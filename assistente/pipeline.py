import csv
import math
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np

from .alerta.decisao import DIRECOES, avaliar, combinar
from .alerta.som import salvar_wav, sintetizar
from .config import PASTA_MODELOS
from .desenho import desenhar
from .geometria.camera import Camera
from .geometria.colisao import lateral_prevista, ttc_por_distancia, ttc_por_escala
from .geometria.corredor import obstaculo_no_corredor
from .percepcao.detector import Detector
from .percepcao.profundidade import Profundidade
from .percepcao.rastreador import Medida, Rastreador
from .preprocessamento.jpeg import comprimir, decodificar
from .preprocessamento.movimento import diferenca_media, imagem_dc
from .preprocessamento.nitidez import FiltroBorrao, indice_nitidez
from .preprocessamento.realce import brilho_medio, equalizar_limitado
from .video import criar_gravador, finalizar_video, ler_quadros, propriedades


@contextmanager
def cronometro(tempos, etapa):
    inicio = time.perf_counter()
    yield
    tempos[etapa] = tempos.get(etapa, 0.0) + (time.perf_counter() - inicio) * 1000


@dataclass
class Estado:
    t: float
    rodou_rede: bool
    motivo: str
    movimento: float = 0.0
    nitidez: float = 0.0
    escuro: bool = False
    objetos: list = field(default_factory=list)
    obstaculo: float = None
    profundidade: np.ndarray = None
    mascara_corredor: np.ndarray = None
    ameacas: list = field(default_factory=list)
    niveis: dict = field(default_factory=lambda: dict.fromkeys(DIRECOES, 0))
    tempos_ms: dict = field(default_factory=dict)

    def linha_log(self):
        linha = {"t": round(self.t, 3), "rodou_rede": int(self.rodou_rede), "motivo": self.motivo,
                 "movimento": round(self.movimento, 2), "nitidez": round(self.nitidez, 4),
                 "escuro": int(self.escuro), "objetos": len(self.objetos),
                 "obstaculo_m": "" if self.obstaculo is None else round(self.obstaculo, 2)}
        linha.update({f"nivel_{d}": n for d, n in self.niveis.items()})
        principal = max(self.ameacas, key=lambda a: a.nivel, default=None)
        linha["ameaca"] = principal.origem if principal else ""
        linha["ameaca_dist_m"] = round(principal.distancia, 2) if principal else ""
        linha["ameaca_ttc_s"] = round(principal.ttc, 2) if principal and principal.ttc < 99 else ""
        linha.update({f"ms_{k}": round(v, 2) for k, v in self.tempos_ms.items()})
        return linha


def fator_reducao(largura, tamanho_entrada):
    fator = 1
    while fator < 8 and largura / (fator * 2) >= tamanho_entrada:
        fator *= 2
    return fator


class Assistente:
    def __init__(self, cfg, largura, altura):
        self.cfg = cfg
        self.camera = Camera(largura, altura, cfg.fov_horizontal_graus,
                             cfg.altura_camera_m, cfg.inclinacao_camera_graus)
        self.detector = Detector(PASTA_MODELOS / cfg.modelo_deteccao, cfg.tamanho_entrada,
                                 cfg.confianca_minima, cfg.classes)
        self.profundidade = (Profundidade(PASTA_MODELOS / cfg.modelo_profundidade,
                                          cfg.tamanho_entrada)
                             if cfg.usar_profundidade else None)
        self.fator = fator_reducao(largura, cfg.tamanho_entrada)
        self.rastreador = Rastreador()
        self.filtro_borrao = FiltroBorrao(cfg.fracao_borrao)
        self.historico_corredor = deque(maxlen=30)
        self.dc_referencia = None
        self.ultimo_t = -math.inf
        self.ultimo = None

    def processar(self, t, quadro):
        cfg, tempos = self.cfg, {}
        dados = comprimir(quadro, cfg.qualidade_jpeg) if cfg.simular_mjpeg else None

        with cronometro(tempos, "movimento"):
            if dados:
                dc = decodificar(dados, 8, cinza=True).astype(np.float32)
            else:
                dc = imagem_dc(cv2.cvtColor(quadro, cv2.COLOR_BGR2GRAY))
            movimento = diferenca_media(dc, self.dc_referencia)

        if dc.mean() < cfg.brilho_sem_visao:
            return self._sem_visao(t, movimento, tempos)

        decorrido = t - self.ultimo_t
        forcado = decorrido >= cfg.intervalo_maximo_s
        mexeu = not cfg.usar_filtro_movimento or movimento > cfg.limiar_movimento
        if not forcado and (decorrido < cfg.intervalo_minimo_s or not mexeu):
            return self._repetir(t, "parado" if not mexeu else "intervalo", movimento, tempos)

        with cronometro(tempos, "decodificacao"):
            if dados:
                imagem = decodificar(dados, self.fator)
            else:
                h, w = quadro.shape[:2]
                imagem = cv2.resize(quadro, (w // self.fator, h // self.fator),
                                    interpolation=cv2.INTER_AREA)

        with cronometro(tempos, "nitidez"):
            nitidez = indice_nitidez(cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY))
            borrado = self.filtro_borrao.borrado(nitidez)
        if cfg.usar_filtro_borrao and borrado and decorrido < 2 * cfg.intervalo_maximo_s:
            return self._repetir(t, "borrado", movimento, tempos, nitidez)

        with cronometro(tempos, "realce"):
            escuro = cfg.usar_equalizacao and brilho_medio(imagem) < cfg.brilho_escuro
            if escuro:
                imagem = equalizar_limitado(imagem)

        with cronometro(tempos, "deteccao"):
            deteccoes = self.detector.detectar(imagem)

        profundidade = None
        if self.profundidade:
            with cronometro(tempos, "profundidade"):
                profundidade = self.profundidade.estimar(imagem)

        with cronometro(tempos, "geometria"):
            escala = quadro.shape[1] / imagem.shape[1]
            medidas = [self._medir(d, escala, profundidade) for d in deteccoes]
            trilhas = self.rastreador.atualizar(t, medidas)
            objetos, ameacas = self._avaliar_objetos(trilhas)
            obstaculo, mascara = None, None
            if profundidade is not None:
                obstaculo, mascara = obstaculo_no_corredor(profundidade, self.camera, cfg)
                ameaca = self._avaliar_corredor(t, obstaculo)
                if ameaca:
                    ameacas.append(ameaca)

        self.dc_referencia = dc
        self.ultimo_t = t
        self.ultimo = Estado(t, True, "processado", movimento, nitidez, escuro, objetos,
                             obstaculo, profundidade, mascara, ameacas, combinar(ameacas), tempos)
        return self.ultimo

    def _sem_visao(self, t, movimento, tempos):
        """Imagem preta não é caminho livre: esquece o passado e avisa o usuário."""
        self.ultimo, self.ultimo_t, self.dc_referencia = None, -math.inf, None
        self.historico_corredor.clear()
        niveis = dict.fromkeys(DIRECOES, 0) | {"sem_visao": 3}
        return Estado(t, False, "sem_visao", movimento, escuro=True, niveis=niveis, tempos_ms=tempos)

    def _repetir(self, t, motivo, movimento, tempos, nitidez=0.0):
        if self.ultimo is None:
            return Estado(t, False, motivo, movimento, nitidez, tempos_ms=tempos)
        u = self.ultimo
        return Estado(t, False, motivo, movimento, nitidez, u.escuro, u.objetos, u.obstaculo,
                      u.profundidade, u.mascara_corredor, u.ameacas, u.niveis, tempos)

    def _medir(self, det, escala, profundidade):
        caixa = det.caixa * escala
        altura_quadro = self.camera.altura
        cortada = caixa[1] <= 0.02 * altura_quadro or caixa[3] >= 0.98 * altura_quadro
        altura_real = self.cfg.classes[det.classe]
        d_pinhole = self.camera.distancia_pinhole(caixa[3] - caixa[1], altura_real)
        d_prof = self._profundidade_na_caixa(caixa, profundidade)
        if det.classe == "person" and not cortada:
            distancia = d_pinhole
        else:
            distancia = d_prof if d_prof is not None else d_pinhole
        lateral = self.camera.lateral_m((caixa[0] + caixa[2]) / 2, distancia)
        return Medida(caixa, det.classe, det.confianca, distancia, lateral, cortada)

    def _profundidade_na_caixa(self, caixa, profundidade):
        if profundidade is None:
            return None
        h, w = profundidade.shape
        sx, sy = w / self.camera.largura, h / self.camera.altura
        x1, y1, x2, y2 = caixa
        mx, my = (x2 - x1) / 4, (y2 - y1) / 4
        regiao = profundidade[int((y1 + my) * sy):max(int((y2 - my) * sy), int((y1 + my) * sy) + 1),
                              int((x1 + mx) * sx):max(int((x2 - mx) * sx), int((x1 + mx) * sx) + 1)]
        return float(np.median(regiao)) if regiao.size else None

    def _avaliar_objetos(self, trilhas):
        objetos, ameacas = [], []
        for trilha in trilhas:
            tempos, medidas = trilha.serie(1.0)
            atual = medidas[-1]
            if not atual.cortada:
                ttc = ttc_por_escala(tempos, [m.caixa[3] - m.caixa[1] for m in medidas])
            else:
                ttc = ttc_por_distancia(tempos, [m.distancia for m in medidas])
            futura = lateral_prevista(tempos, [m.lateral for m in medidas], min(ttc, 3.0))
            ameaca = avaliar(atual.distancia, atual.lateral, futura, ttc, self.cfg,
                             f"{atual.classe}#{trilha.id}")
            objetos.append((trilha.id, atual, ttc, ameaca))
            if ameaca:
                ameacas.append(ameaca)
        return objetos, ameacas

    def _avaliar_corredor(self, t, obstaculo):
        if obstaculo is None:
            self.historico_corredor.clear()
            return None
        self.historico_corredor.append((t, obstaculo))
        recentes = [(ti, d) for ti, d in self.historico_corredor if t - ti <= 1.0]
        ttc = ttc_por_distancia([r[0] for r in recentes], [r[1] for r in recentes])
        return avaliar(obstaculo, 0.0, 0.0, ttc, self.cfg, "corredor")


def processar_video(caminho, cfg, pasta_saida, desenhar_video=True, limite_quadros=None):
    pasta_saida.mkdir(parents=True, exist_ok=True)
    props = propriedades(caminho)
    assistente = Assistente(cfg, props["largura"], props["altura"])
    gravador = None
    if desenhar_video:
        gravador = criar_gravador(pasta_saida / "_sem_audio.mp4", props["fps"],
                                  props["largura"], props["altura"])
    linhas, niveis, tempo_total = [], [], 0.0
    for indice, t, quadro in ler_quadros(caminho):
        if limite_quadros and indice >= limite_quadros:
            break
        inicio = time.perf_counter()
        estado = assistente.processar(t, quadro)
        tempo_total += time.perf_counter() - inicio
        linhas.append(estado.linha_log())
        niveis.append(estado.niveis)
        if gravador:
            gravador.write(desenhar(quadro, estado, assistente.camera, cfg))

    with open(pasta_saida / "log.csv", "w", newline="") as arquivo:
        campos = list(dict.fromkeys(k for linha in linhas for k in linha))
        escritor = csv.DictWriter(arquivo, fieldnames=campos, restval="")
        escritor.writeheader()
        escritor.writerows(linhas)

    salvar_wav(pasta_saida / "alertas.wav", sintetizar(niveis, props["fps"]))
    if gravador:
        gravador.release()
        audio = pasta_saida / "alertas.wav" if cfg.som_no_video else None
        finalizar_video(pasta_saida / "_sem_audio.mp4", pasta_saida / "video_com_alertas.mp4", audio)
        (pasta_saida / "_sem_audio.mp4").unlink()
        if audio:
            audio.unlink()  # o som já está dentro do vídeo

    quadros = len(linhas)
    return {
        "quadros": quadros,
        "fracao_rede": sum(l["rodou_rede"] for l in linhas) / max(quadros, 1),
        "ms_por_quadro": tempo_total * 1000 / max(quadros, 1),
        "fps_processamento": quadros / tempo_total if tempo_total else 0.0,
        "fps_video": props["fps"],
    }
