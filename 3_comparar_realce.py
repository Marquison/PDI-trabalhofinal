"""Qual técnica recupera melhor uma cena escura?

Pega quadros claros dos vídeos, escurece de propósito (com ruído e JPEG),
aplica cada técnica e compara a profundidade estimada com a da imagem clara.
Uso: python 3_comparar_realce.py
Saída em saida/comparacao_realce/: tabela.csv e exemplos.jpg
"""
import csv

import cv2
import numpy as np

from assistente.config import PASTA_MODELOS, PASTA_SAIDA, PASTA_VIDEOS, Config
from assistente.geometria.camera import Camera
from assistente.geometria.corredor import obstaculo_no_corredor
from assistente.percepcao.profundidade import Profundidade
from assistente.preprocessamento.jpeg import comprimir, decodificar
from assistente.preprocessamento.realce import (brilho_medio, corrigir_gama, equalizar_limitado,
                                                equalizar_luminancia, reduzir_ruido_dct)

VIZINHOS = 5
ESCURIDAO = (0.15, 0.06)


def media_temporal(quadros):
    return np.mean(quadros, axis=0).astype(np.uint8)


TECNICAS = {
    "sem realce": lambda q: q[-1],
    "equalizacao": lambda q: equalizar_luminancia(q[-1]),
    "equalizacao limitada": lambda q: equalizar_limitado(q[-1]),
    "gama": lambda q: corrigir_gama(q[-1]),
    "limitada + gama": lambda q: corrigir_gama(equalizar_limitado(q[-1])),
    "gama + limpeza DCT": lambda q: reduzir_ruido_dct(corrigir_gama(q[-1])),
    "media de quadros + gama": lambda q: corrigir_gama(media_temporal(q)),
}


def amostras(por_video=15):
    """Grupos de quadros consecutivos e bem iluminados."""
    for caminho in sorted(PASTA_VIDEOS.glob("*.mp4")):
        captura = cv2.VideoCapture(str(caminho))
        total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
        for inicio in np.linspace(0, total - VIZINHOS - 1, por_video).astype(int):
            captura.set(cv2.CAP_PROP_POS_FRAMES, int(inicio))
            grupo = [captura.read() for _ in range(VIZINHOS)]
            if all(ok for ok, _ in grupo) and brilho_medio(grupo[-1][1]) > 80:
                yield [q for _, q in grupo]
        captura.release()


def escurecer(quadro, ganho, rng):
    escuro = quadro.astype(np.float32) * ganho + rng.normal(0, 2, quadro.shape)
    return decodificar(comprimir(np.clip(escuro, 0, 255).astype(np.uint8), 80))


def main():
    cfg = Config()
    modelo = Profundidade(PASTA_MODELOS / cfg.modelo_profundidade, cfg.tamanho_entrada)
    grupos = list(amostras())
    print(f"{len(grupos)} amostras claras")
    rng = np.random.default_rng(0)
    linhas, exemplos = [], []

    for ganho in ESCURIDAO:
        erros = {nome: [] for nome in TECNICAS}
        acertos = {nome: [] for nome in TECNICAS}
        for i, grupo in enumerate(grupos):
            camera = Camera(grupo[-1].shape[1], grupo[-1].shape[0], cfg.fov_horizontal_graus, cfg.altura_camera_m)
            referencia = modelo.estimar(grupo[-1])
            obstaculo_ref = obstaculo_no_corredor(referencia, camera, cfg)[0] or 9.0
            escuros = [escurecer(q, ganho, rng) for q in grupo]
            painel = [grupo[-1]]
            for nome, tecnica in TECNICAS.items():
                imagem = tecnica(escuros)
                mapa = modelo.estimar(imagem)
                obstaculo = obstaculo_no_corredor(mapa, camera, cfg)[0] or 9.0
                erros[nome].append(float(np.mean(np.abs(mapa - referencia) / referencia)))
                alerta_ref = obstaculo_ref < cfg.distancia_inicio_alerta_m
                acertos[nome].append((obstaculo < cfg.distancia_inicio_alerta_m) == alerta_ref)
                painel.append(imagem)
            if i == len(grupos) // 2:
                for nome, img in zip(["original", *TECNICAS], painel):
                    img = cv2.resize(img, (232, 416))
                    cv2.putText(img, nome, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                    exemplos.append(img)
        for nome in TECNICAS:
            linhas.append({"brilho_restante": f"{ganho:.0%}", "tecnica": nome,
                           "erro_profundidade_%": round(100 * float(np.mean(erros[nome])), 1),
                           "alerta_igual_%": round(100 * float(np.mean(acertos[nome])), 1)})

    pasta = PASTA_SAIDA / "comparacao_realce"
    pasta.mkdir(parents=True, exist_ok=True)
    with open(pasta / "tabela.csv", "w", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    colunas = len(TECNICAS) + 1
    grade = [np.hstack(exemplos[i:i + colunas]) for i in range(0, len(exemplos), colunas)]
    cv2.imwrite(str(pasta / "exemplos.jpg"), np.vstack(grade))
    for linha in linhas:
        print("  ".join(f"{v!s:26}" for v in linha.values()))


if __name__ == "__main__":
    main()
