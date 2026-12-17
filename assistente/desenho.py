import math

import cv2
import numpy as np

from .alerta.decisao import DIRECOES, NIVEL_MAXIMO
from .geometria.corredor import trapezio_no_chao
from .preprocessamento.realce import equalizar_limitado

NOMES = {"person": "pessoa", "bicycle": "bicicleta", "car": "carro", "motorcycle": "moto",
         "bus": "onibus", "truck": "caminhao", "bench": "banco", "dog": "cachorro",
         "cat": "gato", "chair": "cadeira", "couch": "sofa", "bed": "cama",
         "dining table": "mesa", "potted plant": "planta", "tv": "tv",
         "refrigerator": "geladeira", "toilet": "vaso", "fire hydrant": "hidrante",
         "suitcase": "mala"}

VERDE    = (80, 200, 80)
AMARELO  = (0, 200, 200)
VERMELHO = (40, 40, 230)
BRANCO   = (255, 255, 255)
CINZA    = (150, 150, 150)


def cor_do_nivel(nivel):
    if nivel == 0:
        return VERDE
    return AMARELO if nivel < 6 else VERMELHO


def texto(img, msg, pos, escala, cor=BRANCO, espessura=1):
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), espessura + 2, cv2.LINE_AA)
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, espessura, cv2.LINE_AA)


def desenhar_corredor(img, camera, cfg, nivel):
    camada = img.copy()
    cv2.fillPoly(camada, [trapezio_no_chao(camera, cfg)], cor_do_nivel(nivel))
    cv2.addWeighted(camada, 0.25, img, 0.75, 0, img)


def desenhar_objetos(img, objetos, escala):
    for id_, medida, ttc, ameaca in objetos:
        x1, y1, x2, y2 = medida.caixa.astype(int)
        cor = cor_do_nivel(ameaca.nivel if ameaca else 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), cor, max(2, int(2 * escala)))
        rotulo = f"{NOMES.get(medida.classe, medida.classe)} {medida.distancia:.1f}m"
        if math.isfinite(ttc):
            rotulo += f" colide {ttc:.1f}s"
        texto(img, rotulo, (x1, max(y1 - 8, 20)), 0.6 * escala, cor, max(1, int(escala)))


def desenhar_painel(img, estado, escala):
    h, w = img.shape[:2]
    largura = int(w / 3)
    for i, direcao in enumerate(DIRECOES):
        nivel = estado.niveis[direcao]
        x = i * largura
        cv2.rectangle(img, (x + 10, 10), (x + largura - 10, int(50 * escala)), (40, 40, 40), -1)
        preenchido = int((largura - 20) * nivel / NIVEL_MAXIMO)
        cv2.rectangle(img, (x + 10, 10), (x + 10 + preenchido, int(50 * escala)), cor_do_nivel(nivel), -1)
        texto(img, f"{direcao} {nivel}", (x + 20, int(40 * escala)), 0.8 * escala, BRANCO, max(1, int(2 * escala)))

    status = "rede: rodou" if estado.rodou_rede else f"rede: pulada ({estado.motivo})"
    if estado.motivo == "sem_visao":
        texto(img, "SEM VISAO", (int(w * 0.2), h // 2), 2.0 * escala, VERMELHO, 3)
    elif estado.escuro:
        status += " | escuro: equalizado"
    if estado.obstaculo is not None:
        status += f" | corredor: obstaculo a {estado.obstaculo:.1f}m"
    texto(img, status, (15, h - 20), 0.6 * escala, BRANCO if estado.rodou_rede else CINZA, max(1, int(escala)))


def desenhar_profundidade(img, estado, escala):
    if estado.profundidade is None:
        return
    h, w = img.shape[:2]
    largura = int(w * 0.25)
    altura = int(largura * estado.profundidade.shape[0] / estado.profundidade.shape[1])
    normal = np.clip(estado.profundidade / 6.0, 0, 1)
    mapa = cv2.applyColorMap(((1 - normal) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    if estado.mascara_corredor is not None:
        mapa[estado.mascara_corredor] = (0.5 * mapa[estado.mascara_corredor] + (0, 127, 0)).astype(np.uint8)
    mapa = cv2.resize(mapa, (largura, altura))
    y0, x0 = h - altura - int(50 * escala), w - largura - 10
    img[y0:y0 + altura, x0:x0 + largura] = mapa
    texto(img, "profundidade (verde = corredor)", (x0, y0 - 8), 0.45 * escala)


def desenhar(quadro, estado, camera, cfg):
    realcar = cfg.mostrar_equalizado and estado.escuro and estado.motivo != "sem_visao"
    img = equalizar_limitado(quadro) if realcar else quadro.copy()
    escala = max(img.shape[1] / 1280, 0.6)
    if estado.motivo != "sem_visao":
        desenhar_corredor(img, camera, cfg, estado.niveis["frente"])
    desenhar_objetos(img, estado.objetos, escala)
    desenhar_profundidade(img, estado, escala)
    desenhar_painel(img, estado, escala)
    return img
