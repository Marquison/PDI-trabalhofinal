"""Simula uma câmera MJPEG: cada quadro chega comprimido em blocos DCT 8x8.

O decodificador JPEG (libjpeg) consegue entregar a imagem em 1/2, 1/4 ou 1/8
do tamanho usando só os coeficientes DCT de baixa frequência. Em 1/8 ele usa
apenas o coeficiente DC de cada bloco, então quase não faz IDCT.
"""
import io

import cv2
import numpy as np
from PIL import Image


def comprimir(bgr, qualidade=80):
    ok, dados = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return dados.tobytes()


def decodificar(dados, fator=1, cinza=False):
    imagem = Image.open(io.BytesIO(dados))
    modo = "L" if cinza else "RGB"
    if fator > 1:
        imagem.draft(modo, (imagem.width // fator, imagem.height // fator))
    matriz = np.asarray(imagem.convert(modo))
    return matriz if cinza else np.ascontiguousarray(matriz[..., ::-1])
