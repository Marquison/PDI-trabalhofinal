import cv2
from ultralytics import YOLO

LARGURA_MAPA = 160


class Profundidade:
    """YOLO26-depth: distância em metros para cada pixel, com uma câmera só."""

    def __init__(self, caminho, tamanho_entrada):
        self.modelo = YOLO(str(caminho), task="depth")
        self.tamanho = tamanho_entrada

    def estimar(self, bgr):
        r = self.modelo.predict(bgr, imgsz=self.tamanho, verbose=False)[0]
        mapa = r.depth.data.cpu().numpy()
        h, w = mapa.shape
        return cv2.resize(mapa, (LARGURA_MAPA, int(h * LARGURA_MAPA / w)), interpolation=cv2.INTER_AREA)
