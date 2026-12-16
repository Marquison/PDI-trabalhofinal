from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Deteccao:
    caixa: np.ndarray
    classe: str
    confianca: float


class Detector:
    def __init__(self, caminho, tamanho_entrada, confianca, classes):
        self.modelo = YOLO(str(caminho), task="detect")
        self.tamanho = tamanho_entrada
        self.confianca = confianca
        self.classes = set(classes)

    def detectar(self, bgr):
        r = self.modelo.predict(bgr, imgsz=self.tamanho, conf=self.confianca, verbose=False)[0]
        nomes = r.names
        caixas = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        return [Deteccao(c, nomes[k], float(p))
                for c, k, p in zip(caixas, classes, confs) if nomes[k] in self.classes]
