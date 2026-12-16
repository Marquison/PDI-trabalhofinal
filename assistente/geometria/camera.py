import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """Modelo pinhole. Eixos: X para a direita, Y para baixo, Z para frente."""
    largura: int
    altura: int
    fov_graus: float
    altura_m: float = 1.6
    inclinacao_graus: float = 0.0

    @property
    def f(self):
        return (max(self.largura, self.altura) / 2) / math.tan(math.radians(self.fov_graus) / 2)

    @property
    def cx(self):
        return self.largura / 2

    @property
    def cy(self):
        return self.altura / 2

    def distancia_pinhole(self, altura_px, altura_real_m):
        return self.f * altura_real_m / max(altura_px, 1.0)

    def lateral_m(self, u, z):
        return (u - self.cx) * z / self.f

    def projetar(self, x, y, z):
        """Ponto 3D (no referencial do chão, câmera nivelada) -> pixel."""
        t = math.radians(self.inclinacao_graus)
        yc = y * math.cos(t) - z * math.sin(t)
        zc = y * math.sin(t) + z * math.cos(t)
        return self.cx + self.f * x / zc, self.cy + self.f * yc / zc

    def nuvem_de_pontos(self, profundidade):
        """Mapa de profundidade (m) -> coordenadas X, Y, Z de cada pixel."""
        h, w = profundidade.shape
        f = self.f * w / self.largura
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        z = profundidade
        x = (u - w / 2) * z / f
        y = (v - h / 2) * z / f
        t = math.radians(self.inclinacao_graus)
        return x, y * math.cos(t) + z * math.sin(t), -y * math.sin(t) + z * math.cos(t)
