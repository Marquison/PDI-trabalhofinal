from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Medida:
    caixa: np.ndarray
    classe: str
    confianca: float
    distancia: float
    lateral: float
    cortada: bool


@dataclass
class Trilha:
    id: int
    classe: str
    historico: deque = field(default_factory=lambda: deque(maxlen=30))

    @property
    def ultima(self):
        return self.historico[-1][1]

    def serie(self, janela_s):
        t_final = self.historico[-1][0]
        recentes = [(t, m) for t, m in self.historico if t_final - t <= janela_s]
        return [t for t, _ in recentes], [m for _, m in recentes]


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


class Rastreador:
    """Associa detecções entre quadros pela sobreposição (IoU) das caixas."""

    def __init__(self, iou_minimo=0.2, validade_s=1.0):
        self.iou_minimo = iou_minimo
        self.validade_s = validade_s
        self.trilhas = {}
        self.proximo_id = 0

    def atualizar(self, t, medidas):
        self.trilhas = {i: tr for i, tr in self.trilhas.items()
                        if t - tr.historico[-1][0] <= self.validade_s}
        pares = sorted(
            ((iou(tr.ultima.caixa, m.caixa), i, j)
             for i, tr in self.trilhas.items()
             for j, m in enumerate(medidas) if tr.classe == m.classe),
            reverse=True)
        usadas_t, usadas_m, atualizadas = set(), set(), []
        for valor, i, j in pares:
            if valor < self.iou_minimo or i in usadas_t or j in usadas_m:
                continue
            usadas_t.add(i)
            usadas_m.add(j)
            self.trilhas[i].historico.append((t, medidas[j]))
            atualizadas.append(self.trilhas[i])
        for j, m in enumerate(medidas):
            if j not in usadas_m:
                nova = Trilha(self.proximo_id, m.classe)
                nova.historico.append((t, m))
                self.trilhas[self.proximo_id] = nova
                self.proximo_id += 1
                atualizadas.append(nova)
        return atualizadas
