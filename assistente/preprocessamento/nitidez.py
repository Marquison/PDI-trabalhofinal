from collections import deque

import numpy as np

from .dct import dct_blocos

_u, _v = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
ALTAS_FREQUENCIAS = (_u + _v) >= 5


def indice_nitidez(cinza):
    """Fração da energia AC que está nas altas frequências da DCT 8x8."""
    energia = dct_blocos(cinza) ** 2
    ac = energia.sum(axis=(-1, -2)) - energia[..., 0, 0]
    alta = (energia * ALTAS_FREQUENCIAS).sum(axis=(-1, -2))
    com_textura = ac > 64 * 25
    if not com_textura.any():
        return 0.0
    return float(alta[com_textura].sum() / ac[com_textura].sum())


class FiltroBorrao:
    """Compara a nitidez do quadro com a mediana dos quadros recentes."""

    def __init__(self, fracao=0.5, janela=10):
        self.fracao = fracao
        self.historico = deque(maxlen=janela)

    def borrado(self, indice):
        self.historico.append(indice)
        if len(self.historico) < 5:
            return False
        return indice < self.fracao * float(np.median(self.historico))
