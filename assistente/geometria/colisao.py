import math

import numpy as np

SEM_COLISAO = math.inf


def inclinacao(tempos, valores):
    if len(tempos) < 3 or tempos[-1] - tempos[0] < 0.2:
        return None
    return float(np.polyfit(tempos, valores, 1)[0])


def ttc_por_distancia(tempos, distancias):
    v = inclinacao(tempos, distancias)
    if v is None or v > -0.05:
        return SEM_COLISAO
    return distancias[-1] / -v


def ttc_por_escala(tempos, alturas_px):
    """Looming: se a altura cresce, d(ln h)/dt = 1/TTC. Não precisa da distância."""
    k = inclinacao(tempos, np.log(np.maximum(alturas_px, 1.0)))
    if k is None or k < 0.05:
        return SEM_COLISAO
    return 1.0 / k


def lateral_prevista(tempos, laterais, horizonte_s):
    v = inclinacao(tempos, laterais)
    return laterais[-1] if v is None else laterais[-1] + v * horizonte_s
