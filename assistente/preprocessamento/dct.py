"""DCT 2D em blocos 8x8."""
import numpy as np
from scipy.fftpack import dct, idct


def em_blocos(img, n=8):
    h, w = img.shape
    h, w = h - h % n, w - w % n
    return img[:h, :w].reshape(h // n, n, w // n, n).swapaxes(1, 2)


def de_blocos(blocos):
    by, bx, n, _ = blocos.shape
    return blocos.swapaxes(1, 2).reshape(by * n, bx * n)


def dct_blocos(img, n=8):
    """Separabilidade: DCT 1D nas colunas e depois nas linhas de cada bloco."""
    blocos = em_blocos(img.astype(np.float32), n)
    return dct(dct(blocos, norm="ortho", axis=-2), norm="ortho", axis=-1)


def idct_blocos(coef):
    return de_blocos(idct(idct(coef, norm="ortho", axis=-2), norm="ortho", axis=-1))
