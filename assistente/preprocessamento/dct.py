import numpy as np


def matriz_dct(n=8):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    c[0] /= np.sqrt(2)
    return c.astype(np.float32)


def em_blocos(img, n=8):
    h, w = img.shape
    h, w = h - h % n, w - w % n
    return img[:h, :w].reshape(h // n, n, w // n, n).swapaxes(1, 2)


def de_blocos(blocos):
    by, bx, n, _ = blocos.shape
    return blocos.swapaxes(1, 2).reshape(by * n, bx * n)


def dct_blocos(img, n=8):
    c = matriz_dct(n)
    return c @ em_blocos(img.astype(np.float32), n) @ c.T


def idct_blocos(coef):
    c = matriz_dct(coef.shape[-1])
    return de_blocos(c.T @ coef @ c)


def dct2(img):
    a = matriz_dct(img.shape[0])
    b = matriz_dct(img.shape[1])
    return a @ img.astype(np.float32) @ b.T


def idct2(coef):
    a = matriz_dct(coef.shape[0])
    b = matriz_dct(coef.shape[1])
    return a.T @ coef @ b
