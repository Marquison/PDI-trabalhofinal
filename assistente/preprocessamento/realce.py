import numpy as np

from .dct import dct_blocos, idct_blocos

RGB_PARA_YIQ = np.array([[0.299, 0.587, 0.114],
                         [0.596, -0.274, -0.322],
                         [0.211, -0.523, 0.312]], dtype=np.float32)
YIQ_PARA_RGB = np.linalg.inv(RGB_PARA_YIQ).astype(np.float32)


def equalizar_histograma(canal, niveis=256):
    valores = np.clip(np.round(canal), 0, niveis - 1).astype(np.int64)
    histograma = np.bincount(valores.ravel(), minlength=niveis)
    tabela = np.round((niveis - 1) * np.cumsum(histograma) / valores.size)
    return tabela[valores].astype(np.float32)


def brilho_medio(bgr):
    rgb = bgr[..., ::-1].astype(np.float32)
    return float((rgb @ RGB_PARA_YIQ[0]).mean())


def equalizar_luminancia(bgr):
    """Equaliza só o Y (YIQ) para não distorcer as cores."""
    yiq = bgr[..., ::-1].astype(np.float32) @ RGB_PARA_YIQ.T
    yiq[..., 0] = equalizar_histograma(yiq[..., 0])
    rgb = yiq @ YIQ_PARA_RGB.T
    return np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8)[..., ::-1])


def _aplicar_no_y(bgr, funcao):
    yiq = bgr[..., ::-1].astype(np.float32) @ RGB_PARA_YIQ.T
    y_novo = funcao(yiq[..., 0])
    ganho = (y_novo + 1) / (yiq[..., 0] + 1)
    yiq[..., 0] = y_novo
    yiq[..., 1:] *= np.minimum(ganho, 3)[..., None]
    rgb = yiq @ YIQ_PARA_RGB.T
    return np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8)[..., ::-1])


def corrigir_gama(bgr, alvo=110.0):
    """Gama automático: escolhe o expoente que leva o brilho médio até o alvo."""
    def funcao(y):
        media = np.clip(y.mean(), 1, alvo)
        gama = max(np.log(alvo / 255) / np.log(media / 255), 0.25)
        return 255 * (np.clip(y, 0, 255) / 255) ** gama
    return _aplicar_no_y(bgr, funcao)


def equalizar_limitado(bgr, limite=3.0):
    """Equalização com o histograma "podado", para amplificar menos o ruído."""
    def funcao(y):
        valores = np.clip(np.round(y), 0, 255).astype(np.int64)
        histograma = np.bincount(valores.ravel(), minlength=256).astype(np.float64)
        teto = limite * valores.size / 256
        excesso = np.maximum(histograma - teto, 0).sum()
        histograma = np.minimum(histograma, teto) + excesso / 256
        return (255 * np.cumsum(histograma) / valores.size)[valores].astype(np.float32)
    return _aplicar_no_y(bgr, funcao)


def reduzir_ruido_dct(bgr, forca=2.0):
    """Zera coeficientes DCT pequenos (ruído) e mantém os grandes (estrutura)."""
    def funcao(y):
        h, w = y.shape[0] - y.shape[0] % 8, y.shape[1] - y.shape[1] % 8
        coef = dct_blocos(y[:h, :w])
        sigma = np.median(np.abs(coef[..., 4:, 4:])) / 0.6745
        manter = np.abs(coef) > forca * sigma
        manter[..., 0, 0] = True
        limpo = y.copy()
        limpo[:h, :w] = idct_blocos(coef * manter)
        return limpo
    return _aplicar_no_y(bgr, funcao)
