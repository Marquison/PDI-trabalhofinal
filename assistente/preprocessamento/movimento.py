import numpy as np


def imagem_dc(cinza, n=8):
    """Média de cada bloco 8x8: é o coeficiente DC da DCT dividido por 8."""
    h, w = cinza.shape
    h, w = h - h % n, w - w % n
    blocos = cinza[:h, :w].astype(np.float32).reshape(h // n, n, w // n, n)
    return blocos.mean(axis=(1, 3))


def diferenca_media(atual, anterior):
    """Diferença média entre quadros, em % do brilho médio (funciona no escuro também)."""
    if anterior is None or atual.shape != anterior.shape:
        return float("inf")
    diferenca = np.abs(atual.astype(np.float32) - anterior).mean()
    return float(100 * diferenca / (anterior.mean() + 10))
