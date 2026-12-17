"""Sinais sem fala para condução óssea.

Esquerda e direita usam o mesmo tom: quem indica o lado é o fone que toca. O ritmo dos pulsos acelera com
o nível; no nível máximo o som fica contínuo. Frequências baixas (150 Hz)
são sentidas mais como vibração, por isso ficam com o alerta de frente.
"""
import numpy as np
from scipy.io import wavfile

from .decisao import NIVEL_MAXIMO

TAXA_AMOSTRAGEM = 44100
ASSINATURAS = {
    "frente": {"frequencia": 150, "volume": (1.0, 1.0)},
    "esquerda": {"frequencia": 400, "volume": (1.0, 0.0)},
    "direita": {"frequencia": 400, "volume": (0.0, 1.0)},
    "sem_visao": {"frequencia": 1000, "volume": (0.5, 0.5)},
}


def pulsos_por_segundo(nivel):
    return np.where(nivel > 0, 1.0 + (nivel - 1) * 0.9, 0.0)


def suavizar(sinal, ms=5):
    n = int(TAXA_AMOSTRAGEM * ms / 1000)
    return np.convolve(sinal, np.ones(n) / n, mode="same")


def sintetizar(niveis_por_quadro, fps):
    """niveis_por_quadro: lista de dicts {direcao: nivel}, um por quadro."""
    duracao = len(niveis_por_quadro) / fps
    n = int(duracao * TAXA_AMOSTRAGEM)
    t = np.arange(n) / TAXA_AMOSTRAGEM
    quadro = np.minimum((t * fps).astype(int), len(niveis_por_quadro) - 1)
    saida = np.zeros((n, 2))
    for direcao, assinatura in ASSINATURAS.items():
        nivel = np.array([q.get(direcao, 0) for q in niveis_por_quadro], dtype=float)[quadro]
        if not nivel.any():
            continue
        fase = np.cumsum(pulsos_por_segundo(nivel)) / TAXA_AMOSTRAGEM
        ligado = ((fase % 1.0) < 0.5) | (nivel >= NIVEL_MAXIMO)
        envelope = suavizar(ligado * (0.3 + 0.7 * nivel / NIVEL_MAXIMO))
        tom = np.sin(2 * np.pi * assinatura["frequencia"] * t) * envelope
        saida += tom[:, None] * np.array(assinatura["volume"])
    pico = np.abs(saida).max()
    return saida / pico * 0.9 if pico > 0 else saida


def salvar_wav(caminho, audio):
    wavfile.write(caminho, TAXA_AMOSTRAGEM, (audio * 32767).astype(np.int16))
