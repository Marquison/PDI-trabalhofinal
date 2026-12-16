"""A "rédea": um tubo imaginário à frente do corpo do usuário.

Largura = ombros, altura = do chão até um pouco acima da cabeça.
Só o que estiver dentro do tubo está de fato no caminho.
"""
import numpy as np


def dentro_do_corredor(x, cfg, folga=0.0):
    return abs(x) <= cfg.largura_corredor_m / 2 + folga


def mascara_corredor(x, y, z, cfg):
    meia_largura = cfg.largura_corredor_m / 2
    acima_do_chao = y < cfg.altura_camera_m - cfg.folga_chao_m
    abaixo_do_teto = y > -cfg.folga_cabeca_m
    return (np.abs(x) <= meia_largura) & acima_do_chao & abaixo_do_teto & (z > 0.1)


def obstaculo_no_corredor(profundidade, camera, cfg, fracao_minima=0.02):
    """Distância em que o tubo já tem uma área sólida ocupada (ignora pixels soltos)."""
    x, y, z = camera.nuvem_de_pontos(profundidade)
    mascara = mascara_corredor(x, y, z, cfg)
    k = int(fracao_minima * mascara.size)
    if mascara.sum() <= k:
        return None, mascara
    return float(np.partition(z[mascara], k)[k]), mascara


def trapezio_no_chao(camera, cfg, perto=0.8, longe=5.0):
    meia = cfg.largura_corredor_m / 2
    chao = cfg.altura_camera_m
    cantos = [(-meia, perto), (-meia, longe), (meia, longe), (meia, perto)]
    return np.array([camera.projetar(x, chao, z) for x, z in cantos], dtype=np.int32)
