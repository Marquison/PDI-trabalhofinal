import math

import numpy as np

from assistente.alerta import decisao, som
from assistente.config import Config
from assistente.geometria import colisao
from assistente.geometria.camera import Camera
from assistente.geometria.corredor import obstaculo_no_corredor

cfg = Config()
camera = Camera(1280, 720, 70)


def test_distancia_pinhole():
    altura_px = camera.f * 1.7 / 3.0
    assert math.isclose(camera.distancia_pinhole(altura_px, 1.7), 3.0)


def test_tempo_ate_colisao_pela_escala():
    tempos = np.arange(0, 1, 0.1)
    alturas = 100 / (3.0 - 1.0 * tempos)
    assert math.isclose(colisao.ttc_por_escala(tempos, alturas), 2.1, rel_tol=0.2)


def test_parado_nao_gera_colisao():
    tempos = np.arange(0, 1, 0.1)
    assert colisao.ttc_por_distancia(tempos, np.full(10, 2.0)) == math.inf


def test_nivel_sobe_a_cada_30_cm():
    niveis = [decisao.nivel_por_distancia(d, cfg) for d in (3.1, 2.9, 2.6, 2.3, 0.2)]
    assert niveis == [0, 1, 2, 3, 10]


def test_objeto_ao_lado_e_longe_e_ignorado():
    assert decisao.avaliar(2.0, 1.5, 1.5, math.inf, cfg, "x") is None


def test_parede_no_corredor_e_chao_livre():
    parede = np.full((90, 160), 1.5, np.float32)
    assert math.isclose(obstaculo_no_corredor(parede, camera, cfg)[0], 1.5, rel_tol=0.01)
    longe = np.full((90, 160), 20.0, np.float32)
    assert obstaculo_no_corredor(longe, camera, cfg)[0] in (None, 20.0)


def test_cada_direcao_tem_sua_frequencia():
    for direcao, assinatura in som.ASSINATURAS.items():
        audio = som.sintetizar([{direcao: 10}] * 30, 30).sum(axis=1)
        pico = np.argmax(np.abs(np.fft.rfft(audio))) * som.TAXA_AMOSTRAGEM / len(audio)
        assert abs(pico - assinatura["frequencia"]) < 5
