import numpy as np
from scipy.fft import dctn

from assistente.preprocessamento import dct, jpeg, movimento, nitidez, realce

rng = np.random.default_rng(0)


def test_dct_igual_a_do_scipy():
    bloco = rng.uniform(0, 255, (8, 8)).astype(np.float32)
    assert np.allclose(dct.dct_blocos(bloco)[0, 0], dctn(bloco, norm="ortho"), atol=1e-3)


def test_idct_reconstroi_a_imagem():
    img = rng.uniform(0, 255, (32, 48)).astype(np.float32)
    assert np.allclose(dct.idct_blocos(dct.dct_blocos(img)), img, atol=1e-2)


def test_imagem_dc_e_o_coeficiente_dc_dividido_por_8():
    img = rng.uniform(0, 255, (24, 32)).astype(np.float32)
    assert np.allclose(movimento.imagem_dc(img), dct.dct_blocos(img)[..., 0, 0] / 8, atol=1e-2)


def test_borrao_reduz_o_indice_de_nitidez():
    img = rng.uniform(0, 255, (64, 64)).astype(np.float32)
    borrada = (img + np.roll(img, 1, 1) + np.roll(img, 2, 1) + np.roll(img, 3, 1)) / 4
    assert nitidez.indice_nitidez(borrada) < nitidez.indice_nitidez(img)


def test_equalizacao_clareia_e_a_limitada_amplifica_menos():
    escura = np.clip(rng.normal(20, 4, (64, 64, 3)), 0, 255).astype(np.uint8)
    normal = realce.equalizar_luminancia(escura)
    limitada = realce.equalizar_limitado(escura)
    assert normal.mean() > escura.mean()
    assert limitada.std() < normal.std()


def test_jpeg_reduzido_tem_um_oitavo_do_tamanho():
    img = np.zeros((160, 320, 3), np.uint8)
    assert jpeg.decodificar(jpeg.comprimir(img), 8, cinza=True).shape == (20, 40)
