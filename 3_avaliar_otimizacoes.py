"""Quanto cada otimização economiza e quanto ela muda os alertas?

A referência roda a rede em todos os quadros. As outras configurações são
comparadas quadro a quadro com ela.
Uso: python 3_avaliar_otimizacoes.py
Saída em saida/avaliacao/: tabela.csv, decodificacao.csv e sinais.png
"""
import csv
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from assistente.alerta.decisao import DIRECOES
from assistente.alerta.som import ASSINATURAS, TAXA_AMOSTRAGEM, sintetizar
from assistente.config import PASTA_SAIDA, PASTA_VIDEOS, Config
from assistente.pipeline import processar_video
from assistente.preprocessamento.jpeg import comprimir, decodificar

PASTA = PASTA_SAIDA / "avaliacao"
DESLIGADO = dict(usar_filtro_movimento=False, usar_filtro_borrao=False,
                 intervalo_minimo_s=0.0, simular_mjpeg=False)
CONFIGURACOES = {
    "referencia (todos os quadros)": DESLIGADO,
    "+ no maximo 10 vezes por segundo": {**DESLIGADO, "intervalo_minimo_s": 0.1},
    "+ filtro de movimento": {**DESLIGADO, "intervalo_minimo_s": 0.1, "usar_filtro_movimento": True},
    "+ descarte de borrados": {**DESLIGADO, "intervalo_minimo_s": 0.1, "usar_filtro_movimento": True,
                               "usar_filtro_borrao": True},
    "tudo (+ DCT reduzida do MJPEG)": {},
}


def salvar_csv(caminho, linhas):
    with open(caminho, "w", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def rodar(ajustes, video, pasta):
    processar_video(video, Config(**ajustes), pasta, desenhar_video=False)
    with open(pasta / "log.csv") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    niveis = np.array([max(int(l[f"nivel_{d}"]) for d in DIRECOES) for l in linhas])
    custo = [sum(float(v) for k, v in l.items() if k.startswith("ms_") and v) for l in linhas]
    return niveis, np.array(custo), np.array([int(l["rodou_rede"]) for l in linhas])


def avaliar_configuracoes(videos):
    referencias, tabela = {}, []
    for i, (nome, ajustes) in enumerate(CONFIGURACOES.items()):
        niveis, custos, rede = [], [], []
        for video in videos:
            n, c, r = rodar(ajustes, video, PASTA / f"config{i}" / video.stem)
            niveis.append(n), custos.append(c), rede.append(r)
        niveis, custos, rede = map(np.concatenate, (niveis, custos, rede))
        referencias.setdefault("niveis", niveis)
        ref = referencias["niveis"]
        fortes = ref >= 5
        tabela.append({
            "configuracao": nome,
            "rede_rodou_%": round(100 * rede.mean(), 1),
            "ms_por_quadro": round(float(custos.mean()), 1),
            "nivel_parecido_%": round(100 * float((np.abs(niveis - ref) <= 2).mean()), 1),
            "alertas_fortes_perdidos_%": round(100 * float((niveis[fortes] == 0).mean()), 1),
        })
        print(tabela[-1])
    salvar_csv(PASTA / "tabela.csv", tabela)


def medir_decodificacao(video, repeticoes=200):
    """Decodificar o JPEG já reduzido pula parte da IDCT."""
    captura = cv2.VideoCapture(str(video))
    dados = comprimir(cv2.resize(captura.read()[1], (1280, 720)))
    captura.release()
    linhas = []
    for fator in (1, 2, 4, 8):
        inicio = time.perf_counter()
        for _ in range(repeticoes):
            decodificar(dados, fator)
        linhas.append({"tamanho": f"1/{fator}",
                       "ms": round((time.perf_counter() - inicio) * 1000 / repeticoes, 2)})
    salvar_csv(PASTA / "decodificacao.csv", linhas)
    print(linhas)


def desenhar_sinais():
    """Espectro (DFT) de cada sinal. Esquerda e direita coincidem de propósito."""
    plt.figure(figsize=(9, 4))
    for direcao, assinatura in ASSINATURAS.items():
        audio = sintetizar([{direcao: 10}] * 30, 30).sum(axis=1)
        frequencias = np.fft.rfftfreq(len(audio), 1 / TAXA_AMOSTRAGEM)
        espectro = np.abs(np.fft.rfft(audio))
        plt.plot(frequencias, espectro / espectro.max(), linestyle="--" if direcao == "direita" else "-",
                 label=f"{direcao} ({assinatura['frequencia']} Hz)")
    plt.xlim(0, 1200)
    plt.xlabel("frequência (Hz)")
    plt.ylabel("magnitude normalizada")
    plt.title("DFT dos sinais de alerta")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PASTA / "sinais.png", dpi=150)


def main():
    PASTA.mkdir(parents=True, exist_ok=True)
    videos = sorted(PASTA_VIDEOS.glob("*.mp4"))
    desenhar_sinais()
    medir_decodificacao(videos[0])
    avaliar_configuracoes(videos)


if __name__ == "__main__":
    main()
