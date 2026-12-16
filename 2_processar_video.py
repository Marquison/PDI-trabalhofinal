"""Roda o pipeline completo num vídeo salvo.

Uso: python 2_processar_video.py videos/casa.mp4
Sem argumentos, processa todos os vídeos de videos.
Saída em saida/<nome do vídeo>/: vídeo anotado com os sons, log.csv e resumo.json.
"""
import argparse
import json
from pathlib import Path

from assistente.config import PASTA_SAIDA, PASTA_VIDEOS, Config
from assistente.pipeline import processar_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument("--limite", type=int, help="processa só os N primeiros quadros")
    args = parser.parse_args()

    videos = args.videos or sorted(v for v in PASTA_VIDEOS.iterdir()
                                   if v.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))
    for video in videos:
        if not video.exists():
            print(f"{video.name}: não encontrado, pulando")
            continue
        pasta = PASTA_SAIDA / video.stem
        resumo = processar_video(video, Config(), pasta, limite_quadros=args.limite)
        (pasta / "resumo.json").write_text(json.dumps(resumo, indent=2))
        print(f"{video.name}: {resumo['quadros']} quadros, rede rodou em "
              f"{resumo['fracao_rede']:.0%}, {resumo['fps_processamento']:.1f} fps -> {pasta}")


if __name__ == "__main__":
    main()
