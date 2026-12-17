"""Menu no terminal: processa os vídeos, gera os resultados ou apaga tudo.

Uso: clique em Run (ou python main.py)
Saída em saida/<nome do vídeo>/: vídeo anotado com os sons, log.csv e resumo.json.
"""
import importlib
import json
import shutil
import sys

from assistente.config import PASTA_SAIDA, PASTA_VIDEOS, Config

EXTENSOES = (".mp4", ".mov", ".avi", ".mkv")


def listar_videos():
    if not PASTA_VIDEOS.exists():
        return []
    return sorted(v for v in PASTA_VIDEOS.iterdir() if v.suffix.lower() in EXTENSOES)


def rodar():
    videos = listar_videos()
    if not videos:
        print(f"Nenhum vídeo em {PASTA_VIDEOS}")
        return

    print("Carregando o pipeline...")
    from assistente.pipeline import processar_video  # demora, só carrega se for usar

    for video in videos:
        print(f"{video.name}: processando...")
        pasta = PASTA_SAIDA / video.stem
        resumo = processar_video(video, Config(), pasta)
        (pasta / "resumo.json").write_text(json.dumps(resumo, indent=2))
        print(f"{video.name}: {resumo['quadros']} quadros, rede rodou em "
              f"{resumo['fracao_rede']:.0%}, {resumo['fps_processamento']:.1f} fps -> {pasta}")


def limpar():
    if not PASTA_SAIDA.exists():
        print("Não há resultados para apagar.")
    elif input("Apagar todos os resultados? (s/n): ").strip().lower() == "s":
        shutil.rmtree(PASTA_SAIDA)
        print("Resultados apagados. Os vídeos de entrada continuam.")


def rodar_script(nome):
    if not listar_videos():
        print(f"Nenhum vídeo em {PASTA_VIDEOS}")
        return
    print("Isso pode levar alguns minutos...")
    importlib.import_module(nome).main()  # import normal não aceita nome que começa com número
    print(f"Terminado. Resultados em {PASTA_SAIDA}")


def comparar_realce():
    rodar_script("2_comparar_realce")


def avaliar_otimizacoes():
    rodar_script("3_avaliar_otimizacoes")


OPCOES = {"1": ("Rodar", rodar),
          "2": ("Comparar realce no escuro", comparar_realce),
          "3": ("Avaliar otimizações", avaliar_otimizacoes),
          "4": ("Limpar resultados", limpar)}


def mostrar_menu():
    print("\n==============================")
    print("      ALERTA DE COLISÃO")
    print("==============================")
    print(f"Vídeos na pasta: {len(listar_videos())}\n")
    for tecla, (nome, _) in OPCOES.items():
        print(f"  [{tecla}] {nome}")
    print("  [0] Sair\n")


def main():
    if not sys.stdin.isatty():
        print("O menu precisa do terminal (no painel Output não dá para digitar).")
        return

    while True:
        mostrar_menu()
        escolha = input("Escolha: ").strip()
        if escolha == "0":
            break
        if escolha in OPCOES:
            OPCOES[escolha][1]()
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
