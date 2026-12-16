"""Baixa os modelos prontos (YOLO26: detecção e profundidade) para a pasta modelos/."""
import shutil

from ultralytics import YOLO

from assistente.config import PASTA_MODELOS, Config


def baixar(nome):
    destino = PASTA_MODELOS / nome
    if destino.exists():
        print(f"ok    {nome}")
        return
    modelo = YOLO(nome)
    shutil.move(str(modelo.ckpt_path), destino)
    print(f"baixado {nome}")


def main():
    PASTA_MODELOS.mkdir(exist_ok=True)
    cfg = Config()
    baixar(cfg.modelo_deteccao)
    baixar(cfg.modelo_profundidade)


if __name__ == "__main__":
    main()
