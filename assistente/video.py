import subprocess

import cv2
import imageio_ffmpeg


def ler_quadros(caminho):
    captura = cv2.VideoCapture(str(caminho))
    fps = captura.get(cv2.CAP_PROP_FPS) or 30.0
    indice = 0
    while True:
        ok, quadro = captura.read()
        if not ok:
            break
        yield indice, indice / fps, quadro
        indice += 1
    captura.release()


def propriedades(caminho):
    captura = cv2.VideoCapture(str(caminho))
    ok, quadro = captura.read()
    if not ok:
        raise SystemExit(f"não consegui abrir o vídeo {caminho}")
    props = {
        "fps": captura.get(cv2.CAP_PROP_FPS) or 30.0,
        "largura": quadro.shape[1],
        "altura": quadro.shape[0],
    }
    captura.release()
    return props


def criar_gravador(caminho, fps, largura, altura):
    return cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))


def finalizar_video(video, saida, audio=None):
    """Converte para H.264 (abre em qualquer player). Sem áudio, o vídeo sai mudo."""
    entradas = ["-i", str(video)] + (["-i", str(audio)] if audio else [])
    opcoes_audio = ["-c:a", "libmp3lame", "-shortest"] if audio else ["-an"]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *entradas,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *opcoes_audio, str(saida)], check=True)
