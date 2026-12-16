from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_MODELOS = RAIZ / "modelos"
PASTA_VIDEOS = RAIZ / "videos"
PASTA_SAIDA = RAIZ / "saida"

ALTURAS_REAIS_M = {
    "person": 1.70, "bicycle": 1.05, "car": 1.50, "motorcycle": 1.10,
    "bus": 3.00, "truck": 3.00, "bench": 0.80, "dog": 0.50, "cat": 0.30,
    "chair": 0.90, "couch": 0.85, "bed": 0.60, "dining table": 0.75,
    "potted plant": 0.60, "tv": 0.50, "refrigerator": 1.75, "toilet": 0.75,
    "fire hydrant": 0.70, "suitcase": 0.60,
}


@dataclass
class Config:
    # câmera
    fov_horizontal_graus: float = 70.0
    altura_camera_m: float = 1.60
    inclinacao_camera_graus: float = 0.0

    # corredor do corpo (a "rédea")
    largura_corredor_m: float = 0.45
    folga_cabeca_m: float = 0.20
    folga_chao_m: float = 0.15

    # alertas
    distancia_inicio_alerta_m: float = 3.0
    passo_alerta_m: float = 0.30
    ttc_urgente_s: float = 1.5
    distancia_alerta_lateral_m: float = 1.0

    # modelos
    modelo_deteccao: str = "yolo26n.pt"
    modelo_profundidade: str = "yolo26n-depth.pt"
    tamanho_entrada: int = 320
    confianca_minima: float = 0.35
    usar_profundidade: bool = True

    # otimizações
    simular_mjpeg: bool = True
    qualidade_jpeg: int = 80
    usar_filtro_movimento: bool = True
    limiar_movimento: float = 3.0
    usar_filtro_borrao: bool = True
    fracao_borrao: float = 0.5
    intervalo_maximo_s: float = 0.5
    intervalo_minimo_s: float = 0.1

    # realce para ambiente escuro
    usar_equalizacao: bool = True
    brilho_escuro: float = 70.0
    brilho_sem_visao: float = 12.0
    mostrar_equalizado: bool = True

    # vídeo de saída (sem som no vídeo, os sinais ficam em alertas.wav)
    som_no_video: bool = True

    classes: dict = field(default_factory=lambda: dict(ALTURAS_REAIS_M))
