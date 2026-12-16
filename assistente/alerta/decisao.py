import math
from dataclasses import dataclass

DIRECOES = ("esquerda", "frente", "direita")
NIVEL_MAXIMO = 10


@dataclass
class Ameaca:
    direcao: str
    nivel: int
    distancia: float
    ttc: float
    origem: str


def nivel_por_distancia(distancia, cfg):
    if distancia >= cfg.distancia_inicio_alerta_m:
        return 0
    passos = math.ceil((cfg.distancia_inicio_alerta_m - distancia) / cfg.passo_alerta_m)
    return min(max(passos, 1), NIVEL_MAXIMO)


def lado(lateral):
    return "esquerda" if lateral < 0 else "direita"


def avaliar(distancia, lateral, lateral_futura, ttc, cfg, origem):
    meia = cfg.largura_corredor_m / 2
    no_caminho = abs(lateral) <= meia
    vai_cruzar = ttc < 3.0 and abs(lateral_futura) <= meia

    if no_caminho or vai_cruzar:
        nivel = nivel_por_distancia(distancia, cfg)
        if ttc < cfg.ttc_urgente_s:
            nivel = max(nivel, 8)
        direcao = "frente" if no_caminho else lado(lateral)
    elif distancia < cfg.distancia_alerta_lateral_m:
        nivel = min(nivel_por_distancia(distancia, cfg), 3)
        direcao = lado(lateral)
    else:
        return None
    return Ameaca(direcao, nivel, distancia, ttc, origem) if nivel else None


def combinar(ameacas):
    niveis = dict.fromkeys(DIRECOES, 0)
    for a in ameacas:
        niveis[a.direcao] = max(niveis[a.direcao], a.nivel)
    return niveis
