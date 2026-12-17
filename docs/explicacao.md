# Como funciona

## O caminho de um quadro

| Etapa | O que faz                             | Decisão                                           |
|-------|---------------------------------------|---------------------------------------------------|
| 0     | Passa o quadro por JPEG               | Simula uma câmera MJPEG                           |
| 1     | Lê a imagem DC (1/8)                  | Preta: avisa "sem visão". Parada: repete o alerta |
| 2     | Decodifica reduzido                   |                                                   |
| 3     | Mede a nitidez pela DCT               | Borrado: descarta                                 |
| 4     | Verifica o brilho                     | Escuro: equalização limitada                      |
| 5     | Roda YOLO (objetos) e YOLO-depth      | Distância de cada pixel                           |
| 6     | Calcula corredor, distância e colisão | Só conta o que está no corredor                   |
| 7     | Gera o alerta                         | Nível de 1 a 10 por direção, em som               |

O arquivo `assistente/pipeline.py` (função `processar`) segue essa ordem.

## Conceitos de PDI

| Conceito                   | Onde                      | Slides  | Em uma frase                                         |
|----------------------------|---------------------------|---------|------------------------------------------------------|
| DCT 2D em blocos           | `dct.py`                  | 376-440 | Troca pixels por frequências; é o que o JPEG usa     |
| Coeficiente DC             | `movimento.py`, `jpeg.py` | 379     | É a média do bloco: uma miniatura 1/8 quase de graça |
| Energia de alta frequência | `nitidez.py`              | 397-428 | Imagem borrada perde altas frequências               |
| Equalização de histograma  | `realce.py`               | 248-258 | Espalha os tons; o limite evita estourar o ruído     |
| YIQ                        | `realce.py`               | 111-112 | Realça só o brilho (Y), sem mexer na cor             |
| Diferença entre quadros    | `movimento.py`            | 311     | Detecta movimento sem usar rede neural               |
| Frequências em sinais      | `som.py`                  | 397-404 | Cada tipo de alerta é uma senoide numa frequência    |

## Geometria

| Ideia                | Como funciona                                       | Para que serve                     |
|----------------------|-----------------------------------------------------|------------------------------------|
| Câmera pinhole       | `distância = f * altura_real / altura_em_pixels`    | Estimar distância pelo tamanho     |
| Corredor (a "rédea") | Tubo com a largura dos ombros à frente da pessoa    | Ignorar o que está fora do caminho |
| Tempo até a colisão  | `TTC = 1 / taxa de crescimento` do objeto na imagem | Avisar sem precisar da distância   |

## Sons

| Direção   | Tom     | Lado     |
|-----------|---------|----------|
| Frente    | 150 Hz  | os dois  |
| Esquerda  | 400 Hz  | esquerdo |
| Direita   | 400 Hz  | direito  |
| Sem visão | 1000 Hz | os dois  |

Quanto mais perto, mais rápidos os pulsos. O nível sobe a cada 30 cm a partir de 3 m.

## O que o protótipo não faz (diga na apresentação)

| Limitação                          | Motivo                                      |
|------------------------------------|---------------------------------------------|
| Não vê buraco, degrau nem meio-fio | O chão é ignorado                           |
| Erra se a câmera estiver inclinada | Supõe a câmera reta                         |
| Metros aproximados                 | A câmera não é calibrada                    |
| Não vê atrás nem no escuro total   | Uma câmera só, virada para a frente         |
| Testado só em ambiente interno     | Vídeos gravados, processados num computador |
| Não serve para uso real            | Não é seguro para uma pessoa cega           |

## Perguntas prováveis

| Pergunta                             | Resposta                                                                                          |
|--------------------------------------|---------------------------------------------------------------------------------------------------|
| Por que dois modelos?                | O de detecção dá o nome do objeto, mas não conhece parede. O de profundidade acha qualquer volume |
| Vocês treinaram a rede?              | Não. São modelos prontos. O trabalho é o PDI em volta deles e a medição                           |
| Onde a DCT economiza?                | A câmera MJPEG já entrega coeficientes DCT. Com o DC se detecta movimento sem acordar a rede      |
| Por que não usar gama para o escuro? | Testamos: parece melhor aos olhos, mas a rede erra mais (veja `saida/comparacao_realce/`)         |
