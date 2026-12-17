# Alerta de colisão para pessoas com deficiência visual

Protótipo de PDI: a partir de um vídeo de câmera vestível, avisa por sons o que
está no caminho. Roda em CPU, sem internet depois de baixar os modelos.

## Instalação

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

## Ordem de execução

Para usar, coloque um vídeo em `videos/` e rode `.venv/bin/python main.py` (menu no terminal: rodar, gerar resultados ou limpar).
O passo 1 é feito uma vez só.

| Arquivo                    | O que faz                                         |
|----------------------------|---------------------------------------------------|
| `1_baixar_modelos.py`      | Baixa os modelos YOLO26 (detecção e profundidade) |
| `main.py`                  | Menu para rodar o pipeline ou limpar              |
| `2_comparar_realce.py`     | Compara técnicas para cenas escuras               |
| `3_avaliar_otimizacoes.py` | Mede quanto cada otimização economiza             |

## Pastas

| Pasta ou arquivo               | Conteúdo                                   |
|--------------------------------|--------------------------------------------|
| `assistente/preprocessamento/` | PDI: DCT, nitidez, realce, JPEG, movimento |
| `assistente/percepcao/`        | Detector, profundidade, rastreador         |
| `assistente/geometria/`        | Câmera, corredor, tempo até a colisão      |
| `assistente/alerta/`           | Decisão do nível e síntese do som          |
| `assistente/pipeline.py`       | Junta todas as etapas                      |
| `assistente/config.py`         | Todos os parâmetros                        |
| `videos/`                      | Vídeos de entrada                          |
| `saida/`                       | Resultados                                 |
| `docs/explicacao.md`           | Como funciona e como apresentar            |
