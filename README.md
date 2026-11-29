# Classificador de Sentimentos em Português

Modelo que classifica avaliações de e-commerce brasileiro como positivas ou negativas.

## Status

Em desenvolvimento.

## Plano

- [ ] Análise exploratória dos dados
- [ ] Pré-processamento de texto
- [ ] Modelo base (TF-IDF + Regressão Logística)
- [ ] Comparação de modelos
- [ ] Análise de erros
- [ ] App de demonstração (Streamlit)

## Dados

Dataset de avaliações da Olist (Kaggle). Veja `data/README.md`.

## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```