# Classificador de Sentimentos em Português

Classifica avaliações de e-commerce brasileiro como positivas ou negativas
(TF-IDF + Regressão Logística), com app de demonstração em Streamlit.

![App](docs/app.png)

## Resultados

| Modelo | Acurácia | F1 macro |
|---|---|---|
| Regressão Logística | 0,917 | 0,909 |
| SVM linear | 0,915 | 0,906 |
| Naive Bayes | 0,903 | 0,895 |

## Decisões

- Rótulo derivado da nota: 1-2 negativo, 4-5 positivo; nota 3 descartada (ambígua).
- Duplicados removidos antes da divisão treino/teste para evitar vazamento.
- Negações e intensificadores ("não", "muito") mantidos fora das stopwords.
- `class_weight="balanced"` por causa do desbalanceamento (~66/34).

## Limitações

- O rótulo vem da nota, então há ruído (nota alta com texto de reclamação).
- Frases mistas ("bonito, mas frágil") confundem o modelo.
- Próximo passo: testar BERTimbau.

## Como rodar

1. `python3 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. Baixar o dataset (ver seção Dados)
4. `python -m src.treinar`
5. `python -m streamlit run app.py`

## Dados

Dataset público de e-commerce brasileiro da Olist, disponível no Kaggle:
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

- Licença: CC BY-NC-SA 4.0 (confira na página do dataset)
- Os dados **não** estão incluídos neste repositório; baixe pelo link acima.
- Uso neste projeto: apenas educacional e de portfólio.