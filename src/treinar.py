"""Treina o modelo a partir do CSV e salva em models/."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessamento import limpar_texto

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "olist_order_reviews_dataset.csv"
SAIDA = RAIZ / "models" / "modelo_base.joblib"


def carregar_dados():
    df = pd.read_csv(CSV)
    df = df.dropna(subset=["review_comment_message"])
    df = df[df["review_score"] != 3].copy()
    df["sentimento"] = (df["review_score"] >= 4).astype(int)
    df["texto_limpo"] = df["review_comment_message"].apply(limpar_texto)
    df = df[df["texto_limpo"].str.len() > 0]
    return df.drop_duplicates(subset="texto_limpo")


def main():
    df = carregar_dados()
    treino, teste = train_test_split(
        df, test_size=0.2, stratify=df["sentimento"], random_state=42
    )
    modelo = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000),
            ),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    modelo.fit(treino["texto_limpo"], treino["sentimento"])

    pred = modelo.predict(teste["texto_limpo"])
    print(
        classification_report(
            teste["sentimento"], pred, target_names=["negativo", "positivo"], digits=3
        )
    )

    SAIDA.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, SAIDA)
    print(f"Modelo salvo em {SAIDA}")


if __name__ == "__main__":
    main()
