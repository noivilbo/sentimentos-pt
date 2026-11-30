from pathlib import Path

import joblib
import pytest

from src.preprocessamento import limpar_texto

MODELO = Path("models/modelo_base.joblib")


@pytest.mark.skipif(not MODELO.exists(), reason="modelo não treinado")
def test_elogio_e_reclamacao():
    modelo = joblib.load(MODELO)
    pos = modelo.predict([limpar_texto("Produto excelente, recomendo!")])[0]
    neg = modelo.predict([limpar_texto("Péssimo, não recebi o produto")])[0]
    assert pos == 1 and neg == 0
