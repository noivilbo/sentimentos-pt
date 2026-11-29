from src.preprocessamento import limpar_texto


def test_minusculas_e_pontuacao():
    assert limpar_texto("ÓTIMO!!!") == "ótimo"


def test_mantem_negacao():
    assert "não" in limpar_texto("Não gostei").split()


def test_remove_url():
    assert "http" not in limpar_texto("veja http://x.com bom")


def test_letras_repetidas():
    assert limpar_texto("ótimooooo") == "ótimo"
