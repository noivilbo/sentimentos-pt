import re
from nltk.corpus import stopwords

_NEGACOES = {"não", "nem", "nunca", "jamais", "sem", "nada", "nenhum", "nenhuma"}
_INTENSIFICADORES = {"muito", "mais", "menos", "pouco", "bem", "só", "mas"}
STOPWORDS = set(stopwords.words("portuguese")) - _NEGACOES - _INTENSIFICADORES

_URL = re.compile(r"https?://\S+|www\.\S+")
_REPETIDAS = re.compile(r"(.)\1{2,}")  # "ótimooooo" -> "ótimo"
_NAO_LETRA = re.compile(r"[^a-záàâãéêíóôõúüç\s]")
_ESPACOS = re.compile(r"\s+")


def limpar_texto(texto, remover_stopwords=True):
    texto = texto.lower()
    texto = _URL.sub(" ", texto)
    texto = _REPETIDAS.sub(r"\1", texto)
    texto = _NAO_LETRA.sub(" ", texto)
    palavras = _ESPACOS.sub(" ", texto).strip().split()
    if remover_stopwords:
        palavras = [p for p in palavras if p not in STOPWORDS]
    return " ".join(palavras)
