import joblib
import nltk
import streamlit as st

try:
    from nltk.corpus import stopwords

    stopwords.words("portuguese")
except LookupError:
    nltk.download("stopwords")

from src.preprocessamento import limpar_texto

st.set_page_config(page_title="Sentimentos em PT", page_icon="??")


@st.cache_resource
def carregar_modelo():
    return joblib.load("models/modelo_base.joblib")


modelo = carregar_modelo()

st.title("Classificador de sentimentos")
st.write(
    "Digite uma avaliação de produto em português e veja se o modelo a considera positiva ou negativa."
)

EXEMPLOS = {
    "Elogio": "Produto excelente, chegou antes do prazo. Recomendo!",
    "Reclamação": "Não recebi o produto e ninguém responde. Péssimo.",
    "Misto": "Bonito, mas o material é muito frágil. Não recomendo.",
}

if "texto" not in st.session_state:
    st.session_state["texto"] = ""

colunas = st.columns(len(EXEMPLOS))
for coluna, (nome, frase) in zip(colunas, EXEMPLOS.items()):
    if coluna.button(nome, use_container_width=True):
        st.session_state["texto"] = frase

texto = st.text_area("Avaliação", key="texto", height=120)

if st.button("Classificar", type="primary"):
    limpo = limpar_texto(texto)
    if not limpo:
        st.warning("Escreva algo com pelo menos uma palavra significativa.")
    else:
        prob_pos = modelo.predict_proba([limpo])[0][1]
        if prob_pos >= 0.5:
            st.success(f"Positivo ({prob_pos:.0%})")
        else:
            st.error(f"Negativo ({1 - prob_pos:.0%})")
        st.progress(float(prob_pos), text=f"Probabilidade de positivo: {prob_pos:.0%}")
        with st.expander("Texto após o pré-processamento"):
            st.code(limpo)

st.caption(
    "Modelo: TF-IDF + Regressão Logística, treinado em avaliações da Olist. "
    "Limitação: frases com elogio e ressalva ('bonito, mas frágil') ainda confundem o modelo."
)
