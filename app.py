"""Interface Streamlit do protótipo educacional."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from src.data import EXPECTED_FEATURES, PROJECT_ROOT
from src.predict import MODEL_PATH, InputValidationError, load_model, predict_records
from src.preprocess import INTERNAL_TARGET_COLUMN

SAMPLES_PATH = PROJECT_ROOT / "data" / "processed" / "test_samples.csv"
MAX_UPLOAD_BYTES = 1_000_000

st.set_page_config(page_title="Detector de Phishing", page_icon="🛡️", layout="wide")
st.title("Detector de Sites de Phishing com Machine Learning")
st.warning(
    "Protótipo educacional: analisa apenas os 30 atributos tabulares já extraídos. "
    "Não analisa URLs, não visita sites e não oferece garantia de segurança."
)


@st.cache_resource
def cached_model():
    return load_model()


@st.cache_data
def cached_samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLES_PATH)


def show_prediction(result: pd.Series) -> None:
    if int(result["classe_interna"]) == 1:
        st.error(result["resultado"])
    else:
        st.success(result["resultado"])
    st.metric(
        "Probabilidade estimada de phishing",
        f"{float(result['probabilidade_phishing']):.1%}",
        help="Estimativa do modelo, não uma probabilidade calibrada nem garantia de segurança.",
    )


if not MODEL_PATH.is_file():
    st.info("O modelo local ainda não existe. Execute `python -m src.train` na raiz do projeto.")
    st.stop()

try:
    model = cached_model()
except (OSError, TypeError, ValueError) as error:
    st.error(f"Não foi possível carregar o modelo local: {error}")
    st.stop()

example_tab, csv_tab = st.tabs(["Analisar exemplo", "Analisar CSV"])

with example_tab:
    st.subheader("Exemplo do teste reservado")
    if not SAMPLES_PATH.is_file():
        st.info("As amostras não existem. Execute `python -m src.train` para gerá-las.")
    else:
        samples = cached_samples()
        selected = st.selectbox(
            "Escolha uma amostra",
            options=range(len(samples)),
            format_func=lambda index: f"Amostra {index + 1}",
        )
        sample = samples.iloc[[selected]]
        attributes = sample.loc[:, EXPECTED_FEATURES]
        st.dataframe(attributes, use_container_width=True, hide_index=True)
        if st.button("Executar previsão", type="primary"):
            prediction = predict_records(model, attributes).iloc[0]
            show_prediction(prediction)
            actual = int(sample.iloc[0][INTERNAL_TARGET_COLUMN])
            actual_text = "Phishing" if actual == 1 else "Legítimo"
            st.write(f"Rótulo verdadeiro (revelado após a previsão): **{actual_text}**.")

with csv_tab:
    st.subheader("Analisar arquivo CSV")
    st.write(
        "Envie até 1.000 linhas e 1 MB, com exatamente as 30 colunas esperadas. "
        "Um exemplo está em `data/example_input.csv`. O arquivo não é armazenado."
    )
    uploaded = st.file_uploader("Arquivo CSV", type=["csv"])
    if uploaded is not None:
        content = uploaded.getvalue()
        if len(content) > MAX_UPLOAD_BYTES:
            st.error("O arquivo excede o limite de 1 MB.")
        else:
            try:
                incoming = pd.read_csv(BytesIO(content))
                results = predict_records(model, incoming)
            except (pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"Não foi possível ler o CSV: {error}")
            except InputValidationError as error:
                st.error(str(error))
            else:
                display = results.loc[:, ["resultado", "probabilidade_phishing"]].copy()
                display["probabilidade_phishing"] = display["probabilidade_phishing"].map(
                    lambda value: f"{value:.1%}"
                )
                st.dataframe(display, use_container_width=True)
                st.caption(
                    "As probabilidades são estimativas do modelo e não devem ser usadas "
                    "isoladamente para tomar decisões de segurança."
                )
