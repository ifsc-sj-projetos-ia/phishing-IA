"""Interface Streamlit para triagem lexical de uma única URL."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import predict
from src.features import URLValidationError, extract_features
from src.predict import IncompatibleModelError

FEATURE_LABELS = {
    "url_length": "Comprimento da URL canônica",
    "host_length": "Comprimento do host",
    "path_length": "Comprimento do caminho",
    "query_length": "Comprimento da consulta",
    "subdomain_count": "Quantidade de subdomínios",
    "digit_count": "Quantidade de dígitos",
    "digit_ratio": "Proporção de dígitos",
    "special_char_count": "Caracteres não alfanuméricos",
    "hyphen_count": "Hífens",
    "dot_count": "Pontos",
    "at_count": "Arrobas",
    "percent_count": "Sinais de porcentagem",
    "equals_count": "Sinais de igualdade",
    "path_segment_count": "Segmentos de caminho",
    "query_parameter_count": "Parâmetros de consulta",
    "has_ip_host": "Host é um endereço IP",
    "has_explicit_port": "Porta explícita",
    "longest_host_label": "Maior parte do host",
}

st.set_page_config(page_title="Detector de Phishing", page_icon="🛡️")
st.title("Triagem de risco de URL")
st.write(
    "Cole um endereço HTTP/HTTPS, com ou sem esquema. A análise é feita localmente "
    "sobre o texto da URL; o endereço não é aberto nem armazenado."
)

url = st.text_input(
    "URL para analisar",
    placeholder="exemplo.test/caminho",
    help="Aceita HTTP/HTTPS. Não cole credenciais ou tokens sensíveis.",
)
analyze = st.button("Analisar URL", type="primary")


@st.cache_resource
def cached_model():
    return predict.load_model()


if analyze:
    try:
        # Validar antes de carregar o artefato produz o erro mais útil ao usuário.
        features = extract_features(url)
        result = predict.predict_url(cached_model(), url)
    except URLValidationError as error:
        st.error(f"URL inválida: {error}")
    except FileNotFoundError:
        st.error(
            "O modelo treinado não foi encontrado. Na raiz do projeto, execute "
            "python -m src.data e depois python -m src.train."
        )
    except (IncompatibleModelError, OSError, TypeError, ValueError) as error:
        st.error(
            "O modelo local é incompatível ou não pôde ser carregado. "
            f"Execute python -m src.train novamente. Detalhe: {error}"
        )
    else:
        if int(result["classe_interna"]) == 1:
            st.error(result["resultado"])
        else:
            st.success(result["resultado"])
        st.metric(
            "Score de phishing do modelo",
            f"{float(result['probabilidade_phishing']):.1%}",
            help="Score não calibrado; não representa probabilidade real de fraude.",
        )
        st.warning(
            "Triagem educacional: o modelo considera somente sinais lexicais do endereço. "
            "Ele não inspeciona a página, redirecionamentos, certificado, DNS, reputação "
            "ou conteúdo e não pode garantir que um site seja seguro ou malicioso."
        )
        with st.expander("Sinais numéricos analisados"):
            st.caption(
                "Estes valores são entradas do modelo, não causas nem explicações "
                "individuais para a classificação."
            )
            display = pd.DataFrame(
                {
                    "Sinal": [FEATURE_LABELS[name] for name in features],
                    "Valor": list(features.values()),
                }
            )
            st.dataframe(display, hide_index=True, use_container_width=True)
