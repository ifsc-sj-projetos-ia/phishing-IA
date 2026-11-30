from __future__ import annotations

import streamlit as st
from streamlit.testing.v1 import AppTest

from src import predict
from tests.test_predict import fitted_artifact


def test_interface_analyzes_url_and_reports_invalid_input(monkeypatch) -> None:
    st.cache_resource.clear()
    monkeypatch.setattr(predict, "load_model", lambda: fitted_artifact())
    app = AppTest.from_file("app.py").run()

    assert app.text_input[0].label == "URL para analisar"
    assert app.button[0].label == "Analisar URL"

    app.text_input[0].input("new.example/path?item=123")
    app.button[0].click().run()
    assert app.metric[0].label == "Score de phishing do modelo"
    result_messages = [element.value for element in app.success]
    result_messages.extend(element.value for element in app.error)
    assert any(
        message in {"Possível phishing", "Provavelmente legítimo"}
        for message in result_messages
    )

    app.text_input[0].input("not a valid url")
    app.button[0].click().run()
    assert any("URL inválida" in element.value for element in app.error)
