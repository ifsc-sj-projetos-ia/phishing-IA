"""Carregamento seguro do artefato e inferência a partir de uma URL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data import PROJECT_ROOT
from src.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_features

MODEL_PATH = PROJECT_ROOT / "models" / "url_phishing_detector.joblib"
ARTIFACT_SCHEMA_VERSION = 1
PREDICTION_LABELS = {0: "Provavelmente legítimo", 1: "Possível phishing"}


class IncompatibleModelError(ValueError):
    """Indica que o artefato não cumpre o contrato de inferência atual."""


def validate_model_artifact(artifact: Any) -> dict[str, Any]:
    """Impede inferência silenciosa com extrator, ordem ou rótulos incompatíveis."""

    if not isinstance(artifact, dict) or set(artifact) != {"model", "metadata"}:
        raise IncompatibleModelError(
            "Artefato incompatível: esperados modelo e metadados versionados."
        )
    model = artifact["model"]
    metadata = artifact["metadata"]
    if not isinstance(metadata, dict):
        raise IncompatibleModelError("Metadados do artefato são inválidos.")

    expected = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "positive_class": 1,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise IncompatibleModelError(
                f"Artefato incompatível no campo '{key}'; treine o modelo novamente."
            )

    required = ("predict", "predict_proba", "classes_")
    if any(not hasattr(model, attribute) for attribute in required):
        raise IncompatibleModelError(
            "O modelo não possui a interface de classificação esperada."
        )
    if set(model.classes_) != {0, 1} or len(model.classes_) != 2:
        raise IncompatibleModelError("As classes internas do modelo devem ser 0 e 1.")
    model_features = list(getattr(model, "feature_names_in_", []))
    if model_features != FEATURE_NAMES:
        raise IncompatibleModelError(
            "A ordem de atributos registrada no estimador é incompatível."
        )
    return artifact


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    """Carrega exclusivamente o artefato local produzido pelo treinamento."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {path}. Execute python -m src.train."
        )
    return validate_model_artifact(joblib.load(path))


def predict_url(artifact: Any, url: str) -> dict[str, float | int | str]:
    """Extrai sinais da URL e retorna classe e score do modelo treinado."""

    validated = validate_model_artifact(artifact)
    model = validated["model"]
    inputs = pd.DataFrame([extract_features(url)], columns=FEATURE_NAMES)
    prediction = int(model.predict(inputs)[0])
    positive_index = list(model.classes_).index(1)
    phishing_score = float(model.predict_proba(inputs)[0, positive_index])
    return {
        "classe_interna": prediction,
        "resultado": PREDICTION_LABELS[prediction],
        "probabilidade_phishing": phishing_score,
    }
