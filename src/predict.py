"""Validação de entradas e inferência com o modelo local confiável."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data import EXPECTED_FEATURES, FEATURE_ALLOWED_VALUES, PROJECT_ROOT

MAX_INPUT_ROWS = 1_000
MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.joblib"
PREDICTION_LABELS = {0: "Provavelmente legítimo", 1: "Possível phishing"}


class InputValidationError(ValueError):
    """Indica uma entrada que não pode ser usada com segurança pelo modelo."""


def validate_input(data: pd.DataFrame, *, max_rows: int = MAX_INPUT_ROWS) -> pd.DataFrame:
    """Valida esquema/tipos/valores e alinha a ordem das 30 entradas."""
    if data.empty:
        raise InputValidationError("O CSV não possui registros.")
    if len(data) > max_rows:
        raise InputValidationError(
            f"O limite é de {max_rows} registros por análise; recebidos {len(data)}."
        )
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise InputValidationError(f"Há colunas duplicadas: {duplicates}.")
    missing = [column for column in EXPECTED_FEATURES if column not in data.columns]
    extra = [column for column in data.columns if column not in EXPECTED_FEATURES]
    if missing or extra:
        raise InputValidationError(
            f"Esquema inválido. Colunas ausentes: {missing}; colunas extras: {extra}."
        )

    aligned = data.loc[:, EXPECTED_FEATURES].copy()
    for column in EXPECTED_FEATURES:
        numeric = pd.to_numeric(aligned[column], errors="coerce")
        if numeric.isna().any():
            raise InputValidationError(f"A coluna `{column}` contém valor ausente ou não numérico.")
        if not numeric.eq(numeric.round()).all():
            raise InputValidationError(f"A coluna `{column}` deve conter somente inteiros.")
        numeric = numeric.astype("int64")
        invalid = sorted(set(numeric.unique()) - FEATURE_ALLOWED_VALUES[column])
        if invalid:
            allowed = sorted(FEATURE_ALLOWED_VALUES[column])
            raise InputValidationError(
                f"Valores inválidos em `{column}`: {invalid}. Permitidos: {allowed}."
            )
        aligned[column] = numeric
    return aligned


def load_model(path: Path = MODEL_PATH) -> Any:
    """Carrega exclusivamente um artefato local indicado pelo código/chamador."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em {path}. Execute `python -m src.train`."
        )
    model = joblib.load(path)
    required = ("predict", "predict_proba", "classes_")
    if any(not hasattr(model, attribute) for attribute in required):
        raise TypeError("O artefato local não possui a interface de classificação esperada.")
    if 1 not in list(model.classes_):
        raise ValueError("O modelo local não possui a classe positiva interna 1.")
    return model


def predict_records(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    """Prevê classe e score de phishing de registros previamente codificados."""
    aligned = validate_input(data)
    predictions = model.predict(aligned)
    classes = list(model.classes_)
    positive_index = classes.index(1)
    probabilities = model.predict_proba(aligned)[:, positive_index]
    return pd.DataFrame(
        {
            "classe_interna": predictions.astype("int64"),
            "resultado": [PREDICTION_LABELS[int(value)] for value in predictions],
            "probabilidade_phishing": probabilities,
        },
        index=data.index,
    )
