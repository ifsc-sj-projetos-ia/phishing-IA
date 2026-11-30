from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, features_frame
from src.predict import (
    ARTIFACT_SCHEMA_VERSION,
    IncompatibleModelError,
    load_model,
    predict_url,
)


def fitted_artifact() -> dict[str, object]:
    urls = [
        "safe.example/home",
        "docs.example/guide",
        "login-check.example/verify?id=999",
        "192.0.2.1/account/update?token=123456",
    ]
    X = features_frame(urls)
    y = pd.Series([0, 0, 1, 1])
    model = Pipeline(
        [("classifier", RandomForestClassifier(n_estimators=10, random_state=42))]
    ).fit(X, y)
    return {
        "model": model,
        "metadata": {
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": FEATURE_NAMES,
            "positive_class": 1,
        },
    }


def test_predict_url_extracts_features_and_returns_positive_score() -> None:
    artifact = fitted_artifact()
    result = predict_url(artifact, "https://192.0.2.1/account?token=999")
    assert result["classe_interna"] in {0, 1}
    assert 0 <= float(result["probabilidade_phishing"]) <= 1
    assert result["resultado"] in {"Possível phishing", "Provavelmente legítimo"}


def test_load_model_rejects_incompatible_metadata(tmp_path: Path) -> None:
    artifact = fitted_artifact()
    artifact["metadata"]["feature_schema_version"] = "obsolete"
    path = tmp_path / "incompatible.joblib"
    joblib.dump(artifact, path)
    with pytest.raises(IncompatibleModelError, match="feature_schema_version"):
        load_model(path)


def test_predict_rejects_unversioned_estimator() -> None:
    with pytest.raises(IncompatibleModelError, match="modelo e metadados"):
        predict_url(fitted_artifact()["model"], "example.com")


def test_positive_class_is_located_in_reversed_classes() -> None:
    class ReversedClassModel:
        classes_ = np.array([1, 0])
        feature_names_in_ = np.array(FEATURE_NAMES)

        def predict(self, inputs):
            return np.array([1])

        def predict_proba(self, inputs):
            return np.array([[0.8, 0.2]])

    artifact = fitted_artifact()
    artifact["model"] = ReversedClassModel()
    result = predict_url(artifact, "new.example/path")
    assert result["probabilidade_phishing"] == pytest.approx(0.8)
