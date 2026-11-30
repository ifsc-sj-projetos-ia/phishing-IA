from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data import EXPECTED_FEATURES, FEATURE_ALLOWED_VALUES
from src.predict import InputValidationError, load_model, predict_records, validate_input


def valid_inputs(rows: int = 2) -> pd.DataFrame:
    records = []
    for index in range(rows):
        records.append(
            {
                column: sorted(FEATURE_ALLOWED_VALUES[column])[index % len(FEATURE_ALLOWED_VALUES[column])]
                for column in EXPECTED_FEATURES
            }
        )
    return pd.DataFrame(records, columns=EXPECTED_FEATURES)


def test_validation_aligns_column_order() -> None:
    reversed_data = valid_inputs().loc[:, list(reversed(EXPECTED_FEATURES))]
    validated = validate_input(reversed_data)
    assert list(validated.columns) == EXPECTED_FEATURES


def test_validation_rejects_missing_and_invalid_values() -> None:
    with pytest.raises(InputValidationError, match="ausentes"):
        validate_input(valid_inputs().drop(columns="port"))
    invalid = valid_inputs()
    invalid.loc[0, "redirect"] = -1
    with pytest.raises(InputValidationError, match="redirect"):
        validate_input(invalid)


def test_saved_model_inference_uses_positive_class_probability(tmp_path: Path) -> None:
    training = valid_inputs(6)
    labels = pd.Series([0, 1, 0, 1, 0, 1])
    model = RandomForestClassifier(n_estimators=10, random_state=42).fit(training, labels)
    path = tmp_path / "local_test_model.joblib"
    joblib.dump(model, path)

    loaded = load_model(path)
    incoming = training.iloc[[1]].loc[:, list(reversed(EXPECTED_FEATURES))]
    result = predict_records(loaded, incoming)
    expected_probability = loaded.predict_proba(training.iloc[[1]])[0, list(loaded.classes_).index(1)]
    assert result.iloc[0]["probabilidade_phishing"] == pytest.approx(expected_probability)
    assert result.iloc[0]["resultado"] in {"Possível phishing", "Provavelmente legítimo"}
