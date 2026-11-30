from __future__ import annotations

import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS, EXPECTED_FEATURES, DatasetValidationError, validate_dataset


def valid_data() -> pd.DataFrame:
    rows = []
    for target in (-1, 1):
        row = {column: 1 for column in EXPECTED_FEATURES}
        row["url_length"] = 0
        row["result"] = target
        rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_validate_dataset_accepts_expected_schema() -> None:
    validate_dataset(valid_data())


def test_validate_dataset_rejects_missing_column() -> None:
    with pytest.raises(DatasetValidationError, match="ausentes"):
        validate_dataset(valid_data().drop(columns="favicon"))


def test_validate_dataset_rejects_invalid_feature_value() -> None:
    data = valid_data()
    data.loc[0, "port"] = 9
    with pytest.raises(DatasetValidationError, match="fora"):
        validate_dataset(data)
