from __future__ import annotations

import pandas as pd
import pytest

from src.data import EXPECTED_COLUMNS, DatasetValidationError, validate_dataset


def valid_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "URL": ["https://example.test/login", "safe.example.test"],
            "label": [0, 1],
        },
        columns=EXPECTED_COLUMNS,
    )


def test_validate_dataset_accepts_url_and_label_only() -> None:
    validate_dataset(valid_data())


def test_validate_dataset_rejects_missing_or_extra_column() -> None:
    with pytest.raises(DatasetValidationError, match="ausentes"):
        validate_dataset(valid_data().drop(columns="URL"))
    with pytest.raises(DatasetValidationError, match="extras"):
        validate_dataset(valid_data().assign(unused=1))


def test_validate_dataset_rejects_invalid_labels() -> None:
    data = valid_data()
    data.loc[0, "label"] = -1
    with pytest.raises(DatasetValidationError, match="0 e 1"):
        validate_dataset(data)
