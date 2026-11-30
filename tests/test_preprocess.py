from __future__ import annotations

import pandas as pd

from src.data import EXPECTED_COLUMNS, EXPECTED_FEATURES
from src.preprocess import prepare_features_target, split_grouped_data


def grouped_fixture() -> pd.DataFrame:
    rows = []
    for index in range(20):
        row = {
            column: (-1 if (index + position) % 3 == 0 else 1)
            for position, column in enumerate(EXPECTED_FEATURES)
        }
        row["url_length"] = (index % 3) - 1
        row["having_sub_domain"] = ((index // 2) % 3) - 1
        row["redirect"] = index % 2
        row["result"] = -1 if index % 2 == 0 else 1
        rows.extend([row.copy(), row.copy()])
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_positive_label_mapping_and_target_exclusion() -> None:
    X, y = prepare_features_target(grouped_fixture())
    assert "result" not in X.columns
    assert list(X.columns) == EXPECTED_FEATURES
    assert y.iloc[0] == 1
    assert y.iloc[2] == 0


def test_split_keeps_identical_vectors_in_one_partition() -> None:
    X, y = prepare_features_target(grouped_fixture())
    split = split_grouped_data(X, y)
    train_vectors = set(map(tuple, split.X_train.to_numpy().tolist()))
    test_vectors = set(map(tuple, split.X_test.to_numpy().tolist()))
    assert train_vectors.isdisjoint(test_vectors)
    assert set(split.groups_train).isdisjoint(split.groups_test)
