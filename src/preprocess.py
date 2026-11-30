"""Auditoria, transformação do alvo e divisão agrupada dos dados."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import EXPECTED_FEATURES, TARGET_COLUMN, validate_dataset

INTERNAL_TARGET_COLUMN = "is_phishing"
ORIGINAL_TO_INTERNAL_LABEL = {-1: 1, 1: 0}
INTERNAL_LABEL_NAMES = {0: "Legítimo", 1: "Phishing"}
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetSplit:
    """Conjuntos reservados e identificadores dos grupos de atributos."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: np.ndarray
    groups_test: np.ndarray


def prepare_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa entradas e converte -1=phishing/1=legítimo para 1/0."""
    validate_dataset(data)
    X = data.loc[:, EXPECTED_FEATURES].copy().astype("int64")
    y = data[TARGET_COLUMN].map(ORIGINAL_TO_INTERNAL_LABEL)
    if y.isna().any():
        raise ValueError("O alvo contém rótulos sem mapeamento conhecido.")
    return X, y.astype("int64").rename(INTERNAL_TARGET_COLUMN)


def make_feature_groups(X: pd.DataFrame) -> np.ndarray:
    """Atribui o mesmo grupo a vetores de atributos exatamente idênticos."""
    if list(X.columns) != EXPECTED_FEATURES:
        raise ValueError("As colunas de entrada não estão na ordem esperada.")
    group_ids, _ = pd.MultiIndex.from_frame(X).factorize(sort=False)
    return group_ids.astype("int64")


def audit_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Resume qualidade, repetições e conflitos sem alterar registros."""
    X, y = prepare_features_target(data)
    group_sizes = X.groupby(EXPECTED_FEATURES, sort=False, dropna=False).size()
    grouped_labels = (
        pd.concat([X, y], axis="columns")
        .groupby(EXPECTED_FEATURES, sort=False, dropna=False)[INTERNAL_TARGET_COLUMN]
        .nunique()
    )
    conflicting = grouped_labels[grouped_labels > 1]
    conflict_keys = set(conflicting.index.tolist())
    row_keys = list(map(tuple, X.to_numpy().tolist()))
    conflict_rows = sum(key in conflict_keys for key in row_keys)
    return {
        "rows": len(data),
        "feature_count": X.shape[1],
        "dtypes": {column: str(dtype) for column, dtype in X.dtypes.items()},
        "missing_values": int(data.isna().sum().sum()),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "duplicate_feature_rows": int(X.duplicated(keep=False).sum()),
        "unique_feature_vectors": int(len(group_sizes)),
        "conflicting_feature_groups": int(len(conflicting)),
        "rows_in_conflicting_groups": int(conflict_rows),
        "original_target_counts": {
            str(key): int(value)
            for key, value in data[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "internal_target_counts": {
            str(key): int(value) for key, value in y.value_counts().sort_index().items()
        },
        "feature_values": {
            column: sorted(int(value) for value in X[column].unique())
            for column in EXPECTED_FEATURES
        },
        "decision": (
            "Todos os registros foram preservados. Vetores de atributos idênticos, inclusive os "
            "que possuem rótulos conflitantes, permanecem sempre no mesmo grupo durante divisão e CV."
        ),
    }


def split_grouped_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Reserva aproximadamente 20% por grupos, preservando classes quando possível."""
    if len(X) != len(y):
        raise ValueError("Entradas e alvo devem ter a mesma quantidade de linhas.")
    groups = make_feature_groups(X)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    overall_rate = float(y.mean())
    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for train_indices, test_indices in splitter.split(X, y, groups):
        size_error = abs(len(test_indices) / len(X) - 1 / n_splits)
        rate_error = abs(float(y.iloc[test_indices].mean()) - overall_rate)
        candidates.append((size_error + rate_error, train_indices, test_indices))
    _, train_indices, test_indices = min(candidates, key=lambda item: item[0])

    train_groups = groups[train_indices]
    test_groups = groups[test_indices]
    if set(train_groups).intersection(test_groups):
        raise RuntimeError("A divisão compartilhou grupos idênticos entre treino e teste.")
    return DatasetSplit(
        X_train=X.iloc[train_indices].reset_index(drop=True),
        X_test=X.iloc[test_indices].reset_index(drop=True),
        y_train=y.iloc[train_indices].reset_index(drop=True),
        y_test=y.iloc[test_indices].reset_index(drop=True),
        groups_train=train_groups,
        groups_test=test_groups,
    )
