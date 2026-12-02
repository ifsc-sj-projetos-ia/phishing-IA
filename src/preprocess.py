"""Preparação dos dados com deduplicação e separação por domínio."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import (
    ORIGINAL_TO_INTERNAL_LABEL,
    TARGET_COLUMN,
    URL_COLUMN,
    validate_dataset,
)
from src.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    URLValidationError,
    extract_features_from_normalized,
    normalize_url,
)

RANDOM_STATE = 42
INTERNAL_TARGET_COLUMN = "is_phishing"
INTERNAL_LABEL_NAMES = {0: "Legítimo", 1: "Phishing"}
_EXPLICIT_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


@dataclass(frozen=True)
class PreparedDataset:
    """Dados deduplicados, seus grupos e o relatório de preparação."""

    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    canonical_urls: pd.Series
    audit: dict[str, Any]


@dataclass(frozen=True)
class DatasetSplit:
    """Partição holdout com grupos de domínio mutuamente exclusivos."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    groups_test: pd.Series
    canonical_train: pd.Series
    canonical_test: pd.Series


def _count_labels(series: pd.Series) -> dict[str, int]:
    return {
        str(int(label)): int(count)
        for label, count in series.value_counts().sort_index().items()
    }


def prepare_dataset(data: pd.DataFrame) -> PreparedDataset:
    """Converte URLs em atributos e elimina duplicatas/conflitos canônicos.

    Nenhuma URL é incluída no relatório de auditoria: somente contagens
    agregadas são registradas.
    """

    validate_dataset(data, require_official_counts=False)
    records: list[dict[str, Any]] = []
    invalid_count = 0
    formatting: dict[str, dict[str, int]] = {
        "0": {"with_scheme": 0, "without_scheme": 0, "with_path": 0, "with_query": 0, "with_www": 0},
        "1": {"with_scheme": 0, "without_scheme": 0, "with_path": 0, "with_query": 0, "with_www": 0},
    }

    for raw_url, raw_label in data[[URL_COLUMN, TARGET_COLUMN]].itertuples(
        index=False, name=None
    ):
        original_label = int(raw_label)
        try:
            normalized = normalize_url(raw_url)
        except (URLValidationError, TypeError, ValueError):
            invalid_count += 1
            continue

        label_key = str(original_label)
        scheme_key = (
            "with_scheme"
            if _EXPLICIT_SCHEME_RE.match(raw_url.strip())
            else "without_scheme"
        )
        formatting[label_key][scheme_key] += 1
        formatting[label_key]["with_path"] += int(normalized.path not in {"", "/"})
        formatting[label_key]["with_query"] += int(bool(normalized.query))
        formatting[label_key]["with_www"] += int(normalized.host.startswith("www."))

        record: dict[str, Any] = dict(extract_features_from_normalized(normalized))
        record.update(
            {
                "_canonical_url": normalized.canonical,
                "_group": normalized.registered_domain,
                "_original_label": original_label,
                INTERNAL_TARGET_COLUMN: ORIGINAL_TO_INTERNAL_LABEL[original_label],
            }
        )
        records.append(record)

    if not records:
        raise ValueError("Nenhuma URL válida permaneceu após a preparação.")

    prepared = pd.DataFrame.from_records(records)
    conflicting = (
        prepared.groupby("_canonical_url", sort=False)[INTERNAL_TARGET_COLUMN]
        .nunique()
        .gt(1)
    )
    conflicting_canonicals = conflicting[conflicting].index
    conflicting_mask = prepared["_canonical_url"].isin(conflicting_canonicals)
    conflicting_rows_removed = int(conflicting_mask.sum())
    prepared = prepared.loc[~conflicting_mask].copy()

    duplicate_mask = prepared.duplicated("_canonical_url", keep="first")
    duplicate_rows_removed = int(duplicate_mask.sum())
    prepared = prepared.loc[~duplicate_mask].reset_index(drop=True)

    if prepared[INTERNAL_TARGET_COLUMN].nunique() != 2:
        raise ValueError("A preparação precisa preservar as duas classes.")

    X = prepared.loc[:, FEATURE_NAMES].astype("float64")
    y = prepared[INTERNAL_TARGET_COLUMN].astype("int8").rename(INTERNAL_TARGET_COLUMN)
    groups = prepared["_group"].astype("string").rename("registered_domain")
    canonical_urls = prepared["_canonical_url"].astype("string").rename("canonical_url")

    audit: dict[str, Any] = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "raw_rows": int(len(data)),
        "valid_rows_before_cleaning": int(len(records)),
        "invalid_rows_removed": invalid_count,
        "conflicting_canonical_urls_removed": int(len(conflicting_canonicals)),
        "conflicting_rows_removed": conflicting_rows_removed,
        "duplicate_rows_removed": duplicate_rows_removed,
        "final_rows": int(len(prepared)),
        "unique_registered_domains": int(groups.nunique()),
        "original_label_counts_before_cleaning": _count_labels(
            pd.Series([record["_original_label"] for record in records])
        ),
        "internal_label_counts_after_cleaning": _count_labels(y),
        "url_formatting_by_original_label": formatting,
        "label_mapping": {
            "original_0": "internal_1_phishing",
            "original_1": "internal_0_legitimate",
        },
        "canonicalization": "scheme-independent; fragment removed; empty path normalized to slash",
        "conflict_policy": "remove every row for canonical URLs observed with both labels",
        "duplicate_policy": "keep first row after canonicalization",
        "group_policy": "registered domain from offline bundled public suffix snapshot",
    }
    return PreparedDataset(X, y, groups, canonical_urls, audit)


def split_dataset(
    prepared: PreparedDataset,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Seleciona um fold holdout estratificado sem compartilhar domínios."""

    if not 0 < test_size < 1:
        raise ValueError("test_size deve estar entre 0 e 1.")

    n_splits = max(2, round(1 / test_size))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    overall_rate = float(prepared.y.mean())
    candidates: list[tuple[float, Any, Any]] = []
    for train_index, test_index in splitter.split(
        prepared.X, prepared.y, prepared.groups
    ):
        y_train = prepared.y.iloc[train_index]
        y_test = prepared.y.iloc[test_index]
        if y_train.nunique() != 2 or y_test.nunique() != 2:
            continue
        size_error = abs((len(test_index) / len(prepared.y)) - test_size)
        rate_error = abs(float(y_test.mean()) - overall_rate)
        candidates.append((size_error + rate_error, train_index, test_index))

    if not candidates:
        raise ValueError(
            "Não foi possível criar holdout agrupado contendo as duas classes."
        )

    _, train_index, test_index = min(candidates, key=lambda candidate: candidate[0])
    split = DatasetSplit(
        X_train=prepared.X.iloc[train_index].reset_index(drop=True),
        X_test=prepared.X.iloc[test_index].reset_index(drop=True),
        y_train=prepared.y.iloc[train_index].reset_index(drop=True),
        y_test=prepared.y.iloc[test_index].reset_index(drop=True),
        groups_train=prepared.groups.iloc[train_index].reset_index(drop=True),
        groups_test=prepared.groups.iloc[test_index].reset_index(drop=True),
        canonical_train=prepared.canonical_urls.iloc[train_index].reset_index(drop=True),
        canonical_test=prepared.canonical_urls.iloc[test_index].reset_index(drop=True),
    )
    if set(split.groups_train).intersection(split.groups_test):
        raise RuntimeError("A divisão compartilhou domínios entre treino e teste.")
    if set(split.canonical_train).intersection(split.canonical_test):
        raise RuntimeError("A divisão compartilhou URLs entre treino e teste.")
    return split


@dataclass(frozen=True)
class DomainDataset:
    """Um registro por domínio registrável: a representação usada pelo modelo final."""

    domains: pd.Series
    y: pd.Series
    source: pd.Series
    audit: dict[str, Any]


def prepare_domains(prepared: PreparedDataset, tranco: pd.Series) -> DomainDataset:
    """Reduz cada URL ao domínio registrável e acrescenta domínios populares legítimos.

    O domínio elimina os atalhos de formatação da fonte (``www.``, caminho, query),
    presentes em todas as URLs legítimas e só em parte das de phishing.
    """

    phiusiil = pd.DataFrame(
        {"domain": prepared.groups.astype(str), "y": prepared.y, "source": "phiusiil"}
    )
    labels_per_domain = phiusiil.groupby("domain")["y"].nunique()
    conflicting = labels_per_domain[labels_per_domain > 1].index
    phiusiil = phiusiil[~phiusiil["domain"].isin(conflicting)].drop_duplicates("domain")

    tranco_domains = []
    invalid_tranco = 0
    for raw in tranco:
        try:
            normalized = normalize_url(raw)
        except URLValidationError:
            invalid_tranco += 1
            continue
        if not normalized.has_ip_host:
            tranco_domains.append(normalized.registered_domain)
    tranco_frame = (
        pd.DataFrame({"domain": tranco_domains, "y": 0, "source": "tranco"})
        .drop_duplicates("domain")
    )
    known = set(phiusiil["domain"]) | set(conflicting)
    overlap = tranco_frame["domain"].isin(known)
    tranco_frame = tranco_frame[~overlap]

    data = pd.concat([phiusiil, tranco_frame], ignore_index=True)
    audit = {
        "phiusiil_domains_conflicting_removed": int(len(conflicting)),
        "phiusiil_domains": int(len(phiusiil)),
        "phiusiil_domain_counts": _count_labels(phiusiil["y"]),
        "tranco_list_size_used": int(len(tranco)),
        "tranco_invalid_removed": invalid_tranco,
        "tranco_already_in_phiusiil_removed": int(overlap.sum()),
        "tranco_domains_added": int(len(tranco_frame)),
        "final_domains": int(len(data)),
        "final_counts": _count_labels(data["y"]),
    }
    return DomainDataset(
        domains=data["domain"].rename("domain"),
        y=data["y"].astype("int8").rename(INTERNAL_TARGET_COLUMN),
        source=data["source"].rename("source"),
        audit=audit,
    )
