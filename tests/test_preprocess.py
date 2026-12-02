from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.features import FEATURE_NAMES
from src.preprocess import prepare_dataset, prepare_domains, split_dataset


def grouped_fixture() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(30):
        label = index % 2
        domain = f"group-{index}.example"
        rows.append({"URL": f"https://{domain}/path/{index}?id={index}", "label": label})
        rows.append({"URL": f"{domain}/path/{index}?id={index}", "label": label})
    rows.extend(
        [
            {"URL": "https://conflict.example/login", "label": 0},
            {"URL": "conflict.example/login", "label": 1},
        ]
    )
    return pd.DataFrame(rows, columns=["URL", "label"])


def test_mapping_deduplication_and_conflict_removal() -> None:
    prepared = prepare_dataset(grouped_fixture())
    assert list(prepared.X.columns) == FEATURE_NAMES
    assert prepared.audit["duplicate_rows_removed"] == 30
    assert prepared.audit["conflicting_canonical_urls_removed"] == 1
    assert prepared.audit["conflicting_rows_removed"] == 2
    assert prepared.audit["final_rows"] == 30
    assert prepared.y.iloc[0] == 1
    assert prepared.y.iloc[1] == 0


def test_split_keeps_domains_and_urls_in_one_partition() -> None:
    prepared = prepare_dataset(grouped_fixture())
    split = split_dataset(prepared)
    assert set(split.groups_train).isdisjoint(split.groups_test)
    assert set(split.canonical_train).isdisjoint(split.canonical_test)
    assert split.y_train.nunique() == split.y_test.nunique() == 2


def test_every_cv_fold_keeps_domains_and_urls_separate() -> None:
    prepared = prepare_dataset(grouped_fixture())
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train_index, validation_index in cv.split(
        prepared.X, prepared.y, prepared.groups
    ):
        train_groups = set(prepared.groups.iloc[train_index])
        validation_groups = set(prepared.groups.iloc[validation_index])
        train_urls = set(prepared.canonical_urls.iloc[train_index])
        validation_urls = set(prepared.canonical_urls.iloc[validation_index])
        assert train_groups.isdisjoint(validation_groups)
        assert train_urls.isdisjoint(validation_urls)


def test_prepare_domains_collapses_urls_and_skips_known_tranco_domains() -> None:
    prepared = prepare_dataset(grouped_fixture())
    tranco = pd.Series(["group-0.example", "www.popular.com", "popular.com"])
    domains = prepare_domains(prepared, tranco)
    assert domains.domains.is_unique
    assert "conflict.example" not in set(domains.domains)
    tranco_rows = domains.domains[domains.source == "tranco"].tolist()
    assert tranco_rows == ["popular.com"]
    assert domains.y[domains.source == "tranco"].eq(0).all()
