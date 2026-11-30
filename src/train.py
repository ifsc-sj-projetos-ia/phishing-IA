"""Treinamento reproduzível do classificador baseado somente no texto da URL."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import PROJECT_ROOT, RAW_DATA_PATH, load_dataset
from src.evaluate import (
    evaluate_classifier,
    positive_class_scores,
    save_class_distribution,
    save_final_plots,
    save_model_comparison,
)
from src.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from src.predict import ARTIFACT_SCHEMA_VERSION, MODEL_PATH
from src.preprocess import (
    INTERNAL_TARGET_COLUMN,
    RANDOM_STATE,
    PreparedDataset,
    prepare_dataset,
    split_dataset,
)

MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
CV_SPLITS = 3


@dataclass
class Candidate:
    """Resumo da validação e estimador ainda não ajustado no treino completo."""

    name: str
    estimator: Pipeline
    cv_f1_mean: float
    cv_f1_std: float
    fit_seconds_mean: float
    total_search_seconds: float
    parameters: dict[str, Any]


def _pipeline(classifier: Any) -> Pipeline:
    return Pipeline([("classifier", classifier)])


def _grouped_cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )


def _evaluate_dummy(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Candidate:
    classifier = DummyClassifier(strategy="prior")
    estimator = _pipeline(classifier)
    started = time.perf_counter()
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        groups=groups_train,
        cv=_grouped_cv(),
        scoring="f1",
        n_jobs=-1,
        error_score="raise",
    )
    return Candidate(
        name="Dummy (prior)",
        estimator=estimator,
        cv_f1_mean=float(scores["test_score"].mean()),
        cv_f1_std=float(scores["test_score"].std()),
        fit_seconds_mean=float(scores["fit_time"].mean()),
        total_search_seconds=time.perf_counter() - started,
        parameters={"strategy": "prior"},
    )


def _search_candidate(
    name: str,
    classifier: Any,
    parameter_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> Candidate:
    # A busca paraleliza os folds; os estimadores internos usam um único processo.
    search = GridSearchCV(
        _pipeline(classifier),
        param_grid=parameter_grid,
        scoring="f1",
        cv=_grouped_cv(),
        n_jobs=-1,
        refit=False,
        return_train_score=False,
        error_score="raise",
    )
    started = time.perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    best_index = int(search.best_index_)
    best_parameters = search.best_params_
    estimator = _pipeline(clone(classifier)).set_params(**best_parameters)
    return Candidate(
        name=name,
        estimator=estimator,
        cv_f1_mean=float(search.cv_results_["mean_test_score"][best_index]),
        cv_f1_std=float(search.cv_results_["std_test_score"][best_index]),
        fit_seconds_mean=float(search.cv_results_["mean_fit_time"][best_index]),
        total_search_seconds=time.perf_counter() - started,
        parameters={
            key.removeprefix("classifier__"): value
            for key, value in best_parameters.items()
        },
    )


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
) -> list[Candidate]:
    """Compara baseline, árvore e floresta com CV agrupada em três dobras."""

    return [
        _evaluate_dummy(X_train, y_train, groups_train),
        _search_candidate(
            "Árvore de decisão",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "classifier__max_depth": [8, 16, None],
                "classifier__min_samples_leaf": [1, 5],
            },
            X_train,
            y_train,
            groups_train,
        ),
        _search_candidate(
            "Floresta aleatória",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "classifier__n_estimators": [120],
                "classifier__max_depth": [12, None],
                "classifier__min_samples_leaf": [1, 3],
            },
            X_train,
            y_train,
            groups_train,
        ),
    ]


def _save_processed_data(split: Any) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split.X_train.assign(**{INTERNAL_TARGET_COLUMN: split.y_train}).to_csv(
        PROCESSED_DIR / "train.csv", index=False
    )
    split.X_test.assign(**{INTERNAL_TARGET_COLUMN: split.y_test}).to_csv(
        PROCESSED_DIR / "test.csv", index=False
    )


def _counts(values: pd.Series) -> dict[str, int]:
    return {
        str(int(key)): int(value)
        for key, value in values.value_counts().sort_index().items()
    }


def _save_error_analysis(
    actual: pd.Series, predicted: Any, scores: pd.Series
) -> None:
    rows = pd.DataFrame(
        {
            "actual": actual.reset_index(drop=True),
            "predicted": predicted,
            "score": scores.reset_index(drop=True),
        }
    )
    false_positives = rows[(rows["actual"] == 0) & (rows["predicted"] == 1)]
    false_negatives = rows[(rows["actual"] == 1) & (rows["predicted"] == 0)]
    summary = {
        "privacy_note": "Somente contagens e estatísticas agregadas; nenhuma URL é registrada.",
        "false_positives": int(len(false_positives)),
        "false_negatives": int(len(false_negatives)),
        "false_positive_score_mean": (
            float(false_positives["score"].mean()) if len(false_positives) else None
        ),
        "false_negative_score_mean": (
            float(false_negatives["score"].mean()) if len(false_negatives) else None
        ),
        "score_quantiles": {
            str(quantile): float(rows["score"].quantile(quantile))
            for quantile in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
    }
    (RESULTS_DIR / "error_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _artifact_metadata(selected: Candidate) -> dict[str, Any]:
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "dataset_uci_id": 967,
        "dataset_sha256": hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": FEATURE_NAMES,
        "positive_class": 1,
        "class_mapping": {"0": "legitimate", "1": "phishing"},
        "selected_model": selected.name,
        "selection_cv_f1_mean": selected.cv_f1_mean,
        "selection_cv_f1_std": selected.cv_f1_std,
        "parameters": selected.parameters,
    }


def train() -> dict[str, Any]:
    """Executa preparação, seleção, teste reservado e persistência."""

    data = load_dataset()
    prepared: PreparedDataset = prepare_dataset(data)
    split = split_dataset(prepared)
    _save_processed_data(split)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    candidates = compare_models(split.X_train, split.y_train, split.groups_train)
    comparison = pd.DataFrame(
        [
            {
                "model": candidate.name,
                "cv_f1_mean": candidate.cv_f1_mean,
                "cv_f1_std": candidate.cv_f1_std,
                "fit_seconds_mean": candidate.fit_seconds_mean,
                "total_search_seconds": candidate.total_search_seconds,
                "parameters": json.dumps(
                    candidate.parameters, ensure_ascii=False, sort_keys=True
                ),
            }
            for candidate in candidates
        ]
    ).sort_values("cv_f1_mean", ascending=False, ignore_index=True)
    comparison.to_csv(RESULTS_DIR / "cv_comparison.csv", index=False)

    selected = max(candidates, key=lambda candidate: candidate.cv_f1_mean)
    final_model = clone(selected.estimator)
    fit_started = time.perf_counter()
    final_model.fit(split.X_train, split.y_train)
    final_fit_seconds = time.perf_counter() - fit_started
    test_metrics = evaluate_classifier(final_model, split.X_test, split.y_test)
    test_metrics.update(
        {
            "selected_model": selected.name,
            "selection_metric": "F1 de phishing na CV agrupada de 3 dobras",
            "selected_cv_f1_mean": selected.cv_f1_mean,
            "selected_cv_f1_std": selected.cv_f1_std,
            "final_fit_seconds": final_fit_seconds,
            "test_rows": int(len(split.X_test)),
        }
    )

    artifact = {"model": final_model, "metadata": _artifact_metadata(selected)}
    joblib.dump(artifact, MODEL_PATH, compress=3)
    model_metadata = {
        **artifact["metadata"],
        "artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "artifact_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "artifact_size_bytes": MODEL_PATH.stat().st_size,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "tldextract_version": version("tldextract"),
        "random_state": RANDOM_STATE,
        "cv_splits": CV_SPLITS,
        "split_strategy": (
            "Holdout and CV use StratifiedGroupKFold with registered domain groups."
        ),
        "train_rows": int(len(split.X_train)),
        "test_rows": int(len(split.X_test)),
        "train_class_counts": _counts(split.y_train),
        "test_class_counts": _counts(split.y_test),
        "capability": "Classifies a URL from offline lexical signals extracted from its text.",
        "limitations": (
            "Educational model; does not visit the site, query DNS/WHOIS, inspect page content, "
            "or guarantee safety. The score is not calibrated."
        ),
    }
    MODEL_METADATA_PATH.write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audit = dict(prepared.audit)
    audit["holdout"] = {
        "train_rows": int(len(split.X_train)),
        "test_rows": int(len(split.X_test)),
        "train_class_counts": _counts(split.y_train),
        "test_class_counts": _counts(split.y_test),
        "shared_registered_domains": int(
            len(set(split.groups_train).intersection(split.groups_test))
        ),
        "shared_canonical_urls": int(
            len(set(split.canonical_train).intersection(split.canonical_test))
        ),
    }
    (RESULTS_DIR / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    predictions = final_model.predict(split.X_test)
    scores = positive_class_scores(final_model, split.X_test)
    _save_error_analysis(split.y_test, predictions, scores)
    save_class_distribution(prepared.y)
    save_model_comparison(comparison)
    save_final_plots(final_model, split.X_test, split.y_test)
    return test_metrics


def main() -> None:
    metrics = train()
    print(f"Modelo selecionado: {metrics['selected_model']}")
    print(
        "Teste reservado — "
        f"F1: {metrics['f1_phishing']:.4f}; "
        f"recall: {metrics['recall_phishing']:.4f}; "
        f"precisão: {metrics['precision_phishing']:.4f}; "
        f"acurácia: {metrics['accuracy']:.4f}; "
        f"ROC-AUC: {metrics['roc_auc']:.4f}."
    )


if __name__ == "__main__":
    main()
