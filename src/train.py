"""Treinamento, seleção e persistência dos modelos de classificação."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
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

from src.data import EXPECTED_FEATURES, PROJECT_ROOT, load_dataset
from src.evaluate import (
    evaluate_classifier,
    save_class_distribution,
    save_final_plots,
    save_model_comparison,
)
from src.preprocess import (
    INTERNAL_TARGET_COLUMN,
    RANDOM_STATE,
    audit_dataset,
    prepare_features_target,
    split_grouped_data,
)

MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.joblib"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


@dataclass
class Candidate:
    """Resultado de validação e estimador pronto para ajuste final."""

    name: str
    estimator: Pipeline
    cv_f1_mean: float
    cv_f1_std: float
    fit_seconds_mean: float
    total_search_seconds: float
    parameters: dict[str, Any]


def _pipeline(classifier: Any) -> Pipeline:
    return Pipeline([("classifier", classifier)])


def _evaluate_default(
    name: str,
    classifier: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: Any,
    cv: StratifiedGroupKFold,
) -> Candidate:
    estimator = _pipeline(classifier)
    started = time.perf_counter()
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        return_train_score=False,
    )
    elapsed = time.perf_counter() - started
    return Candidate(
        name=name,
        estimator=estimator,
        cv_f1_mean=float(scores["test_score"].mean()),
        cv_f1_std=float(scores["test_score"].std()),
        fit_seconds_mean=float(scores["fit_time"].mean()),
        total_search_seconds=elapsed,
        parameters=classifier.get_params(),
    )


def _search_candidate(
    name: str,
    classifier: Any,
    parameter_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: Any,
    cv: StratifiedGroupKFold,
) -> Candidate:
    search = GridSearchCV(
        _pipeline(classifier),
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=False,
        return_train_score=False,
    )
    started = time.perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    elapsed = time.perf_counter() - started
    best_index = int(search.best_index_)
    best_parameters = search.best_params_
    estimator = _pipeline(clone(classifier)).set_params(**best_parameters)
    return Candidate(
        name=name,
        estimator=estimator,
        cv_f1_mean=float(search.cv_results_["mean_test_score"][best_index]),
        cv_f1_std=float(search.cv_results_["std_test_score"][best_index]),
        fit_seconds_mean=float(search.cv_results_["mean_fit_time"][best_index]),
        total_search_seconds=elapsed,
        parameters={key.removeprefix("classifier__"): value for key, value in best_parameters.items()},
    )


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: Any,
) -> list[Candidate]:
    """Compara padrões e grades pequenas usando apenas o conjunto de treino."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = [
        _evaluate_default(
            "Dummy (mais frequente)", DummyClassifier(strategy="most_frequent"),
            X_train, y_train, groups_train, cv,
        ),
        _evaluate_default(
            "Árvore (padrão)", DecisionTreeClassifier(random_state=RANDOM_STATE),
            X_train, y_train, groups_train, cv,
        ),
        _evaluate_default(
            "Floresta (padrão)",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            X_train, y_train, groups_train, cv,
        ),
    ]
    candidates.extend(
        [
            _search_candidate(
                "Árvore (ajustada)",
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                {
                    "classifier__max_depth": [5, 10, None],
                    "classifier__min_samples_leaf": [1, 5],
                },
                X_train, y_train, groups_train, cv,
            ),
            _search_candidate(
                "Floresta (ajustada)",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                {
                    "classifier__n_estimators": [100, 200],
                    "classifier__max_depth": [10, None],
                    "classifier__min_samples_leaf": [1, 3],
                },
                X_train, y_train, groups_train, cv,
            ),
        ]
    )
    return candidates


def _save_processed_data(split: Any) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train = split.X_train.assign(**{INTERNAL_TARGET_COLUMN: split.y_train})
    test = split.X_test.assign(**{INTERNAL_TARGET_COLUMN: split.y_test})
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    test.sample(n=min(100, len(test)), random_state=RANDOM_STATE).to_csv(
        PROCESSED_DIR / "test_samples.csv", index=False
    )


def train() -> dict[str, Any]:
    """Executa todo o experimento e grava somente resultados observados."""
    data = load_dataset()
    X, y = prepare_features_target(data)
    audit = audit_dataset(data)
    split = split_grouped_data(X, y)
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
                "parameters": json.dumps(candidate.parameters, ensure_ascii=False, sort_keys=True),
            }
            for candidate in candidates
        ]
    ).sort_values("cv_f1_mean", ascending=False, ignore_index=True)
    comparison.to_csv(RESULTS_DIR / "cv_comparison.csv", index=False)

    # Seleção ocorre exclusivamente pelo maior F1 médio da classe phishing na CV.
    selected = max(candidates, key=lambda candidate: candidate.cv_f1_mean)
    final_model = clone(selected.estimator)
    fit_started = time.perf_counter()
    final_model.fit(split.X_train, split.y_train)
    final_fit_seconds = time.perf_counter() - fit_started
    test_metrics = evaluate_classifier(final_model, split.X_test, split.y_test)
    test_metrics.update(
        {
            "selected_model": selected.name,
            "selection_metric": "F1 da classe phishing na validação cruzada agrupada",
            "selected_cv_f1_mean": selected.cv_f1_mean,
            "selected_cv_f1_std": selected.cv_f1_std,
            "final_fit_seconds": final_fit_seconds,
            "test_rows": len(split.X_test),
        }
    )

    joblib.dump(final_model, MODEL_PATH, compress=3)
    metadata = {
        "artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "artifact_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "artifact_size_bytes": MODEL_PATH.stat().st_size,
        "selected_model": selected.name,
        "parameters": selected.parameters,
        "feature_columns": EXPECTED_FEATURES,
        "classes": [int(value) for value in final_model.classes_],
        "class_mapping": {
            "original_-1": "phishing",
            "original_1": "legítimo",
            "internal_1": "phishing (classe positiva)",
            "internal_0": "legítimo",
        },
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "split_strategy": (
            "StratifiedGroupKFold com 5 dobras; uma dobra escolhida por proximidade de tamanho "
            "e proporção para teste. Vetores idênticos definem os grupos."
        ),
        "train_rows": len(split.X_train),
        "test_rows": len(split.X_test),
        "train_class_counts": {
            str(key): int(value) for key, value in split.y_train.value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(key): int(value) for key, value in split.y_test.value_counts().sort_index().items()
        },
        "selection_metric": test_metrics["selection_metric"],
    }
    MODEL_METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    predictions = split.X_test.copy()
    predictions["actual"] = split.y_test
    predictions["predicted"] = final_model.predict(split.X_test)
    probabilities = final_model.predict_proba(split.X_test)
    positive_index = list(final_model.classes_).index(1)
    predictions["phishing_score"] = probabilities[:, positive_index]
    predictions.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    errors = predictions[predictions["actual"] != predictions["predicted"]].copy()
    errors["error_type"] = errors.apply(
        lambda row: "falso_negativo" if row["actual"] == 1 else "falso_positivo", axis=1
    )
    errors.to_csv(RESULTS_DIR / "test_errors.csv", index=False)

    save_class_distribution(y)
    save_model_comparison(comparison)
    save_final_plots(final_model, split.X_test, split.y_test)
    return test_metrics


def main() -> None:
    metrics = train()
    print(f"Modelo selecionado: {metrics['selected_model']}")
    print(
        "Teste reservado — "
        f"F1: {metrics['f1_phishing']:.4f}; recall: {metrics['recall_phishing']:.4f}; "
        f"precisão: {metrics['precision_phishing']:.4f}; acurácia: {metrics['accuracy']:.4f}; "
        f"ROC-AUC: {metrics['roc_auc']:.4f}."
    )


if __name__ == "__main__":
    main()
