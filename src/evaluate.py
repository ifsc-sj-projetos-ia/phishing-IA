"""Métricas, análise de erros e visualizações dos experimentos."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data import PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


def positive_class_scores(model: Any, X: pd.DataFrame) -> pd.Series:
    """Obtém scores da classe interna 1 usando a posição real em ``classes_``."""
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("O modelo não possui a classe positiva interna 1.")
    return pd.Series(probabilities[:, classes.index(1)], index=X.index, name="phishing_score")


def evaluate_classifier(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
) -> dict[str, Any]:
    """Calcula métricas finais e tempos de inferência no teste reservado."""
    started = time.perf_counter()
    scores = positive_class_scores(model, X_test)
    elapsed = time.perf_counter() - started
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_phishing": float(precision_score(y_test, predictions, pos_label=1)),
        "recall_phishing": float(recall_score(y_test, predictions, pos_label=1)),
        "f1_phishing": float(f1_score(y_test, predictions, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "true_negatives": int(true_negative),
        "false_positives": int(false_positive),
        "false_negatives": int(false_negative),
        "true_positives": int(true_positive),
        "inference_seconds": elapsed,
        "inference_ms_per_row": elapsed * 1_000 / len(X_test),
        "threshold": threshold,
    }


def save_class_distribution(y: pd.Series) -> Path:
    """Salva a distribuição integral das classes internas."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.barplot(x=["Legítimo", "Phishing"], y=counts.values, hue=["Legítimo", "Phishing"],
                legend=False, palette="Set2", ax=axis)
    axis.set(title="Distribuição das classes", xlabel="Classe", ylabel="Registros")
    for position, value in enumerate(counts.values):
        axis.text(position, value, f"{value}", ha="center", va="bottom")
    figure.tight_layout()
    path = FIGURES_DIR / "class_distribution.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_model_comparison(comparison: pd.DataFrame) -> Path:
    """Salva F1 médio e desvio-padrão da validação cruzada."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ordered = comparison.sort_values("cv_f1_mean", ascending=True)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.barh(
        ordered["model"], ordered["cv_f1_mean"], xerr=ordered["cv_f1_std"],
        color=sns.color_palette("Blues", n_colors=len(ordered)), capsize=4,
    )
    axis.set(
        title="F1 de phishing na validação cruzada (3 dobras, só treino)",
        xlabel="F1 médio (barras: desvio-padrão)",
        ylabel="Modelo",
        xlim=(0, 1),
    )
    figure.tight_layout()
    path = FIGURES_DIR / "model_comparison.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_final_plots(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
) -> list[Path]:
    """Salva matriz de confusão e curvas ROC/precisão-recall do teste."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    scores = positive_class_scores(model, X_test)
    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Legítimo", "Phishing"],
        yticklabels=["Legítimo", "Phishing"], ax=axis,
    )
    axis.set(title="Matriz de confusão no teste reservado", xlabel="Previsto", ylabel="Real")
    figure.tight_layout()
    confusion_path = FIGURES_DIR / "confusion_matrix.png"
    figure.savefig(confusion_path, dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, scores)
    precision, recall, _ = precision_recall_curve(y_test, scores)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(false_positive_rate, true_positive_rate, label="Modelo")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Aleatório")
    axes[0].set(title="Curva ROC", xlabel="Taxa de falsos positivos", ylabel="Sensibilidade")
    axes[0].legend()
    axes[1].plot(recall, precision)
    axes[1].set(title="Curva precisão-recall", xlabel="Recall", ylabel="Precisão")
    figure.tight_layout()
    curves_path = FIGURES_DIR / "roc_precision_recall.png"
    figure.savefig(curves_path, dpi=160)
    plt.close(figure)
    return [confusion_path, curves_path]


def save_shortcut_figure(formatting: dict[str, dict[str, int]]) -> Path:
    """Mostra, por classe, a fração de URLs com www., caminho e query."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for original_label, name in (("1", "Legítimo"), ("0", "Phishing")):
        counts = formatting[original_label]
        total = counts["with_scheme"] + counts["without_scheme"]
        for key, label in (("with_www", "começa com www."), ("with_path", "tem caminho"),
                           ("with_query", "tem query")):
            rows.append({"Classe": name, "Formato": label, "Fração": counts[key] / total})
    figure, axis = plt.subplots(figsize=(7, 4))
    sns.barplot(pd.DataFrame(rows), x="Formato", y="Fração", hue="Classe",
                palette="Set2", ax=axis)
    axis.set(title="Atalho de formatação na base PhiUSIIL", xlabel="", ylim=(0, 1.05))
    figure.tight_layout()
    path = FIGURES_DIR / "shortcut_formatting.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
