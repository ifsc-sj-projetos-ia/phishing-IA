"""Experimentos reproduzíveis e exportação do modelo final para a página web.

Experimento 1 (URL completa) reproduz o modelo original e mede o atalho de
formatação da fonte. Experimento 2 (domínio registrável) é o modelo publicado.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from src.data import (
    PROJECT_ROOT,
    RAW_DATA_PATH,
    TRANCO_LIST_ID,
    load_dataset,
    load_tranco,
)
from src.evaluate import (
    evaluate_classifier,
    positive_class_scores,
    save_class_distribution,
    save_final_plots,
    save_model_comparison,
    save_shortcut_figure,
)
from src.features import _EXTRACT, features_frame, normalize_url
from src.preprocess import (
    RANDOM_STATE,
    DomainDataset,
    prepare_dataset,
    prepare_domains,
    split_dataset,
)

RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
WEB_MODEL_PATH = PROJECT_ROOT / "docs" / "model.json"
CV_SPLITS = 3
TRANCO_TRAIN_TOP = 50_000
ALLOWLIST_TOP = 10_000
THRESHOLD_GRID = [round(0.2 + 0.05 * step, 2) for step in range(15)]


@dataclass
class Candidate:
    """Resultado da validação cruzada e estimador ainda não ajustado."""

    name: str
    estimator: Pipeline
    cv_f1_mean: float
    cv_f1_std: float
    seconds: float
    parameters: dict[str, Any]


def domain_text_model() -> Pipeline:
    """N-gramas de caracteres do domínio + regressão logística (exportável para JS)."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3_000, class_weight="balanced", random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def _domain_lexical_features(domains: Any) -> pd.DataFrame:
    return features_frame(list(domains))


def _search(
    name: str,
    estimator: Pipeline,
    grid: dict[str, list[Any]],
    X: Any,
    y: pd.Series,
    cv: Any,
    groups: pd.Series | None = None,
) -> Candidate:
    search = GridSearchCV(
        estimator, grid, scoring="f1", cv=cv, n_jobs=-1, refit=False, error_score="raise"
    )
    started = time.perf_counter()
    search.fit(X, y, groups=groups)
    best = int(search.best_index_)
    return Candidate(
        name=name,
        estimator=clone(estimator).set_params(**search.best_params_),
        cv_f1_mean=float(search.cv_results_["mean_test_score"][best]),
        cv_f1_std=float(search.cv_results_["std_test_score"][best]),
        seconds=time.perf_counter() - started,
        parameters={k.split("__", 1)[-1]: v for k, v in search.best_params_.items()},
    )


def url_experiment() -> tuple[list[Candidate], dict[str, Any], dict[str, Any]]:
    """Experimento 1: modelo original, sobre 18 sinais da URL completa."""
    prepared = prepare_dataset(load_dataset())
    split = split_dataset(prepared)
    cv = StratifiedGroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    args = (split.X_train, split.y_train, cv, split.groups_train)
    candidates = [
        _search("URL · Dummy", Pipeline([("classifier", DummyClassifier())]),
                {"classifier__strategy": ["prior"]}, *args),
        _search("URL · Árvore de decisão",
                Pipeline([("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
                {"classifier__max_depth": [8, 16, None], "classifier__min_samples_leaf": [1, 5]},
                *args),
        _search("URL · Floresta aleatória",
                Pipeline([("classifier", RandomForestClassifier(
                    n_estimators=120, random_state=RANDOM_STATE, n_jobs=1))]),
                {"classifier__max_depth": [12, None], "classifier__min_samples_leaf": [1, 3]},
                *args),
    ]
    best = max(candidates, key=lambda candidate: candidate.cv_f1_mean)
    model = clone(best.estimator).fit(split.X_train, split.y_train)
    metrics = evaluate_classifier(model, split.X_test, split.y_test)
    metrics["model"] = best.name

    # Regra sem aprendizado: "sem www. = phishing". Mede quanto o atalho explica.
    test_hosts = split.canonical_test.map(lambda url: normalize_url(url).host)
    rule = (~test_hosts.str.startswith("www.")).astype(int)
    rule_metrics = {
        "rule": "phishing se o host não começa com www.",
        "precision_phishing": float(precision_score(split.y_test, rule)),
        "recall_phishing": float(recall_score(split.y_test, rule)),
        "f1_phishing": float(f1_score(split.y_test, rule)),
    }
    audit = dict(prepared.audit)
    audit["holdout"] = {
        "train_rows": int(len(split.X_train)),
        "test_rows": int(len(split.X_test)),
        "shared_registered_domains": len(set(split.groups_train) & set(split.groups_test)),
    }
    save_shortcut_figure(audit["url_formatting_by_original_label"])
    return candidates, {"url_model": metrics, "www_rule": rule_metrics}, {
        "prepared": prepared, "audit": audit
    }


def domain_experiment(domains: DomainDataset) -> tuple[list[Candidate], Any]:
    """Experimento 2: candidatos sobre o domínio registrável."""
    stratify = domains.y.astype(str) + domains.source
    train_index, test_index = train_test_split(
        domains.domains.index, test_size=0.2, stratify=stratify, random_state=RANDOM_STATE
    )
    X_train, y_train = domains.domains[train_index], domains.y[train_index]
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    lexical = FunctionTransformer(_domain_lexical_features)
    candidates = [
        _search("Domínio · Dummy", Pipeline([("classifier", DummyClassifier())]),
                {"classifier__strategy": ["prior"]}, X_train.to_frame(), y_train, cv),
        _search("Domínio · Floresta (18 sinais)",
                Pipeline([("lexical", lexical), ("classifier", RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=3, random_state=RANDOM_STATE,
                    n_jobs=1))]),
                {"classifier__max_depth": [12, None]}, X_train, y_train, cv),
        _search("Domínio · N-gramas + Regressão logística", domain_text_model(),
                {"classifier__C": [0.5, 1.0, 2.0]}, X_train, y_train, cv),
    ]
    return candidates, (train_index, test_index)


def tune_threshold(estimator: Pipeline, X_train: Any, y_train: pd.Series) -> float:
    """Escolhe o limiar de maior F1 em predições fora-da-dobra (somente treino)."""
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_predict(
        estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    return max(THRESHOLD_GRID, key=lambda t: f1_score(y_train, scores >= t))


def _punycode_rule(rule: str) -> str:
    prefix = rule[:2] if rule.startswith("*.") else rule[:1] if rule.startswith("!") else ""
    labels = rule[len(prefix):].split(".")
    return prefix + ".".join(label.encode("idna").decode("ascii") for label in labels)


def export_web_model(
    model: Pipeline, threshold: float, allowlist: list[str], summary: dict[str, Any]
) -> None:
    """Grava tudo o que a página precisa para reproduzir o score no navegador."""
    tfidf: TfidfVectorizer = model.named_steps["tfidf"]
    classifier: LogisticRegression = model.named_steps["classifier"]
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("Esperadas as classes internas 0 (legítimo) e 1 (phishing).")
    vocabulary = sorted(tfidf.vocabulary_, key=tfidf.vocabulary_.get)
    rules = _EXTRACT._get_tld_extractor().tlds(include_psl_private_domains=False)
    # O navegador entrega hosts em punycode; a lista traz sufixos em Unicode.
    suffixes = sorted(set(rules) | {_punycode_rule(rule) for rule in rules})
    payload = {
        "format": "tfidf-char_wb-logreg-v1",
        "ngram_range": list(tfidf.ngram_range),
        "sublinear_tf": tfidf.sublinear_tf,
        "vocabulary": vocabulary,
        "idf": [round(float(value), 6) for value in tfidf.idf_],
        "coef": [round(float(value), 6) for value in classifier.coef_[0]],
        "intercept": round(float(classifier.intercept_[0]), 6),
        "threshold": threshold,
        "suffixes": suffixes,
        "allowlist": allowlist,
        "summary": summary,
    }
    WEB_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEB_MODEL_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def _write(name: str, content: Any) -> None:
    (RESULTS_DIR / name).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def train() -> dict[str, Any]:
    """Executa os dois experimentos, avalia o teste reservado e exporta o modelo."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    url_candidates, url_results, url_context = url_experiment()
    prepared = url_context["prepared"]

    domains = prepare_domains(prepared, load_tranco(TRANCO_TRAIN_TOP))
    domain_candidates, (train_index, test_index) = domain_experiment(domains)
    selected = max(domain_candidates, key=lambda candidate: candidate.cv_f1_mean)
    if "tfidf" not in selected.estimator.named_steps:
        # A página estática só executa o modelo linear; outro vencedor exige revisão.
        raise RuntimeError(f"{selected.name} venceu a CV, mas não é exportável para a web.")

    X_train, y_train = domains.domains[train_index], domains.y[train_index]
    X_test, y_test = domains.domains[test_index], domains.y[test_index]
    threshold = tune_threshold(selected.estimator, X_train, y_train)
    model = clone(selected.estimator).fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test, threshold)
    default_metrics = evaluate_classifier(model, X_test, y_test)
    scores = positive_class_scores(model, X_test)
    source_test = domains.source[test_index]
    phiusiil = source_test == "phiusiil"
    predicted = (scores >= threshold).astype(int)
    metrics.update(
        {
            "selected_model": selected.name,
            "parameters": selected.parameters,
            "selection": "F1 de phishing na CV estratificada de 3 dobras (somente treino)",
            "test_rows": int(len(X_test)),
            "phiusiil_only_f1": float(f1_score(y_test[phiusiil], predicted[phiusiil])),
            "tranco_false_positive_rate": float(predicted[~phiusiil].mean()),
            "threshold_selection": "maior F1 em predições fora-da-dobra do treino",
            "f1_at_default_threshold_0_5": default_metrics["f1_phishing"],
            "tranco_false_positive_rate_at_0_5": float(
                (scores[~phiusiil] >= 0.5).mean()
            ),
        }
    )

    tfidf = model.named_steps["tfidf"]
    coef = pd.Series(model.named_steps["classifier"].coef_[0],
                     index=tfidf.get_feature_names_out())
    top_ngrams = {
        "phishing": coef.nlargest(25).round(3).to_dict(),
        "legitimo": coef.nsmallest(25).round(3).to_dict(),
    }
    # Domínios populares (públicos) marcados como phishing: base da análise de erro.
    tranco_rank = {d: i for i, d in enumerate(load_tranco(TRANCO_TRAIN_TOP)) if d}
    popular_errors = (
        pd.DataFrame({"domain": X_test, "score": scores})[~phiusiil & (predicted == 1)]
        .assign(rank=lambda frame: frame["domain"].map(tranco_rank))
        .sort_values("rank").head(20)
    )

    phishing_domains = set(domains.domains[domains.y == 1])
    allowlist = [
        domain
        for domain in dict.fromkeys(
            normalize_url(raw).registered_domain for raw in load_tranco(ALLOWLIST_TOP)
        )
        if domain not in phishing_domains
    ]

    comparison = pd.DataFrame(
        [
            {
                "experiment": experiment,
                "model": candidate.name,
                "cv_f1_mean": candidate.cv_f1_mean,
                "cv_f1_std": candidate.cv_f1_std,
                "search_seconds": round(candidate.seconds, 1),
                "parameters": json.dumps(candidate.parameters, sort_keys=True),
            }
            for experiment, group in (("URL completa", url_candidates),
                                      ("Domínio", domain_candidates))
            for candidate in group
        ]
    )
    comparison.to_csv(RESULTS_DIR / "cv_comparison.csv", index=False)
    _write("test_metrics.json", metrics)
    _write("shortcut_experiment.json", url_results)
    _write("top_ngrams.json", top_ngrams)
    _write("error_analysis.json", {
        "false_positives": metrics["false_positives"],
        "false_negatives": metrics["false_negatives"],
        "popular_domains_flagged": popular_errors.round({"score": 3}).to_dict("records"),
    })
    _write("data_audit.json", {**url_context["audit"], "domain_dataset": domains.audit})
    _write("dataset_versions.json", {
        "phiusiil_sha256": hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest(),
        "tranco_list_id": TRANCO_LIST_ID,
        "tranco_train_top": TRANCO_TRAIN_TOP,
        "allowlist_top": ALLOWLIST_TOP,
        "random_state": RANDOM_STATE,
    })

    save_class_distribution(domains.y)
    save_model_comparison(comparison)
    save_final_plots(model, X_test, y_test, threshold)
    export_web_model(model, threshold, allowlist, {
        "model": selected.name,
        "f1": round(metrics["f1_phishing"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "precision": round(metrics["precision_phishing"], 4),
        "recall": round(metrics["recall_phishing"], 4),
        "threshold": threshold,
        "train_domains": int(len(X_train)),
        "tranco_list_id": TRANCO_LIST_ID,
    })
    return {**metrics, "url_model": url_results["url_model"], "www_rule": url_results["www_rule"]}


def main() -> None:
    metrics = train()
    url, rule = metrics["url_model"], metrics["www_rule"]
    print(f"Experimento 1 — {url['model']} (URL completa): F1 {url['f1_phishing']:.4f}")
    print(f"Regra 'sem www. = phishing' (sem IA): F1 {rule['f1_phishing']:.4f}")
    print(
        f"Experimento 2 — {metrics['selected_model']}: F1 {metrics['f1_phishing']:.4f}; "
        f"precisão {metrics['precision_phishing']:.4f}; recall {metrics['recall_phishing']:.4f}; "
        f"ROC-AUC {metrics['roc_auc']:.4f}; FP em domínios populares "
        f"{metrics['tranco_false_positive_rate']:.2%}; limiar {metrics['threshold']}."
    )
    print(f"Modelo web exportado em {WEB_MODEL_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
