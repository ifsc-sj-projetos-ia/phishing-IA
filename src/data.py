"""Obtenção, leitura e validação do dataset oficial da UCI."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.io import arff

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "phishing_websites.csv"
METADATA_PATH = PROJECT_ROOT / "reports" / "results" / "dataset_metadata.json"
TARGET_COLUMN = "result"
EXPECTED_ROWS = 11_055
EXPECTED_FEATURES = [
    "having_ip_address", "url_length", "shortining_service", "having_at_symbol",
    "double_slash_redirecting", "prefix_suffix", "having_sub_domain", "sslfinal_state",
    "domain_registration_length", "favicon", "port", "https_token", "request_url",
    "url_of_anchor", "links_in_tags", "sfh", "submitting_to_email", "abnormal_url",
    "redirect", "on_mouseover", "rightclick", "popupwindow", "iframe", "age_of_domain",
    "dnsrecord", "web_traffic", "page_rank", "google_index", "links_pointing_to_page",
    "statistical_report",
]
EXPECTED_COLUMNS = [*EXPECTED_FEATURES, TARGET_COLUMN]
ALLOWED_VALUES = {-1, 0, 1}
TERNARY_FEATURES = {
    "url_length", "having_sub_domain", "sslfinal_state", "url_of_anchor",
    "links_in_tags", "sfh", "web_traffic", "links_pointing_to_page",
}
FEATURE_ALLOWED_VALUES = {
    column: ({-1, 0, 1} if column in TERNARY_FEATURES else {-1, 1})
    for column in EXPECTED_FEATURES
}
FEATURE_ALLOWED_VALUES["redirect"] = {0, 1}


class DatasetValidationError(ValueError):
    """Indica que o dataset não corresponde ao esquema oficial esperado."""


def validate_dataset(data: pd.DataFrame, *, require_official_size: bool = False) -> None:
    """Valida colunas, tipos, ausências e domínio dos valores."""
    missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    extra = [column for column in data.columns if column not in EXPECTED_COLUMNS]
    if missing or extra:
        raise DatasetValidationError(
            f"Esquema inválido. Colunas ausentes: {missing}; colunas extras: {extra}."
        )
    if list(data.columns) != EXPECTED_COLUMNS:
        raise DatasetValidationError("A ordem das colunas difere do esquema oficial.")
    if data.empty:
        raise DatasetValidationError("O dataset está vazio.")
    if require_official_size and len(data) != EXPECTED_ROWS:
        raise DatasetValidationError(
            f"Esperados {EXPECTED_ROWS} registros oficiais, recebidos {len(data)}."
        )
    if data.isna().any().any():
        columns = data.columns[data.isna().any()].tolist()
        raise DatasetValidationError(f"Foram encontrados valores ausentes em: {columns}.")
    non_numeric = [
        column for column in EXPECTED_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric:
        raise DatasetValidationError(f"Colunas não numéricas: {non_numeric}.")

    invalid: dict[str, list[int | float]] = {}
    allowed_by_column = {**FEATURE_ALLOWED_VALUES, TARGET_COLUMN: {-1, 1}}
    for column in EXPECTED_COLUMNS:
        unexpected = sorted(set(data[column].unique().tolist()) - allowed_by_column[column])
        if unexpected:
            invalid[column] = unexpected
    if invalid:
        raise DatasetValidationError(f"Valores fora de -1, 0 e 1: {invalid}.")
    target_values = set(data[TARGET_COLUMN].unique().tolist())
    if target_values != {-1, 1}:
        raise DatasetValidationError(
            f"O alvo deve conter exatamente -1 e 1; encontrados {sorted(target_values)}."
        )


def _dataset_metadata(data: pd.DataFrame, csv_path: Path, source_method: str) -> dict[str, Any]:
    """Monta metadados verificáveis da cópia local."""
    return {
        "dataset": "Phishing Websites",
        "uci_id": 327,
        "source_url": "https://archive.ics.uci.edu/dataset/327/phishing+websites",
        "doi": "10.24432/C51W2X",
        "license": "CC BY 4.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_method": source_method,
        "rows": len(data),
        "feature_columns": EXPECTED_FEATURES,
        "target_column": TARGET_COLUMN,
        "columns": list(data.columns),
        "original_target_counts": {
            str(key): int(value)
            for key, value in data[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "missing_values": int(data.isna().sum().sum()),
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "local_file": str(csv_path.relative_to(PROJECT_ROOT)),
    }


def _save_validated_dataset(data: pd.DataFrame, source_method: str) -> pd.DataFrame:
    """Grava somente uma resposta integralmente validada e registra sua origem."""
    normalized = data.loc[:, EXPECTED_COLUMNS].astype("int64")
    validate_dataset(normalized, require_official_size=True)
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = RAW_DATA_PATH.with_suffix(".csv.tmp")
    normalized.to_csv(temporary_path, index=False)
    temporary_path.replace(RAW_DATA_PATH)
    metadata = _dataset_metadata(normalized, RAW_DATA_PATH, source_method)
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return normalized


def download_dataset(*, force: bool = False) -> pd.DataFrame:
    """Baixa a base pelo pacote ``ucimlrepo`` ou reutiliza o cache local."""
    if RAW_DATA_PATH.exists() and not force:
        return load_dataset()

    from ucimlrepo import fetch_ucirepo

    repository = fetch_ucirepo(id=327)
    features = repository.data.features
    targets = repository.data.targets
    if not isinstance(features, pd.DataFrame) or not isinstance(targets, pd.DataFrame):
        raise DatasetValidationError("A UCI não retornou tabelas pandas válidas.")
    if list(features.columns) != EXPECTED_FEATURES:
        raise DatasetValidationError("As variáveis retornadas pela UCI mudaram.")
    if list(targets.columns) != [TARGET_COLUMN]:
        raise DatasetValidationError("A coluna-alvo retornada pela UCI mudou.")
    return _save_validated_dataset(
        pd.concat([features, targets], axis="columns"),
        "ucimlrepo.fetch_ucirepo(id=327)",
    )


def import_arff(arff_path: Path) -> pd.DataFrame:
    """Importa o ARFF oficial como alternativa para ambientes sem internet."""
    if not arff_path.is_file():
        raise FileNotFoundError(f"Arquivo ARFF não encontrado: {arff_path}")
    records, _ = arff.loadarff(arff_path)
    data = pd.DataFrame(records)
    if data.shape[1] != len(EXPECTED_COLUMNS):
        raise DatasetValidationError(
            f"O ARFF deve ter 31 colunas; foram encontradas {data.shape[1]}."
        )
    # O ARFF oficial usa capitalização e grafias diferentes da API; a ordem é a mesma.
    data.columns = EXPECTED_COLUMNS
    for column in EXPECTED_COLUMNS:
        if data[column].dtype == object:
            data[column] = data[column].map(
                lambda value: value.decode("utf-8") if isinstance(value, bytes) else value
            )
        data[column] = pd.to_numeric(data[column], errors="raise")
    return _save_validated_dataset(data, f"ARFF oficial: {arff_path.name}")


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega e valida a cópia CSV local sem usar a rede."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset não encontrado em {path}. Execute `python -m src.data`."
        )
    data = pd.read_csv(path)
    validate_dataset(data, require_official_size=path.resolve() == RAW_DATA_PATH.resolve())
    return data.astype("int64")


def main() -> None:
    parser = argparse.ArgumentParser(description="Obtém e valida o dataset oficial da UCI.")
    parser.add_argument("--force", action="store_true", help="baixa novamente a base oficial")
    parser.add_argument("--arff", type=Path, help="importa o ARFF oficial informado")
    args = parser.parse_args()

    data = import_arff(args.arff) if args.arff else download_dataset(force=args.force)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    print(f"Dataset validado: {data.shape[0]} linhas x {data.shape[1]} colunas.")
    print(f"Cópia local: {RAW_DATA_PATH.relative_to(PROJECT_ROOT)}")
    print(f"SHA-256: {metadata['sha256']}")


if __name__ == "__main__":
    main()
