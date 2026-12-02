"""Aquisição e validação das URLs do dataset oficial UCI 967."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from urllib.request import urlopen

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil_urls.csv"
METADATA_PATH = PROJECT_ROOT / "reports" / "results" / "dataset_metadata.json"
URL_COLUMN = "URL"
TARGET_COLUMN = "label"
EXPECTED_COLUMNS = [URL_COLUMN, TARGET_COLUMN]
EXPECTED_ROWS = 235_795
EXPECTED_ORIGINAL_COUNTS = {0: 100_945, 1: 134_850}
ORIGINAL_TO_INTERNAL_LABEL = {0: 1, 1: 0}
# Versão fixa da lista Tranco: garante que o treino seja reproduzível.
TRANCO_LIST_ID = "JZYLY"
TRANCO_URL = f"https://tranco-list.eu/download/{TRANCO_LIST_ID}/1000000"
TRANCO_PATH = PROJECT_ROOT / "data" / "raw" / f"tranco_{TRANCO_LIST_ID}.csv"


class DatasetValidationError(ValueError):
    """Indica que a fonte não corresponde ao contrato do PhiUSIIL."""


def validate_dataset(data: pd.DataFrame, *, require_official_counts: bool = False) -> None:
    """Valida somente as colunas URL e label, sem acessar endereços."""
    missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    extra = [column for column in data.columns if column not in EXPECTED_COLUMNS]
    if missing or extra:
        raise DatasetValidationError(
            f"Esquema inválido. Colunas ausentes: {missing}; colunas extras: {extra}."
        )
    if list(data.columns) != EXPECTED_COLUMNS:
        raise DatasetValidationError("A ordem esperada é URL, label.")
    if data.empty:
        raise DatasetValidationError("O dataset está vazio.")
    if data.isna().any().any():
        raise DatasetValidationError("O dataset contém URL ou rótulo ausente.")
    if not data[URL_COLUMN].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise DatasetValidationError("Toda URL deve ser um texto não vazio.")
    if not pd.api.types.is_numeric_dtype(data[TARGET_COLUMN]):
        raise DatasetValidationError("A coluna label deve ser numérica.")
    labels = set(data[TARGET_COLUMN].unique().tolist())
    if labels != {0, 1}:
        raise DatasetValidationError(f"Os rótulos originais devem ser 0 e 1; recebidos {labels}.")
    if require_official_counts:
        counts = {
            int(key): int(value)
            for key, value in data[TARGET_COLUMN].value_counts().sort_index().items()
        }
        if len(data) != EXPECTED_ROWS or counts != EXPECTED_ORIGINAL_COUNTS:
            raise DatasetValidationError(
                "Dimensões ou classes divergem da publicação oficial: "
                f"linhas={len(data)}, contagens={counts}."
            )


def _metadata(data: pd.DataFrame, source_method: str) -> dict[str, Any]:
    return {
        "dataset": "PhiUSIIL Phishing URL (Website)",
        "uci_id": 967,
        "authors": ["Arvind Prasad", "Shalini Chandra"],
        "source_url": "https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset",
        "doi": "https://doi.org/10.1016/j.cose.2023.103545",
        "license": "CC BY 4.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_method": source_method,
        "rows": len(data),
        "columns_used": EXPECTED_COLUMNS,
        "original_target_mapping": {"0": "phishing", "1": "legítimo"},
        "internal_target_mapping": {"1": "phishing", "0": "legítimo"},
        "original_target_counts": {
            str(key): int(value)
            for key, value in data[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "sha256": hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest(),
        "local_file": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
        "privacy_note": "Metadados agregados; nenhuma URL é registrada neste arquivo.",
    }


def _save_dataset(data: pd.DataFrame, source_method: str) -> pd.DataFrame:
    normalized = data.loc[:, EXPECTED_COLUMNS].copy()
    normalized[URL_COLUMN] = normalized[URL_COLUMN].astype(str)
    normalized[TARGET_COLUMN] = pd.to_numeric(normalized[TARGET_COLUMN], errors="raise").astype("int8")
    validate_dataset(normalized, require_official_counts=True)
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = RAW_DATA_PATH.with_suffix(".csv.tmp")
    normalized.to_csv(temporary, index=False)
    temporary.replace(RAW_DATA_PATH)
    METADATA_PATH.write_text(
        json.dumps(_metadata(normalized, source_method), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return normalized


def download_dataset(*, force: bool = False) -> pd.DataFrame:
    """Obtém URL e label pelo ucimlrepo ou reutiliza o cache exclusivo do UCI 967."""
    if RAW_DATA_PATH.is_file() and not force:
        return load_dataset()
    from ucimlrepo import fetch_ucirepo

    repository = fetch_ucirepo(id=967)
    features = repository.data.features
    targets = repository.data.targets
    if URL_COLUMN not in features.columns or list(targets.columns) != [TARGET_COLUMN]:
        raise DatasetValidationError("A resposta do UCI 967 mudou de esquema.")
    data = pd.concat(
        [features.loc[:, [URL_COLUMN]].reset_index(drop=True), targets.reset_index(drop=True)],
        axis="columns",
    )
    return _save_dataset(data, "ucimlrepo.fetch_ucirepo(id=967)")


def import_official_csv(csv_path: Path) -> pd.DataFrame:
    """Importa o CSV oficial completo ou uma cópia reduzida com URL e label."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV oficial não encontrado: {csv_path}")
    data = pd.read_csv(csv_path, usecols=lambda column: column in EXPECTED_COLUMNS)
    if list(data.columns) != EXPECTED_COLUMNS:
        # A ordem do CSV completo pode variar; validação por nomes antes de alinhar.
        missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
        if missing:
            raise DatasetValidationError(f"Colunas ausentes no CSV oficial: {missing}.")
        data = data.loc[:, EXPECTED_COLUMNS]
    return _save_dataset(data, f"CSV oficial local: {csv_path.name}")


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Carrega a cópia local sem rede e sem expor URLs em logs."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset UCI 967 não encontrado em {path}. Execute `python -m src.data`."
        )
    data = pd.read_csv(path, dtype={URL_COLUMN: "string", TARGET_COLUMN: "int8"})
    data[URL_COLUMN] = data[URL_COLUMN].astype(str)
    validate_dataset(data, require_official_counts=path.resolve() == RAW_DATA_PATH.resolve())
    return data


def download_tranco(*, force: bool = False) -> Path:
    """Baixa a lista Tranco fixa (ranking, domínio) usada como exemplos legítimos."""
    if TRANCO_PATH.is_file() and not force:
        return TRANCO_PATH
    TRANCO_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = TRANCO_PATH.with_suffix(".csv.tmp")
    with urlopen(TRANCO_URL, timeout=120) as response:
        temporary.write_bytes(response.read())
    temporary.replace(TRANCO_PATH)
    return TRANCO_PATH


def load_tranco(top: int, path: Path = TRANCO_PATH) -> pd.Series:
    """Retorna os ``top`` domínios mais populares, na ordem do ranking."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Lista Tranco não encontrada em {path}. Execute `python -m src.data`."
        )
    data = pd.read_csv(path, header=None, names=["rank", "domain"], nrows=top)
    if data["domain"].isna().any() or not data["rank"].is_monotonic_increasing:
        raise DatasetValidationError("A lista Tranco está corrompida.")
    return data["domain"].astype(str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Obtém URL e label do dataset UCI 967.")
    parser.add_argument("--force", action="store_true", help="baixa novamente a base")
    parser.add_argument("--csv", type=Path, help="importa o CSV oficial local")
    args = parser.parse_args()
    data = import_official_csv(args.csv) if args.csv else download_dataset(force=args.force)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    print(f"Dataset UCI 967 validado: {len(data)} registros; colunas URL e label.")
    print(f"Contagens originais: {metadata['original_target_counts']}")
    print(f"SHA-256 da cópia usada: {metadata['sha256']}")
    print(f"Lista Tranco {TRANCO_LIST_ID}: {download_tranco(force=args.force)}")


if __name__ == "__main__":
    main()
