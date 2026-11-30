"""Normaliza URLs e extrai sinais lexicais sem realizar chamadas de rede."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

import pandas as pd
import tldextract

MAX_URL_LENGTH = 8_192
FEATURE_SCHEMA_VERSION = "url-lexical-v1"
FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "subdomain_count",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "hyphen_count",
    "dot_count",
    "at_count",
    "percent_count",
    "equals_count",
    "path_segment_count",
    "query_parameter_count",
    "has_ip_host",
    "has_explicit_port",
    "longest_host_label",
]

_SCHEME_PATTERN = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
_SCHEME_WITH_AUTHORITY_PATTERN = re.compile(
    r"^([A-Za-z][A-Za-z0-9+.-]*)://"
)
_SCHEMELESS_HOST_PORT_PATTERN = re.compile(r"^[^/?#]+:\d+(?:[/?#]|$)")
_HOST_LABEL_PATTERN = re.compile(r"^[a-z0-9-]+$")
_EXTRACT = tldextract.TLDExtract(
    cache_dir=None,
    suffix_list_urls=(),
    include_psl_private_domains=False,
)


class URLValidationError(ValueError):
    """Indica uma URL que não pode ser normalizada com segurança."""


@dataclass(frozen=True)
class NormalizedURL:
    """Representação determinística usada por treino, grupos e inferência."""

    canonical: str
    host: str
    registered_domain: str
    path: str
    query: str
    port: int | None
    has_ip_host: bool
    subdomain_count: int


def _contains_forbidden_whitespace(value: str) -> bool:
    return any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value)


def _normalize_host(hostname: str) -> tuple[str, bool]:
    host = hostname.rstrip(".")
    if not host:
        raise URLValidationError("A URL não possui um host válido.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            ascii_host = host.encode("idna").decode("ascii").lower()
        except UnicodeError as error:
            raise URLValidationError("O nome de domínio internacional é inválido.") from error
        if len(ascii_host) > 253:
            raise URLValidationError("O host excede o tamanho permitido pelo DNS.")
        labels = ascii_host.split(".")
        if any(
            not label
            or len(label) > 63
            or not _HOST_LABEL_PATTERN.fullmatch(label)
            or label.startswith("-")
            or label.endswith("-")
            for label in labels
        ):
            raise URLValidationError("O host contém um rótulo DNS inválido.")
        return ascii_host, False
    return ip.compressed.lower(), True


@lru_cache(maxsize=100_000)
def _domain_parts(host: str, is_ip: bool) -> tuple[str, int]:
    if is_ip:
        return host, 0
    extracted = _EXTRACT(host)
    if extracted.suffix and extracted.domain:
        registered = f"{extracted.domain}.{extracted.suffix}"
        subdomain_count = len([part for part in extracted.subdomain.split(".") if part])
        return registered, subdomain_count
    # Hosts sem sufixo reconhecido permanecem inteiros como grupo conservador.
    return host, 0


def normalize_url(raw_url: str) -> NormalizedURL:
    """Valida e normaliza uma URL sem abrir o endereço nem consultar serviços."""
    if not isinstance(raw_url, str):
        raise URLValidationError("A URL deve ser um texto.")
    value = raw_url.strip()
    if not value:
        raise URLValidationError("Informe uma URL.")
    if len(value) > MAX_URL_LENGTH:
        raise URLValidationError(f"A URL excede o limite de {MAX_URL_LENGTH} caracteres.")
    if _contains_forbidden_whitespace(value):
        raise URLValidationError("A URL não pode conter espaços ou caracteres de controle.")

    scheme_match = _SCHEME_WITH_AUTHORITY_PATTERN.match(value)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme not in {"http", "https"}:
            raise URLValidationError("Somente URLs HTTP ou HTTPS são aceitas.")
        parsed = urlsplit(value)
    elif (
        _SCHEME_PATTERN.match(value)
        and not _SCHEMELESS_HOST_PORT_PATTERN.match(value)
    ):
        raise URLValidationError("Somente URLs HTTP ou HTTPS são aceitas.")
    else:
        parsed = urlsplit(f"//{value}")

    if not parsed.netloc or parsed.hostname is None:
        raise URLValidationError("A URL não possui um host válido.")
    try:
        port = parsed.port
    except ValueError as error:
        raise URLValidationError("A porta informada é inválida.") from error
    if port is not None and not 1 <= port <= 65_535:
        raise URLValidationError("A porta deve estar entre 1 e 65535.")

    host, is_ip = _normalize_host(parsed.hostname)
    registered_domain, subdomain_count = _domain_parts(host, is_ip)
    userinfo = parsed.netloc.rsplit("@", 1)[0] if "@" in parsed.netloc else ""
    display_host = f"[{host}]" if ":" in host and is_ip else host
    authority = f"{userinfo}@{display_host}" if userinfo else display_host
    if port is not None:
        authority = f"{authority}:{port}"
    path = parsed.path or "/"
    canonical = f"{authority}{path}"
    if parsed.query:
        canonical = f"{canonical}?{parsed.query}"
    # Fragmentos são removidos: não são enviados ao servidor HTTP.
    return NormalizedURL(
        canonical=canonical,
        host=host,
        registered_domain=registered_domain,
        path=path,
        query=parsed.query,
        port=port,
        has_ip_host=is_ip,
        subdomain_count=subdomain_count,
    )


def extract_features_from_normalized(
    normalized: NormalizedURL,
) -> dict[str, float | int]:
    """Extrai o contrato numérico de uma URL já validada e normalizada."""

    lexical = normalized.canonical
    digit_count = sum(character.isdigit() for character in lexical)
    special_count = sum(not character.isalnum() for character in lexical)
    labels = normalized.host.split(".")
    values: dict[str, float | int] = {
        "url_length": len(lexical),
        "host_length": len(normalized.host),
        "path_length": len(normalized.path),
        "query_length": len(normalized.query),
        "subdomain_count": normalized.subdomain_count,
        "digit_count": digit_count,
        "digit_ratio": digit_count / len(lexical) if lexical else 0.0,
        "special_char_count": special_count,
        "hyphen_count": lexical.count("-"),
        "dot_count": lexical.count("."),
        "at_count": lexical.count("@"),
        "percent_count": lexical.count("%"),
        "equals_count": lexical.count("="),
        "path_segment_count": len([part for part in normalized.path.split("/") if part]),
        "query_parameter_count": len(normalized.query.split("&")) if normalized.query else 0,
        "has_ip_host": int(normalized.has_ip_host),
        "has_explicit_port": int(normalized.port is not None),
        "longest_host_label": max(len(label) for label in labels),
    }
    return {name: values[name] for name in FEATURE_NAMES}


def extract_features(raw_url: str) -> dict[str, float | int]:
    """Valida, normaliza e extrai o contrato numérico usado pelo modelo."""

    return extract_features_from_normalized(normalize_url(raw_url))


def features_frame(urls: list[str]) -> pd.DataFrame:
    """Aplica o extrator compartilhado e preserva a ordem do contrato."""
    return pd.DataFrame([extract_features(url) for url in urls], columns=FEATURE_NAMES)
