from __future__ import annotations

import pytest

from src.features import FEATURE_NAMES, URLValidationError, extract_features, normalize_url


def test_scheme_does_not_change_canonical_form_or_features() -> None:
    with_scheme = "https://Sub.Example.COM/path?a=1#ignored"
    without_scheme = "sub.example.com/path?a=1"
    assert normalize_url(with_scheme).canonical == normalize_url(without_scheme).canonical
    assert extract_features(with_scheme) == extract_features(without_scheme)


def test_domain_group_uses_offline_public_suffix_snapshot() -> None:
    normalized = normalize_url("https://a.b.example.co.uk/login")
    assert normalized.registered_domain == "example.co.uk"
    assert normalized.subdomain_count == 2


def test_ip_idn_port_and_userinfo_are_handled_deterministically() -> None:
    ip_url = normalize_url("http://user@192.0.2.1:8080/a")
    assert ip_url.has_ip_host is True
    assert ip_url.registered_domain == "192.0.2.1"
    assert extract_features("münich.example/path")["host_length"] == len(
        "xn--mnich-kva.example"
    )
    assert extract_features("http://example.com:8080")["has_explicit_port"] == 1
    assert extract_features("example.com:8080/path")["has_explicit_port"] == 1


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "ftp://example.com/file",
        "https://example.com:99999",
        "https:///missing-host",
        "https://-invalid.example",
        "x" * 8_193,
    ],
)
def test_invalid_urls_are_rejected(url: str) -> None:
    with pytest.raises(URLValidationError):
        normalize_url(url)


def test_feature_contract_order_is_stable() -> None:
    assert list(extract_features("example.com")) == FEATURE_NAMES
