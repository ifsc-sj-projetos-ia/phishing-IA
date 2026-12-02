"""A página web deve reproduzir exatamente o domínio e o score do scikit-learn."""

from __future__ import annotations

import json
import shutil
import subprocess

import pandas as pd
import pytest

from src import train
from src.data import PROJECT_ROOT
from src.features import normalize_url

NODE = shutil.which("node")
SCRIPT = """
import { readFileSync } from "node:fs";
import { prepareModel, analyze } from "%s";
const model = prepareModel(JSON.parse(readFileSync(process.argv[1], "utf8")));
const inputs = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(inputs.map((input) => {
  try { return analyze(model, input); } catch (error) { return { error: error.message }; }
})));
""" % (PROJECT_ROOT / "docs" / "detector.mjs").as_uri()


@pytest.mark.skipif(NODE is None, reason="Node.js não instalado")
def test_browser_inference_matches_sklearn(tmp_path, monkeypatch) -> None:
    domains = pd.Series(
        ["secure-login-verify.com", "account-update-paypal.top", "bank-confirm.xyz",
         "wikipedia.org", "ifsc.edu.br", "receitas.com.br", "example.co.uk", "openlibrary.org"]
    )
    y = pd.Series([1, 1, 1, 0, 0, 0, 0, 0])
    model = train.domain_text_model().fit(domains, y)
    monkeypatch.setattr(train, "WEB_MODEL_PATH", tmp_path / "model.json")
    train.export_web_model(model, 0.5, ["popular.com"], {})

    inputs = ["https://login.secure-verify.co.uk/a?b=1", "WWW.Wikipedia.org", "münchen.de",
              "x.ck", "192.0.2.1:8080/x", "https://mail.popular.com", "ftp://example.com", ""]
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", SCRIPT, str(tmp_path / "model.json")],
        input=json.dumps(inputs), capture_output=True, text=True, check=True,
    )
    outputs = json.loads(result.stdout)

    for raw, output in zip(inputs[:5], outputs[:5]):
        domain = normalize_url(raw).registered_domain
        assert output["domain"] == domain
        expected = model.predict_proba(pd.Series([domain]))[0, 1]
        assert output["score"] == pytest.approx(expected, abs=1e-4)
    assert outputs[5]["known"] is True and outputs[5]["domain"] == "popular.com"
    assert "HTTP" in outputs[6]["error"] and outputs[7]["error"] == "Informe uma URL."
