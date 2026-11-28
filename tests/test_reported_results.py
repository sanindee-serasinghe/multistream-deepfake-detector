"""Reported Colab figures stay consistent, and the Wilson interval is locked.

The 58/60 bounds are a known value of the Wilson score interval
(no continuity correction, z = NormalDist().inv_cdf(0.975)):
0.886362257256914 to 0.9908106807438021.
"""

from __future__ import annotations

import json
from pathlib import Path

from dfdetect.eval.metrics import wilson_interval

_ROOT = Path(__file__).resolve().parents[1]
_HEADLINE = "96.7% video-level accuracy (58/60) on a 60-video held-out DFD test subset"
_WILSON_DISPLAY = "88.6% to 99.1% (0.8864 to 0.9908)"
_WILSON_LOW = 0.886362257256914
_WILSON_HIGH = 0.9908106807438021


def test_wilson_interval_58_of_60() -> None:
    low, high = wilson_interval(58, 60)

    assert low == _WILSON_LOW
    assert high == _WILSON_HIGH
    assert low < 58 / 60 < high
    assert f"{low * 100:.1f}% to {high * 100:.1f}% ({low:.4f} to {high:.4f})" == _WILSON_DISPLAY


def test_readme_docs_and_metrics_share_the_headline() -> None:
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    results = (_ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    limitations = (_ROOT / "docs" / "limitations.md").read_text(encoding="utf-8")
    payload = json.loads((_ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))

    for text in (readme, results, limitations):
        assert _HEADLINE in text
        assert _WILSON_DISPLAY in text
        assert "0.9667" in text
        assert "0.9622" in text
        assert "96.67%" not in text

    assert payload["headline"].rstrip(".") == _HEADLINE
    assert payload["source"].startswith("Original Colab notebook run.")
    assert "not recomputed" in payload["source"]
    assert payload["wilson_95"]["source"].startswith("Computed in this repository")
    assert "Not a notebook output." in payload["wilson_95"]["source"]

    final = payload["final_test"]
    assert final["printed"]["accuracy"] == "0.9667"
    assert final["printed"]["f1"] == "0.9667"
    assert final["printed"]["roc_auc"] == "0.9622"
    assert final["correct"] == 58
    assert final["n"] == 60
    assert f"{final['accuracy']:.4f}" == "0.9667"
    assert f"{final['f1']:.4f}" == "0.9667"
    assert f"{final['roc_auc']:.4f}" == "0.9622"

    low, high = wilson_interval(final["correct"], final["n"])
    assert payload["wilson_95"]["low"] == low
    assert payload["wilson_95"]["high"] == high
    assert payload["wilson_95"]["display"] == _WILSON_DISPLAY
    assert payload["wilson_95"]["successes"] == 58
    assert payload["wilson_95"]["trials"] == 60
