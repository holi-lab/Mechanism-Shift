from __future__ import annotations

import json
from pathlib import Path

import pytest

from mechanism_shift.probes.logit_lens_metrics import (
    compute_logit_gap_summary,
    compute_logitlens_quant_metrics,
    compute_name_mass_gap,
    is_name_token,
    logsumexp,
    normalize_piece,
)


def _write_sample_ar_json(path: Path) -> None:
    payload = {
        "mode": "ar",
        "model": "Qwen/Qwen2.5-7B",
        "layers": [0, 1],
        "examples": [
            {
                "positions": [
                    {
                        "token": "▁Mary",
                        "per_layer_top": [
                            [{"token": "▁the", "logit": 1.0}],
                            [
                                {"token": "▁Mary", "logit": 5.0},
                                {"token": "▁John", "logit": 3.0},
                                {"token": "▁store", "logit": 1.0},
                                {"token": "▁42", "logit": 0.5},
                                {"token": "+", "logit": 0.1},
                            ],
                        ],
                    }
                ]
            }
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_token_classifiers() -> None:
    assert normalize_piece("▁Mary") == "Mary"
    assert is_name_token("Mary")
    assert not is_name_token("42")
    assert not is_name_token("store")


def test_logit_lens_metrics_end_to_end(tmp_path: Path) -> None:
    _write_sample_ar_json(tmp_path / "qwen_ioi" / "ioi_logit_lens_ar.json")

    quant = compute_logitlens_quant_metrics(tmp_path, top_k_eval=10)
    assert len(quant) == 1
    row = quant[0]
    assert row["Hit@10"] == pytest.approx(1.0)
    assert row["Rank@10_mean"] == pytest.approx(1.0)
    assert row["NameFrac@10"] == pytest.approx(2.0 / 5.0)
    assert row["DigitFrac@10"] == pytest.approx(1.0 / 5.0)
    assert row["OperatorFrac@10"] == pytest.approx(1.0 / 5.0)
    assert row["Top1Gap_mean"] == pytest.approx(2.0)

    gaps = compute_logit_gap_summary(tmp_path)
    assert gaps[0]["mean_gap"] == pytest.approx(2.0)

    lme = compute_name_mass_gap(tmp_path, top_k_eval=10)
    expected_lme = logsumexp([5.0, 3.0]) - logsumexp([1.0, 0.5, 0.1])
    assert lme[0]["delta_lme_mean"] == pytest.approx(expected_lme)
