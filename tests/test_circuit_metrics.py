from __future__ import annotations

import json
from pathlib import Path

import pytest

from mechanism_shift.circuits.metrics import (
    budget_sensitivity_sweep,
    compare_circuit_pair,
    compute_cog,
    compute_component_scores,
    compute_jaccard,
    extract_layers_from_edge_name,
    load_edge_list,
    top_k_components,
)


def test_extract_layers_from_edge_name() -> None:
    assert extract_layers_from_edge_name("a3.h12<q>->m15") == [3, 15]
    assert extract_layers_from_edge_name("input->a0.h1<k>") == [0]
    assert extract_layers_from_edge_name("m27->logits") == [27]


def test_compute_cog() -> None:
    edges = [
        {"name": "m2->m4", "score": 1.0},  # contributes 2*1 + 4*1 = 6, mass = 2
        {"name": "a10.h0<v>->logits", "score": -2.0},  # contributes 10*2 = 20, mass = 2
    ]
    assert compute_cog(edges) == pytest.approx((6.0 + 20.0) / 4.0)


def test_component_scores_and_topk() -> None:
    edges = [
        {"name": "a1.h2->m3", "score": 2.0},
        {"name": "m3->a5.h0<q>", "score": -3.0},
    ]
    scores = compute_component_scores(edges)
    assert scores["m3"] == pytest.approx(5.0)
    assert scores["a5.h0"] == pytest.approx(3.0)
    assert scores["a1.h2"] == pytest.approx(2.0)

    top2 = [c for c, _ in top_k_components(edges, k=2)]
    assert top2 == ["m3", "a5.h0"]


def test_compare_circuit_pair_and_sweep(tmp_path: Path) -> None:
    arm_edges = [
        {"name": "a20.h1->m22", "score": 5.0},
        {"name": "m22->a24.h3<q>", "score": 4.0},
        {"name": "a18.h0->m20", "score": 3.0},
    ]
    mdm_edges = [
        {"name": "a2.h1->m4", "score": 6.0},
        {"name": "m4->a6.h2<k>", "score": 5.0},
        {"name": "a20.h1->m22", "score": 1.0},
    ]

    arm_json = tmp_path / "arm.json"
    arm_json.write_text(json.dumps({"edges": arm_edges}), encoding="utf-8")
    loaded = load_edge_list(arm_json)
    assert len(loaded) == 3
    assert loaded[0]["name"] == "a20.h1->m22"

    res = compare_circuit_pair(arm_edges, mdm_edges, budget=3, top_k=2)
    assert res["edge_jaccard"] == pytest.approx(1.0 / 5.0)
    assert res["cog_mdm"] < res["cog_arm"]
    assert res["delta_cog"] < 0

    sweep = budget_sensitivity_sweep(arm_edges, mdm_edges, budgets=[1, 2, 3], top_k=2)
    assert len(sweep["per_budget"]) == 3
    assert sweep["summary"]["depth_trend"] == "Earlier MDM"
    assert compute_jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1.0 / 3.0)
