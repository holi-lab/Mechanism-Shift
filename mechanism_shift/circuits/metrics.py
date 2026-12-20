from __future__ import annotations

"""
Attribution-guided circuit comparison metrics (§3.3.2, Table 2, Table 3, Appendix C.1):

  - Edge-level Jaccard overlap:      J(E_ARM^top, E_MDM^top)
  - Component-level importance s(v): sum of |a_{u->v}| + |a_{v->u}| over retained edges
  - Top-K component Jaccard overlap: J(V_ARM^K, V_MDM^K)
  - Layer-wise Center of Gravity:    CoG = sum_l (l * A_l) / sum_l A_l
  - Equal-budget sensitivity sweep:  recomputed across matched budgets n in {50, 100, ..., 1000}
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


_MLP_RE = re.compile(r"^m(\d+)$")
_ATTN_RE = re.compile(r"^a(\d+)\.h(\d+)(?:<[^>]+>)?$")


def normalize_component_name(token: str) -> str:
    """Strip Q/K/V input port annotations (e.g. 'a12.h3<q>' -> 'a12.h3')."""
    s = str(token).strip()
    if "<" in s:
        s = s.split("<", 1)[0]
    return s


def extract_endpoints_from_edge_name(name: str, *, strip_ports: bool = False) -> List[str]:
    """Return endpoint component tokens from a directed edge name 'src->dst'."""
    parts = [p.strip() for p in str(name).split("->") if p.strip()]
    if strip_ports:
        return [normalize_component_name(p) for p in parts]
    return parts


def extract_layers_from_edge_name(name: str) -> List[int]:
    """Extract transformer layer indices for MLP ('mL') and attention ('aL.hH') endpoints."""
    layers: List[int] = []
    for part in extract_endpoints_from_edge_name(name, strip_ports=False):
        m_mlp = _MLP_RE.fullmatch(part)
        if m_mlp:
            layers.append(int(m_mlp.group(1)))
            continue
        m_attn = _ATTN_RE.fullmatch(part)
        if m_attn:
            layers.append(int(m_attn.group(1)))
    return layers


def load_edge_list(path: str | Path, *, top_n: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load ranked EAP-IG edges from either:
      - JSON: {'edges': [{'name': str, 'score': float}, ...]} or a raw list of edge dicts
      - CSV:  columns ['name', 'score'] (or ['edge', 'score'])

    Edges are sorted by descending absolute attribution score and optionally truncated to top_n.
    """
    p = Path(path)
    raw: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        entries = obj.get("edges", []) if isinstance(obj, dict) else obj
        for e in entries:
            if isinstance(e, dict) and ("name" in e or "edge" in e):
                raw.append(
                    {
                        "name": str(e.get("name", e.get("edge", ""))),
                        "score": float(e.get("score", 0.0)),
                    }
                )
    elif p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("name") or row.get("edge") or ""
                if not name:
                    continue
                score_val = row.get("score") or row.get("attribution") or "0.0"
                raw.append({"name": str(name), "score": float(score_val)})
    else:
        raise ValueError(f"Unsupported edge file format: {p}")

    raw.sort(key=lambda x: abs(float(x["score"])), reverse=True)
    if top_n is not None and top_n > 0:
        return raw[: int(top_n)]
    return raw


def compute_jaccard(a: Set[str], b: Set[str]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def compute_component_scores(
    edges: Sequence[Dict[str, Any]],
    *,
    strip_ports: bool = True,
    use_abs: bool = True,
) -> Dict[str, float]:
    """
    Aggregate incident edge attributions into component importance scores s(v):
        s(v) = sum_{(u,v) in E} |a_{u->v}| + sum_{(v,u) in E} |a_{v->u}|
    """
    scores: Dict[str, float] = defaultdict(float)
    for e in edges:
        w = abs(float(e.get("score", 0.0))) if use_abs else float(e.get("score", 0.0))
        for endpoint in extract_endpoints_from_edge_name(str(e.get("name", "")), strip_ports=strip_ports):
            if endpoint in {"input", "logits"}:
                continue
            scores[endpoint] += w
    return dict(scores)


def top_k_components(
    edges: Sequence[Dict[str, Any]],
    k: int = 100,
    *,
    strip_ports: bool = True,
) -> List[Tuple[str, float]]:
    """Return the Top-K components ranked by aggregated absolute attribution score."""
    comp_scores = compute_component_scores(edges, strip_ports=strip_ports, use_abs=True)
    ranked = sorted(comp_scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[: int(k)] if k > 0 else ranked


def compute_cog(edges: Sequence[Dict[str, Any]]) -> Optional[float]:
    """
    Compute the layer-wise Center of Gravity (CoG):
        CoG = sum_l (l * A_l) / sum_l A_l
    where each edge contributes |score| to the layer(s) of its transformer endpoints.
    """
    weighted = 0.0
    mass = 0.0
    for e in edges:
        name = str(e.get("name", ""))
        score = abs(float(e.get("score", 0.0)))
        for li in extract_layers_from_edge_name(name):
            weighted += float(li) * score
            mass += score
    if mass <= 0.0:
        return None
    return weighted / mass


def compare_circuit_pair(
    arm_edges: Sequence[Dict[str, Any]],
    mdm_edges: Sequence[Dict[str, Any]],
    *,
    budget: int = 1000,
    top_k: int = 100,
) -> Dict[str, Any]:
    """Compare matched top-n ARM and MDM subgraphs on edge overlap, Top-K overlap, and CoG."""
    arm_top = sorted(arm_edges, key=lambda e: abs(float(e.get("score", 0.0))), reverse=True)[:budget]
    mdm_top = sorted(mdm_edges, key=lambda e: abs(float(e.get("score", 0.0))), reverse=True)[:budget]

    arm_edge_set = {str(e["name"]) for e in arm_top}
    mdm_edge_set = {str(e["name"]) for e in mdm_top}

    arm_comp_set = {c for c, _ in top_k_components(arm_top, k=top_k)}
    mdm_comp_set = {c for c, _ in top_k_components(mdm_top, k=top_k)}

    cog_arm = compute_cog(arm_top)
    cog_mdm = compute_cog(mdm_top)
    delta_cog = (cog_mdm - cog_arm) if (cog_arm is not None and cog_mdm is not None) else None

    return {
        "budget": int(budget),
        "top_k_components": int(top_k),
        "num_arm_edges": len(arm_top),
        "num_mdm_edges": len(mdm_top),
        "edge_jaccard": compute_jaccard(arm_edge_set, mdm_edge_set),
        "topk_component_jaccard": compute_jaccard(arm_comp_set, mdm_comp_set),
        "cog_arm": cog_arm,
        "cog_mdm": cog_mdm,
        "delta_cog": delta_cog,
    }


def budget_sensitivity_sweep(
    arm_edges: Sequence[Dict[str, Any]],
    mdm_edges: Sequence[Dict[str, Any]],
    *,
    budgets: Iterable[int] = (50, 100, 200, 300, 500, 700, 1000),
    top_k: int = 100,
) -> Dict[str, Any]:
    """Recompute ARM-MDM overlap and CoG across matched edge budgets (Appendix C.1, Table 6)."""
    per_budget: List[Dict[str, Any]] = []
    for n in budgets:
        per_budget.append(compare_circuit_pair(arm_edges, mdm_edges, budget=int(n), top_k=top_k))

    jaccards = [float(r["edge_jaccard"]) for r in per_budget]
    mean_j = float(np.mean(jaccards)) if jaccards else 0.0
    std_j = float(np.std(jaccards)) if jaccards else 0.0
    cv_j = (std_j / mean_j) if mean_j > 0 else float("nan")

    delta_cogs = [float(r["delta_cog"]) for r in per_budget if r["delta_cog"] is not None]
    if delta_cogs and all(d < -1.0 for d in delta_cogs):
        depth_trend = "Earlier MDM"
    elif delta_cogs and all(d > 1.0 for d in delta_cogs):
        depth_trend = "Later MDM"
    else:
        depth_trend = "No consistent shift"

    return {
        "per_budget": per_budget,
        "summary": {
            "jaccard_min": min(jaccards) if jaccards else float("nan"),
            "jaccard_max": max(jaccards) if jaccards else float("nan"),
            "jaccard_cv": cv_j,
            "depth_trend": depth_trend,
        },
    }
