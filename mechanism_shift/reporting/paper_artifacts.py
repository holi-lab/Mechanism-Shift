from __future__ import annotations

"""Assemble entropy, circuit, logit-lens, and neuron outputs into paper-ready artifact tables."""

import json
from pathlib import Path
from typing import Any, Dict, List

from mechanism_shift.circuits.metrics import compute_cog
from mechanism_shift.utils.io import load_json, save_csv, save_json


def _read_entropy_rows(metrics_out_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not metrics_out_root.exists():
        return rows
    for p in sorted(metrics_out_root.glob("**/entropy_gap_summary*.json")):
        try:
            obj = load_json(p)
            if isinstance(obj, list):
                for row in obj:
                    if isinstance(row, dict):
                        row2 = dict(row)
                        row2["_source"] = str(p)
                        rows.append(row2)
        except Exception:
            continue
    return rows


def _read_circuit_rows(outputs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not outputs_root.exists():
        return rows
    for p in sorted(outputs_root.glob("**/*_avg_edges.json")):
        try:
            obj = load_json(p)
            edges = obj.get("edges", [])
            cog = compute_cog(edges if isinstance(edges, list) else [])
            rows.append(
                {
                    "file": str(p),
                    "task": obj.get("task", ""),
                    "model": obj.get("model_name", obj.get("hooked_model", "")),
                    "steps_averaged": obj.get("steps_averaged", ""),
                    "top_n_edges": obj.get("top_n_edges", ""),
                    "num_edges": len(edges) if isinstance(edges, list) else 0,
                    "cog": "" if cog is None else cog,
                }
            )
        except Exception:
            continue
    return rows


def _read_logitlens_rows(metrics_out_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not metrics_out_root.exists():
        return rows
    patterns = (
        "logitlens_quant_metrics*.csv",
        "logit_gap_from_logitlens*.csv",
        "label_alignment_from_logitlens*.csv",
        "name_alignment_from_logitlens*.csv",
        "name_mass_gap_topk*.csv",
    )
    for pattern in patterns:
        for p in sorted(metrics_out_root.glob(f"**/{pattern}")):
            rows.append({"file": str(p), "kind": pattern.replace("*", "")})
    return rows


def _read_neuron_rows(outputs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not outputs_root.exists():
        return rows
    for p in sorted(outputs_root.glob("**/explanations_index.jsonl")):
        ok = fail = total = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                total += 1
                try:
                    if bool(json.loads(s).get("ok", False)):
                        ok += 1
                    else:
                        fail += 1
                except Exception:
                    fail += 1
        rows.append({"file": str(p), "total": total, "ok": ok, "fail": fail})
    return rows


def assemble_paper_artifacts(
    *,
    outputs_root: str | Path,
    metrics_out_root: str | Path,
    report_dir: str | Path,
) -> Dict[str, Any]:
    """Collect experiment outputs across all stages and write summary CSV tables + manifest."""
    out_r = Path(outputs_root).resolve()
    met_r = Path(metrics_out_root).resolve()
    rep_d = Path(report_dir).resolve()
    rep_d.mkdir(parents=True, exist_ok=True)

    entropy_rows = _read_entropy_rows(met_r)
    circuit_rows = _read_circuit_rows(out_r)
    logitlens_rows = _read_logitlens_rows(met_r)
    neuron_rows = _read_neuron_rows(out_r)

    save_csv(
        rep_d / "table_entropy_gap.csv",
        entropy_rows,
        [
            "series",
            "task",
            "ar_model",
            "masked_model",
            "mean_entropy_ar",
            "mean_entropy_masked",
            "gap",
            "n_ar",
            "n_masked",
            "_source",
        ],
    )
    save_csv(
        rep_d / "table_circuit_summary.csv",
        circuit_rows,
        ["file", "task", "model", "steps_averaged", "top_n_edges", "num_edges", "cog"],
    )
    save_csv(
        rep_d / "table_logitlens_artifacts.csv",
        logitlens_rows,
        ["file", "kind"],
    )
    save_csv(
        rep_d / "table_neuron_explanations.csv",
        neuron_rows,
        ["file", "total", "ok", "fail"],
    )

    manifest = {
        "outputs_root": str(out_r),
        "metrics_out_root": str(met_r),
        "entropy_rows": len(entropy_rows),
        "circuit_rows": len(circuit_rows),
        "logitlens_rows": len(logitlens_rows),
        "neuron_rows": len(neuron_rows),
        "tables": [
            "table_entropy_gap.csv",
            "table_circuit_summary.csv",
            "table_logitlens_artifacts.csv",
            "table_neuron_explanations.csv",
        ],
    }
    save_json(rep_d / "artifact_manifest.json", manifest)
    return manifest
