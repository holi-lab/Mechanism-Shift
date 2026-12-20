#!/usr/bin/env python3
"""Compare matched ARM and MDM EAP-IG subgraphs: Edge Jaccard, Top-K Overlap, CoG, and Budget Sweep (Table 3, Table 6)."""

from __future__ import annotations

import argparse
from pathlib import Path

from mechanism_shift.circuits.metrics import (
    budget_sensitivity_sweep,
    compare_circuit_pair,
    load_edge_list,
)
from mechanism_shift.utils.config import load_yaml_config
from mechanism_shift.utils.io import save_csv, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm-edges", type=str, required=True, help="ARM EAP-IG edges JSON or CSV.")
    p.add_argument("--mdm-edges", type=str, required=True, help="MDM EAP-IG edges JSON or CSV.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (e.g. configs/experiments/budget_sensitivity.yaml).")
    p.add_argument("--budget", type=int, default=1000, help="Matched top-n edge budget for primary comparison.")
    p.add_argument("--top-k", type=int, default=100, help="Top-K components for component overlap.")
    p.add_argument("--budgets", type=int, nargs="*", default=None, help="If provided (or via --sweep), run equal-budget sweep.")
    p.add_argument("--sweep", action="store_true", help="Run equal-budget sweep across {50, 100, 200, 300, 500, 700, 1000}.")
    p.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    p.add_argument("--csv-output", type=str, default=None, help="Optional output CSV path for sweep rows.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("budget_sensitivity", {}) if args.config else {}

    arm_edges = load_edge_list(args.arm_edges)
    mdm_edges = load_edge_list(args.mdm_edges)
    top_k = args.top_k if args.top_k else int(cfg.get("top_k_components", 100))

    primary = compare_circuit_pair(arm_edges, mdm_edges, budget=args.budget, top_k=top_k)
    print(
        f"[compare_circuits] budget={primary['budget']} | "
        f"Edge Jaccard={primary['edge_jaccard']:.4f} | "
        f"Top-{top_k} Jaccard={primary['topk_component_jaccard']:.4f} | "
        f"CoG(ARM)={primary['cog_arm']:.2f} -> CoG(MDM)={primary['cog_mdm']:.2f} "
        f"(ΔCoG={primary['delta_cog']:+.2f})"
    )

    payload = {"primary": primary}
    if args.sweep or args.budgets:
        budgets = args.budgets or cfg.get("budgets", [50, 100, 200, 300, 500, 700, 1000])
        sweep_res = budget_sensitivity_sweep(arm_edges, mdm_edges, budgets=budgets, top_k=top_k)
        payload["sweep"] = sweep_res
        s = sweep_res["summary"]
        print(
            f"[budget_sweep] Jaccard range=[{s['jaccard_min']:.4f}, {s['jaccard_max']:.4f}] | "
            f"CV={s['jaccard_cv']:.3f} | trend={s['depth_trend']}"
        )
        if args.csv_output:
            save_csv(
                args.csv_output,
                sweep_res["per_budget"],
                [
                    "budget",
                    "top_k_components",
                    "num_arm_edges",
                    "num_mdm_edges",
                    "edge_jaccard",
                    "topk_component_jaccard",
                    "cog_arm",
                    "cog_mdm",
                    "delta_cog",
                ],
            )
            print(f"[compare_circuits] wrote CSV: {Path(args.csv_output)}")

    if args.output:
        save_json(args.output, payload)
        print(f"[compare_circuits] wrote JSON: {Path(args.output)}")


if __name__ == "__main__":
    main()
