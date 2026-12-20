#!/usr/bin/env python3
"""Compute consecutive diffusion-step Jaccard overlaps across per-step circuits."""

from __future__ import annotations

import argparse
from pathlib import Path

from mechanism_shift.circuits.timestep_overlap import (
    compute_timestep_overlap,
    summarize_timestep_overlap,
)
from mechanism_shift.utils.io import save_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step-dir", type=str, required=True, help="Directory with <model>/*_step_<t>_* circuit files.")
    p.add_argument("--top-n", type=int, default=100, help="Top-N edges per step.")
    p.add_argument("--out-dir", type=str, default="outputs/timestep_overlap")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = compute_timestep_overlap(args.step_dir, top_n=args.top_n)
    summary = summarize_timestep_overlap(rows)

    out_dir = Path(args.out_dir)
    per_step_csv = save_csv(
        out_dir / "overlap_per_step.csv",
        rows,
        [
            "model",
            "step_from",
            "step_to",
            "jaccard_edges",
            "jaccard_components",
            "edges_size_t",
            "edges_size_t1",
            "components_size_t",
            "components_size_t1",
        ],
    )
    summary_csv = save_csv(
        out_dir / "overlap_summary.csv",
        summary,
        ["model", "mean_jaccard_edges", "mean_jaccard_components", "num_step_pairs"],
    )
    print(f"[compute_timestep_overlap] wrote: {per_step_csv}")
    print(f"[compute_timestep_overlap] wrote: {summary_csv}")


if __name__ == "__main__":
    main()
