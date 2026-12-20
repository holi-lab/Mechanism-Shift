#!/usr/bin/env python3
"""Extract equal-budget EAP-IG attribution subgraphs for a Masked Diffusion Model (§3.3.1)."""

from __future__ import annotations

import argparse

from mechanism_shift.circuits.diffusion_eapig import run_diffusion_eapig
from mechanism_shift.data.contract import task_arg_choices
from mechanism_shift.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (e.g. configs/experiments/circuit_discovery.yaml).")
    p.add_argument("--task", type=str, choices=task_arg_choices(), required=True)
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--dataset-split", type=str, default="test")
    p.add_argument("--trajectories-dir", type=str, required=True)
    p.add_argument("--hooked-model", type=str, required=True, help="Backbone HookedTransformer ID (e.g. Qwen/Qwen2.5-7B).")
    p.add_argument("--history-key", type=str, default="history", help="Dream: 'history', DiffuLLaMA: 'trajectory_tokens'.")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ig-steps", type=int, default=None)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--all-steps", action="store_true")
    p.add_argument("--steps-from-longest-label", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--top-n-edges", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default="fp16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("circuit_discovery", {}) if args.config else {}
    mdm_cfg = cfg.get("mdm", {})

    steps_from_longest = (
        args.steps_from_longest_label
        if args.steps_from_longest_label is not None
        else bool(mdm_cfg.get("steps_from_longest_label", True))
    )

    out_path = run_diffusion_eapig(
        task=args.task,
        dataset_path=args.dataset_path,
        trajectories_dir=args.trajectories_dir,
        hooked_model=args.hooked_model,
        output_dir=args.output_dir,
        dataset_split=args.dataset_split,
        history_key=args.history_key,
        max_examples=args.max_examples if args.max_examples is not None else int(cfg.get("max_examples", 500)),
        batch_size=args.batch_size if args.batch_size is not None else int(mdm_cfg.get("batch_size", 2)),
        ig_steps=args.ig_steps if args.ig_steps is not None else int(mdm_cfg.get("ig_steps", 16)),
        step=args.step,
        all_steps=args.all_steps,
        steps_from_longest_label=steps_from_longest,
        top_n_edges=args.top_n_edges if args.top_n_edges is not None else int(cfg.get("top_n_edges", 1000)),
        device=args.device,
        dtype=args.dtype,
    )
    print(f"[extract_mdm_circuit] saved: {out_path}")


if __name__ == "__main__":
    main()
