#!/usr/bin/env python3
"""Extract equal-budget EAP-IG attribution subgraphs for an Autoregressive Model (§3.3.1)."""

from __future__ import annotations

import argparse

from mechanism_shift.circuits.ar_eapig import run_ar_eapig
from mechanism_shift.data.contract import task_arg_choices
from mechanism_shift.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (e.g. configs/experiments/circuit_discovery.yaml).")
    p.add_argument("--model", type=str, required=True, help="HF/TransformerLens ARM ID (e.g. Qwen/Qwen2.5-7B).")
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--task", type=str, choices=task_arg_choices(), required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ig-steps", type=int, default=None)
    p.add_argument("--max-token-steps", type=int, default=-1)
    p.add_argument("--top-n-edges", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dtype", type=str, choices=["fp32", "fp16", "bf16"], default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("circuit_discovery", {}) if args.config else {}
    ar_cfg = cfg.get("ar", {})

    out_path = run_ar_eapig(
        model_name=args.model,
        dataset_path=args.dataset_path,
        task=args.task,
        output_dir=args.output_dir,
        split=args.split,
        max_examples=args.max_examples if args.max_examples is not None else int(cfg.get("max_examples", 500)),
        batch_size=args.batch_size if args.batch_size is not None else int(ar_cfg.get("batch_size", 1)),
        ig_steps=args.ig_steps if args.ig_steps is not None else int(ar_cfg.get("ig_steps", 5)),
        max_token_steps=args.max_token_steps,
        top_n_edges=args.top_n_edges if args.top_n_edges is not None else int(cfg.get("top_n_edges", 1000)),
        device=args.device,
        dtype=args.dtype or str(ar_cfg.get("dtype", "fp16")),
    )
    print(f"[extract_ar_circuit] saved: {out_path}")


if __name__ == "__main__":
    main()
