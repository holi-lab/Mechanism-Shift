#!/usr/bin/env python3
"""Compute the MDM conditional-entropy gap ΔH = H(x_t | x_<t) - H(x_t | x_\\t) (§3.2, Appendix A)."""

from __future__ import annotations

import argparse

from mechanism_shift.entropy.conditional_entropy import compute_conditional_entropy_gap
from mechanism_shift.utils.io import save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, default="GSAI-ML/LLaDA-8B-Base", help="HF model ID or local path (Dream or LLaDA).")
    p.add_argument("--datasets-root", type=str, required=True, help="Directory containing prepared HF task datasets.")
    p.add_argument("--mask-token-id", type=int, default=None, help="Mask token ID (inferred from tokenizer if omitted; 126336 for LLaDA).")
    p.add_argument("--ioi-tokenizer", type=str, default="Qwen/Qwen2.5-7B", help="Tokenizer used to decode IOI correct_idx.")
    p.add_argument("--max-examples", type=int, default=256)
    p.add_argument("--si-max-examples", type=int, default=100)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--precision", type=str, choices=["auto", "fp32", "fp16", "bf16"], default="bf16")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default="outputs/entropy_gap.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results = compute_conditional_entropy_gap(
        model_name=args.model,
        datasets_root=args.datasets_root,
        mask_token_id=args.mask_token_id,
        ioi_tokenizer_name=args.ioi_tokenizer,
        max_examples=args.max_examples,
        si_max_examples=args.si_max_examples,
        device=args.device,
        precision=args.precision,
        local_files_only=args.local_files_only,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    out_path = save_json(args.output, results)
    for task, stats in results.items():
        print(
            f"{task:14s} n={stats['n']:4d}  H_prefix={stats['mean_H_prefix']:.3f}  "
            f"H_bidir={stats['mean_H_bidir']:.3f}  dH={stats['dH']:+.3f} "
            f"[{stats['dH_ci_lo']:+.3f}, {stats['dH_ci_hi']:+.3f}]  ({stats['regime']})"
        )
    print(f"[compute_entropy_gap] saved: {out_path}")


if __name__ == "__main__":
    main()
