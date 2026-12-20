#!/usr/bin/env python3
"""Build a token-group-disjoint HuggingFace DatasetDict from a [clean, corrupted, label] CSV."""

from __future__ import annotations

import argparse

from mechanism_shift.data.builder import build_token_split_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=str, required=True, help="Input CSV with columns [clean, corrupted, label].")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for save_to_disk DatasetDict.")
    p.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-7B", help="HF tokenizer ID for label token IDs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--validation-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = build_token_split_dataset(
        csv_path=args.csv,
        out_dir=args.out_dir,
        tokenizer_name=args.tokenizer,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    print(
        f"[prepare_dataset] saved to {meta['out_dir']} | "
        f"counts={meta['counts']} | token_groups={meta['num_token_groups']}"
    )


if __name__ == "__main__":
    main()
