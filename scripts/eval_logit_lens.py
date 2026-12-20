#!/usr/bin/env python3
"""Evaluate saved logit-lens JSON outputs: Hit@10, NameFrac@10, LogitGap, Entropy@10, ΔLME, and NER counts (Table 4, Appendix Tables 13–14)."""

from __future__ import annotations

import argparse
from pathlib import Path

from mechanism_shift.probes.logit_lens_metrics import (
    compute_logit_gap_summary,
    compute_logitlens_quant_metrics,
    compute_name_mass_gap,
    compute_ner_category_counts,
)
from mechanism_shift.utils.io import save_csv, save_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root-result", type=str, required=True, help="Directory with per-model logit-lens JSON subfolders.")
    p.add_argument("--out-dir", type=str, default="outputs/logit_lens_metrics")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--trim-frac", type=float, default=0.0)
    p.add_argument("--run-ner", action="store_true", help="Also run NER category counts (Table 4; requires HF NER model or spaCy).")
    p.add_argument("--ner-backend", type=str, choices=["hf", "spacy"], default="hf")
    p.add_argument("--hf-ner-model", type=str, default="dslim/bert-base-NER")
    p.add_argument("--spacy-model", type=str, default="en_core_web_sm")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)

    quant_rows = compute_logitlens_quant_metrics(args.root_result, top_k_eval=args.top_k)
    save_csv(
        out_dir / "logitlens_quant_metrics.csv",
        quant_rows,
        [
            "dir",
            "json",
            "mode",
            "model",
            "top_k_eval",
            "N_positions",
            "Hit@10",
            "Rank@10_mean",
            "NameFrac@10",
            "DigitFrac@10",
            "OperatorFrac@10",
            "Top1Gap_mean",
            "Entropy@10_mean",
        ],
    )
    save_json(out_dir / "logitlens_quant_metrics.json", quant_rows)

    gap_rows = compute_logit_gap_summary(args.root_result, trim_frac=args.trim_frac)
    save_csv(
        out_dir / "logit_gap_summary.csv",
        gap_rows,
        ["dir", "json", "mode", "model", "N_positions", "mean_gap", "median_gap", "trimmed_mean_gap", "trim_frac"],
    )
    save_json(out_dir / "logit_gap_summary.json", gap_rows)

    lme_rows = compute_name_mass_gap(args.root_result, top_k_eval=args.top_k, trim_frac=args.trim_frac)
    save_csv(
        out_dir / "delta_lme_summary.csv",
        lme_rows,
        [
            "dir",
            "json",
            "mode",
            "model",
            "top_k_eval",
            "N_valid_positions",
            "delta_lme_mean",
            "delta_lme_median",
            "delta_lme_trimmed_mean",
        ],
    )
    save_json(out_dir / "delta_lme_summary.json", lme_rows)

    if args.run_ner:
        token_rows, cat_rows, summary = compute_ner_category_counts(
            args.root_result,
            top_k_eval=args.top_k,
            ner_backend=args.ner_backend,
            hf_model=args.hf_ner_model,
            spacy_model=args.spacy_model,
        )
        save_csv(
            out_dir / "ner_counts_tokens.csv",
            token_rows,
            ["dir", "json", "mode", "model", "top_k_eval", "category", "token", "count"],
        )
        save_csv(
            out_dir / "ner_counts_categories.csv",
            cat_rows,
            ["dir", "json", "mode", "model", "top_k_eval", "category", "count"],
        )
        save_json(out_dir / "ner_counts_summary.json", summary)

    print(f"[eval_logit_lens] wrote summaries to {out_dir} ({len(quant_rows)} runs evaluated)")


if __name__ == "__main__":
    main()
