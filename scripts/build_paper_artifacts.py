#!/usr/bin/env python3
"""Assemble entropy, circuit, logit-lens, and neuron outputs into paper-ready artifact tables."""

from __future__ import annotations

import argparse

from mechanism_shift.reporting.paper_artifacts import assemble_paper_artifacts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs-root", type=str, default="outputs")
    p.add_argument("--metrics-out-root", type=str, default="outputs/metrics")
    p.add_argument("--report-dir", type=str, default="outputs/report_artifacts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = assemble_paper_artifacts(
        outputs_root=args.outputs_root,
        metrics_out_root=args.metrics_out_root,
        report_dir=args.report_dir,
    )
    print(
        f"[build_paper_artifacts] wrote tables to {args.report_dir} | "
        f"entropy={manifest['entropy_rows']} circuit={manifest['circuit_rows']} "
        f"logitlens={manifest['logitlens_rows']} neuron={manifest['neuron_rows']}"
    )


if __name__ == "__main__":
    main()
