#!/usr/bin/env python3
"""Run early-layer neuron activation extraction, NeuronRecord conversion, and automated explanation (§4.2.2, Appendix Table 8)."""

from __future__ import annotations

import argparse

from mechanism_shift.probes.neurons.pipeline import run_early_layer_neuron_pipeline
from mechanism_shift.utils.config import load_yaml_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (e.g. configs/experiments/early_layer_neurons.yaml).")
    p.add_argument("--task-name", type=str, required=True)
    p.add_argument("--mode", type=str, choices=["ar", "ddm", "dream"], required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--top-components-file", type=str, required=True, help="Top-components CSV or EAP-IG circuit JSON.")
    p.add_argument("--result-root", type=str, default="outputs/neurons")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--layer-max", type=int, default=None)
    p.add_argument("--neuron-start", type=int, default=None)
    p.add_argument("--neuron-count", type=int, default=None)
    p.add_argument("--max-positions", type=int, default=None)
    p.add_argument("--diffusion-steps", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--openai-model", type=str, default=None)
    p.add_argument("--max-neurons-explain", type=int, default=None)
    p.add_argument("--max-concurrent", type=int, default=None)
    p.add_argument("--skip-explain", action="store_true", help="Stop after NeuronRecord conversion (skip OpenAI API calls).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("early_layer_neurons", {}) if args.config else {}
    exp_cfg = cfg.get("explainer", {})

    out_dir = run_early_layer_neuron_pipeline(
        task_name=args.task_name,
        mode=args.mode,
        model=args.model,
        dataset_path=args.dataset_path,
        top_components_file=args.top_components_file,
        result_root=args.result_root,
        split=args.split,
        max_examples=args.max_examples if args.max_examples is not None else int(cfg.get("max_examples", 64)),
        layer_max=args.layer_max if args.layer_max is not None else int(cfg.get("layer_max", 4)),
        neuron_start=args.neuron_start if args.neuron_start is not None else int(cfg.get("neuron_start", 0)),
        neuron_count=args.neuron_count if args.neuron_count is not None else int(cfg.get("neuron_count", 64)),
        max_positions=args.max_positions if args.max_positions is not None else int(cfg.get("max_positions", 8)),
        diffusion_steps=args.diffusion_steps if args.diffusion_steps is not None else int(cfg.get("diffusion_steps", 16)),
        max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else int(cfg.get("max_new_tokens", 8)),
        openai_model=args.openai_model or str(exp_cfg.get("openai_model", "gpt-4o-mini")),
        max_neurons_explain=(
            args.max_neurons_explain if args.max_neurons_explain is not None else int(exp_cfg.get("max_neurons", 64))
        ),
        max_concurrent=args.max_concurrent if args.max_concurrent is not None else int(exp_cfg.get("max_concurrent", 4)),
        skip_explain=args.skip_explain,
    )
    print(f"[run_neuron_pipeline] done: {out_dir}")


if __name__ == "__main__":
    main()
