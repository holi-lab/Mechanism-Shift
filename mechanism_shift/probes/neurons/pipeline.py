from __future__ import annotations

"""
End-to-end early-layer neuron interpretation pipeline (§4.2.2, Appendix Table 8):
  1. Select early layers (<= layer_max) from top-components CSV or circuit edge JSON
  2. Extract per-token neuron activations (AR / DiffuLLaMA / Dream)
  3. Convert activations to OpenAI neuron-explainer NeuronRecord JSON format
  4. Generate automated natural-language explanations via OpenAI API
"""

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Set

from mechanism_shift.circuits.metrics import extract_layers_from_edge_name


def extract_layers_from_top_components(path: str | Path) -> List[int]:
    """Extract sorted transformer layer indices from a circuit JSON or top-components CSV."""
    p = Path(path)
    found: Set[int] = set()
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for edge in obj.get("edges", []):
            if isinstance(edge, dict):
                for li in extract_layers_from_edge_name(str(edge.get("name", ""))):
                    found.add(int(li))
        return sorted(found)

    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("name") or row.get("component") or row.get("edge") or ""
            for li in extract_layers_from_edge_name(name):
                found.add(int(li))
    return sorted(found)


def run_early_layer_neuron_pipeline(
    *,
    task_name: str,
    mode: str,
    model: str,
    dataset_path: str | Path,
    top_components_file: str | Path,
    result_root: str | Path,
    split: str = "test",
    max_examples: int = 64,
    layer_max: int = 4,
    neuron_start: int = 0,
    neuron_count: int = 64,
    max_positions: int = 8,
    diffusion_steps: int = 16,
    max_new_tokens: int = 8,
    openai_model: str = "gpt-4o-mini",
    max_neurons_explain: int = 64,
    max_concurrent: int = 4,
    skip_explain: bool = False,
    python_bin: str = sys.executable,
) -> Path:
    """Execute the 3-stage early-layer neuron interpretation pipeline."""
    layers = [li for li in extract_layers_from_top_components(top_components_file) if li <= int(layer_max)]
    if not layers:
        raise RuntimeError(
            f"No transformer layers <= {layer_max} found in {top_components_file}."
        )

    neurons = list(range(int(neuron_start), int(neuron_start) + int(neuron_count)))
    neurons_str = [str(n) for n in neurons]
    layers_str = [str(li) for li in layers]

    root = Path(result_root).resolve()
    act_dir = root / task_name / mode / "activations"
    rec_dir = root / task_name / mode / "neuronrecords"
    exp_dir = root / task_name / mode / "explanations"
    act_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Neuron activation extraction
    if mode == "ar":
        cmd = [
            python_bin,
            "-m",
            "mechanism_shift.probes.neurons.extract_ar",
            "--model",
            model,
            "--dataset_path",
            str(dataset_path),
            "--split",
            split,
            "--task_name",
            task_name,
            "--max_examples",
            str(max_examples),
            "--result",
            str(act_dir),
            "--layers",
            *layers_str,
            "--neurons",
            *neurons_str,
        ]
    elif mode == "ddm":
        cmd = [
            python_bin,
            "-m",
            "mechanism_shift.probes.neurons.extract_ddm",
            "--model_name",
            model,
            "--dataset_path",
            str(dataset_path),
            "--split",
            split,
            "--task_name",
            task_name,
            "--max_examples",
            str(max_examples),
            "--max_new_tokens",
            str(max_new_tokens),
            "--diffusion_steps",
            str(diffusion_steps),
            "--max_positions",
            str(max_positions),
            "--result",
            str(act_dir),
            "--layers",
            *layers_str,
            "--neurons",
            *neurons_str,
        ]
    elif mode == "dream":
        cmd = [
            python_bin,
            "-m",
            "mechanism_shift.probes.neurons.extract_dream",
            "--model_name",
            model,
            "--dataset_path",
            str(dataset_path),
            "--split",
            split,
            "--task_name",
            task_name,
            "--max_examples",
            str(max_examples),
            "--max_new_tokens",
            str(max_new_tokens),
            "--steps",
            str(diffusion_steps),
            "--max_positions",
            str(max_positions),
            "--result",
            str(act_dir),
            "--layers",
            *layers_str,
            "--neurons",
            *neurons_str,
        ]
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    subprocess.run(cmd, check=True)

    act_json = act_dir / f"{task_name}_neuron_activations_{mode}.json"
    if not act_json.exists():
        raise FileNotFoundError(f"Expected activation JSON not found: {act_json}")

    # Stage 2: Convert to NeuronRecord JSONs
    subprocess.run(
        [
            python_bin,
            "-m",
            "mechanism_shift.probes.neurons.to_record",
            "--input",
            str(act_json),
            "--output_dir",
            str(rec_dir),
            "--layers",
            *layers_str,
            "--neurons",
            *neurons_str,
            "--top_k_most_positive",
            "50",
        ],
        check=True,
    )

    # Stage 3: Automated explanations (requires OPENAI_API_KEY)
    if not skip_explain:
        subprocess.run(
            [
                python_bin,
                "-m",
                "mechanism_shift.probes.neurons.explainer",
                "--neurons_root",
                str(rec_dir / "neurons"),
                "--out_root",
                str(exp_dir),
                "--model",
                openai_model,
                "--max_neurons",
                str(max_neurons_explain),
                "--max_concurrent",
                str(max_concurrent),
            ],
            check=True,
        )

    return exp_dir
