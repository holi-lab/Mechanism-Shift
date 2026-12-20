# Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models

[Injin Kong](mailto:mtkong77@snu.ac.kr)\* · [Hyoungjoon Lee](mailto:hjoon721@snu.ac.kr) · [Yohan Jo](mailto:yohan.jo@snu.ac.kr)

*Graduate School of Data Science, Seoul National University*

[![ACL Anthology](https://img.shields.io/badge/ACL%20Anthology-EMNLP%202026-8A2BE2)](https://aclanthology.org/2026.emnlp-main.1072/)
[![arXiv](https://img.shields.io/badge/arXiv-2601.14758-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2601.14758)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

---

## Overview

Post-training pretrained autoregressive models (**ARMs**) into masked diffusion models (**MDMs**) provides an efficient path to non-autoregressive language modeling, yet it remains unclear whether diffusion post-training preserves inherited autoregressive computation or rewires it.

We compare two paired 7B ARM–MDM families (**Qwen2.5-7B / Dream-Base-7B** and **LLaMA-2-7B / DiffuLLaMA-7B**) across four controlled diagnostic tasks spanning **causal (prefix-dominant)** regimes (**IOI**, **Greater-Than**) and **global** regimes (**Countdown**, **Semantic Infilling**). Using matched-sparsity **EAP-IG** subgraphs, layer-wise **Center of Gravity (CoG)**, **component-wise logit lens**, and **early-layer neuron explanations**, we find a **task-dependent mechanism shift**:

- **Causal / prefix-dominant tasks (IOI, Greater-Than):** MDMs largely retain inherited high-attribution pathways or exhibit only mild depth changes.
- **Globally constrained tasks (Countdown, Semantic Infilling):** MDMs strongly reorganize computation and shift attribution mass dramatically toward **earlier layers** (e.g., CoG dropping from `16.5 → 4.8` in Qwen/Dream on Countdown and `13.7 → 3.8` on Semantic Infilling).
- **Component & neuron level:** ARMs rely on sharply specialized components (high `LogitGap`, high `ΔLME`), whereas MDMs exhibit weaker single-component dominance and more diffuse, distributed output-space alignment.

<p align="center">
  <img src="docs/figures/mechanism_shift.png" alt="Overview of the mechanism shift analysis pipeline" width="90%">
</p>

> *Figure 1. Overview of the top-attribution-subgraph analysis pipeline. We extract equal-budget EAP-IG subgraphs for each ARM and post-trained MDM, compare retained edges, components, and depth-wise attribution (CoG), and probe high-attribution components via component-wise logit lens and early-layer neuron explanations.*

### Headline results: Circuit overlap & depth localization (Table 3)

Matched top-1,000 EAP-IG attribution subgraphs on each pair's shared-success pool ($n = 500$). Values report point estimates with 95% bootstrap confidence intervals.

| Regime | Task | Pair | Edge Overlap | Top-$K$ Overlap | CoG (ARM) | CoG (MDM) | $\Delta\mathrm{CoG}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Causal** | IOI | Q/D | 0.193 [.174, .214] | 0.105 [.091, .121] | 17.5 | 20.4 | +2.9 |
| **Causal** | IOI | L/DL | 0.088 [.074, .104] | 0.124 [.108, .143] | 18.2 | 19.8 | +1.6 |
| **Causal** | Greater-Than | Q/D | 0.290 [.268, .313] | 0.515 [.489, .542] | 18.7 | 14.4 | -4.3 |
| **Causal** | Greater-Than | L/DL | 0.054 [.044, .066] | 0.117 [.101, .135] | 17.3 | 11.7 | -5.6 |
| **Global** | Countdown | Q/D | 0.008 [.005, .012] | 0.093 [.079, .109] | 16.5 | **4.8** | **-11.7** |
| **Global** | Countdown | L/DL | 0.032 [.025, .041] | 0.081 [.067, .098] | 17.1 | **5.3** | **-11.8** |
| **Global** | Semantic Infilling | Q/D | 0.225 [.191, .263] | 0.429 [.386, .471] | 13.7 | **3.8** | **-9.9** |
| **Global** | Semantic Infilling | L/DL | 0.018 [.010, .031] | 0.124 [.096, .158] | 13.1 | **3.9** | **-9.2** |

Full walk-through and Appendix tables are documented in [`docs/reproducing_results.md`](docs/reproducing_results.md).

---

## Table of contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Reproducing the paper](#reproducing-the-paper)
- [Full analysis pipeline](#full-analysis-pipeline)
- [Repository layout](#repository-layout)
- [Datasets](#datasets)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone https://github.com/holi-lab/Mechanism-Shift.git
cd Mechanism-Shift

# Core library + CLI dependencies
pip install -e .

# Optional extras: circuit discovery (TransformerLens), NER probes, automated neuron explanations
pip install -e ".[all]"

# Install EAP-IG (used for matched-sparsity circuit discovery)
# Note: keep score accumulation in float32 to avoid fp16 underflow on 7B models (see docs/pipeline.md).
pip install "git+https://github.com/hannamw/EAP-IG.git"

cp .env.example .env  # fill in HF_TOKEN (for gated Llama-2) and OPENAI_API_KEY (for §4.2.2)
set -a && source .env && set +a
```

---

## Quickstart

Prepare a token-group-disjoint Greater-Than dataset from the included CSV and run circuit comparison / equal-budget sensitivity analysis:

```bash
# 1. Materialize a HuggingFace DatasetDict from the bundled Greater-Than CSV (CPU-only).
python scripts/prepare_dataset.py \
  --csv data/greater_than_data.csv \
  --out-dir data/processed/greater_than_qwen \
  --tokenizer Qwen/Qwen2.5-7B

# 2. Extract matched top-1,000 ARM EAP-IG subgraph (GPU).
python scripts/extract_ar_circuit.py \
  --config configs/experiments/circuit_discovery.yaml \
  --model Qwen/Qwen2.5-7B \
  --dataset-path data/processed/greater_than_qwen \
  --task greater_than \
  --output-dir outputs/circuits/qwen_gt

# 3. Compare ARM vs. MDM edge files & run the Appendix C.1 equal-budget sweep (CPU-only).
python scripts/compare_circuits.py \
  --arm-edges outputs/circuits/qwen_gt/greater_than_ar_avg_edges.json \
  --mdm-edges outputs/circuits/dream_gt/greater_than_avg_edges.json \
  --config configs/experiments/budget_sensitivity.yaml \
  --sweep \
  --output outputs/comparison/qwen_dream_gt.json \
  --csv-output outputs/comparison/qwen_dream_gt_sweep.csv
```

---

## Reproducing the paper

The table below maps every main-body and appendix paper artifact to its corresponding CLI command. Full recipes are in [`docs/reproducing_results.md`](docs/reproducing_results.md).

| Paper artifact | Command |
| :--- | :--- |
| **§3.2 / Appendix A** — Conditional-entropy gap $\Delta H$ (Dream & LLaDA) | `scripts/compute_entropy_gap.py` |
| **Table 1 / §3.2** — Token-group-disjoint dataset preparation | `scripts/prepare_dataset.py` |
| **Table 2 & Table 3** — ARM & MDM EAP-IG extraction, Edge/Top-$K$ Overlap, CoG | `scripts/extract_ar_circuit.py`, `scripts/extract_mdm_circuit.py` → `scripts/compare_circuits.py` |
| **Appendix C.1 (Table 6)** — Equal-budget sensitivity sweep ($n \in \{50,\dots,1000\}$) | `scripts/compare_circuits.py --sweep --config configs/experiments/budget_sensitivity.yaml` |
| **Timestep stability** — Consecutive diffusion-step Jaccard overlap | `scripts/compute_timestep_overlap.py` |
| **Table 4 & Table 5** — Component-wise logit lens & NER category distribution | `scripts/run_logit_lens.py` → `scripts/eval_logit_lens.py --run-ner` |
| **Appendix Tables 13–14** — LogitGap, $\Delta\mathrm{LME}$, NameFrac@10, Entropy@10 | `scripts/eval_logit_lens.py` |
| **§4.2.2 / Appendix Table 8** — Early-layer neuron activations & explanations | `scripts/run_neuron_pipeline.py --config configs/experiments/early_layer_neurons.yaml` |
| **Paper artifact tables** — Unified summary CSVs & manifest | `scripts/build_paper_artifacts.py` |

---

## Full analysis pipeline

```bash
# (1) Build tokenized task datasets (GT, SI; see data/README.md for IOI and Countdown)
python scripts/prepare_dataset.py \
  --csv data/greater_than_data.csv \
  --out-dir data/processed/greater_than_qwen \
  --tokenizer Qwen/Qwen2.5-7B

# (2) Verify causal vs. global task regime via MDM conditional-entropy gap ΔH (§3.2)
python scripts/compute_entropy_gap.py \
  --model GSAI-ML/LLaDA-8B-Base \
  --mask-token-id 126336 \
  --datasets-root data/processed \
  --output outputs/metrics/llada_entropy_gap.json

# (3) Extract ARM & MDM matched-sparsity EAP-IG subgraphs (§3.3.1)
python scripts/extract_ar_circuit.py \
  --config configs/experiments/circuit_discovery.yaml \
  --model Qwen/Qwen2.5-7B \
  --dataset-path data/processed/greater_than_qwen \
  --task greater_than \
  --output-dir outputs/circuits/qwen_gt

python scripts/extract_mdm_circuit.py \
  --config configs/experiments/circuit_discovery.yaml \
  --task greater_than \
  --dataset-path data/processed/greater_than_qwen \
  --trajectories-dir outputs/trajectories/dream_gt \
  --hooked-model Qwen/Qwen2.5-7B \
  --history-key history \
  --output-dir outputs/circuits/dream_gt

# (4) Compute Edge Overlap, Top-K Component Overlap, CoG, and equal-budget sweep (§3.3.2, Table 3, Table 6)
python scripts/compare_circuits.py \
  --arm-edges outputs/circuits/qwen_gt/greater_than_ar_avg_edges.json \
  --mdm-edges outputs/circuits/dream_gt/greater_than_avg_edges.json \
  --sweep \
  --output outputs/comparison/qwen_dream_gt.json

# (5) Run component-wise logit-lens probes & evaluate specialization metrics (§4.2.1, Table 4, Tables 13-14)
python scripts/run_logit_lens.py --mode components-ar --help
python scripts/eval_logit_lens.py \
  --root-result outputs/logit_lens \
  --out-dir outputs/metrics/logit_lens \
  --run-ner

# (6) Run early-layer neuron activation extraction & automated explanations (§4.2.2, Table 8)
python scripts/run_neuron_pipeline.py \
  --config configs/experiments/early_layer_neurons.yaml \
  --task-name ioi \
  --mode dream \
  --model Dream-org/Dream-v0-Base-7B \
  --dataset-path data/processed/ioi_qwen \
  --top-components-file outputs/circuits/dream_ioi/ioi_avg_edges.json \
  --result-root outputs/neurons
```

---

## Repository layout

```text
Mechanism-Shift/
├── mechanism_shift/               # Installable Python library (pip install -e .)
│   ├── data/                      # Task data contract & token-group-disjoint dataset builder
│   ├── entropy/                   # MDM conditional-entropy gap ΔH (§3.2, Appendix A)
│   ├── circuits/                  # EAP-IG extraction (AR & MDM), Overlap, CoG, Budget Sweep, Timestep Overlap
│   │   └── runners/               # Verified task-specific IOI / Countdown EAP-IG & trajectory runners
│   ├── probes/                    # Component-wise Logit-Lens, ΔLME, NER counts, Early-layer Neurons
│   │   ├── logit_lens/            # AR / DiffuLLaMA / Dream logit-lens extractors
│   │   └── neurons/               # Activation extractors, NeuronRecord adapter, automated explainer pipeline
│   ├── models/                    # HookedTransformer loaders & custom Dream / DiffuLLaMA HF modeling
│   ├── reporting/                 # Paper artifact & table assembler
│   └── utils/                     # Device/dtype helpers, YAML config loader, IO, deterministic bootstrap CI
│
├── configs/                       # Model pairs, task definitions, and per-stage experiment YAMLs
├── scripts/                       # Thin CLI entry points — one per pipeline stage
├── data/                          # Raw Greater-Than & Semantic Infilling CSVs + dataset schema docs
├── docs/                          # Reproduction guide · dataset specification · pipeline walk-through
└── tests/                         # Unit tests for circuit metrics, logit-lens probes, and data contracts
```

---

## Datasets

Raw CSVs for **Greater-Than** (`data/greater_than_data.csv`) and **Semantic Infilling** (`data/perfectly_aligned_infilling.csv`) are bundled directly under `data/`. Dataset schemas, clean–corrupted intervention specifications, and instructions for building **IOI** and **Countdown** shared-success pools are documented in [`data/README.md`](data/README.md) and [`docs/data.md`](docs/data.md).

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kong-etal-2026-mechanism,
    title = "Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models",
    author = "Kong, Injin  and
      Lee, Hyoungjoon  and
      Jo, Yohan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1072/",
    doi = "10.18653/2026.emnlp-main.1072",
    pages = "24615--24643",
    ISBN = "979-8-89176-459-0"
}
```

---

## License

This code is released under the [MIT License](LICENSE).

---

## Acknowledgements

This work was supported by the National Research Foundation of Korea (NRF) grant (RS-2024-00333484) and by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant (RS-2024-00338140, Development of Learning and Utilization Technology to Reflect Sustainability of Generative Language Models and Up-to-dateness over Time), both funded by the Korean government (MSIT). This work was also supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant (No. RS-2026-25551943, Military-Industry-Academia Cooperation Center (Seoul (Yongsan))) funded by the Korean government (MND), and by the National Supercomputing Center with supercomputing resources including technical support (KSC-2025-CRE-0332).
