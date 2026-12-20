# Reproducing the Paper Results

This guide maps each table and analysis in [*Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models* (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1072/) to exact commands in this repository.

## Hardware & Environment Notes

- All 7B experiments in the paper were run on NVIDIA A6000 GPUs (<10 GPU-hours per model for circuit extraction and analysis).
- Make sure `HF_TOKEN` is exported in `.env` when loading gated `meta-llama/Llama-2-7b-hf` checkpoints, and `OPENAI_API_KEY` when running automated neuron explanations (§4.2.2).
- When installing `EAP-IG`, ensure the `scores` tensor in `eap/attribute.py:get_scores_eap_ig` is accumulated in `torch.float32` rather than `model.cfg.dtype` (`fp16`) to prevent underflow on 7B models.

---

## 1. Task Regime Verification: Conditional-Entropy Gap $\Delta H$ (§3.2, Appendix A)

We operationalize the causal vs. global task split via:

$$\Delta H := H_{\mathrm{MDM}}(x_t \mid x_{<t}) - H_{\mathrm{MDM}}(x_t \mid x_{\setminus t})$$

Positive $\Delta H$ indicates a global regime where bidirectional context reduces uncertainty; non-positive $\Delta H$ indicates a causal / prefix-dominant regime.

```bash
# Cross-model verification with LLaDA-8B-Base
python scripts/compute_entropy_gap.py \
  --model GSAI-ML/LLaDA-8B-Base \
  --mask-token-id 126336 \
  --datasets-root data/processed \
  --max-examples 256 \
  --si-max-examples 100 \
  --output outputs/metrics/llada_entropy_gap.json
```

Reference LLaDA-8B-Base results:

| Task | $n$ | $H_{\text{prefix}}$ | $H_{\text{bidir}}$ | $\Delta H$ (95% CI) | Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| IOI | 256 | 3.279 | 3.557 | -0.278 [-0.408, -0.140] | Causal |
| Greater-Than | 256 | 1.396 | 1.426 | -0.030 [-0.058, -0.004] | Causal |
| Countdown | 256 | 1.126 | 0.587 | +0.539 [+0.509, +0.568] | Global |
| Semantic Infilling | 100 | 3.209 | 1.882 | +1.327 [+1.064, +1.579] | Global |

---

## 2. Circuit Discovery & Comparison (Tables 2–3, Appendix C.1 Table 6)

### Step A: Extract ARM top-1,000 EAP-IG subgraph

```bash
python scripts/extract_ar_circuit.py \
  --config configs/experiments/circuit_discovery.yaml \
  --model Qwen/Qwen2.5-7B \
  --dataset-path data/processed/greater_than_qwen \
  --task greater_than \
  --output-dir outputs/circuits/qwen_gt
```

### Step B: Extract MDM top-1,000 EAP-IG subgraph from diffusion trajectories

```bash
python scripts/extract_mdm_circuit.py \
  --config configs/experiments/circuit_discovery.yaml \
  --task greater_than \
  --dataset-path data/processed/greater_than_qwen \
  --trajectories-dir outputs/trajectories/dream_gt \
  --hooked-model Qwen/Qwen2.5-7B \
  --history-key history \
  --output-dir outputs/circuits/dream_gt
```

For DiffuLLaMA trajectories, pass `--hooked-model meta-llama/Llama-2-7b-hf --history-key trajectory_tokens`.
Verified task-specific runners for IOI and Countdown are also preserved under `mechanism_shift/circuits/runners/` (`python -m mechanism_shift.circuits.runners.dream_ioi_eap`, `diffullama_ioi_eap`, `dream_countdown_eap`, `diffullama_countdown_eap`).

### Step C: Compute Edge Overlap, Top-$K$ Overlap, CoG, and Equal-Budget Sweep

```bash
python scripts/compare_circuits.py \
  --arm-edges outputs/circuits/qwen_gt/greater_than_ar_avg_edges.json \
  --mdm-edges outputs/circuits/dream_gt/greater_than_avg_edges.json \
  --config configs/experiments/budget_sensitivity.yaml \
  --budget 1000 \
  --top-k 100 \
  --sweep \
  --output outputs/comparison/qwen_dream_gt.json \
  --csv-output outputs/comparison/qwen_dream_gt_sweep.csv
```

### Step D: Consecutive Diffusion-Step Stability

```bash
python scripts/compute_timestep_overlap.py \
  --step-dir outputs/circuits/countdown_steps \
  --top-n 100 \
  --out-dir outputs/metrics/timestep_overlap
```

---

## 3. Component-Wise Logit Lens & Output-Space Dominance Probes (Tables 4–5, Appendix Tables 11–14)

### Step A: Run Logit-Lens Extraction

Use the unified dispatcher `scripts/run_logit_lens.py`:

```bash
# AR component-wise logit lens (TransformerLens)
python scripts/run_logit_lens.py --mode components-ar --help

# Dream / DiffuLLaMA component-wise logit lens
python scripts/run_logit_lens.py --mode components-dream --help
python scripts/run_logit_lens.py --mode components-ddm --help
```

### Step B: Evaluate Quantitative Metrics & NER Category Distribution

```bash
python scripts/eval_logit_lens.py \
  --root-result outputs/logit_lens \
  --out-dir outputs/metrics/logit_lens \
  --top-k 10 \
  --run-ner \
  --ner-backend hf \
  --hf-ner-model dslim/bert-base-NER
```

This generates:
- `logitlens_quant_metrics.{csv,json}` — `Hit@10`, `Rank@10`, `NameFrac@10`, `DigitFrac@10`, `OperatorFrac@10`, `Top1Gap_mean`, `Entropy@10_mean` (Appendix Table 13)
- `logit_gap_summary.{csv,json}` — Mean / median / trimmed logit gaps
- `delta_lme_summary.{csv,json}` — $\Delta\mathrm{LME} = \mathrm{logsumexp}(\text{name logits}) - \mathrm{logsumexp}(\text{non-name logits})$ (Appendix Table 14)
- `ner_counts_{tokens,categories}.csv`, `ner_counts_summary.json` — NER token category distribution & `NameFrac@10` (Table 4)

---

## 4. Early-Layer Neuron Activations & Automated Explanations (§4.2.2, Appendix Table 8)

```bash
python scripts/run_neuron_pipeline.py \
  --config configs/experiments/early_layer_neurons.yaml \
  --task-name ioi \
  --mode dream \
  --model Dream-org/Dream-v0-Base-7B \
  --dataset-path data/processed/ioi_qwen \
  --top-components-file outputs/circuits/dream_ioi/ioi_avg_edges.json \
  --result-root outputs/neurons
```

Pass `--skip-explain` to stop after `NeuronRecord` generation without invoking the OpenAI API.

---

## 5. Assembling Paper Artifact Tables

```bash
python scripts/build_paper_artifacts.py \
  --outputs-root outputs \
  --metrics-out-root outputs/metrics \
  --report-dir outputs/report_artifacts
```
