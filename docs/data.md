# Datasets & Clean–Corrupted Intervention Protocol

This document summarizes the four diagnostic benchmarks used in the paper (§3.2 and Appendix A).

## Benchmark Summary

| Task | Regime | Full Eval Pool | Circuit Pool ($n$) | Diffusion Steps (Q/D · L/DL) | Bundled Raw CSV |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **IOI** | Causal | 700 | 500 | 1 · 1 | Standard IOI templates |
| **Greater-Than (GT)** | Causal | 700 | 500 | 2 · 2 | `data/greater_than_data.csv` |
| **Countdown** | Global | 2,500 | 500 | 12 · 13 | Arithmetic planning prompts |
| **Semantic Infilling (SI)** | Global | 1,000 | 500 | 3 · 4 | `data/perfectly_aligned_infilling.csv` |

## Shared-Success Protocol (§3.2)

For each task and paired ARM–MDM family $p = (A_p, M_p)$, we first evaluate both models on the full task set $\mathcal{D}$ and form the pair-specific common-correct pool:

$$\mathcal{D}_{\text{common}}^{(p)} = \{x \in \mathcal{D} : A_p(x) = y(x) \land M_p(x) = y(x)\}$$

We then sample $n = 500$ shared-success examples to form $\mathcal{D}_{\text{circuit}}^{(p)}$. All EAP-IG attribution, overlap, CoG, and component/neuron probes are computed exclusively on $\mathcal{D}_{\text{circuit}}^{(p)}$.

## Clean–Corrupted Interventions (Appendix A.1)

Across paired ARMs and MDMs, clean and corrupted inputs share the same target positions, mask realization, denoising schedule, and timestep aggregation. `[MASK]` tokens are **never** used as the semantic corruption itself.

- **IOI:** Name/role substitution changing the correct indirect object while keeping sentence structure identical.
- **Greater-Than:** Shifting the reference year within the same century (e.g., `1352 -> 1301`) while preserving target continuation format.
- **Countdown:** Shifting the target by `+1` and shuffling source digits, retaining solvable instances with matching output-span length.
- **Semantic Infilling:** Replacing the constraining context span with a matched semantic contrast while fixing the masked target span.

## Dataset Contract (`mechanism_shift/data/contract.py`)

Prepared HuggingFace `DatasetDict` objects saved via `scripts/prepare_dataset.py` expose:

| Column | Type | Description |
| :--- | :--- | :--- |
| `clean` / `text` | `str` | Clean prompt context |
| `corrupted` | `str` | Semantically corrupted counterfactual prompt |
| `label` | `str` | Ground-truth target string |
| `label_token_ids` | `list[int]` | Model-tokenizer token IDs for `label` |
| `label_token_len` | `int` | Number of target tokens |
| `token_group` | `str` | Disjoint split grouping key preventing label leakage across splits |
