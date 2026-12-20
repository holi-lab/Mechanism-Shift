# Analysis Pipeline Architecture

The codebase implements the three-stage comparative mechanistic pipeline described in §3.3 of the paper:

```text
  [1. EAP-IG Discovery]         [2. Circuit Comparison]          [3. Component & Neuron Probes]
  ARM & MDM matched top-1,000   Edge Jaccard J(E_ARM, E_MDM)     Component-wise Logit Lens
  attribution subgraphs    -->  Top-K Component Overlap     -->  LogitGap, ΔLME, NameFrac@10
  (n=500 common-correct)        Layer-wise CoG & Budget Sweep    Early-layer (0–4) Neurons
```

## Stage 1: Equal-Budget EAP-IG Discovery (`mechanism_shift/circuits/`)

- **ARMs (`ar_eapig.py`)**: Uses `HookedTransformer` with split Q/K/V inputs, `use_attn_result=True`, `use_hook_mlp_in=True`, and ungrouped GQA. Multi-token targets average edge attribution matrices across token positions.
- **MDMs (`diffusion_eapig.py`)**: Evaluates EAP-IG over aligned clean/corrupted denoising trajectories (`history` for Dream, `trajectory_tokens` for DiffuLLaMA) and averages edge scores across diffusion steps bounded by target length.
- **Numerical precision note**: When running EAP-IG on 7B models in `fp16`, edge score accumulators inside `eap.attribute.get_scores_eap_ig` should use `torch.float32` to prevent gradient underflow.

## Stage 2: Attribution-Guided Comparison (`mechanism_shift/circuits/metrics.py`)

- **Edge Jaccard**: $J(\mathcal{E}^{\text{top}}_{\text{ARM}}, \mathcal{E}^{\text{top}}_{\text{MDM}})$ over matched cardinality $|\mathcal{E}^{\text{top}}| = n$ (default $n = 1{,}000$).
- **Component Importance**: $s(v) = \sum_{(u,v)\in \mathcal{E}^{\text{top}}} |a_{u\to v}| + \sum_{(v,u)\in \mathcal{E}^{\text{top}}} |a_{v\to u}|$, selecting the Top-$K$ ($K=100$) components.
- **Center of Gravity (CoG)**: $\mathrm{CoG} = \frac{\sum_l l A_l}{\sum_l A_l}$, measuring depth-wise localization across transformer layers.
- **Equal-Budget Sensitivity (Appendix C.1)**: Recomputes overlap and CoG across $n \in \{50, 100, 200, 300, 500, 700, 1000\}$ to verify stability of depth-level conclusions.

## Stage 3: Mechanism Interpretation (`mechanism_shift/probes/`)

- **Component-wise Logit Lens (`probes/logit_lens/`, `probes/logit_lens_metrics.py`)**: Projects intermediate attention-head and MLP outputs through each model's native final norm and unembedding matrix $W_U$ to compute `Hit@10`, `NameFrac@10`, `Top1Gap`, `Entropy@10`, `ΔLME`, and NER category distributions.
- **Early-Layer Neuron Analysis (`probes/neurons/`)**: Extracts residual-stream activations in layers `0–4` for components appearing in Top-$K$ circuits, converts them into OpenAI `NeuronRecord` files, and generates aggregate-level automated explanations.
