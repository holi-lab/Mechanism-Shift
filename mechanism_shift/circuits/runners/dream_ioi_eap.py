import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformer_lens import HookedTransformer

from eap.graph import Graph
from eap.attribute import get_scores_eap_ig, get_scores_clean_corrupted
from eap.utils import tokenize_plus


def _resolve_repo_root() -> Path:
    """
    Resolve repository root from this file's location.

    This file lives at:
        <repo_root>/analysis/circuit-analysis/dream_ioi_eap.py
    so we go three levels up.
    """
    return Path(__file__).resolve().parents[3]


class IoiDataset(Dataset):
    """
    Dataset over (clean_text, corrupted_text, positions) for Dream IOI single-step trajectories.

    - clean_text / corrupted_text: decoded sequences (prompt + generated) from Dream.
    - positions: list[int] of token positions (in HookedTransformer token space, incl. BOS)
      where clean vs corrupted first diverge (IOI answer slot).
    """

    def __init__(
        self,
        examples: List[Tuple[str, str, List[int], int, int]],
    ) -> None:
        self._examples = examples

    def __len__(self) -> int:  # noqa: D401
        return len(self._examples)

    def __getitem__(self, idx: int) -> Tuple[str, str, List[int], int, int]:
        return self._examples[idx]


def _collate_ioi_batch(
    batch: List[Tuple[str, str, List[int], int, int]]
) -> Tuple[List[str], List[str], Dict[str, torch.Tensor]]:
    """
    Collate function for IoiDataset.

    Returns:
        clean_texts: List[str]
        corrupted_texts: List[str]
        positions: LongTensor [batch, max_pos] padded with -1
    """
    clean_texts: List[str] = []
    corrupted_texts: List[str] = []
    pos_tensors: List[torch.Tensor] = []
    correct_ids: List[int] = []
    incorrect_ids: List[int] = []

    for clean, corr, positions, correct_id, incorrect_id in batch:
        clean_texts.append(clean)
        corrupted_texts.append(corr)
        if positions:
            pos_tensors.append(torch.tensor(positions, dtype=torch.long))
        else:
            pos_tensors.append(torch.empty(0, dtype=torch.long))
        correct_ids.append(int(correct_id))
        incorrect_ids.append(int(incorrect_id))

    max_len = max((p.numel() for p in pos_tensors), default=0)
    if max_len == 0:
        # No positions in this batch; create a [batch, 0] tensor.
        pos_label = torch.empty(len(batch), 0, dtype=torch.long)
    else:
        padded: List[torch.Tensor] = []
        for p in pos_tensors:
            if p.numel() < max_len:
                pad = torch.full((max_len - p.numel()), -1, dtype=torch.long)
                p = torch.cat([p, pad], dim=0)
            padded.append(p)
        pos_label = torch.stack(padded, dim=0)

    label: Dict[str, torch.Tensor] = {
        "positions": pos_label,
        "correct_ids": torch.tensor(correct_ids, dtype=torch.long),
        "incorrect_ids": torch.tensor(incorrect_ids, dtype=torch.long),
    }

    return clean_texts, corrupted_texts, label


def metric_logit_margin_on_positions(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    input_lengths: torch.Tensor,
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    IOI DDM용 metric: 지정된 위치에서 logit(correct) - logit(incorrect)의 평균.
    """
    positions = label["positions"]
    correct_ids = label["correct_ids"]
    incorrect_ids = label["incorrect_ids"]

    batch_size, seq_len, _ = logits.shape

    log_probs = torch.log_softmax(logits, dim=-1)
    margins: List[torch.Tensor] = []

    for b in range(batch_size):
        length_b = int(input_lengths[b].item())
        corr_id = int(correct_ids[b].item())
        inc_id = int(incorrect_ids[b].item())

        for pos in positions[b]:
            pos_i = int(pos.item())
            if pos_i < 0 or pos_i >= length_b:
                continue
            lp = log_probs[b, pos_i]
            margin = lp[corr_id] - lp[inc_id]
            margins.append(margin)

    if not margins:
        return (logits * 0).sum()

    return torch.stack(margins).mean()


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run EAP-IG on Dream+IOI single-step diffusion trajectories to obtain an edge circuit.\n"
            "We use the Dream-generated full sequences (prompt + one answer token) as inputs, and\n"
            "define the IOI answer position as the first token where clean vs corrupt sequences diverge\n"
            "under the HookedTransformer Qwen tokenizer."
        )
    )

    parser.add_argument(
        "--trajectories_dir",
        type=str,
        default=str(
            repo_root
            / "analysis"
            / "outputs"
            / "dream_ioi_single_step_csv"
        ),
        help="Directory containing ioi_dream_example_*.json files.",
    )
    parser.add_argument(
        "--hooked_model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help=(
            "Model name or path to load via HookedTransformer.from_pretrained. "
            "Should be tokenizer/vocab-compatible with Dream (Qwen-based). "
            "Default: Qwen/Qwen2.5-7B."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for the HookedTransformer, e.g. 'cuda' or 'cpu' (auto if not set).",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=500,
        help="Maximum number of trajectory JSONs to use.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for EAP-IG dataloader. Reduce if OOM occurs.",
    )
    parser.add_argument(
        "--ig_steps",
        type=int,
        default=16,
        help="Number of integrated-gradient steps for EAP-IG.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(repo_root / "analysis" / "outputs" / "dream_ioi_eap"),
        help="Where to save the edge circuit.",
    )
    parser.add_argument(
        "--top_n_edges",
        type=int,
        default=500,
        help="How many top-scoring edges to keep in the output circuit JSON.",
    )

    return parser.parse_args()


def _select_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_dream_examples(
    trajectories_dir: Path,
    model: HookedTransformer,
    max_examples: int,
) -> List[Tuple[str, str, List[int], int, int]]:
    """
    Build (clean_text, corr_text, positions) examples for Dream IOI single-step trajectories.

    Strategy:
    - For each trajectory JSON:
        * Decode Dream 'final_tokens' for clean & corrupt using the HookedTransformer tokenizer
          (they should share Qwen vocab / tokenization).
        * Re-tokenize with HookedTransformer (with BOS) and truncate to the shorter length.
        * Define the IOI label position as the first index where clean vs corrupt tokens diverge
          (earliest mismatch). This should correspond to the generated IOI name slot.
        * Decode the truncated tokens back to text; use that text as the EAP-IG input.
    """
    files = sorted(trajectories_dir.glob("ioi_dream_example_*.json"))
    if max_examples is not None and max_examples < len(files):
        files = files[:max_examples]

    examples: List[Tuple[str, str, List[int], int, int]] = []

    for idx, f in enumerate(files):
        with f.open("r", encoding="utf-8") as fh:
            data: Dict[str, Any] = json.load(fh)

        clean = data.get("clean", {})
        corr = data.get("corr", {})

        # Dream에서 저장한 최종 토큰 시퀀스 (prompt + 1 토큰)
        dream_clean_tokens: List[int] = (clean.get("final_tokens") or [[[]]])[0]
        dream_corr_tokens: List[int] = (corr.get("final_tokens") or [[[]]])[0]

        if not dream_clean_tokens or not dream_corr_tokens:
            continue

        # 1) Dream 토큰 공간에서 "최초로 다른 토큰" 위치를 찾는다.
        #    이 위치가 IOI 이름 토큰 슬롯이라고 가정한다.
        min_len_dream = min(len(dream_clean_tokens), len(dream_corr_tokens))
        label_pos_dream = -1
        for i in range(min_len_dream):
            if dream_clean_tokens[i] != dream_corr_tokens[i]:
                label_pos_dream = i
                break

        if label_pos_dream < 0:
            # 두 시퀀스가 완전히 동일하면 IOI 예제가 아님
            continue

        # 2) Dream 토큰을 Qwen 토크나이저로 디코딩해 EAP에 쓸 텍스트를 만든다.
        #    (양쪽 다 Dream 토큰 min_len 만큼만 사용해 길이를 맞춘다.)
        dream_clean_tokens_trunc = dream_clean_tokens[:min_len_dream]
        dream_corr_tokens_trunc = dream_corr_tokens[:min_len_dream]

        clean_text = model.tokenizer.decode(dream_clean_tokens_trunc, skip_special_tokens=False)
        corr_text = model.tokenizer.decode(dream_corr_tokens_trunc, skip_special_tokens=False)

        # 3) HookedTransformer는 BOS 토큰을 앞에 하나 붙이므로,
        #    label position은 Dream index + 1 로 맞춰준다.
        label_pos = label_pos_dream + 1

        correct_id = int(data.get("correct_idx", -1))
        incorrect_id = int(data.get("incorrect_idx", -1))
        if correct_id < 0 or incorrect_id < 0:
            continue

        examples.append((clean_text, corr_text, [label_pos], correct_id, incorrect_id))

    return examples


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    device = _select_device(args.device)
    print(f"[dream-ioi-eap] Using device: {device}")

    trajectories_dir = Path(args.trajectories_dir)
    if not trajectories_dir.exists():
        raise FileNotFoundError(f"Trajectories directory not found: {trajectories_dir}")

    # 1) Load HookedTransformer model and construct EAP-IG graph.
    print(f"[dream-ioi-eap] Loading HookedTransformer from: {args.hooked_model}")
    model = HookedTransformer.from_pretrained(
        args.hooked_model,
        device=str(device),
        dtype=torch.float16,  # Use float16 to reduce memory usage
    )
    # EAP(EAP-IG/clean-corrupted)이 attention head / MLP edge에 올바르게 hook을 걸도록
    # TransformerLens config 플래그를 명시적으로 켜 줍니다.
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    if model.cfg.n_key_value_heads is not None:
        model.cfg.ungroup_grouped_query_attention = True
    model.eval()

    print("[dream-ioi-eap] Building Graph from model config...")
    graph = Graph.from_model(model)

    # 2) Build dataset from Dream trajectories
    examples = load_dream_examples(
        trajectories_dir=trajectories_dir,
        model=model,
        max_examples=args.max_examples,
    )
    if not examples:
        raise RuntimeError(f"No usable Dream IOI examples found in {trajectories_dir}")

    print(f"[dream-ioi-eap] Loaded {len(examples)} examples from Dream trajectories")

    dataset = IoiDataset(examples)
    dataloader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        collate_fn=_collate_ioi_batch,
    )

    # 3-a) 디버그: EAP 훅 없이, 동일 데이터셋에 대해 margin이 0이 아닌지 먼저 확인
    try:
        first_clean, first_corr, first_label = next(iter(dataloader))
        with torch.no_grad():
            clean_tokens_dbg, attn_dbg, input_lengths_dbg, _ = tokenize_plus(model, first_clean)
            corr_tokens_dbg, _, _, _ = tokenize_plus(model, first_corr)
            clean_logits_dbg = model(clean_tokens_dbg, attention_mask=attn_dbg)
            corr_logits_dbg = model(corr_tokens_dbg, attention_mask=attn_dbg)
            margin_debug = metric_logit_margin_on_positions(
                corr_logits_dbg, clean_logits_dbg, input_lengths_dbg, first_label
            )
            print(
                f"[dream-ioi-eap/debug] standalone margin(corr, clean) = {float(margin_debug.item()):.6e}"
            )
    except StopIteration:
        print("[dream-ioi-eap/debug] Empty dataloader, skipping standalone KL check")

    # 3-b) Run EAP (clean-corrupted) to get edge scores
    print(
        f"[dream-ioi-eap] Running EAP on {len(dataset)} examples "
        f"(batch_size={args.batch_size})..."
    )

    step_graph = Graph.from_model(model)

    scores = get_scores_clean_corrupted(
        model=model,
        graph=step_graph,
        dataloader=dataloader,
        metric=metric_logit_margin_on_positions,
        quiet=False,
    )

    # Basic stats
    with torch.no_grad():
        max_abs_score = float(scores.abs().max().item())
        nz_mask = scores != 0
        nonzero_scores = int(nz_mask.sum().item())
        total_scores = int(scores.numel())
        real_edge_mask = step_graph.real_edge_mask.to(scores.device)
        nonzero_and_real = int((nz_mask & real_edge_mask).sum().item())

    print(
        f"[dream-ioi-eap] Raw scores stats: "
        f"max_abs={max_abs_score:.6e}, nonzero={nonzero_scores}/{total_scores}, "
        f"nonzero_on_real_edges={nonzero_and_real}"
    )

    # 4) Extract top-N edges by absolute score (scores 행렬에서 직접 읽어서) and save as a circuit JSON
    edge_items: List[Tuple[str, float]] = []
    for edge in step_graph.edges.values():
        fi, bi = edge.matrix_index
        fi_int = int(fi)
        bi_int = int(bi)
        if bi_int < 0:
            bi_int = scores.shape[1] + bi_int
        edge_score = float(scores[fi_int, bi_int].item())
        edge_items.append((edge.name, edge_score))

    # Sort by absolute score descending
    edge_items.sort(key=lambda x: abs(x[1]), reverse=True)

    # Optional: normalize scores to [-1, 1] by max absolute value for stability/comparability
    max_abs = max((abs(s) for _, s in edge_items), default=0.0)
    if max_abs > 0.0:
        edge_items = [(name, score / max_abs) for name, score in edge_items]

    top_k = edge_items[: int(args.top_n_edges)]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    circuit: Dict[str, Any] = {
        "hooked_model": args.hooked_model,
        "step": 0,
        "top_n_edges": int(args.top_n_edges),
        "edges": [
            {"name": name, "score": score}
            for name, score in top_k
        ],
    }

    out_path = output_dir / "dream_ioi_step_000_circuit.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(circuit, f, ensure_ascii=False, indent=2)

    print(f"[dream-ioi-eap] Saved Dream IOI circuit to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


