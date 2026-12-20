import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformer_lens import HookedTransformer

from eap.graph import Graph
from eap.attribute import get_scores_eap_ig
from eap.utils import tokenize_plus


def _resolve_repo_root() -> Path:
    """
    Resolve repository root from this file's location.

    This file lives at:
        <repo_root>/analysis/circuit-analysis/diffullama_ioi_eap.py
    so we go three levels up.
    """
    return Path(__file__).resolve().parents[3]


class StepDataset(Dataset):
    """
    Dataset over (clean_text, corrupted_text, positions) for a fixed diffusion step.

    - clean_text / corrupted_text: strings at that diffusion step.
    - positions: list[int] of token positions that became "fixed" at this step
      (we will compute the metric only on these positions).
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


def _collate_step_batch(
    batch: List[Tuple[str, str, List[int], int, int]]
) -> Tuple[List[str], List[str], Dict[str, torch.Tensor]]:
    """
    Collate function for StepDataset.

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
                pad = torch.full((max_len - p.numel(),), -1, dtype=torch.long)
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

    - logits / clean_logits: [batch, seq, vocab]  (clean_logits는 사용하지 않음)
    - input_lengths: [batch]
    - label:
        {
          "positions": LongTensor [batch, P] (padded with -1),
          "correct_ids": LongTensor [batch],
          "incorrect_ids": LongTensor [batch],
        }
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
            lp = log_probs[b, pos_i]  # [vocab]
            margin = lp[corr_id] - lp[inc_id]
            margins.append(margin)

    if not margins:
        # 유효한 위치가 없으면 gradient가 끊기지 않도록 0 반환
        return (logits * 0).sum()
    
    return torch.stack(margins).mean()


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run EAP-IG on diffullama+IOI diffusion trajectories to obtain step-wise edge circuits.\n"
            "For a given diffusion step index, we build an EAP-IG dataset where the clean/corrupted "
            "inputs are the sequences at that step, and the metric focuses only on the positions that "
            "became fixed at that step."
        )
    )

    parser.add_argument(
        "--trajectories_dir",
        type=str,
        default=str(
            repo_root
            / "analysis"
            / "outputs"
            / "diffullama_ioi_trajectories"
        ),
        help="Directory containing ioi_diffullama_example_*.json files.",
    )
    parser.add_argument(
        "--hooked_model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help=(
            "Model name or path to load via HookedTransformer.from_pretrained. "
            "Should be architecture-compatible with diffullama. "
            "Default: meta-llama/Llama-2-7b-hf (diffullama's base architecture)."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for the HookedTransformer, e.g. 'cuda' or 'cpu' (auto if not set).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Diffusion step index to analyze (0-based). If not specified, processes all steps.",
    )
    parser.add_argument(
        "--all_steps",
        action="store_true",
        help="Process all diffusion steps. Overrides --step if specified.",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=100,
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
        default=str(repo_root / "analysis" / "outputs" / "diffullama_ioi_eap"),
        help="Where to save the step-wise edge circuits.",
    )
    parser.add_argument(
        "--top_n_edges",
        type=int,
        default=500,
        help="How many top-scoring edges to keep in the output circuit JSON.",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=str(
            repo_root
            / "eap-ig-ar"
            / "eap-ig"
            / "ioi_llama_l2_hf.csv"
        ),
        help="Path to IOI CSV (used to fetch correct/incorrect token ids).",
    )

    return parser.parse_args()


def _select_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_available_steps(trajectories_dir: Path, max_examples: int) -> List[int]:
    """
    Get all available diffusion step indices from trajectory files.
    """
    files = sorted(trajectories_dir.glob("ioi_diffullama_example_*.json"))
    if max_examples is not None and max_examples < len(files):
        files = files[:max_examples]
    
    if not files:
        return []
    
    # Check first file to get step range
    with files[0].open("r", encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)
        clean = data.get("clean", {})
        traj_clean: List[List[int]] = clean.get("trajectory_tokens", [])
        return list(range(len(traj_clean)))


def load_step_examples(
    trajectories_dir: Path,
    model: HookedTransformer,
    step_idx: int,
    max_examples: int,
    ioi_rows: List[Tuple[int, int]],
) -> List[Tuple[str, str, List[int], int, int]]:
    """
    Build (clean_text, corr_text, positions, correct_id, incorrect_id) examples
    for a fixed diffusion step.

    correct/incorrect ids are taken from the original IOI CSV using csv_row_index.
    """
    files = sorted(trajectories_dir.glob("ioi_diffullama_example_*.json"))
    if max_examples is not None and max_examples < len(files):
        files = files[:max_examples]

    examples: List[Tuple[str, str, List[int], int, int]] = []

    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            data: Dict[str, Any] = json.load(fh)

        clean = data.get("clean", {})
        corr = data.get("corr", {})

        traj_clean: List[List[int]] = clean.get("trajectory_tokens", [])
        traj_corr: List[List[int]] = corr.get("trajectory_tokens", [])
        acts_clean: List[Dict[str, Any]] = clean.get("activations", [])

        if step_idx >= len(traj_clean) or step_idx >= len(traj_corr):
            continue

        tokens_clean = traj_clean[step_idx]
        tokens_corr = traj_corr[step_idx]

        # Ensure clean and corrupted have the same length by truncating to the shorter one
        min_len = min(len(tokens_clean), len(tokens_corr))
        if min_len == 0:
            continue
        tokens_clean = tokens_clean[:min_len]
        tokens_corr = tokens_corr[:min_len]

        # Find the activations entry for this step (if any), to get newly fixed positions.
        positions: List[int] = []
        for entry in acts_clean:
            if int(entry.get("step", -1)) == step_idx:
                positions = [int(p) for p in entry.get("positions", [])]
                break

        # Filter positions to only include valid indices (within min_len)
        positions = [p for p in positions if 0 <= p < min_len]

        # Decode using the HookedTransformer tokenizer; this assumes it is compatible
        clean_text = model.tokenizer.decode(tokens_clean, skip_special_tokens=False)
        corr_text = model.tokenizer.decode(tokens_corr, skip_special_tokens=False)
        
        # Re-tokenize to ensure they have the same length after tokenization
        clean_tokens_check = model.to_tokens(clean_text, prepend_bos=True)
        corr_tokens_check = model.to_tokens(corr_text, prepend_bos=True)
        
        clean_len_check = clean_tokens_check.shape[1]
        corr_len_check = corr_tokens_check.shape[1]
        
        # If tokenized lengths still differ, truncate the longer one
        if clean_len_check != corr_len_check:
            min_check_len = min(clean_len_check, corr_tokens_check.shape[1])
            # Truncate by re-decoding the truncated tokens
            clean_text = model.tokenizer.decode(
                clean_tokens_check[0, :min_check_len],
                skip_special_tokens=False,
            )
            corr_text = model.tokenizer.decode(
                corr_tokens_check[0, :min_check_len],
                skip_special_tokens=False,
            )
            # Update positions (subtract 1 for BOS token)
            positions = [p for p in positions if p < min_check_len - 1]

        csv_row_index = int(data.get("csv_row_index", -1))
        if csv_row_index < 0 or csv_row_index >= len(ioi_rows):
            continue
        correct_id, incorrect_id = ioi_rows[csv_row_index]

        examples.append((clean_text, corr_text, positions, correct_id, incorrect_id))

    return examples


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    device = _select_device(args.device)
    print(f"[diffullama-ioi-eap] Using device: {device}")

    trajectories_dir = Path(args.trajectories_dir)
    if not trajectories_dir.exists():
        raise FileNotFoundError(f"Trajectories directory not found: {trajectories_dir}")

    # 0) Load IOI CSV to get (correct_idx, incorrect_idx) per row
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"IOI CSV not found: {csv_path}")
    ioi_rows: List[Tuple[int, int]] = []
    with csv_path.open("r", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        for row in reader:
            ioi_rows.append(
                (int(row["correct_idx"]), int(row["incorrect_idx"]))
            )

    # 1) Load HookedTransformer model and construct EAP-IG graph.
    print(f"[diffullama-ioi-eap] Loading HookedTransformer from: {args.hooked_model}")
    model = HookedTransformer.from_pretrained(
        args.hooked_model,
        device=str(device),
        dtype=torch.float16,  # Use float16 to reduce memory usage
    )
    # EAP/EAP-IG가 attention head 및 MLP edge를 제대로 잡으려면 TL config 플래그를 켜줘야 합니다.
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    if model.cfg.n_key_value_heads is not None:
        model.cfg.ungroup_grouped_query_attention = True
    model.eval()

    print("[diffullama-ioi-eap] Building Graph from model config...")
    graph = Graph.from_model(model)

    # Determine which steps to process
    if args.all_steps or args.step is None:
        available_steps = get_available_steps(trajectories_dir, args.max_examples)
        if not available_steps:
            raise RuntimeError(f"No trajectory files found in {trajectories_dir}")
        steps_to_process = available_steps
        print(f"[diffullama-ioi-eap] Processing all {len(steps_to_process)} steps: {steps_to_process}")
    else:
        steps_to_process = [int(args.step)]
        print(f"[diffullama-ioi-eap] Processing step {args.step}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each step
    for step_idx in steps_to_process:
        print(f"\n[diffullama-ioi-eap] {'='*60}")
        print(f"[diffullama-ioi-eap] Processing step {step_idx}/{len(steps_to_process)-1}")
        print(f"[diffullama-ioi-eap] {'='*60}")

        # 2) Build dataset for this diffusion step
        examples = load_step_examples(
            trajectories_dir=trajectories_dir,
            model=model,
            step_idx=step_idx,
            max_examples=args.max_examples,
            ioi_rows=ioi_rows,
        )
        if not examples:
            print(f"[diffullama-ioi-eap] Warning: No examples found for step={step_idx}, skipping...")
            continue

        dataset = StepDataset(examples)
        dataloader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=False,
            collate_fn=_collate_step_batch,
        )

        # 3) Run EAP-IG (logit margin metric) to get edge scores for this step
        # Create a wrapper dataloader that ensures clean and corrupted have the same tokenized length
        def align_length_dataloader(original_dataloader):
            """Wrapper that ensures clean and corrupted texts tokenize to the same length."""
            for clean, corrupted, label in original_dataloader:
                aligned_clean: List[str] = []
                aligned_corrupted: List[str] = []
                aligned_positions: List[torch.Tensor] = []
                aligned_correct_ids: List[torch.Tensor] = []
                aligned_incorrect_ids: List[torch.Tensor] = []
                
                positions = label["positions"]
                correct_ids = label["correct_ids"]
                incorrect_ids = label["incorrect_ids"]
                
                for c, cor, pos_vec, corr_id, inc_id in zip(
                    clean, corrupted, positions, correct_ids, incorrect_ids
                ):
                    # Tokenize both to check lengths
                    c_tokens, _, _, c_len = tokenize_plus(model, [c])
                    cor_tokens, _, _, cor_len = tokenize_plus(model, [cor])
                    
                    if c_len != cor_len:
                        # Truncate to shorter length
                        min_len = min(c_len, cor_len)
                        # Decode truncated tokens
                        c_aligned = model.tokenizer.decode(
                            c_tokens[0, :min_len],
                            skip_special_tokens=False,
                        )
                        cor_aligned = model.tokenizer.decode(
                            cor_tokens[0, :min_len],
                            skip_special_tokens=False,
                        )
                        
                        # Update label positions (subtract 1 for BOS token)
                        if pos_vec.numel() > 0:
                            pos_aligned = pos_vec[pos_vec < min_len - 1]
                        else:
                            pos_aligned = pos_vec
                        
                        aligned_clean.append(c_aligned)
                        aligned_corrupted.append(cor_aligned)
                        aligned_positions.append(pos_aligned)
                        aligned_correct_ids.append(corr_id)
                        aligned_incorrect_ids.append(inc_id)
                    else:
                        aligned_clean.append(c)
                        aligned_corrupted.append(cor)
                        aligned_positions.append(pos_vec)
                        aligned_correct_ids.append(corr_id)
                        aligned_incorrect_ids.append(inc_id)
                
                # Pad positions to same length
                max_label_len = max((l.numel() for l in aligned_positions), default=0)
                if max_label_len == 0:
                    aligned_pos_tensor = torch.empty(
                        len(aligned_positions), 0, dtype=torch.long
                    )
                else:
                    padded_labels = []
                    for l in aligned_positions:
                        if l.numel() < max_label_len:
                            pad = torch.full((max_label_len - l.numel(),), -1, dtype=torch.long)
                            l = torch.cat([l, pad], dim=0)
                        padded_labels.append(l)
                    aligned_pos_tensor = torch.stack(padded_labels, dim=0)
                
                out_label: Dict[str, torch.Tensor] = {
                    "positions": aligned_pos_tensor,
                    "correct_ids": torch.stack(aligned_correct_ids),
                    "incorrect_ids": torch.stack(aligned_incorrect_ids),
                }
                
                yield aligned_clean, aligned_corrupted, out_label
        
        print(
            f"[diffullama-ioi-eap] Running EAP-IG on {len(dataset)} examples "
            f"(batch_size={args.batch_size}, ig_steps={args.ig_steps})..."
        )
        
        # Create a new graph for each step to reset scores
        step_graph = Graph.from_model(model)
        
        scores = get_scores_eap_ig(
            model=model,
            graph=step_graph,
            dataloader=align_length_dataloader(dataloader),
            metric=metric_logit_margin_on_positions,
            steps=int(args.ig_steps),
            quiet=False,
        )
        # scores is a [n_forward, n_backward] tensor; step_graph.scores is also updated.

        # === 디버그 1: scores 텐서와 step_graph.scores가 정말 같은 객체인지 확인 ===
        same_tensor = scores.data_ptr() == step_graph.scores.data_ptr()
        print(f"[diffullama-ioi-eap] scores and step_graph.scores share storage: {same_tensor}")

        # === 디버그 2: raw score / real_edge_mask 통계 출력 ===
        with torch.no_grad():
            max_abs_score = float(scores.abs().max().item())
            nz_mask = scores != 0
            nonzero_scores = int(nz_mask.sum().item())
            total_scores = int(scores.numel())

            # real_edge_mask와의 교집합 크기 확인
            real_edge_mask = step_graph.real_edge_mask.to(scores.device)
            nonzero_and_real = int((nz_mask & real_edge_mask).sum().item())

        print(
            f"[diffullama-ioi-eap] Raw scores stats: "
            f"max_abs={max_abs_score:.6e}, nonzero={nonzero_scores}/{total_scores}, "
            f"nonzero_on_real_edges={nonzero_and_real}"
        )

        # === 디버그 3: scores가 non-zero인 좌표 몇 개를 뽑아서, 해당 좌표에 edge가 매핑되는지 및 값 비교 ===
        with torch.no_grad():
            nz_indices = nz_mask.nonzero(as_tuple=False)
            sample_nz = nz_indices[:10]

            # (fi, bi) -> edge 매핑
            index_to_edge: Dict[Tuple[int, int], Any] = {}
            for edge in step_graph.edges.values():
                fi, bi = edge.matrix_index
                index_to_edge[(int(fi), int(bi))] = edge

            debug_coord_lines: List[str] = []
            for idx in range(sample_nz.shape[0]):
                fi, bi = sample_nz[idx]
                fi_i = int(fi.item())
                bi_i = int(bi.item())
                is_real = bool(real_edge_mask[fi_i, bi_i].item())

                score_val = float(scores[fi_i, bi_i].item())
                graph_score_val = float(step_graph.scores[fi_i, bi_i].item())

                edge = index_to_edge.get((fi_i, bi_i), None)
                if edge is None:
                    edge_name = ""
                    edge_score = None
                else:
                    edge_name = edge.name
                    edge_score = float(edge.score)

                debug_coord_lines.append(
                    f"  (fi={fi_i}, bi={bi_i}) "
                    f"is_real={is_real} "
                    f"scores={score_val:.6e} "
                    f"step_graph.scores={graph_score_val:.6e} "
                    f"edge_name='{edge_name}' "
                    f"edge.score={edge_score}"
                )

        print("[diffullama-ioi-eap] Sample non-zero coords & edge mapping:")
        for line in debug_coord_lines:
            print(line)

        # === 디버그 4: edge 객체들 중 non-zero score를 가진 것 몇 개 출력 (scores 행렬 기준) ===
        debug_edges: List[Tuple[str, float]] = []
        for edge in step_graph.edges.values():
            fi, bi = edge.matrix_index
            # logits 쪽은 bi == -1 이므로, 실제 인덱스로 변환
            bi_int = int(bi)
            if bi_int < 0:
                bi_int = scores.shape[1] + bi_int
            s_val = float(scores[int(fi), bi_int].item())
            if s_val != 0.0:
                debug_edges.append((edge.name, s_val))
            if len(debug_edges) >= 10:
                break
        print("[diffullama-ioi-eap] Sample non-zero edge scores (via scores matrix):", debug_edges)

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

        circuit: Dict[str, Any] = {
            "hooked_model": args.hooked_model,
            "step": step_idx,
            "top_n_edges": int(args.top_n_edges),
            "edges": [
                {"name": name, "score": score}
                for name, score in top_k
            ],
        }

        out_path = output_dir / f"diffullama_ioi_step_{step_idx:03d}_circuit.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(circuit, f, ensure_ascii=False, indent=2)

        print(f"[diffullama-ioi-eap] Saved step-{step_idx} circuit to {out_path}")

    print(f"\n[diffullama-ioi-eap] Completed processing {len(steps_to_process)} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


