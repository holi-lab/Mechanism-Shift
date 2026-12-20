import argparse
import json
import sys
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
    This file lives at:
        <repo_root>/analysis/circuit-analysis/dream_countdown_eap.py
    so we go three levels up.
    """
    return Path(__file__).resolve().parents[3]


def _add_countdown_utils_to_syspath(repo_root: Path) -> None:
    countdown_dir = repo_root / "eap-ig-ar" / "eap-ig"
    if countdown_dir.exists() and str(countdown_dir) not in sys.path:
        sys.path.append(str(countdown_dir))


class CountdownStepDataset(Dataset):
    """
    Dataset over (clean_text, corrupted_text, answer_token_ids) for a fixed diffusion step.

    - clean_text / corrupted_text: strings at that diffusion step.
    - answer_token_ids: tokenized 정답 expression 시퀀스 (HookedTransformer tokenizer 기준).
    """

    def __init__(
        self,
        examples: List[Tuple[str, str, List[int]]],
    ) -> None:
        self._examples = examples

    def __len__(self) -> int:  # noqa: D401
        return len(self._examples)

    def __getitem__(self, idx: int) -> Tuple[str, str, List[int]]:
        return self._examples[idx]


def _collate_countdown_step_batch(
    batch: List[Tuple[str, str, List[int]]]
) -> Tuple[List[str], List[str], List[List[int]]]:
    """
    Collate function for CountdownStepDataset.

    Returns:
        clean_texts: List[str]
        corrupted_texts: List[str]
        answer_ids: List[List[int]]
    """
    clean_texts: List[str] = []
    corrupted_texts: List[str] = []
    answer_ids: List[List[int]] = []

    for clean, corr, ans_ids in batch:
        clean_texts.append(clean)
        corrupted_texts.append(corr)
        answer_ids.append(ans_ids)

    return clean_texts, corrupted_texts, answer_ids


def metric_logprob_sequence(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    input_lengths: torch.Tensor,
    target_token_ids: List[List[int]],
    mean: bool = True,
    loss: bool = False,
) -> torch.Tensor:
    """
    멀티 토큰 정답 expression 시퀀스에 대한 log prob 합을 metric으로 사용하는 함수.

    - logits / clean_logits: [batch, seq, vocab]  (clean_logits는 사용하지 않음)
    - input_lengths: [batch] (tokenize_plus에서 온 길이)
    - target_token_ids: List[ List[token_id] ], 길이 = batch
    """
    batch_size, seq_len, vocab_size = logits.shape
    device = logits.device

    log_probs = torch.log_softmax(logits, dim=-1)

    per_example_scores: List[torch.Tensor] = []
    for b in range(batch_size):
        seq_tokens = target_token_ids[b]
        if not seq_tokens:
            continue

        length_b = int(input_lengths[b].item())
        # 시작 위치: 마지막 입력 토큰 바로 다음
        start_pos = max(length_b - 1, 0)
        end_pos = min(start_pos + len(seq_tokens), seq_len)
        used_len = end_pos - start_pos
        if used_len <= 0:
            continue

        target_ids_tensor = torch.tensor(
            seq_tokens[:used_len], device=device, dtype=torch.long
        )

        lp_slice = log_probs[b, start_pos:end_pos]  # [used_len, vocab]
        lp_selected = lp_slice.gather(
            dim=-1, index=target_ids_tensor.unsqueeze(-1)
        ).squeeze(-1)  # [used_len]

        per_example_scores.append(lp_selected.sum())

    if not per_example_scores:
        # 유효한 예제가 없으면 gradient가 끊기지 않도록 0 반환
        return (logits * 0).sum()

    scores = torch.stack(per_example_scores, dim=0)  # [n_valid]
    if loss:
        scores = -scores
    if mean:
        scores = scores.mean()
    return scores


def _parse_nums_target_from_prompt(prompt: str) -> Tuple[List[int], int]:
    """
    countdown 프롬프트 문자열에서 nums, target을 파싱한다.

    포맷 (countdown_dataset_maker._format_countdown과 동일):
        Given N numbers, use +-*/ ...
        Input: a,b,c,d
        Output:
    여기서 마지막 숫자가 target, 앞의 숫자들이 nums.
    """
    lines = prompt.splitlines()
    input_line = ""
    for ln in lines:
        if ln.strip().startswith("Input:"):
            input_line = ln.strip()
            break
    if not input_line:
        raise ValueError(f"Could not find 'Input:' line in prompt: {prompt!r}")

    _, rhs = input_line.split("Input:", 1)
    nums_str = rhs.strip()
    parts = [p.strip() for p in nums_str.split(",") if p.strip()]
    if len(parts) < 2:
        raise ValueError(f"Expected at least 2 numbers in Input line, got: {nums_str!r}")
    ints = [int(p) for p in parts]
    nums = ints[:-1]
    target = ints[-1]
    return nums, target


def _load_answer_strs(
    tokenizer,
    clean_texts: List[str],
) -> List[List[int]]:
    """
    각 clean 프롬프트에서 nums/target을 파싱한 뒤,
    countdown_dataset_maker._calculate_correct_answer를 이용해 answer_str을 만들고
    HookedTransformer tokenizer로 토큰 ID 시퀀스로 변환한다.

    정답식을 찾지 못한 예제는 빈 리스트를 반환한다.
    """
    repo_root = _resolve_repo_root()
    _add_countdown_utils_to_syspath(repo_root)
    from countdown_dataset_maker import _calculate_correct_answer  # type: ignore[import]

    all_ids: List[List[int]] = []
    for prompt in clean_texts:
        try:
            nums, target = _parse_nums_target_from_prompt(prompt)
            ans_str = _calculate_correct_answer(nums, target)
            if not ans_str:
                all_ids.append([])
                continue
            token_ids = tokenizer(
                ans_str,
                add_special_tokens=False,
            ).input_ids
            all_ids.append([int(t) for t in token_ids])
        except Exception:
            # 파싱/계산 실패 시 빈 정답으로 처리
            all_ids.append([])
    return all_ids


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run EAP-IG on Dream+Countdown diffusion trajectories to obtain step-wise edge circuits.\n"
            "각 diffusion step별로 (clean_text, corrupt_text)를 AR Qwen에 넣고, 정답 expression "
            "log prob 합을 metric으로 하는 EAP-IG 회로를 구합니다."
        )
    )

    parser.add_argument(
        "--trajectories_dir",
        type=str,
        default=str(
            repo_root
            / "analysis"
            / "outputs"
            / "dream_step16_len8"
            / "countdown"
        ),
        help="Directory containing countdown Dream trajectory *.json files.",
    )
    parser.add_argument(
        "--hooked_model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help=(
            "Model name or path to load via HookedTransformer.from_pretrained. "
            "Should match the backbone used by Dream (Qwen2.5-7B)."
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
        default=200,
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
        default=str(_resolve_repo_root() / "analysis" / "outputs" / "dream_countdown_eap"),
        help="Where to save the step-wise and averaged edge circuits.",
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


def get_available_steps(trajectories_dir: Path, max_examples: int) -> List[int]:
    """
    Get all available diffusion step indices from Dream countdown trajectory files.
    """
    files = sorted(trajectories_dir.glob("*.json"))
    if max_examples is not None and max_examples < len(files):
        files = files[:max_examples]

    if not files:
        return []

    with files[0].open("r", encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)
        clean = data.get("clean", {})
        traj_clean: List[List[int]] = clean.get("history", [])
        return list(range(len(traj_clean)))


def load_step_examples(
    trajectories_dir: Path,
    model: HookedTransformer,
    step_idx: int,
    max_examples: int,
) -> List[Tuple[str, str, List[int]]]:
    """
    Build (clean_text, corr_text, answer_token_ids) examples for a fixed diffusion step.
    """
    files = sorted(trajectories_dir.glob("*.json"))
    if max_examples is not None and max_examples < len(files):
        files = files[:max_examples]

    # 먼저 모든 clean_text에서 answer_token_ids를 구하기 위해 clean 프롬프트를 읽어온다.
    clean_prompts: List[str] = []
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            data: Dict[str, Any] = json.load(fh)
        clean_prompts.append(str(data.get("clean_text", "")))

    answer_token_ids_all = _load_answer_strs(model.tokenizer, clean_prompts)

    examples: List[Tuple[str, str, List[int]]] = []

    for file_idx, f in enumerate(files):
        with f.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        clean = data.get("clean", {})
        corr = data.get("corrupt", {}) or data.get("corrupted", {})

        # Dream countdown은 history = [steps, batch(=1), seq] 구조
        traj_clean: List[List[List[int]]] = clean.get("history", [])
        traj_corr: List[List[List[int]]] = corr.get("history", [])

        if step_idx >= len(traj_clean) or step_idx >= len(traj_corr):
            continue

        # batch=1이므로 0번 배치만 사용해 [seq]로 평탄화
        if not traj_clean[step_idx] or not traj_corr[step_idx]:
            continue
        tokens_clean = traj_clean[step_idx][0]
        tokens_corr = traj_corr[step_idx][0]

        # 길이 맞추기 (seq 차원 기준)
        min_len = min(len(tokens_clean), len(tokens_corr))
        if min_len == 0:
            continue
        tokens_clean = tokens_clean[:min_len]
        tokens_corr = tokens_corr[:min_len]

        # Decode to text with HookedTransformer tokenizer
        clean_text = model.tokenizer.decode(tokens_clean, skip_special_tokens=False)
        corr_text = model.tokenizer.decode(tokens_corr, skip_special_tokens=False)

        # Re-tokenize and truncate to same length if needed
        clean_tokens_check, _, _, _ = tokenize_plus(model, [clean_text])
        corr_tokens_check, _, _, _ = tokenize_plus(model, [corr_text])

        clean_len_check = clean_tokens_check.shape[1]
        corr_len_check = corr_tokens_check.shape[1]

        if clean_len_check != corr_len_check:
            min_check_len = min(clean_len_check, corr_len_check)
            clean_text = model.tokenizer.decode(
                clean_tokens_check[0, :min_check_len],
                skip_special_tokens=False,
            )
            corr_text = model.tokenizer.decode(
                corr_tokens_check[0, :min_check_len],
                skip_special_tokens=False,
            )

        ans_ids = answer_token_ids_all[file_idx]
        examples.append((clean_text, corr_text, ans_ids))

    return examples


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    device = _select_device(args.device)
    print(f"[dream-countdown-eap] Using device: {device}")

    trajectories_dir = Path(args.trajectories_dir)
    if not trajectories_dir.exists():
        raise FileNotFoundError(f"Trajectories directory not found: {trajectories_dir}")

    # 1) Load HookedTransformer model.
    print(f"[dream-countdown-eap] Loading HookedTransformer from: {args.hooked_model}")
    model = HookedTransformer.from_pretrained(
        args.hooked_model,
        device=str(device),
        dtype=torch.float16,
    )
    # EAP-IG가 attention head / MLP edge를 제대로 잡으려면 TL config 플래그를 켜줘야 합니다.
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    if model.cfg.n_key_value_heads is not None:
        model.cfg.ungroup_grouped_query_attention = True
    model.eval()

    print("[dream-countdown-eap] Building Graph from model config...")
    graph = Graph.from_model(model)

    # Determine which steps to process
    if args.all_steps or args.step is None:
        available_steps = get_available_steps(trajectories_dir, args.max_examples)
        if not available_steps:
            raise RuntimeError(f"No trajectory files found in {trajectories_dir}")
        steps_to_process = available_steps
        print(
            f"[dream-countdown-eap] "
            f"Processing all {len(steps_to_process)} steps: {steps_to_process}"
        )
    else:
        steps_to_process = [int(args.step)]
        print(f"[dream-countdown-eap] Processing step {args.step}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    accumulated_scores: torch.Tensor | None = None
    steps_contributed = 0

    for step_idx in steps_to_process:
        print(f"\n[dream-countdown-eap] {'='*60}")
        print(
            f"[dream-countdown-eap] Processing step {step_idx}/"
            f"{len(steps_to_process) - 1}"
        )
        print(f"[dream-countdown-eap] {'='*60}")

        examples = load_step_examples(
            trajectories_dir=trajectories_dir,
            model=model,
            step_idx=step_idx,
            max_examples=args.max_examples,
        )
        if not examples:
            print(
                f"[dream-countdown-eap] Warning: No examples found for step={step_idx}, skipping..."
            )
            continue

        dataset = CountdownStepDataset(examples)
        dataloader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=False,
            collate_fn=_collate_countdown_step_batch,
        )

        # clean / corrupted가 HookedTokenizer 기준으로도 같은 길이가 되도록
        # 재토크나이즈 후 truncate 하는 래퍼를 씌운다.
        def align_length_dataloader(original_dataloader):
            """Wrapper that ensures clean and corrupted texts tokenize to the same length."""
            for clean_batch, corrupted_batch, ans_ids_batch in original_dataloader:
                aligned_clean: List[str] = []
                aligned_corrupted: List[str] = []
                aligned_ans_ids: List[List[int]] = []

                for c, cor, ans_ids in zip(
                    clean_batch, corrupted_batch, ans_ids_batch
                ):
                    c_tokens, _, _, c_len = tokenize_plus(model, [c])
                    cor_tokens, _, _, cor_len = tokenize_plus(model, [cor])

                    if c_len != cor_len:
                        min_len = min(c_len, cor_len)
                        c_aligned = model.tokenizer.decode(
                            c_tokens[0, :min_len],
                            skip_special_tokens=False,
                        )
                        cor_aligned = model.tokenizer.decode(
                            cor_tokens[0, :min_len],
                            skip_special_tokens=False,
                        )
                        aligned_clean.append(c_aligned)
                        aligned_corrupted.append(cor_aligned)
                        aligned_ans_ids.append(ans_ids)
                    else:
                        aligned_clean.append(c)
                        aligned_corrupted.append(cor)
                        aligned_ans_ids.append(ans_ids)

                yield aligned_clean, aligned_corrupted, aligned_ans_ids

        print(
            f"[dream-countdown-eap] Running EAP-IG on {len(dataset)} examples "
            f"(batch_size={args.batch_size}, ig_steps={args.ig_steps})..."
        )

        step_graph = Graph.from_model(model)

        scores = get_scores_eap_ig(
            model=model,
            graph=step_graph,
            dataloader=align_length_dataloader(dataloader),
            metric=metric_logprob_sequence,
            steps=int(args.ig_steps),
            quiet=False,
        )

        scores = scores.to(torch.float32)
        if accumulated_scores is None:
            accumulated_scores = scores.clone()
        else:
            accumulated_scores += scores
        steps_contributed += 1

        # per-step circuit JSON
        edge_items: List[Tuple[str, float]] = []
        for edge in step_graph.edges.values():
            fi, bi = edge.matrix_index
            fi_int = int(fi)
            bi_int = int(bi)
            if bi_int < 0:
                bi_int = scores.shape[1] + bi_int
            edge_score = float(scores[fi_int, bi_int].item())
            edge_items.append((edge.name, edge_score))

        edge_items.sort(key=lambda x: abs(x[1]), reverse=True)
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

        out_path = output_dir / f"dream_countdown_step_{step_idx:03d}_circuit.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(circuit, f, ensure_ascii=False, indent=2)

        print(
            f"[dream-countdown-eap] Saved step-{step_idx} circuit to {out_path}"
        )

    # 평균 circuit
    if accumulated_scores is not None and steps_contributed > 0:
        accumulated_scores /= float(steps_contributed)

        avg_graph = Graph.from_model(model)
        avg_graph.scores = accumulated_scores

        edge_items: List[Tuple[str, float]] = []
        scores_avg = accumulated_scores
        for edge in avg_graph.edges.values():
            fi, bi = edge.matrix_index
            fi_int = int(fi)
            bi_int = int(bi)
            if bi_int < 0:
                bi_int = scores_avg.shape[1] + bi_int
            edge_score = float(scores_avg[fi_int, bi_int].item())
            edge_items.append((edge.name, edge_score))

        edge_items.sort(key=lambda x: abs(x[1]), reverse=True)
        max_abs = max((abs(s) for _, s in edge_items), default=0.0)
        if max_abs > 0.0:
            edge_items = [(name, score / max_abs) for name, score in edge_items]

        top_k = edge_items[: int(args.top_n_edges)]

        avg_circuit: Dict[str, Any] = {
            "hooked_model": args.hooked_model,
            "steps_averaged": steps_contributed,
            "top_n_edges": int(args.top_n_edges),
            "edges": [
                {"name": name, "score": score}
                for name, score in top_k
            ],
        }

        avg_path = output_dir / "dream_countdown_avg_circuit.json"
        with avg_path.open("w", encoding="utf-8") as f:
            json.dump(avg_circuit, f, ensure_ascii=False, indent=2)

        print(
            f"[dream-countdown-eap] Saved averaged countdown circuit to {avg_path}"
        )

    print(
        f"\n[dream-countdown-eap] Completed processing {steps_contributed} steps"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



