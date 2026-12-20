from __future__ import annotations

"""Task-agnostic Diffusion EAP-IG subgraph extraction from trajectory JSON files (§3.3.1)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset

from mechanism_shift.data.contract import (
    SUPPORTED_TASKS,
    get_label_token_ids,
    normalize_task_name,
)
from mechanism_shift.models.loaders import load_hooked_transformer_for_eap


class DiffusionStepDataset(Dataset):
    def __init__(self, examples: List[Tuple[str, str, List[int]]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[str, str, List[int]]:
        return self.examples[idx]


def collate_step(
    batch: Sequence[Tuple[str, str, List[int]]]
) -> Tuple[List[str], List[str], List[List[int]]]:
    clean, corrupted, labels = zip(*batch)
    return list(clean), list(corrupted), list(labels)


def metric_logprob_sequence(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    input_lengths: torch.Tensor,
    target_token_ids: List[List[int]],
    mean: bool = True,
    loss: bool = False,
) -> torch.Tensor:
    del clean_logits
    log_probs = torch.log_softmax(logits, dim=-1)
    per_ex: List[torch.Tensor] = []
    for b in range(logits.shape[0]):
        labels = target_token_ids[b]
        if not labels:
            continue
        start = max(int(input_lengths[b].item()) - 1, 0)
        end = min(start + len(labels), logits.shape[1])
        used = end - start
        if used <= 0:
            continue
        ids = torch.tensor(labels[:used], device=logits.device, dtype=torch.long)
        lp = log_probs[b, start:end].gather(dim=-1, index=ids.unsqueeze(-1)).squeeze(-1)
        per_ex.append(lp.sum())
    if not per_ex:
        return (logits * 0).sum()
    scores = torch.stack(per_ex, dim=0)
    if loss:
        scores = -scores
    if mean:
        scores = scores.mean()
    return scores


def _extract_step_tokens(history: Any, step_idx: int) -> List[int]:
    if not isinstance(history, list) or step_idx >= len(history):
        return []
    step = history[step_idx]
    if isinstance(step, list) and step and isinstance(step[0], list):
        step = step[0]
    if isinstance(step, list):
        return [int(x) for x in step]
    return []


def _read_traj_files(traj_dir: Path, max_examples: int) -> List[Path]:
    files = sorted(traj_dir.glob("*.json"))
    if max_examples > 0:
        files = files[:max_examples]
    return files


def _trajectory_num_steps(path: Path, history_key: str) -> int:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    clean_obj = obj.get("clean", {})
    hist = clean_obj.get(history_key, [])
    return len(hist) if isinstance(hist, list) else 0


def _edge_rows(graph: Any, scores: torch.Tensor) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    scores_cpu = scores.to("cpu")
    for edge in graph.edges.values():
        fi, bi = edge.matrix_index
        fi_i = int(fi)
        bi_i = int(bi)
        if bi_i < 0:
            bi_i = scores_cpu.shape[1] + bi_i
        rows.append({"name": edge.name, "score": float(scores_cpu[fi_i, bi_i].item())})
    rows.sort(key=lambda x: abs(x["score"]), reverse=True)
    return rows


def _load_step_examples(
    files: List[Path],
    step_idx: int,
    history_key: str,
    ds_split: Any,
    model: Any,
    tokenizer: Any,
) -> List[Tuple[str, str, List[int]]]:
    from eap.utils import tokenize_plus

    examples: List[Tuple[str, str, List[int]]] = []
    for fallback_idx, fp in enumerate(files):
        with fp.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        clean_obj = obj.get("clean", {})
        corr_obj = obj.get("corr", {}) or obj.get("corrupt", {}) or obj.get("corrupted", {})
        clean_tokens = _extract_step_tokens(clean_obj.get(history_key, []), step_idx)
        corr_tokens = _extract_step_tokens(corr_obj.get(history_key, []), step_idx)
        if not clean_tokens or not corr_tokens:
            continue

        min_len = min(len(clean_tokens), len(corr_tokens))
        clean_tokens = clean_tokens[:min_len]
        corr_tokens = corr_tokens[:min_len]
        if not clean_tokens:
            continue

        clean_text = tokenizer.decode(clean_tokens, skip_special_tokens=False)
        corr_text = tokenizer.decode(corr_tokens, skip_special_tokens=False)

        clean_check, _, _, n_clean = tokenize_plus(model, [clean_text])
        corr_check, _, _, n_corr = tokenize_plus(model, [corr_text])
        if n_clean != n_corr:
            min_check = min(n_clean, n_corr)
            clean_text = tokenizer.decode(clean_check[0, :min_check].tolist(), skip_special_tokens=False)
            corr_text = tokenizer.decode(corr_check[0, :min_check].tolist(), skip_special_tokens=False)

        row_idx = int(obj.get("csv_row_index", fallback_idx))
        if not (0 <= row_idx < len(ds_split)):
            continue
        row = ds_split[row_idx]
        label_ids = get_label_token_ids(row, tokenizer)
        if not label_ids:
            continue
        examples.append((clean_text, corr_text, [int(t) for t in label_ids]))
    return examples


def run_diffusion_eapig(
    *,
    task: str,
    dataset_path: str | Path,
    trajectories_dir: str | Path,
    hooked_model: str,
    output_dir: str | Path,
    dataset_split: str = "test",
    history_key: str = "history",
    max_examples: int = 500,
    batch_size: int = 2,
    ig_steps: int = 16,
    step: Optional[int] = None,
    all_steps: bool = False,
    steps_from_longest_label: bool = True,
    top_n_edges: int = 1000,
    device: Optional[str] = None,
    dtype: str = "fp16",
) -> Path:
    """Extract step-wise and step-averaged EAP-IG attribution subgraphs for Dream / DiffuLLaMA."""
    from eap.attribute import get_scores_eap_ig
    from eap.graph import Graph

    norm_task = normalize_task_name(task)
    if norm_task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task: {task!r}")

    model = load_hooked_transformer_for_eap(hooked_model, device=device, precision=dtype)
    tokenizer = model.tokenizer

    ds_all = load_from_disk(str(dataset_path))
    if dataset_split not in ds_all:
        raise KeyError(f"Split '{dataset_split}' not found in dataset {dataset_path}.")
    ds_split = ds_all[dataset_split]

    files = _read_traj_files(Path(trajectories_dir), int(max_examples))
    if not files:
        raise RuntimeError(f"No trajectory JSON files found in {trajectories_dir}.")

    if all_steps or step is None:
        n_steps = _trajectory_num_steps(files[0], history_key)
        if n_steps <= 0:
            raise RuntimeError("Could not infer diffusion step count from trajectory files.")
        steps = list(range(n_steps))
    else:
        steps = [int(step)]

    if steps_from_longest_label:
        longest = 0
        for i in range(len(ds_split)):
            longest = max(longest, len(get_label_token_ids(ds_split[i], tokenizer)))
        if longest > 0:
            steps = [s for s in steps if s < longest]
    if not steps:
        raise RuntimeError("No diffusion steps selected after filtering.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    accumulated_scores = None
    steps_used = 0
    for step_idx in steps:
        examples = _load_step_examples(
            files=files,
            step_idx=step_idx,
            history_key=history_key,
            ds_split=ds_split,
            model=model,
            tokenizer=tokenizer,
        )
        if not examples:
            continue
        dataset = DiffusionStepDataset(examples)
        dataloader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, collate_fn=collate_step)
        g = Graph.from_model(model)
        scores = get_scores_eap_ig(
            model=model,
            graph=g,
            dataloader=dataloader,
            metric=metric_logprob_sequence,
            steps=int(ig_steps),
            quiet=False,
        ).to(torch.float32)

        if accumulated_scores is None:
            accumulated_scores = scores.clone()
        else:
            accumulated_scores += scores
        steps_used += 1

        step_rows = _edge_rows(g, scores)[: int(top_n_edges)]
        step_path = out_dir / f"{norm_task}_step_{step_idx:03d}_edges.json"
        with step_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "task": norm_task,
                    "step": step_idx,
                    "hooked_model": hooked_model,
                    "top_n_edges": int(top_n_edges),
                    "num_examples": len(dataset),
                    "edges": step_rows,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    if accumulated_scores is None or steps_used == 0:
        raise RuntimeError("No usable steps produced EAP-IG scores.")

    accumulated_scores /= float(steps_used)
    g_avg = Graph.from_model(model)
    g_avg.scores = accumulated_scores
    avg_rows = _edge_rows(g_avg, accumulated_scores)[: int(top_n_edges)]
    avg_path = out_dir / f"{norm_task}_avg_edges.json"
    with avg_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "task": norm_task,
                "hooked_model": hooked_model,
                "steps_averaged": steps_used,
                "top_n_edges": int(top_n_edges),
                "edges": avg_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return avg_path
