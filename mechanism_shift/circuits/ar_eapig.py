from __future__ import annotations

"""Task-agnostic AR EAP-IG subgraph extraction (§3.3.1)."""

import json
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset

from mechanism_shift.data.contract import (
    SUPPORTED_TASKS,
    get_clean_corrupted_pair,
    get_label_token_ids,
    get_text,
    normalize_task_name,
)
from mechanism_shift.models.loaders import load_hooked_transformer_for_eap


class TaskPairDataset(Dataset):
    def __init__(self, examples: List[Tuple[str, str, List[int]]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[str, str, List[int]]:
        return self.examples[idx]


def collate_task(
    batch: Sequence[Tuple[str, str, List[int]]]
) -> Tuple[List[str], List[str], List[List[int]]]:
    clean, corrupted, labels = zip(*batch)
    return list(clean), list(corrupted), list(labels)


def logprob_diff_sequence(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    input_length: torch.Tensor,
    target_token_ids: List[List[int]],
    mean: bool = True,
    loss: bool = False,
) -> torch.Tensor:
    del clean_logits
    log_probs = torch.log_softmax(logits, dim=-1)
    out: List[torch.Tensor] = []
    for b in range(logits.shape[0]):
        labels = target_token_ids[b]
        if not labels:
            out.append((logits[b] * 0).sum())
            continue
        start = max(int(input_length[b].item()) - 1, 0)
        end = min(start + len(labels), logits.shape[1])
        used = end - start
        if used <= 0:
            out.append((logits[b] * 0).sum())
            continue
        ids = torch.tensor(labels[:used], device=logits.device, dtype=torch.long)
        lp = log_probs[b, start:end].gather(dim=-1, index=ids.unsqueeze(-1)).squeeze(-1)
        out.append(lp.sum())
    scores = torch.stack(out, dim=0)
    if loss:
        scores = -scores
    if mean:
        scores = scores.mean()
    return scores


def logprob_single_token_step(
    logits: torch.Tensor,
    clean_logits: torch.Tensor,
    input_length: torch.Tensor,
    target_token_ids: List[List[int]],
    *,
    token_step: int,
    mean: bool = True,
    loss: bool = False,
) -> torch.Tensor:
    del clean_logits
    log_probs = torch.log_softmax(logits, dim=-1)
    out: List[torch.Tensor] = []
    for b in range(logits.shape[0]):
        labels = target_token_ids[b]
        if token_step >= len(labels):
            continue
        pos = max(int(input_length[b].item()) - 1, 0) + token_step
        if pos < 0 or pos >= logits.shape[1]:
            continue
        tid = int(labels[token_step])
        tid_t = torch.tensor(tid, device=logits.device, dtype=torch.long)
        lp = log_probs[b, pos].gather(dim=-1, index=tid_t.view(1)).squeeze(-1)
        out.append(lp)
    if not out:
        return (logits * 0).sum()
    scores = torch.stack(out, dim=0)
    if loss:
        scores = -scores
    if mean:
        scores = scores.mean()
    return scores


def _edge_rows(graph: Any, scores: torch.Tensor) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    scores_cpu = scores.to("cpu")
    for edge in graph.edges.values():
        fi, bi = edge.matrix_index
        fi_i = int(fi)
        bi_i = int(bi)
        if bi_i < 0:
            bi_i = scores_cpu.shape[1] + bi_i
        out.append({"name": edge.name, "score": float(scores_cpu[fi_i, bi_i].item())})
    out.sort(key=lambda x: abs(x["score"]), reverse=True)
    return out


def run_ar_eapig(
    *,
    model_name: str,
    dataset_path: str | Path,
    task: str,
    output_dir: str | Path,
    split: str = "test",
    max_examples: int = 500,
    batch_size: int = 1,
    ig_steps: int = 5,
    max_token_steps: int = -1,
    top_n_edges: int = 1000,
    device: Optional[str] = None,
    dtype: str = "fp16",
) -> Path:
    """Extract matched top-n EAP-IG attribution subgraphs for an autoregressive model."""
    from eap.attribute import attribute
    from eap.evaluate import evaluate_baseline, evaluate_graph
    from eap.graph import Graph
    from eap.utils import tokenize_plus

    norm_task = normalize_task_name(task)
    if norm_task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task: {task!r}")

    model = load_hooked_transformer_for_eap(model_name, device=device, precision=dtype)

    ds_all = load_from_disk(str(dataset_path))
    if split not in ds_all:
        raise KeyError(f"Split '{split}' not found in dataset {dataset_path}.")
    ds = ds_all[split]

    examples: List[Tuple[str, str, List[int]]] = []
    longest_label = 0
    for i in range(min(int(max_examples), len(ds))):
        row = ds[i]
        clean, corrupted = get_clean_corrupted_pair(row)
        if not clean or not corrupted:
            continue
        _, _, _, n_pos_clean = tokenize_plus(model, [clean])
        _, _, _, n_pos_corr = tokenize_plus(model, [corrupted])
        if n_pos_clean != n_pos_corr:
            continue

        label_ids = get_label_token_ids(row, model.tokenizer)
        if not label_ids and "correct_idx" in row:
            try:
                label_ids = [int(row["correct_idx"])]
            except Exception:
                label_ids = []
        if not label_ids:
            text = get_text(row)
            if text:
                label_ids = get_label_token_ids({"label": text.split()[-1]}, model.tokenizer)
        if not label_ids:
            continue
        longest_label = max(longest_label, len(label_ids))
        examples.append((clean, corrupted, [int(t) for t in label_ids]))

    if not examples:
        raise RuntimeError("No usable examples found for task-agnostic AR EAP-IG.")

    dataset = TaskPairDataset(examples)
    dataloader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, collate_fn=collate_task)
    resolved_steps = longest_label if max_token_steps < 0 else int(max_token_steps)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if resolved_steps == 0:
        graph = Graph.from_model(model)
        metric_fn = partial(logprob_diff_sequence, mean=True, loss=True)
        attribute(model, graph, dataloader, metric_fn, method="EAP-IG-inputs", ig_steps=int(ig_steps))
        scores_avg = graph.scores.to(torch.float32)
        edges = _edge_rows(graph, scores_avg)[: int(top_n_edges)]
        out_path = out_dir / f"{norm_task}_ar_edges.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "task": norm_task,
                    "model_name": model_name,
                    "dataset_path": str(dataset_path),
                    "split": split,
                    "num_examples": len(dataset),
                    "top_n_edges": int(top_n_edges),
                    "edges": edges,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        return out_path

    accumulated_scores = None
    steps_used = 0
    for token_step in range(resolved_steps):
        g_step = Graph.from_model(model)
        metric_fn = partial(logprob_single_token_step, token_step=token_step, mean=True, loss=True)
        attribute(model, g_step, dataloader, metric_fn, method="EAP-IG-inputs", ig_steps=int(ig_steps))
        scores_step = g_step.scores.to(torch.float32)
        if accumulated_scores is None:
            accumulated_scores = scores_step.clone()
        else:
            accumulated_scores += scores_step
        steps_used += 1

        g_step.apply_topn(max(int(top_n_edges), 1), True)
        step_edges = _edge_rows(g_step, scores_step)[: int(top_n_edges)]
        step_out = out_dir / f"{norm_task}_ar_tokstep_{token_step:02d}_edges.json"
        with step_out.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "task": norm_task,
                    "model_name": model_name,
                    "token_step": token_step,
                    "top_n_edges": int(top_n_edges),
                    "edges": step_edges,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    assert accumulated_scores is not None
    accumulated_scores /= float(max(steps_used, 1))
    g_avg = Graph.from_model(model)
    g_avg.scores = accumulated_scores
    avg_edges = _edge_rows(g_avg, accumulated_scores)[: int(top_n_edges)]

    baseline_metric = partial(logprob_diff_sequence, mean=False, loss=False)
    baseline = evaluate_baseline(model, dataloader, baseline_metric).mean().item()
    circuit = evaluate_graph(model, g_avg, dataloader, baseline_metric).mean().item()

    out_path = out_dir / f"{norm_task}_ar_avg_edges.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "task": norm_task,
                "model_name": model_name,
                "dataset_path": str(dataset_path),
                "split": split,
                "num_examples": len(dataset),
                "steps_averaged": steps_used,
                "top_n_edges": int(top_n_edges),
                "baseline_metric": float(baseline),
                "circuit_metric": float(circuit),
                "edges": avg_edges,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return out_path
