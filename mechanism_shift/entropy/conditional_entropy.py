from __future__ import annotations

"""
Conditional entropy gap ΔH for operationalizing causal vs. global task regimes (§3.2, Appendix A):

    ΔH := H_MDM(x_t | x_<t) - H_MDM(x_t | x_\t)

where:
  - Prefix conditioning H(x_t | x_<t): mask target position t and all subsequent positions (>= t).
  - Bidirectional conditioning H(x_t | x_\t): mask only position t.

Positive ΔH indicates that bidirectional context reduces uncertainty (global regime),
whereas non-positive ΔH indicates a prefix-dominant / causal regime.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer

from mechanism_shift.utils.device import select_device, select_dtype
from mechanism_shift.utils.seeding import bootstrap_ci


def _load_split(dataset_dir: Path):
    ds = load_from_disk(str(dataset_dir))
    if hasattr(ds, "keys"):
        for preferred in ("train", "test", "all"):
            if preferred in ds:
                return ds[preferred]
        return ds[list(ds.keys())[0]]
    return ds


def build_task_span_examples(
    datasets_root: str | Path,
    *,
    ioi_tokenizer: Any,
    max_examples: int = 256,
    si_max_examples: int = 100,
    dataset_subdirs: Optional[Dict[str, str]] = None,
) -> Dict[str, List[Tuple[str, Tuple[int, int]]]]:
    """Build (full_text, (char_start, char_end)) spans across the four diagnostic benchmarks."""
    root = Path(datasets_root)
    subdirs = dataset_subdirs or {
        "Greater-Than": "greater_than_qwen_all",
        "Countdown": "countdown_qwen",
        "Sem-Infill": "perfectly_aligned_infilling_qwen_all",
        "IOI": "ioi_qwen",
    }

    examples: Dict[str, List[Tuple[str, Tuple[int, int]]]] = {}

    # Greater-Than: continuation of the target year
    gt_dir = root / subdirs["Greater-Than"]
    if gt_dir.exists():
        rows = _load_split(gt_dir)
        gt_items: List[Tuple[str, Tuple[int, int]]] = []
        for r in rows.select(range(min(max_examples, len(rows)))):
            clean = str(r["clean"])
            lab = str(r["label"])
            full = clean + lab
            gt_items.append((full, (len(clean), len(full))))
        examples["Greater-Than"] = gt_items

    # Countdown: prompt + arithmetic expression
    cd_dir = root / subdirs["Countdown"]
    if cd_dir.exists():
        rows = _load_split(cd_dir)
        cd_items: List[Tuple[str, Tuple[int, int]]] = []
        for r in rows.select(range(min(max_examples, len(rows)))):
            prompt = str(r["prompt"])
            ans = str(r["answer_str"])
            full = prompt + ans
            cd_items.append((full, (len(prompt), len(full))))
        examples["Countdown"] = cd_items

    # Semantic Infilling: target span embedded inside surrounding context
    si_dir = root / subdirs["Sem-Infill"]
    if si_dir.exists():
        rows = _load_split(si_dir)
        si_items: List[Tuple[str, Tuple[int, int]]] = []
        for r in rows.select(range(min(si_max_examples, len(rows)))):
            clean = str(r["clean"])
            lab = str(r["label"])
            idx = clean.find(lab)
            if idx < 0:
                continue
            si_items.append((clean, (idx, idx + len(lab))))
        examples["Sem-Infill"] = si_items

    # IOI: append indirect object name with trailing punctuation so it is not final token
    ioi_dir = root / subdirs["IOI"]
    if ioi_dir.exists():
        rows = _load_split(ioi_dir)
        ioi_items: List[Tuple[str, Tuple[int, int]]] = []
        for r in rows.select(range(min(max_examples, len(rows)))):
            clean = str(r["clean"])
            name = ioi_tokenizer.decode([int(r["correct_idx"])])
            full = clean + name + " ."
            ioi_items.append((full, (len(clean), len(clean) + len(name))))
        examples["IOI"] = ioi_items

    return examples


def target_token_positions(
    tokenizer: Any,
    full_text: str,
    span: Tuple[int, int],
) -> Tuple[List[int], List[int]]:
    """Map a character span (start, end) to overlapping token positions."""
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    ids: List[int] = list(enc["input_ids"])
    offsets = enc["offset_mapping"]
    start, end = span
    tpos = [i for i, (s, e) in enumerate(offsets) if e > start and s < end and e > s]
    return ids, tpos


@torch.no_grad()
def compute_example_entropies(
    model: Any,
    token_ids: Sequence[int],
    positions: Sequence[int],
    *,
    mask_token_id: int,
    device: torch.device | str,
) -> Tuple[float, float]:
    """Compute mean (H_prefix, H_bidir) over target token positions for one example."""
    ids = torch.tensor(list(token_ids), dtype=torch.long, device=device)
    h_prefix: List[float] = []
    h_bidir: List[float] = []
    for t in positions:
        for mode, store in (("prefix", h_prefix), ("bidir", h_bidir)):
            x = ids.clone()
            if mode == "prefix":
                x[t:] = mask_token_id
            else:
                x[t] = mask_token_id
            out = model(x.unsqueeze(0))
            logits = out.logits if hasattr(out, "logits") else out[0]
            probs = torch.softmax(logits[0, t].float(), dim=-1)
            ent = float(-(probs * torch.log(probs + 1e-12)).sum().item())
            store.append(ent)
    return (
        float(np.mean(h_prefix)) if h_prefix else float("nan"),
        float(np.mean(h_bidir)) if h_bidir else float("nan"),
    )


def compute_conditional_entropy_gap(
    *,
    model_name: str,
    datasets_root: str | Path,
    mask_token_id: Optional[int] = None,
    ioi_tokenizer_name: str = "Qwen/Qwen2.5-7B",
    max_examples: int = 256,
    si_max_examples: int = 100,
    device: str = "auto",
    precision: str = "bf16",
    trust_remote_code: bool = True,
    local_files_only: bool = False,
    bootstrap_samples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """Run the MDM conditional-entropy gap evaluation across all available diagnostic tasks."""
    resolved_device = select_device(device)
    dtype = select_dtype(precision)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    ioi_tok = AutoTokenizer.from_pretrained(
        ioi_tokenizer_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        torch_dtype=dtype,
    ).to(resolved_device).eval()

    resolved_mask_id = mask_token_id
    if resolved_mask_id is None:
        resolved_mask_id = getattr(tokenizer, "mask_token_id", None)
    if resolved_mask_id is None:
        raise ValueError("mask_token_id could not be inferred from tokenizer; please pass --mask_token_id.")

    task_examples = build_task_span_examples(
        datasets_root,
        ioi_tokenizer=ioi_tok,
        max_examples=max_examples,
        si_max_examples=si_max_examples,
    )

    results: Dict[str, Dict[str, Any]] = {}
    for task, items in task_examples.items():
        per_prefix: List[float] = []
        per_bidir: List[float] = []
        per_gap: List[float] = []
        for full_text, span in items:
            ids, tpos = target_token_positions(tokenizer, full_text, span)
            if not tpos:
                continue
            hp, hb = compute_example_entropies(
                model,
                ids,
                tpos,
                mask_token_id=int(resolved_mask_id),
                device=resolved_device,
            )
            if np.isnan(hp) or np.isnan(hb):
                continue
            per_prefix.append(hp)
            per_bidir.append(hb)
            per_gap.append(hp - hb)

        gap = float(np.mean(per_gap)) if per_gap else float("nan")
        lo, hi = bootstrap_ci(per_gap, num_samples=bootstrap_samples, level=ci_level, seed=seed)
        results[task] = {
            "n": len(per_gap),
            "mean_H_prefix": float(np.mean(per_prefix)) if per_prefix else float("nan"),
            "mean_H_bidir": float(np.mean(per_bidir)) if per_bidir else float("nan"),
            "dH": gap,
            "dH_ci_lo": lo,
            "dH_ci_hi": hi,
            "regime": "global (bidir helps)" if gap > 0 else "causal (prefix-dominant)",
        }
    return results
