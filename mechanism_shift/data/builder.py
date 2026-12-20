from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


def _parse_label_int(label: str) -> int:
    try:
        return int(label)
    except Exception:
        return -1


def _token_ids_for_label(tokenizer: Any, label: str) -> List[int]:
    return tokenizer.encode(label, add_special_tokens=False)


def _group_key(token_ids: Sequence[int]) -> str:
    if not token_ids:
        return "<empty>"
    return ",".join(str(x) for x in token_ids)


def _split_indices_by_group(
    group_to_indices: Dict[str, List[int]],
    total_rows: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[int]]:
    ratio_sum = train_ratio + validation_ratio + test_ratio
    if ratio_sum <= 0:
        raise ValueError("Sum of split ratios must be > 0.")

    train_ratio /= ratio_sum
    validation_ratio /= ratio_sum
    test_ratio /= ratio_sum

    target_validation = int(round(total_rows * validation_ratio))
    target_test = int(round(total_rows * test_ratio))

    keys = list(group_to_indices.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    splits: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}
    for key in keys:
        rows = group_to_indices[key]
        if len(splits["validation"]) < target_validation:
            splits["validation"].extend(rows)
        elif len(splits["test"]) < target_test:
            splits["test"].extend(rows)
        else:
            splits["train"].extend(rows)

    for split_name in ("train", "validation", "test"):
        rng.shuffle(splits[split_name])

    return splits


def build_token_split_dataset(
    csv_path: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_name: str = "gpt2",
    seed: int = 42,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Build a token-group-disjoint HuggingFace DatasetDict from a [clean, corrupted, label] CSV."""
    csv_p = Path(csv_path)
    out_p = Path(out_dir)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_p)
    required_cols = {"clean", "corrupted", "label"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_p}: {sorted(missing)}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    out_df = df.copy()
    out_df["label"] = out_df["label"].astype(str)
    out_df["text"] = out_df["clean"]
    out_df["label_int"] = out_df["label"].map(_parse_label_int)
    out_df["label_token_ids"] = out_df["label"].map(lambda x: _token_ids_for_label(tokenizer, x))
    out_df["label_token_len"] = out_df["label_token_ids"].map(len)
    out_df["label_token_id"] = out_df["label_token_ids"].map(lambda ids: int(ids[0]) if len(ids) == 1 else -1)
    out_df["token_group"] = out_df["label_token_ids"].map(_group_key)

    group_to_indices: Dict[str, List[int]] = {}
    for idx, key in enumerate(out_df["token_group"].tolist()):
        group_to_indices.setdefault(key, []).append(idx)

    split_indices = _split_indices_by_group(
        group_to_indices=group_to_indices,
        total_rows=len(out_df),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    dataset = DatasetDict(
        {
            split: Dataset.from_pandas(
                out_df.iloc[indices].reset_index(drop=True),
                preserve_index=False,
            )
            for split, indices in split_indices.items()
        }
    )
    dataset.save_to_disk(str(out_p))

    meta: Dict[str, Any] = {
        "csv": str(csv_p),
        "out_dir": str(out_p),
        "tokenizer": tokenizer_name,
        "seed": int(seed),
        "ratios": {
            "train": float(train_ratio),
            "validation": float(validation_ratio),
            "test": float(test_ratio),
        },
        "counts": {k: len(v) for k, v in split_indices.items()},
        "num_token_groups": len(group_to_indices),
        "num_single_token_labels": int((out_df["label_token_len"] == 1).sum()),
        "num_multi_token_labels": int((out_df["label_token_len"] > 1).sum()),
    }
    (out_p / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
