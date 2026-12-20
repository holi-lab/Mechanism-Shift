from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


TASK_ALIASES: Dict[str, str] = {
    "pai": "perfectly_aligned_infilling",
    "si": "perfectly_aligned_infilling",
    "gt": "greater_than",
}

SUPPORTED_TASKS: Tuple[str, ...] = (
    "ioi",
    "countdown",
    "greater_than",
    "perfectly_aligned_infilling",
)


def normalize_task_name(task: str) -> str:
    t = str(task).strip().lower()
    return TASK_ALIASES.get(t, t)


def task_arg_choices() -> List[str]:
    return list(SUPPORTED_TASKS) + list(TASK_ALIASES.keys())


def infer_text_field(example: Mapping[str, Any]) -> str:
    for key in ("text", "clean", "prompt", "ioi_sentences"):
        if key in example and isinstance(example[key], str):
            return key
    for k, v in example.items():
        if isinstance(v, str):
            return str(k)
    raise KeyError("Could not infer text field from example.")


def get_text(row: Mapping[str, Any]) -> str:
    for key in ("text", "clean", "prompt", "ioi_sentences"):
        value = row.get(key, None)
        if isinstance(value, str) and value:
            return value
    return ""


def get_clean_corrupted_pair(row: Mapping[str, Any]) -> Tuple[str, str]:
    clean = row.get("clean", None)
    corrupted = row.get("corrupted", None)
    if isinstance(clean, str) and isinstance(corrupted, str) and clean and corrupted:
        return clean, corrupted
    text = get_text(row)
    return text, text


def get_label_text(row: Mapping[str, Any]) -> str:
    for key in ("label", "answer_str", "target", "answer", "completion"):
        value = row.get(key, None)
        if isinstance(value, str) and value:
            return value
    value = row.get("label_int", None)
    if isinstance(value, int) and value >= 0:
        return str(value)
    return ""


def _normalize_label_token_ids(value: Any) -> Optional[List[int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    out: List[int] = []
    for v in value:
        try:
            out.append(int(v))
        except Exception:
            return None
    return out if out else None


def get_label_token_ids(row: Mapping[str, Any], tokenizer: Any) -> List[int]:
    ids = _normalize_label_token_ids(row.get("label_token_ids", None))
    if ids is not None:
        return ids
    label = get_label_text(row)
    if not label:
        return []
    tok = tokenizer(label, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    return [int(t) for t in tok]


def get_first_label_token_id(row: Mapping[str, Any], tokenizer: Any) -> Optional[int]:
    tok = row.get("label_token_id", None)
    if isinstance(tok, int) and tok >= 0:
        return int(tok)
    ids = get_label_token_ids(row, tokenizer)
    return int(ids[0]) if ids else None
