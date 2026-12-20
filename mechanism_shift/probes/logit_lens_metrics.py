from __future__ import annotations

"""
Quantitative output-space probes over saved component-wise logit-lens JSON results
(§3.3.3, §4.2.1, Table 4, Appendix Tables 13–14):

  - Hit@K, Rank@K, NameFrac@K, DigitFrac@K, OperatorFrac@K
  - Top-1 LogitGap (top1 - top2) and Entropy@K
  - ΔLME = logsumexp(name logits) - logsumexp(non-name logits)
  - NER category distribution (PERSON, ORG, LOC, DIGIT, OPERATOR, MISC, OTHER)
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NAME_RE = re.compile(r"^[A-Z][a-z]+$")
DIGIT_RE = re.compile(r"^[0-9]+$")
OPS = {"+", "-", "*", "/", "(", ")", "[", "]"}
STOP_TOKENS = {
    "<s>",
    "</s>",
    "<|endoftext|>",
    "<|beginoftext|>",
    ",",
    ".",
    ";",
    ":",
    "'",
    '"',
    "!",
    "?",
    "’t",
    "'t",
    "'s",
}

_PREFERRED_JSONS = (
    "ioi_logit_lens_ar.json",
    "ioi_logit_lens_ddm.json",
    "ioi_logit_lens_dream.json",
    "ioi_logit_lens_tl_components.json",
    "countdown_logit_lens_tl_components.json",
    "countdown_logit_lens_ddm_components.json",
    "ioi_logit_lens_ddm_components.json",
    "ioi_logit_lens_dream_components.json",
)


def normalize_piece(tok: str) -> str:
    if tok.startswith("▁") or tok.startswith("Ġ"):
        tok = tok[1:]
    if tok.startswith("##"):
        tok = tok[2:]
    return tok.strip()


def is_name_token(tok: str) -> bool:
    if not tok or tok in STOP_TOKENS:
        return False
    if not all(c.isalpha() or c in {"-", "'"} for c in tok):
        return False
    return NAME_RE.match(tok) is not None


def is_digit_token(tok: str) -> bool:
    return bool(DIGIT_RE.match(tok))


def is_operator_token(tok: str) -> bool:
    return tok in OPS


def softmax_topk(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps] if s > 0 else []


def logsumexp(values: List[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _trimmed_mean(vals: List[float], trim_frac: float) -> float:
    if not vals:
        return 0.0
    if trim_frac <= 0.0:
        return _mean(vals)
    n = len(vals)
    k = int(n * trim_frac)
    if 2 * k >= n:
        return _mean(vals)
    trimmed = sorted(vals)[k : n - k]
    return _mean(trimmed) if trimmed else _mean(vals)


def find_logit_lens_json(directory: Path) -> Optional[Path]:
    for name in _PREFERRED_JSONS:
        p = directory / name
        if p.exists():
            return p
    for p in sorted(directory.glob("*logit_lens*.json")):
        return p
    for p in sorted(directory.glob("*.json")):
        return p
    return None


def iter_logit_lens_positions(obj: Dict[str, Any]) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Extract normalized position entries {'true_token': str, 'tops': list} from AR/DDM/Dream JSON."""
    mode = "ar"
    mh = str(obj.get("mode", "")).lower()
    if "ddm" in mh:
        mode = "ddm"
    if "dream" in mh:
        mode = "dream"
    model = str(obj.get("model", ""))

    items: List[Dict[str, Any]] = []
    if mode == "ar":
        for ex in obj.get("examples", []):
            for pos in ex.get("positions", []):
                tops: List[Dict[str, Any]] = []
                tops_all = pos.get("per_layer_top", [])
                if isinstance(tops_all, list) and tops_all:
                    tops = tops_all[-1]
                elif isinstance(pos.get("components", None), dict):
                    layers_comp = pos["components"].get("layers", [])
                    if isinstance(layers_comp, list) and layers_comp:
                        resid_out = layers_comp[-1].get("resid_out", {})
                        if isinstance(resid_out, dict):
                            tops = resid_out.get("top", [])
                if isinstance(tops, list) and tops:
                    items.append({"true_token": str(pos.get("token", "")), "tops": tops})
    else:
        for ex in obj.get("examples", []):
            steps = ex.get("steps", None)
            if not isinstance(steps, list):
                steps = ex.get("trajectory", None)
            if not isinstance(steps, list) or not steps:
                continue
            last = steps[-1]
            for pos in last.get("positions", []):
                tops = pos.get("top", [])
                if (not isinstance(tops, list) or not tops) and isinstance(pos.get("components", None), dict):
                    layers_comp = pos["components"].get("layers", [])
                    if isinstance(layers_comp, list) and layers_comp:
                        resid_out = layers_comp[-1].get("resid_out", {})
                        if isinstance(resid_out, dict):
                            tops = resid_out.get("top", [])
                if isinstance(tops, list) and tops:
                    items.append({"true_token": str(pos.get("token", "")), "tops": tops})
    return mode, model, items


def compute_logitlens_quant_metrics(
    root_result: str | Path,
    *,
    top_k_eval: int = 10,
) -> List[Dict[str, Any]]:
    """Compute Hit@K, Rank@K, NameFrac@K, DigitFrac@K, OperatorFrac@K, Top1Gap, Entropy@K per run dir."""
    root = Path(root_result)
    k = max(1, int(top_k_eval))
    rows: List[Dict[str, Any]] = []

    subdirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not subdirs and find_logit_lens_json(root) is not None:
        subdirs = [root]

    for sub in subdirs:
        js = find_logit_lens_json(sub)
        if js is None:
            continue
        with js.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        mode, model, items = iter_logit_lens_positions(obj)

        hit_k = 0
        rank_sum = 0.0
        npos = 0
        name_cnt = digit_cnt = op_cnt = tok_total = 0
        gaps: List[float] = []
        entropies: List[float] = []

        for it in items:
            tops = it.get("tops", [])
            if not isinstance(tops, list) or not tops:
                continue
            npos += 1
            cands = tops[:k]
            top_tokens = [normalize_piece(str(c.get("token", ""))) for c in cands]
            top_logits = [float(c.get("logit", 0.0)) for c in cands]

            true_tok = normalize_piece(str(it.get("true_token", "")))
            try:
                rank = top_tokens.index(true_tok) + 1
                hit_k += 1
            except ValueError:
                rank = k + 1
            rank_sum += rank

            tok_total += len(top_tokens)
            name_cnt += sum(1 for t in top_tokens if is_name_token(t))
            digit_cnt += sum(1 for t in top_tokens if is_digit_token(t))
            op_cnt += sum(1 for t in top_tokens if is_operator_token(t))

            if len(top_logits) >= 2:
                gaps.append(top_logits[0] - top_logits[1])

            probs = softmax_topk(top_logits)
            if probs:
                entropies.append(-sum(p * math.log(p + 1e-12) for p in probs))

        if npos == 0:
            continue
        rows.append(
            {
                "dir": sub.name,
                "json": js.name,
                "mode": mode,
                "model": model,
                "top_k_eval": k,
                "N_positions": npos,
                "Hit@10": hit_k / npos,
                "Rank@10_mean": rank_sum / npos,
                "NameFrac@10": (name_cnt / tok_total) if tok_total else 0.0,
                "DigitFrac@10": (digit_cnt / tok_total) if tok_total else 0.0,
                "OperatorFrac@10": (op_cnt / tok_total) if tok_total else 0.0,
                "Top1Gap_mean": _mean(gaps),
                "Entropy@10_mean": _mean(entropies),
            }
        )
    return rows


def compute_logit_gap_summary(
    root_result: str | Path,
    *,
    trim_frac: float = 0.0,
) -> List[Dict[str, Any]]:
    """Compute per-run mean, median, and trimmed-mean top1-top2 logit gap."""
    root = Path(root_result)
    trim = max(0.0, min(0.45, float(trim_frac)))
    rows: List[Dict[str, Any]] = []

    subdirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not subdirs and find_logit_lens_json(root) is not None:
        subdirs = [root]

    for sub in subdirs:
        js = find_logit_lens_json(sub)
        if js is None:
            continue
        with js.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        mode, model, items = iter_logit_lens_positions(obj)
        gaps: List[float] = []
        for it in items:
            tops = it.get("tops", [])
            if len(tops) >= 2:
                t1, t2 = tops[0].get("logit", None), tops[1].get("logit", None)
                if t1 is not None and t2 is not None:
                    gaps.append(float(t1) - float(t2))
        rows.append(
            {
                "dir": sub.name,
                "json": js.name,
                "mode": mode,
                "model": model,
                "N_positions": len(gaps),
                "mean_gap": _mean(gaps),
                "median_gap": _median(gaps),
                "trimmed_mean_gap": _trimmed_mean(gaps, trim),
                "trim_frac": trim,
            }
        )
    return rows


def compute_name_mass_gap(
    root_result: str | Path,
    *,
    top_k_eval: int = 10,
    trim_frac: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Compute ΔLME = logsumexp(name logits) - logsumexp(non-name logits)
    over Top-K aligned tokens (Appendix Table 14).
    """
    root = Path(root_result)
    k = max(1, int(top_k_eval))
    trim = max(0.0, min(0.45, float(trim_frac)))
    rows: List[Dict[str, Any]] = []

    subdirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not subdirs and find_logit_lens_json(root) is not None:
        subdirs = [root]

    for sub in subdirs:
        js = find_logit_lens_json(sub)
        if js is None:
            continue
        with js.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        mode, model, items = iter_logit_lens_positions(obj)

        deltas: List[float] = []
        for it in items:
            cands = it.get("tops", [])[:k]
            name_logits: List[float] = []
            non_name_logits: List[float] = []
            for c in cands:
                tok = normalize_piece(str(c.get("token", "")))
                logit = c.get("logit", None)
                if logit is None:
                    continue
                if is_name_token(tok):
                    name_logits.append(float(logit))
                else:
                    non_name_logits.append(float(logit))
            if name_logits and non_name_logits:
                deltas.append(logsumexp(name_logits) - logsumexp(non_name_logits))

        rows.append(
            {
                "dir": sub.name,
                "json": js.name,
                "mode": mode,
                "model": model,
                "top_k_eval": k,
                "N_valid_positions": len(deltas),
                "delta_lme_mean": _mean(deltas),
                "delta_lme_median": _median(deltas),
                "delta_lme_trimmed_mean": _trimmed_mean(deltas, trim),
            }
        )
    return rows


def _load_ner_backend(backend: str, hf_model: str, spacy_model: str):
    if backend == "hf":
        from transformers import pipeline

        return pipeline("token-classification", model=hf_model, aggregation_strategy="simple", device=-1)
    if backend == "spacy":
        import spacy

        return spacy.load(spacy_model)
    raise ValueError(f"Unsupported NER backend: {backend!r}")


def _ner_category(token: str, nlp: Any) -> str:
    tok = normalize_piece(token)
    if not tok or tok in STOP_TOKENS:
        return "OTHER"
    if is_digit_token(tok):
        return "DIGIT"
    if is_operator_token(tok):
        return "OPERATOR"
    try:
        if hasattr(nlp, "task") and getattr(nlp, "task", "") == "token-classification":
            res = nlp(tok)
            if res:
                grp = str(res[0].get("entity_group", "")).upper()
                if grp in {"PER", "PERSON"}:
                    return "PERSON"
                if grp == "ORG":
                    return "ORG"
                if grp in {"LOC", "GPE"}:
                    return "LOC"
                return "MISC"
            return "OTHER"
        doc = nlp(tok)
        if doc.ents:
            lbl = doc.ents[0].label_.upper()
            if lbl in {"PER", "PERSON"}:
                return "PERSON"
            if lbl == "ORG":
                return "ORG"
            if lbl in {"LOC", "GPE"}:
                return "LOC"
            return "MISC"
        return "OTHER"
    except Exception:
        return "OTHER"


def compute_ner_category_counts(
    root_result: str | Path,
    *,
    top_k_eval: int = 10,
    ner_backend: str = "hf",
    hf_model: str = "dslim/bert-base-NER",
    spacy_model: str = "en_core_web_sm",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute NER category counts (Table 4) across Top-K aligned tokens."""
    root = Path(root_result)
    k = max(1, int(top_k_eval))
    nlp = _load_ner_backend(ner_backend, hf_model, spacy_model)

    global_token_counts: Dict[str, Counter] = defaultdict(Counter)
    global_cat_counts: Counter = Counter()
    per_dir_breakdown: Dict[str, Counter] = defaultdict(Counter)

    token_rows: List[Dict[str, Any]] = []
    category_rows: List[Dict[str, Any]] = []

    subdirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not subdirs and find_logit_lens_json(root) is not None:
        subdirs = [root]

    for sub in subdirs:
        js = find_logit_lens_json(sub)
        if js is None:
            continue
        with js.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        mode, model, items = iter_logit_lens_positions(obj)

        local_tokens: Dict[str, Counter] = defaultdict(Counter)
        local_cats: Counter = Counter()
        for it in items:
            for c in it.get("tops", [])[:k]:
                tok = normalize_piece(str(c.get("token", "")))
                if not tok or tok in STOP_TOKENS:
                    continue
                cat = _ner_category(tok, nlp)
                local_tokens[cat][tok] += 1
                local_cats[cat] += 1

        for cat, ctr in local_tokens.items():
            for tok, cnt in ctr.most_common():
                token_rows.append(
                    {
                        "dir": sub.name,
                        "json": js.name,
                        "mode": mode,
                        "model": model,
                        "top_k_eval": k,
                        "category": cat,
                        "token": tok,
                        "count": cnt,
                    }
                )
                global_token_counts[cat][tok] += cnt

        for cat, cnt in local_cats.items():
            category_rows.append(
                {
                    "dir": sub.name,
                    "json": js.name,
                    "mode": mode,
                    "model": model,
                    "top_k_eval": k,
                    "category": cat,
                    "count": cnt,
                }
            )
            global_cat_counts[cat] += cnt
            per_dir_breakdown[sub.name][cat] += cnt

    summary = {
        "global_category_totals": dict(global_cat_counts),
        "top_tokens_by_category": {
            cat: global_token_counts[cat].most_common(50) for cat in global_token_counts
        },
        "per_dir_breakdown": {d: dict(cnt) for d, cnt in per_dir_breakdown.items()},
    }
    return token_rows, category_rows, summary
