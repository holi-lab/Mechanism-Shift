from __future__ import annotations

"""
IOI dataset-based logit lens for autoregressive HF CausalLM models (Qwen, LLaMA, etc.).

Compared to `logit_lens.py` (single prompt, last token only), this script:
- Loads an IOI dataset produced by `data/scripts/prepare_ioi.py` (save_to_disk format).
- Tokenizes each example with a fixed `max_seq_length` (default: 8).
- For every non-pad token position in the sequence and every selected layer,
  applies a logit lens (final norm + lm_head) and records top-k tokens.

Output format (JSON):
{
  "model": "<hf_id_or_path>",
  "dataset_path": "<path>",
  "split": "<split>",
  "max_seq_length": 8,
  "layers": [int, ...],              # indices within hidden_states
  "top_k": int,
  "examples": [
    {
      "index": int,
      "text": "<original text>",
      "tokens": ["...", ...],        # decoded input_ids (up to max_seq_length)
      "positions": [
        {
          "position": int,           # token index in [0, seq_len-1]
          "token_id": int,
          "token": "<str>",
          "per_layer_top": [
            [                        # for each layer in `layers` (same order)
              {
                "token_id": int,
                "token": "<str>",
                "logit": float,
                "prob": float
              },
              ...
            ]
          ]
        },
        ...
      ]
    },
    ...
  ]
}

NOTE:
- This is intended for relatively small slices of IOI (e.g., a few hundred examples),
  as full top-k over all tokens, layers, and 10k+ examples can be large/slow.
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse utilities from the single-prompt logit-lens script.
# NOTE: We import as a plain module (no relative import) so that this file
# can be executed directly as a script: `python analysis/logit-lens/ioi_logit_lens_ar.py ...`.
from mechanism_shift.probes.logit_lens.core import (  # type: ignore
    get_final_norm_module,
    get_lm_head,
    select_device,
    select_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IOI dataset logit lens over all token positions for AR CausalLM models."
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="HF model id or local path (AutoModelForCausalLM compatible).",
    )
    parser.add_argument(
        "--dataset_path",
        required=True,
        type=str,
        help="Path to IOI dataset produced by data/scripts/prepare_ioi.py (save_to_disk root).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use (default: test).",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=8,
        help="Maximum sequence length for tokenization (IOI-specific, default: 8).",
    )
    parser.add_argument(
        "--result",
        required=True,
        type=str,
        help="Output directory to save JSON results.",
    )
    parser.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Specific hidden_states indices to analyze; if omitted, use 1..N-1 (exclude embeddings at 0).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-k tokens per (layer, position) for JSON.",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=512,
        help="Maximum number of dataset examples to process (for speed/memory).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for model forward passes.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device selection.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Computation dtype.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Enable when loading custom model repos requiring remote code.",
    )
    return parser.parse_args()


def _select_text_key(example) -> str:
    if "ioi_sentences" in example:
        return "ioi_sentences"
    if "text" in example:
        return "text"
    # Fallback: pick first string-looking field
    for k, v in example.items():
        if isinstance(v, str):
            return k
    raise KeyError("Could not find a text field (e.g., 'ioi_sentences' or 'text') in the dataset example.")


@torch.no_grad()
def run_logit_lens_ioi(args: argparse.Namespace) -> Dict:
    device = select_device(args.device)
    dtype = select_dtype(args.precision)
    # Some CUDA stacks (especially with LLaMA) do not support torch.triu on bf16
    # attention masks; in that case, prefer float16 instead of bfloat16.
    if dtype == torch.bfloat16:
        dtype = torch.float16

    # Load dataset
    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    dataset = raw[args.split]
    num_total = len(dataset)
    num_use = min(num_total, int(args.max_examples))

    # Figure out which column holds the text.
    text_key = _select_text_key(dataset[0])

    # Load tokenizer/model
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    lm_head = get_lm_head(model)
    final_norm = get_final_norm_module(model)

    # Determine layer indices (within outputs.hidden_states)
    # hidden_states[0] = embeddings; [1..] = transformer layers.
    # We will infer length from a single dummy forward pass.
    dummy_inputs = tokenizer("Hello", return_tensors="pt")
    dummy_inputs = {k: v.to(next(model.parameters()).device) for k, v in dummy_inputs.items()}
    dummy_out = model(**dummy_inputs, output_hidden_states=True, use_cache=False)
    num_hidden = len(dummy_out.hidden_states)

    if args.layers:
        layer_indices = [i for i in args.layers if 0 <= i < num_hidden]
    else:
        layer_indices = list(range(1, num_hidden))  # exclude embeddings at 0

    results: Dict = {
        "model": args.model,
        "dataset_path": args.dataset_path,
        "split": args.split,
        "max_seq_length": int(args.max_seq_length),
        "layers": layer_indices,
        "top_k": int(args.top_k),
        "num_examples": int(num_use),
        "examples": [],
    }

    batch_size = max(1, int(args.batch_size))
    idx = 0
    while idx < num_use:
        j = min(num_use, idx + batch_size)
        # `Dataset[i:j]` returns a dict-of-lists; we want a proper Dataset slice.
        batch_ds = dataset.select(range(idx, j))
        texts = [ex[text_key] for ex in batch_ds]

        enc = tokenizer(
            texts,
            return_tensors="pt",
            max_length=int(args.max_seq_length),
            padding="max_length",
            truncation=True,
        )
        input_ids = enc["input_ids"].to(next(model.parameters()).device)
        attention_mask = enc["attention_mask"].to(input_ids.device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states: List[torch.Tensor] = list(outputs.hidden_states)  # each: [B, seq, hidden]

        # Prepare decoded tokens for each example.
        decoded_tokens: List[List[str]] = [
            tokenizer.convert_ids_to_tokens(row.tolist(), skip_special_tokens=False)
            for row in input_ids
        ]

        # For each selected layer, compute logits for all tokens in the batch.
        # We apply final_norm (if present) and then lm_head, vectorized over [B, seq].
        per_layer_logits: List[torch.Tensor] = []  # list of [B, seq, vocab]
        for li in layer_indices:
            hs = hidden_states[li]  # [B, seq, hidden]
            if final_norm is not None:
                try:
                    hs = final_norm(hs)
                except Exception:
                    # In case the norm has a non-standard signature, skip normalization.
                    pass
            B, S, H = hs.shape
            flat_hs = hs.view(B * S, H)
            flat_logits = lm_head(flat_hs)  # [B*S, vocab]
            per_layer_logits.append(flat_logits.view(B, S, -1))

        # Now build JSON entries per example.
        for b_idx in range(j - idx):
            ex = batch_ds[b_idx]
            attn = attention_mask[b_idx]  # [seq]
            ids_row = input_ids[b_idx]

            positions_payload = []
            seq_len = int(attn.sum().item())  # count non-pad tokens

            for pos in range(seq_len):
                tok_id = int(ids_row[pos].item())
                tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)

                per_layer_top_all: List[List[Dict[str, float]]] = []
                for layer_logits in per_layer_logits:
                    logits_vec = layer_logits[b_idx, pos]  # [vocab]
                    probs = torch.softmax(logits_vec, dim=-1)
                    k = min(int(args.top_k), logits_vec.shape[-1])
                    top_probs, top_idx = torch.topk(probs, k=k, dim=-1)
                    top_logits = logits_vec[top_idx]

                    layer_top = []
                    for tid, logit, prob in zip(top_idx, top_logits, top_probs):
                        tid_int = int(tid.item())
                        layer_top.append(
                            {
                                "token_id": tid_int,
                                "token": tokenizer.decode([tid_int], skip_special_tokens=False),
                                "logit": float(logit.item()),
                                "prob": float(prob.item()),
                            }
                        )
                    per_layer_top_all.append(layer_top)

                positions_payload.append(
                    {
                        "position": pos,
                        "token_id": tok_id,
                        "token": tok_str,
                        "per_layer_top": per_layer_top_all,
                    }
                )

            results["examples"].append(
                {
                    "index": int(idx + b_idx),
                    "text": ex[text_key],
                    "tokens": decoded_tokens[b_idx][: seq_len],
                    "positions": positions_payload,
                }
            )

        idx = j

    return results


def main() -> None:
    args = parse_args()
    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, "ioi_logit_lens_ar.json")

    results = run_logit_lens_ioi(args)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved IOI AR logit-lens JSON to: {out_path}")


if __name__ == "__main__":
    main()


