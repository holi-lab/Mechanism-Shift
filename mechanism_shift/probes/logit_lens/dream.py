from __future__ import annotations

"""
IOI-style diffusion logit lens for Dream diffusion language models.

For each IOI example text, we:
- Use it as a user prompt for Dream's diffusion_generate (optionally via chat template).
- Run diffusion_generate with output_history=True for a fixed number of steps.
- For every diffusion step, we:
  - Take the token ids at that step (history entry).
  - Treat tokens whose id != mask_token_id as "alive" (unmasked) tokens.
  - Run a single forward pass of the Dream model on that token sequence to get logits.
  - Record a top-k logit lens for every alive position.

The JSON format mirrors `ioi_logit_lens_ddm.py`:
{
  "mode": "dream_ddm",
  "model": "<hf_id>",
  "dataset_path": "<ioi_save_to_disk_root>",
  "split": "test",
  "max_new_tokens": 8,
  "steps": 16,
  "top_k": 10,
  "max_positions": 8,
  "num_examples": N,
  "examples": [
    {
      "index": 0,
      "text": "<ioi sentence>",
      "trajectory": [
        {
          "step": 0,
          "token_ids": [...],
          "alive_mask": [...],     # 1 where token_id != mask_token_id
          "positions": [
            {
              "position": int,
              "token_id": int,
              "token": "<str>",
              "top": [
                { "token_id": int, "token": "<str>", "logit": float, "prob": float },
                ...
              ]
            },
            ...
          ]
        },
        ...
      ]
    },
    ...
  ]
}
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoConfig, AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Compatibility patch: scaled_dot_product_attention for older torch versions
# ---------------------------------------------------------------------------
if not hasattr(F, "scaled_dot_product_attention"):
    def _scaled_dot_product_attention_fallback(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Minimal PyTorch < 2.0 compatible implementation of
        torch.nn.functional.scaled_dot_product_attention.

        This is not optimized, but is sufficient for offline logit-lens analysis.
        """
        # query, key, value: [batch, heads, L, d]
        d = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d)

        if is_causal:
            Lq, Lk = scores.size(-2), scores.size(-1)
            causal_mask = torch.triu(
                torch.ones(Lq, Lk, dtype=torch.bool, device=scores.device),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        if attn_mask is not None:
            # Broadcast-compatible additive mask (as used in HF models)
            scores = scores + attn_mask

        attn = torch.softmax(scores, dim=-1)
        if dropout_p > 0.0 and attn.requires_grad:
            attn = F.dropout(attn, p=dropout_p)
        return torch.matmul(attn, value)

    # Attach to torch.nn.functional so Dream's modeling_dream.py can find it.
    F.scaled_dot_product_attention = _scaled_dot_product_attention_fallback  # type: ignore[attr-defined]


def _select_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_chat_model(model_name: str) -> bool:
    """
    Heuristic: treat models containing 'instruct' (case-insensitive) as chat models.
    """
    return "instruct" in model_name.lower()


def _select_text_key(example: Dict[str, Any]) -> str:
    if "ioi_sentences" in example:
        return "ioi_sentences"
    if "text" in example:
        return "text"
    for k, v in example.items():
        if isinstance(v, str):
            return k
    raise KeyError("Could not find a text field (e.g., 'ioi_sentences' or 'text') in the dataset example.")


def _prepare_inputs_chat(
    tokenizer,
    prompt: str,
    device: torch.device,
):
    """
    Build Dream chat-style inputs using apply_chat_template, as recommended
    in Dream's official examples (for Instruct-style checkpoints).
    """
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    )
    input_ids = inputs["input_ids"].to(device=device)
    attention_mask = inputs["attention_mask"].to(device=device)
    return input_ids, attention_mask


def _prepare_inputs_plain(
    tokenizer,
    prompt: str,
    device: torch.device,
):
    """
    Simple non-chat encoding: just tokenize the raw prompt.
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device=device)
    attention_mask = inputs["attention_mask"].to(device=device)
    return input_ids, attention_mask


def _build_dream_model(
    model_name: str,
    device: torch.device,
):
    """
    Load Dream diffusion LLM from HF Hub, following the usage in
    model-weight/inference_dream.py and circuit-finding/dream_trajectory.py.
    """
    tok_kwargs = dict(trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
    config = AutoConfig.from_pretrained(model_name, **tok_kwargs)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32,
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    return model, tokenizer, config


def _run_dream_trajectory(
    model,
    tokenizer,
    config,
    device: torch.device,
    model_name: str,
    prompt: str,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    use_chat_template: bool,
) -> Dict[str, Any]:
    """
    Run DreamModel.diffusion_generate with output_history=True and
    return per-step token ids (trajectory).
    """
    if use_chat_template:
        input_ids, attention_mask = _prepare_inputs_chat(tokenizer, prompt, device)
    else:
        input_ids, attention_mask = _prepare_inputs_plain(tokenizer, prompt, device)

    output = model.diffusion_generate(  # type: ignore[attr-defined]
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        output_history=True,
        return_dict_in_generate=True,
        steps=steps,
        temperature=temperature,
        top_p=top_p,
    )

    sequences: torch.Tensor = output.sequences  # type: ignore[assignment]
    final_ids = sequences[0].tolist()
    final_text = tokenizer.decode(final_ids, skip_special_tokens=True)

    history = getattr(output, "history", None)
    if history is None and isinstance(output, dict):
        history = output.get("history", None)
    if history is None:
        raise RuntimeError(
            "Dream diffusion_generate output does not expose a 'history' field; "
            "please check the Dream library version."
        )

    # Normalize history into a list of Python lists of token ids per step.
    traj_tokens: List[List[int]] = []
    for step_tokens in history:
        if isinstance(step_tokens, torch.Tensor):
            traj_tokens.append([int(t) for t in step_tokens[0].tolist()])
        elif isinstance(step_tokens, (list, tuple)):
            if step_tokens and isinstance(step_tokens[0], (list, tuple, torch.Tensor)):
                first = step_tokens[0]
                if isinstance(first, torch.Tensor):
                    traj_tokens.append([int(t) for t in first.tolist()])
                else:
                    traj_tokens.append([int(t) for t in first])
            else:
                traj_tokens.append([int(t) for t in step_tokens])
        else:
            raise TypeError(f"Unexpected history element type: {type(step_tokens)}")

    return {
        "mode": "dream_ddm",
        "model_name": model_name,
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "steps": steps,
        "temperature": temperature,
        "top_p": top_p,
        "final_text": final_text,
        "trajectory": traj_tokens,
    }


def _extract_logits_from_dream_output(out) -> torch.Tensor:
    """
    Given the raw forward output from DreamModel, extract a [B, seq, vocab] logits tensor.
    """
    if hasattr(out, "logits"):
        return out.logits  # type: ignore[return-value]
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out:
        first = out[0]
        if isinstance(first, torch.Tensor):
            return first
        if hasattr(first, "logits"):
            return first.logits  # type: ignore[return-value]
    if isinstance(out, dict) and "logits" in out:
        return out["logits"]  # type: ignore[return-value]
    raise RuntimeError("Could not extract logits from Dream model output.")


def _run_dream_logitlens_for_prompt(
    model,
    tokenizer,
    config,
    device: torch.device,
    model_name: str,
    prompt: str,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_positions: int,
    use_chat_template: bool,
) -> Dict[str, Any]:
    """
    For a single IOI prompt:
    - Run diffusion_generate to get per-step token sequences.
    - For each step, run a forward pass to obtain logits for that step's tokens.
    - For each token that is not mask_token_id, compute top-k logit lens.
    """
    traj_info = _run_dream_trajectory(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device,
        model_name=model_name,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        steps=steps,
        temperature=temperature,
        top_p=top_p,
        use_chat_template=use_chat_template,
    )

    # Determine mask token id
    mask_token_id = int(getattr(config, "mask_token_id", getattr(tokenizer, "mask_token_id", -1)))
    if mask_token_id < 0:
        raise RuntimeError("mask_token_id not found in Dream config/tokenizer; cannot detect alive tokens.")

    trajectory_tokens: List[List[int]] = traj_info["trajectory"]
    traj_payload: List[Dict[str, Any]] = []

    for step_idx, ids in enumerate(trajectory_tokens):
        ids_tensor = torch.tensor([ids], device=device, dtype=torch.long)
        # Dream의 self-attention은 torch.nn.functional.scaled_dot_product_attention 을 사용하며,
        # 이 때 attn_mask 의 dtype 이 bool 또는 float (또는 query 와 동일한 dtype) 이어야 한다.
        # 여기서는 단순한 "전체 토큰 활성" 마스크이므로 bool 마스크로 전달한다.
        attn_mask = torch.ones_like(ids_tensor, device=device, dtype=torch.bool)

        with torch.no_grad():
            out = model(
                input_ids=ids_tensor,
                attention_mask=attn_mask,
            )
        logits = _extract_logits_from_dream_output(out)[0]  # [seq, vocab]

        alive_mask = [(1 if tid != mask_token_id else 0) for tid in ids]
        positions_payload: List[Dict[str, Any]] = []

        seq_limit = min(len(ids), int(max_positions))

        for pos in range(seq_limit):
            tok_id = int(ids[pos])
            if tok_id == mask_token_id:
                continue
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)

            vec = logits[pos]  # [vocab]
            probs = torch.softmax(vec, dim=-1)
            k = min(int(top_k), vec.shape[-1])
            top_probs, top_idx = torch.topk(probs, k=k, dim=-1)
            top_logits = vec[top_idx]

            top_list = []
            for tid, logit, prob in zip(top_idx, top_logits, top_probs):
                tid_int = int(tid.item())
                top_list.append(
                    {
                        "token_id": tid_int,
                        "token": tokenizer.decode([tid_int], skip_special_tokens=False),
                        "logit": float(logit.item()),
                        "prob": float(prob.item()),
                    }
                )

            positions_payload.append(
                {
                    "position": pos,
                    "token_id": tok_id,
                    "token": tok_str,
                    "top": top_list,
                }
            )

        traj_payload.append(
            {
                "step": int(step_idx),
                "token_ids": [int(t) for t in ids],
                "alive_mask": alive_mask,
                "positions": positions_payload,
            }
        )

    return {
        "prompt": prompt,
        "max_new_tokens": int(max_new_tokens),
        "steps": int(steps),
        "trajectory": traj_payload,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="IOI-based diffusion logit lens for Dream diffusion language models."
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="Dream-org/Dream-v0-Instruct-7B",
        help="HF model id, e.g. Dream-org/Dream-v0-Instruct-7B or Dream-org/Dream-v0-Base-7B",
    )
    p.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="IOI dataset path produced by data/scripts/prepare_ioi.py (save_to_disk root).",
    )
    p.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use (default: test).",
    )
    p.add_argument(
        "--max_examples",
        type=int,
        default=128,
        help="Maximum number of IOI examples to process.",
    )
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
        help="Max new tokens for Dream diffusion_generate (controls generation length).",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=16,
        help="Number of diffusion steps.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.95,
        help="Sampling temperature.",
    )
    p.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling top-p.",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-k tokens to record per (step, position).",
    )
    p.add_argument(
        "--max_positions",
        type=int,
        default=8,
        help="Maximum number of positions per step to analyze (truncates sequence).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda | cpu (default: auto).",
    )
    p.add_argument(
        "--result",
        type=str,
        required=True,
        help="Output directory to save JSON results.",
    )
    p.add_argument(
        "--force_chat",
        action="store_true",
        help="Force using chat template even if model name does not contain 'instruct'.",
    )
    p.add_argument(
        "--force_plain",
        action="store_true",
        help="Force plain tokenization (no chat template) even if model seems Instruct-style.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = _select_device(args.device)

    model, tokenizer, config = _build_dream_model(args.model_name, device=device)

    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    ds = raw[args.split]

    num_total = len(ds)
    num_use = min(num_total, int(args.max_examples))
    text_key = _select_text_key(ds[0])

    # Decide whether to use chat template
    auto_chat = _is_chat_model(args.model_name)
    if args.force_chat:
        use_chat = True
    elif args.force_plain:
        use_chat = False
    else:
        use_chat = auto_chat

    results: Dict[str, Any] = {
        "mode": "dream_ddm",
        "model": args.model_name,
        "dataset_path": args.dataset_path,
        "split": args.split,
        "max_new_tokens": int(args.max_new_tokens),
        "steps": int(args.steps),
        "top_k": int(args.top_k),
        "max_positions": int(args.max_positions),
        "num_examples": int(num_use),
        "use_chat_template": bool(use_chat),
        "examples": [],
    }

    for idx in range(num_use):
        ex = ds[idx]
        text = ex[text_key]

        ex_payload = _run_dream_logitlens_for_prompt(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            model_name=args.model_name,
            prompt=text,
            max_new_tokens=args.max_new_tokens,
            steps=args.steps,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_positions=args.max_positions,
            use_chat_template=use_chat,
        )
        ex_payload["index"] = int(idx)
        ex_payload["text"] = text

        results["examples"].append(ex_payload)

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, "ioi_logit_lens_dream.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[ioi_logit_lens_dream] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()


