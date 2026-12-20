import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a logit lens over hidden states using the model's final norm and lm_head."
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="HF model id or local path to model weights (AutoModelForCausalLM compatible).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt to analyze. If not provided, use --prompt_file or a default prompt.",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Path to a text file containing the prompt.",
    )
    parser.add_argument(
        "--result",
        required=True,
        type=str,
        help="Output directory to save JSON and image results.",
    )
    parser.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Specific layer indices to analyze (0-based on hidden_states; 0 is embeddings). If omitted, analyze all transformer layers.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-k tokens per layer for JSON and visualization union.",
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
    parser.add_argument(
        "--heatmap_max_tokens",
        type=int,
        default=50,
        help="Maximum number of distinct tokens to display in the heatmap (union of per-layer top_k).",
    )
    return parser.parse_args()


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def select_dtype(precision: str):
    if precision == "auto":
        if torch.cuda.is_available():
            # Prefer bf16 on modern GPUs if available
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def read_prompt(prompt: Optional[str], prompt_file: Optional[str]) -> str:
    if prompt is not None:
        return prompt
    if prompt_file is not None:
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return "Hello, world!"


def get_lm_head(model) -> torch.nn.Module:
    # Common path for CausalLM models
    if hasattr(model, "lm_head") and isinstance(model.lm_head, torch.nn.Module):
        return model.lm_head
    # Fallback to output embeddings accessor
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        lm = get_out()
        if isinstance(lm, torch.nn.Module):
            return lm
    raise RuntimeError("Could not locate lm_head / output embeddings module on the model.")


def get_final_norm_module(model) -> Optional[torch.nn.Module]:
    """
    Try several common attribute paths for the final normalization module across popular architectures.
    Returns a module or None (identity) if not found.
    """
    candidate_paths = [
        # GPT-2 / GPT-NeoX-like
        "transformer.ln_f",
        # LLaMA/Gemma/Mistral-like (transformers>=4.40)
        "model.norm",
        # Some GPT-NeoX variants
        "gpt_neox.final_layer_norm",
        # MPT-like
        "transformer.norm_f",
        # Falcon-like
        "transformer.ln_f",
    ]
    for path in candidate_paths:
        node = model
        ok = True
        for attr in path.split("."):
            if hasattr(node, attr):
                node = getattr(node, attr)
            else:
                ok = False
                break
        if ok and isinstance(node, torch.nn.Module):
            return node
    return None


@torch.no_grad()
def compute_layer_logits_for_last_token(
    hidden_states: List[torch.Tensor],
    final_norm: Optional[torch.nn.Module],
    lm_head: torch.nn.Module,
) -> List[torch.Tensor]:
    """
    For each layer's hidden state, apply final_norm (if present) and project to logits via lm_head.
    Uses the last token position only.
    Returns a list of tensors [num_layers x vocab_size] (one per layer considered).
    """
    layer_logits: List[torch.Tensor] = []
    # hidden_states[0] is embeddings; [1..] are layer outputs; include them all except maybe final if user chooses.
    for hs in hidden_states:
        # hs: [batch, seq, hidden]
        if final_norm is not None:
            try:
                hs = final_norm(hs)
            except Exception:
                # In case the norm module expects a different call signature
                pass
        last_h = hs[:, -1, :]  # [batch, hidden]
        logits = lm_head(last_h)  # [batch, vocab]
        layer_logits.append(logits.squeeze(0))
    return layer_logits


def build_union_top_tokens(
    per_layer_topk_token_ids: List[List[int]],
    limit: int,
) -> List[int]:
    """
    Build a union of token ids from per-layer top-k lists, capped at 'limit' unique tokens.
    """
    union: List[int] = []
    for token_ids in per_layer_topk_token_ids:
        for tid in token_ids:
            if tid not in union:
                union.append(tid)
                if len(union) >= limit:
                    return union
    return union


def save_json(
    path: str,
    prompt: str,
    tokenizer,
    per_layer_top: List[List[Tuple[int, float, float]]],
) -> None:
    """
    per_layer_top: list over layers -> list of (token_id, logit, prob)
    """
    data: Dict = {
        "prompt": prompt,
        "layers": [],
    }
    for layer_idx, top_list in enumerate(per_layer_top):
        layer_entry = {
            "layer_index": layer_idx,
            "top_tokens": [
                {
                    "token_id": int(tid),
                    "token": tokenizer.decode([int(tid)], skip_special_tokens=False),
                    "logit": float(logit),
                    "prob": float(prob),
                }
                for (tid, logit, prob) in top_list
            ],
        }
        data["layers"].append(layer_entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_heatmap_image(
    path: str,
    tokenizer,
    union_token_ids: List[int],
    per_layer_probs_on_union: torch.Tensor,
) -> None:
    """
    per_layer_probs_on_union: [num_layers, num_union_tokens]
    """
    # Token labels (may be long; keep concise)
    token_labels = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in union_token_ids]
    # Replace newlines for readability
    token_labels = [s.replace("\n", "\\n") for s in token_labels]

    plt.figure(figsize=(min(24, max(10, len(union_token_ids) * 0.6)), 0.4 * per_layer_probs_on_union.shape[0] + 4))
    ax = plt.gca()
    im = ax.imshow(per_layer_probs_on_union.cpu().numpy(), aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_xlabel("Tokens (union of per-layer top-k)")
    ax.set_ylabel("Layer index (hidden_states order)")
    ax.set_xticks(range(len(token_labels)))
    ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(per_layer_probs_on_union.shape[0]))
    ax.set_yticklabels([str(i) for i in range(per_layer_probs_on_union.shape[0])], fontsize=8)
    cbar = plt.colorbar(im)
    cbar.set_label("Probability", rotation=270, labelpad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()

    # Prepare output directory
    os.makedirs(args.result, exist_ok=True)
    json_out = os.path.join(args.result, "logit_lens.json")
    img_out = os.path.join(args.result, "logit_lens_heatmap.png")

    prompt = read_prompt(args.prompt, args.prompt_file)
    device = select_device(args.device)
    dtype = select_dtype(args.precision)

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        # Set pad token if missing to avoid warnings on generation-like flows
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    # Find final norm and lm_head
    lm_head = get_lm_head(model)
    final_norm = get_final_norm_module(model)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
        hidden_states: List[torch.Tensor] = list(outputs.hidden_states)  # each: [1, seq, hidden]

    # Determine which layers to use: by default, exclude embeddings (0) and include all transformer layers.
    layer_indices: List[int]
    if args.layers is not None and len(args.layers) > 0:
        # Filter valid range
        layer_indices = [i for i in args.layers if 0 <= i < len(hidden_states)]
    else:
        # 1..N-1 (exclude embeddings-only at 0)
        layer_indices = list(range(1, len(hidden_states)))

    selected_hidden = [hidden_states[i] for i in layer_indices]

    per_layer_logits = compute_layer_logits_for_last_token(
        hidden_states=selected_hidden,
        final_norm=final_norm,
        lm_head=lm_head,
    )  # list of [vocab]

    # Convert logits to probabilities (softmax)
    per_layer_probs: List[torch.Tensor] = [torch.softmax(l, dim=-1) for l in per_layer_logits]

    # Gather per-layer top-k for JSON
    per_layer_top_for_json: List[List[Tuple[int, float, float]]] = []
    per_layer_topk_token_ids: List[List[int]] = []
    for probs, logits in zip(per_layer_probs, per_layer_logits):
        k = min(args.top_k, probs.shape[-1])
        top_probs, top_idx = torch.topk(probs, k=k, dim=-1)
        # align logits for the same top indices
        top_logits = logits[top_idx]
        top_tuples = [(int(idx), float(logit), float(prob)) for idx, logit, prob in zip(top_idx, top_logits, top_probs)]
        per_layer_top_for_json.append(top_tuples)
        per_layer_topk_token_ids.append([int(i) for i in top_idx])

    # Save JSON
    save_json(json_out, prompt, tokenizer, per_layer_top_for_json)

    # Build union token set for heatmap and construct [num_layers, num_union_tokens] probabilities
    union_token_ids = build_union_top_tokens(per_layer_topk_token_ids, limit=max(args.top_k, args.heatmap_max_tokens))
    if len(union_token_ids) > args.heatmap_max_tokens:
        union_token_ids = union_token_ids[: args.heatmap_max_tokens]

    # Create a tensor of probabilities for the union tokens
    probs_on_union = []
    for probs in per_layer_probs:
        probs_on_union.append(probs[union_token_ids].unsqueeze(0))
    per_layer_probs_on_union = torch.cat(probs_on_union, dim=0)  # [num_layers, num_union_tokens]

    # Save heatmap image
    save_heatmap_image(img_out, tokenizer, union_token_ids, per_layer_probs_on_union)

    # Simple console message
    print(f"Saved JSON to: {json_out}")
    print(f"Saved heatmap image to: {img_out}")


if __name__ == "__main__":
    main()


