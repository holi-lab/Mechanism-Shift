from __future__ import annotations

"""
IOI-style diffusion logit lens for DiffuGem-based discrete diffusion LLMs
(e.g. diffusionfamily/diffullama).

For each IOI example text, we:
- Use it as a prefix prompt for the discrete diffusion sampler.
- Run diffusion sampling for a fixed number of steps (e.g., 16) and sequence length (gen_len).
- At every diffusion step, take the masked input x_t (with [MASK] tokens) and:
  - Identify all positions that are not the mask token (i.e., currently "alive" tokens).
  - Run the denoiser once on x_t to get logits.
  - Record a logit lens (top-k tokens) for every alive position.

This gives a JSON of shape:
{
  "mode": "ddm",
  "model": "<hf_id>",
  "dataset_path": "<ioi_save_to_disk_root>",
  "split": "test",
  "gen_len": 8,
  "diffusion_steps": 16,
  "top_k": 10,
  "num_examples": N,
  "examples": [
    {
      "index": 0,
      "text": "<ioi sentence>",
      "steps": [
        {
          "step": 0,
          "token_ids": [...],      # x_t token ids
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

NOTE:
- This does *not* require modifying DiffuGem; we rely on its `generate_samples` helper
  and use the optional `xt_trajectory` logging to recover x_t at each step.
- We treat "alive" tokens as those whose id is not equal to the tokenizer's `mask_token_id`.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch
from datasets import load_from_disk
from transformers import AutoConfig, AutoTokenizer


def _repo_root() -> Path:
    """
    Resolve repository root from this file location.

    This script lives at:
      <repo_root>/analysis/logit-lens/ioi_logit_lens_ddm.py
    so repo_root is `parents[2]`:
      parents[0] = analysis/logit-lens
      parents[1] = analysis
      parents[2] = <repo_root>
    """
    return Path(__file__).resolve().parents[3]


def _add_diffugem_to_syspath() -> Path:
    repo_root = _repo_root()
    diffugem_dir = repo_root / "model-pretraining" / "DiffuGem"
    if not diffugem_dir.exists():
        raise FileNotFoundError(
            f"Expected DiffuGem directory at {diffugem_dir}, but it does not exist. "
            "Make sure `model-pretraining/DiffuGem` is present in this repo clone."
        )
    if str(diffugem_dir) not in sys.path:
        sys.path.append(str(diffugem_dir))
    return diffugem_dir


def _select_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _select_text_key(example: Dict[str, Any]) -> str:
    if "ioi_sentences" in example:
        return "ioi_sentences"
    if "text" in example:
        return "text"
    for k, v in example.items():
        if isinstance(v, str):
            return k
    raise KeyError("Could not find a text field (e.g., 'ioi_sentences' or 'text') in the dataset example.")


def _build_ddm_model(
    model_name: str,
    device: torch.device,
):
    """
    Construct a DiscreteDiffusionModel for diffullama-style checkpoints.

    Mirrors circuit-finding/ddm_trajectory.py:_build_ddm_model for the diffullama branch.
    """
    _add_diffugem_to_syspath()
    from model import DiscreteDiffusionModel  # type: ignore

    config = AutoConfig.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # For diffullama, we wrap an explicit backbone CausalLM.
    # IMPORTANT:
    # - Use a single-device load (no device_map="auto") to avoid Accelerate sharding
    #   which can put rotary_emb / position_ids on different GPUs and break bmm().
    # - Stay in float32 to avoid bf16 + torch.triu attention-mask issues.
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
    ).to(device)

    ddm = DiscreteDiffusionModel(
        model=base,
        config=config,
        tokenizer=tokenizer,
        device=str(device),
    )
    ddm = ddm.to(device)
    ddm.eval()
    return ddm, tokenizer, config


def _run_ddm_logitlens_for_prompt(
    ddm,
    tokenizer,
    device: torch.device,
    prompt: str,
    gen_len: int,
    diffusion_steps: int,
    logits_temp: float,
    topp_temp: float,
    top_k: int,
    max_positions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run DDM sampling for a single prompt and compute logit-lens for each
    alive token at every diffusion step using x_t (masked input).
    """
    from model import generate_samples  # type: ignore

    device_str = str(device)
    gen_len = int(gen_len)

    # Build prefix ids (BOS + encoded prompt), clamp to leave at least 1 free slot.
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "eos_token_id", None)
    if bos_id is None:
        bos_id = tokenizer.pad_token_id or 0

    prefix_ids = [bos_id] + tokenizer.encode(prompt)
    if len(prefix_ids) > gen_len - 1:
        prefix_ids = prefix_ids[: gen_len - 1]
    src_mask_list = [1] * len(prefix_ids) + [0] * (gen_len - len(prefix_ids))
    x0 = prefix_ids + [0] * (gen_len - len(prefix_ids))

    inputs = {
        "input_ids": torch.tensor([x0], device=device, dtype=torch.long),
        "src_mask": torch.tensor([src_mask_list], device=device, dtype=torch.long),
    }

    # Diffusion args with x_t trajectory logging.
    diff_args = SimpleNamespace(
        shift=True,
        diffusion_steps=int(diffusion_steps),
        logits_temp=float(logits_temp),
        topp_temp=float(topp_temp),
        record_xt=True,
        xt_trajectory=[],
    )

    _ = generate_samples(ddm, diff_args, tokenizer, inputs, verbose=False)

    # Mask token id (DiffuGem uses tokenizer.mask_token_id)
    mask_token_id = int(getattr(tokenizer, "mask_token_id", -1))
    if mask_token_id < 0:
        raise RuntimeError("Tokenizer does not define mask_token_id; required for identifying alive tokens.")

    steps_payload: List[Dict[str, Any]] = []

    for step_idx, xt_ids in enumerate(getattr(diff_args, "xt_trajectory", [])):
        # xt_ids: List[int] token ids at this step (masked positions use mask_token_id)
        ids_tensor = torch.tensor([xt_ids], device=device, dtype=torch.long)

        # Forward through DDM denoiser to get logits over vocab.
        logits = ddm(
            ids_tensor,
            attention_mask=None,
            output_hidden_states=False,
        )  # [1, seq, vocab]
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logits = logits[0]  # [seq, vocab]

        alive_mask = [(1 if tid != mask_token_id else 0) for tid in xt_ids]
        positions_payload: List[Dict[str, Any]] = []

        seq_limit = len(xt_ids)
        if max_positions is not None:
            seq_limit = min(seq_limit, int(max_positions))

        for pos in range(seq_limit):
            tok_id = int(xt_ids[pos])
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

        steps_payload.append(
            {
                "step": int(step_idx),
                "token_ids": [int(t) for t in xt_ids],
                "alive_mask": alive_mask,
                "positions": positions_payload,
            }
        )

    return {
        "prompt": prompt,
        "gen_len": gen_len,
        "diffusion_steps": int(diffusion_steps),
        "steps": steps_payload,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="IOI-based diffusion logit lens for DiffuGem DDM models (e.g., diffusionfamily/diffullama)."
    )
    p.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HF model id, e.g. diffusionfamily/diffullama",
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
        "--gen_len",
        type=int,
        default=8,
        help="Sequence length for diffusion generation (tokens).",
    )
    p.add_argument(
        "--diffusion_steps",
        type=int,
        default=16,
        help="Number of diffusion steps.",
    )
    p.add_argument(
        "--logits_temp",
        type=float,
        default=0.95,
        help="Logits temperature used in the sampler (must match DDM config if you want exact trajectories).",
    )
    p.add_argument(
        "--topp_temp",
        type=float,
        default=0.9,
        help="Top-p temperature for nucleus sampling in the sampler.",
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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = _select_device(args.device)

    ddm, tokenizer, _config = _build_ddm_model(args.model_name, device=device)

    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    ds = raw[args.split]

    num_total = len(ds)
    num_use = min(num_total, int(args.max_examples))
    text_key = _select_text_key(ds[0])

    results: Dict[str, Any] = {
        "mode": "ddm",
        "model": args.model_name,
        "dataset_path": args.dataset_path,
        "split": args.split,
        "gen_len": int(args.gen_len),
        "diffusion_steps": int(args.diffusion_steps),
        "top_k": int(args.top_k),
        "max_positions": int(args.max_positions),
        "num_examples": int(num_use),
        "examples": [],
    }

    for idx in range(num_use):
        ex = ds[idx]
        text = ex[text_key]

        ex_payload = _run_ddm_logitlens_for_prompt(
            ddm=ddm,
            tokenizer=tokenizer,
            device=device,
            prompt=text,
            gen_len=args.gen_len,
            diffusion_steps=args.diffusion_steps,
            logits_temp=args.logits_temp,
            topp_temp=args.topp_temp,
            top_k=args.top_k,
            max_positions=args.max_positions,
        )
        ex_payload["index"] = int(idx)
        ex_payload["text"] = text

        results["examples"].append(ex_payload)

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, "ioi_logit_lens_ddm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[ioi_logit_lens_ddm] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()


