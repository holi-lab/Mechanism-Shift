from __future__ import annotations

"""
IOI-style neuron activations for Dream diffusion language models.

각 IOI 예제에 대해:
- DreamModel.diffusion_generate(..., output_history=True) 로 diffusion trajectory 를 얻고,
- 매 diffusion step 에서 토큰 시퀀스를 꺼낸 뒤,
- mask 가 아닌(alive) 토큰 위치에 대해, 지정한 레이어/뉴런의 activation 을 기록한다.

출력 JSON 구조(요약):
{
  "mode": "dream_ddm_neuron",
  "model": "<hf_id>",
  "dataset_path": "<ioi_save_to_disk_root>",
  "split": "test",
  "max_new_tokens": 8,
  "steps": 16,
  "layers": [int, ...],
  "neurons": [int, ...],
  "max_positions": 8,
  "num_examples": N,
  "use_chat_template": bool,
  "examples": [
    {
      "index": 0,
      "text": "<ioi sentence>",
      "prompt": "<ioi sentence>",
      "max_new_tokens": 8,
      "steps": 16,
      "trajectory": [
        {
          "step": 0,
          "token_ids": [...],
          "alive_mask": [...],
          "positions": [
            {
              "position": int,
              "token_id": int,
              "token": "<str>",
              "layers": [
                {
                  "layer_index": int,
                  "neurons": [
                    { "neuron_index": int, "activation": float },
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
# (mirrors implementation in analysis/logit-lens/ioi_logit_lens_dream.py)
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

        This is not optimized, but is sufficient for offline analysis.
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
    간단 휴리스틱: 이름에 'instruct' 가 들어가면 chat 모델로 취급.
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
    Dream Instruct 스타일 모델에 대해 chat template 을 사용하는 입력 준비.
    """
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    )
    input_ids = inputs["input_ids"].to(device=device)
    # Dream 모델의 self-attention 은 torch.nn.functional.scaled_dot_product_attention 을 사용하며,
    # 이때 attn_mask 의 dtype 이 bool 또는 float (또는 query 와 동일한 dtype) 이어야 한다.
    # tokenizer 가 돌려주는 기본 mask 는 long 이므로 여기서 bool 로 변환해 둔다.
    attention_mask = inputs["attention_mask"].to(device=device).to(dtype=torch.bool)
    return input_ids, attention_mask


def _prepare_inputs_plain(
    tokenizer,
    prompt: str,
    device: torch.device,
):
    """
    일반(non-chat) 토크나이즈.
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device=device)
    # 위와 동일하게 attention_mask 를 bool dtype 으로 맞춰 준다.
    attention_mask = inputs["attention_mask"].to(device=device).to(dtype=torch.bool)
    return input_ids, attention_mask


def _build_dream_model(
    model_name: str,
    device: torch.device,
):
    """
    Dream diffusion LLM 로드.
    analysis/logit-lens/ioi_logit_lens_dream.py 와 동일한 정책을 따른다.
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
    DreamModel.diffusion_generate 로 per-step token trajectory 를 얻는다.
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
        "mode": "dream_ddm_neuron",
        "model_name": model_name,
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "steps": steps,
        "temperature": temperature,
        "top_p": top_p,
        "final_text": final_text,
        "trajectory_tokens": traj_tokens,
    }


@torch.no_grad()
def _run_dream_neuron_for_prompt(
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
    top_k_dummy: int,  # 유지용(미사용), logit-lens 와 인터페이스 맞추기용
    max_positions: int,
    use_chat_template: bool,
    layer_indices: List[int],
    neurons: List[int],
) -> Dict[str, Any]:
    """
    한 IOI 프롬프트에 대해:
    - Dream diffusion_generate 로 step별 토큰 시퀀스를 얻고,
    - 각 step, alive token 에 대해 지정한 레이어/뉴런 activation 을 기록한다.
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

    mask_token_id = int(getattr(config, "mask_token_id", getattr(tokenizer, "mask_token_id", -1)))
    if mask_token_id < 0:
        raise RuntimeError("mask_token_id not found in Dream config/tokenizer; cannot detect alive tokens.")

    trajectory_tokens: List[List[int]] = traj_info["trajectory_tokens"]
    traj_payload: List[Dict[str, Any]] = []

    for step_idx, ids in enumerate(trajectory_tokens):
        ids_tensor = torch.tensor([ids], device=device, dtype=torch.long)
        # Dream 의 scaled_dot_product_attention 규약에 맞게 bool 마스크를 사용한다.
        attn_mask = torch.ones_like(ids_tensor, device=device, dtype=torch.bool)

        out = model(
            input_ids=ids_tensor,
            attention_mask=attn_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = getattr(out, "hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("Dream model output does not contain hidden_states; cannot log neuron activations.")

        alive_mask = [(1 if tid != mask_token_id else 0) for tid in ids]
        positions_payload: List[Dict[str, Any]] = []

        seq_limit = min(len(ids), int(max_positions))

        for pos in range(seq_limit):
            tok_id = int(ids[pos])
            if tok_id == mask_token_id:
                continue
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=False)

            layers_payload: List[Dict[str, Any]] = []
            for li in layer_indices:
                if not (0 <= li < len(hidden_states)):
                    continue
                hs = hidden_states[li]  # [batch, seq, hidden]
                if hs.dim() != 3 or hs.size(0) != 1:
                    continue
                vec = hs[0, pos]  # [hidden]
                hidden_dim = vec.shape[-1]

                neuron_entries: List[Dict[str, Any]] = []
                for n_idx in neurons:
                    if 0 <= n_idx < hidden_dim:
                        act = float(vec[n_idx].item())
                        neuron_entries.append(
                            {
                                "neuron_index": int(n_idx),
                                "activation": act,
                            }
                        )

                layers_payload.append(
                    {
                        "layer_index": int(li),
                        "neurons": neuron_entries,
                    }
                )

            positions_payload.append(
                {
                    "position": pos,
                    "token_id": tok_id,
                    "token": tok_str,
                    "layers": layers_payload,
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
        description="IOI-based diffusion neuron activations for Dream diffusion language models."
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="Dream-org/Dream-v0-Base-7B",
        help="HF model id, e.g. Dream-org/Dream-v0-Base-7B or Dream-org/Dream-v0-Instruct-7B",
    )
    p.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Task dataset path (save_to_disk root).",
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
        default=32,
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
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Indices into hidden_states to analyze; if omitted, use 1..N-1 (exclude embeddings at 0).",
    )
    p.add_argument(
        "--neurons",
        nargs="+",
        type=int,
        default=None,
        help="Neuron indices (within the hidden dimension) to analyze for each layer. "
        "If omitted, use all neurons 0..hidden_dim-1.",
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
        "--task_name",
        type=str,
        default="ioi",
        help="Task name used in output metadata/filename.",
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
    task_name = str(getattr(args, "task_name", "ioi"))
    device = _select_device(args.device)

    model, tokenizer, config = _build_dream_model(args.model_name, device=device)

    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    ds = raw[args.split]

    num_total = len(ds)
    num_use = min(num_total, int(args.max_examples))
    text_key = _select_text_key(ds[0])

    # chat template 사용 여부 결정
    auto_chat = _is_chat_model(args.model_name)
    if args.force_chat:
        use_chat = True
    elif args.force_plain:
        use_chat = False
    else:
        use_chat = auto_chat

    # hidden_states 길이 추론용 더미 forward
    dummy_ids, dummy_mask = _prepare_inputs_plain(tokenizer, "Hello", device)
    dummy_out = model(
        input_ids=dummy_ids,
        attention_mask=dummy_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    dummy_hs = getattr(dummy_out, "hidden_states", None)
    if dummy_hs is None:
        raise RuntimeError("Dream model did not return hidden_states on dummy forward.")
    num_hidden = len(dummy_hs)

    if args.layers:
        layer_indices = [i for i in args.layers if 0 <= i < num_hidden]
    else:
        layer_indices = list(range(1, num_hidden))  # 0 = embeddings

    # 뉴런 인덱스: 명시된 경우 해당 인덱스만, 없으면 hidden_dim 전체 사용
    if args.neurons is not None and len(args.neurons) > 0:
        neurons = [int(n) for n in args.neurons]
    else:
        last_hs = dummy_hs[-1]
        hidden_dim = last_hs.shape[-1]
        neurons = list(range(hidden_dim))

    meta: Dict[str, Any] = {
        "mode": "dream_ddm_neuron",
        "task_name": task_name,
        "model": args.model_name,
        "dataset_path": args.dataset_path,
        "split": args.split,
        "max_new_tokens": int(args.max_new_tokens),
        "steps": int(args.steps),
        "layers": layer_indices,
        "neurons": neurons,
        "max_positions": int(args.max_positions),
        "num_examples": int(num_use),
        "use_chat_template": bool(use_chat),
    }

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, f"{task_name}_neuron_activations_dream.json")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{\n")
        meta_items = list(meta.items())
        for i, (k, v) in enumerate(meta_items):
            f.write(f'  "{k}": ')
            json.dump(v, f, ensure_ascii=False)
            f.write(",\n")
        f.write('  "examples": [\n')

        first = True
        for idx in range(num_use):
            ex = ds[idx]
            text = ex[text_key]

            ex_payload = _run_dream_neuron_for_prompt(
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
                top_k_dummy=0,
                max_positions=args.max_positions,
                use_chat_template=use_chat,
                layer_indices=layer_indices,
                neurons=neurons,
            )
            ex_payload["index"] = int(idx)
            ex_payload["text"] = text

            if not first:
                f.write(",\n")
            f.write("    ")
            json.dump(ex_payload, f, ensure_ascii=False)
            first = False

            if (idx + 1) % 10 == 0:
                print(f"[{task_name}-neuron-dream] processed {idx + 1}/{num_use} examples")

        f.write("\n  ]\n}\n")

    print(f"[{task_name}-neuron-dream] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()


