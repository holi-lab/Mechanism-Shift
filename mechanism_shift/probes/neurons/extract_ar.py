from __future__ import annotations

"""
IOI dataset 기반으로 AR CausalLM (Qwen / LLaMA / diffullama-AR 등)에 대해
지정한 레이어·뉴런의 per-token activation 을 JSON 으로 저장하는 스크립트.

- IOI 데이터 형식은 `data/scripts/prepare_ioi.py` / `circuit-finding/data/datasets/ioi/...` 과 동일.
- logit-lens 와 달리, 여기서는 logits 이 아니라 hidden_states 의 특정 뉴런 값만 기록한다.
"""

import argparse
import json
import os
from typing import Dict, List, Any, Optional

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def select_dtype(precision: str) -> torch.dtype:
    if precision == "auto":
        if torch.cuda.is_available():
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


def _select_text_key(example: Dict[str, Any]) -> str:
    """
    IOI 데이터셋에서 텍스트가 들어 있는 컬럼 이름을 추론한다.

    우선순위: 'ioi_sentences' > 'text' > 첫 번째 string 필드.
    """
    if "ioi_sentences" in example:
        return "ioi_sentences"
    if "text" in example:
        return "text"
    for k, v in example.items():
        if isinstance(v, str):
            return k
    raise KeyError("Could not find a text field (e.g., 'ioi_sentences' or 'text') in the dataset example.")


@torch.no_grad()
def collect_neuron_activations_for_prompt(
    model,
    tokenizer,
    prompt: str,
    layers: List[int],
    neurons: List[int],
    max_seq_length: int,
):
    """
    한 개 프롬프트에 대해 지정한 레이어/뉴런의 per-token activation 을 수집한다.

    - 토크나이즈는 IOI 와 맞추기 위해 max_length 고정, padding='max_length', truncation=True 사용.
    """
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=max_seq_length,
        padding="max_length",
        truncation=True,
    )
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden_states: List[torch.Tensor] = list(outputs.hidden_states)  # 각 원소: [1, seq, hidden]

    token_ids = input_ids[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids, skip_special_tokens=False)
    attn = attention_mask[0].tolist()
    seq_len = int(sum(attn))  # non-pad 토큰 개수 (참고용)

    max_index = len(hidden_states) - 1
    valid_layers = [i for i in layers if 0 <= i <= max_index]

    results_layers: List[Dict[str, Any]] = []
    for layer_idx in valid_layers:
        hs = hidden_states[layer_idx].squeeze(0)  # [seq, hidden]
        seq, hidden_dim = hs.shape

        valid_neurons = [n for n in neurons if 0 <= n < hidden_dim]
        neuron_entries: List[Dict[str, Any]] = []
        for n_idx in valid_neurons:
            acts = hs[:, n_idx].detach().cpu().tolist()  # [seq]
            neuron_entries.append(
                {
                    "neuron_index": int(n_idx),
                    "activations": acts,
                }
            )

        results_layers.append(
            {
                "layer_index": int(layer_idx),
                "neurons": neuron_entries,
            }
        )

    return {
        "prompt": prompt,
        "tokens": tokens,
        "token_ids": token_ids,
        "attention_mask": attn,
        "effective_seq_len": seq_len,
        "layers": results_layers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IOI dataset-based neuron activations for AR CausalLM models.",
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
        help="Path to task dataset (save_to_disk root).",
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
        "--task_name",
        type=str,
        default="ioi",
        help="Task name used in output metadata/filename.",
    )
    parser.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Specific hidden_states indices to analyze; if omitted, use 1..N-1 (exclude embeddings at 0).",
    )
    parser.add_argument(
        "--neurons",
        nargs="+",
        type=int,
        default=None,
        help="Neuron indices (within the hidden dimension) to analyze for each layer. "
        "If omitted, use all neurons 0..hidden_dim-1.",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=64,
        help="Maximum number of dataset examples to process (for speed/memory).",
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


def main() -> None:
    args = parse_args()

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, f"{args.task_name}_neuron_activations_ar.json")

    device = select_device(args.device)
    dtype = select_dtype(args.precision)
    if dtype == torch.bfloat16:
        # 일부 CUDA 스택에서 bf16 마스크 관련 이슈가 있으므로, 필요시 fp16 으로 다운그레이드
        dtype = torch.float16

    # 1) IOI 데이터셋 로드
    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    dataset = raw[args.split]
    num_total = len(dataset)
    num_use = min(num_total, int(args.max_examples))

    text_key = _select_text_key(dataset[0])

    # 2) 토크나이저 / 모델 로드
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

    # 3) 레이어 인덱스 결정 (hidden_states 길이 기준)
    dummy = tokenizer("Hello", return_tensors="pt")
    dummy = {k: v.to(next(model.parameters()).device) for k, v in dummy.items()}
    dummy_out = model(**dummy, output_hidden_states=True, use_cache=False)
    num_hidden = len(dummy_out.hidden_states)

    if args.layers:
        layer_indices = [i for i in args.layers if 0 <= i < num_hidden]
    else:
        layer_indices = list(range(1, num_hidden))  # 0 = embeddings

    # 뉴런 인덱스 결정: 명시된 경우 해당 인덱스만, 아니면 hidden_dim 전체 사용
    if args.neurons is not None and len(args.neurons) > 0:
        neurons = [int(n) for n in args.neurons]
    else:
        # 더미 forward 에서 마지막 hidden state 의 차원을 기준으로 hidden_dim 추론
        last_hs = dummy_out.hidden_states[-1]
        hidden_dim = last_hs.shape[-1]
        neurons = list(range(hidden_dim))

    results: Dict[str, Any] = {
        "mode": "ar_neuron",
        "task_name": args.task_name,
        "model": args.model,
        "dataset_path": args.dataset_path,
        "split": args.split,
        "max_seq_length": int(args.max_seq_length),
        "layers": layer_indices,
        "neurons": neurons,
        "num_examples": int(num_use),
        "examples": [],
    }

    # 4) IOI 예제별로 뉴런 activation 수집
    for idx in range(num_use):
        ex = dataset[idx]
        text = ex[text_key]

        ex_result = collect_neuron_activations_for_prompt(
            model=model,
            tokenizer=tokenizer,
            prompt=text,
            layers=layer_indices,
            neurons=neurons,
            max_seq_length=int(args.max_seq_length),
        )

        results["examples"].append(
            {
                "index": int(idx),
                "text": text,
                **ex_result,
            }
        )

        if (idx + 1) % 20 == 0:
            print(f"[ioi-neuron-ar] processed {idx + 1}/{num_use} examples")

    # 5) 저장
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[{args.task_name}-neuron-ar] Saved neuron activations to: {out_path}")


if __name__ == "__main__":
    main()


