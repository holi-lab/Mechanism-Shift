from __future__ import annotations

"""
Countdown 태스크 기반 DiffuGem DDM (예: diffusionfamily/diffullama) per-layer
logit lens 스크립트.

- 데이터셋: HuggingFace `predibase/countdown`
- 각 예제의 countdown `prompt` 를 prefix 로 사용해 discrete diffusion 샘플링을 수행하고,
- 매 diffusion step 에 대해:
    * 현재 masked input x_t (토큰 시퀀스) 를 가져와
    * DDM denoiser (LLaMA backbone) 를 한 번 forward
    * 각 alive 토큰 위치에 대해
        - resid_in
        - per-layer: attn.sum, mlp, resid_out
      을 unembedding( lm_head )으로 투영해 top-k logit-lens를 기록합니다.

구현은 `ioi_logit_lens_ddm_components.py` 에 정의된
  - `_build_ddm_model`
  - `_run_ddm_components_for_prompt`
를 countdown 프롬프트에 재사용하는 thin wrapper 입니다.
"""

import argparse
import json
import os
from typing import Any, Dict, List

from datasets import load_dataset, load_from_disk  # type: ignore

import ioi_logit_lens_ddm_components as ioi_ddm  # 같은 디렉터리 내 모듈


def _format_countdown(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    `circuit-finding/data/datasets/countdown.py` 와 동일한 방식으로
    countdown 예제를 prompt / label 형식으로 변환합니다.
    """
    nums = row["nums"]
    target = row["target"]
    all_numbers = nums + [target]
    input_str = ",".join(map(str, all_numbers))
    prompt = (
        f"Given {len(all_numbers)} numbers, use +-*/ to operate over the first "
        f"{len(nums)} numbers to achieve the last number.\n"
        f"Input: {input_str}\n"
        f"Output:"
    )
    return {
        "prompt": prompt,
        "label": str(target),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Countdown-based diffusion logit lens for DiffuGem DDM models (e.g., diffusionfamily/diffullama)."
    )
    p.add_argument(
        "--dataset_path",
        type=str,
        default="predibase/countdown",
        help=(
            "Path to HF countdown dataset (load_from_disk). "
            "If left as 'predibase/countdown', will use HF Hub dataset instead."
        ),
    )
    p.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HF model id, e.g. diffusionfamily/diffullama",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        help="Countdown split to use (default: train).",
    )
    p.add_argument(
        "--max_examples",
        type=int,
        default=200,
        help="Maximum number of countdown examples to process.",
    )
    p.add_argument(
        "--gen_len",
        type=int,
        default=8,
        help=(
            "(Deprecated for countdown DDM components) Total sequence length. "
            "Effective length is len(BOS+prompt) + max_new_tokens."
        ),
    )
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
        help=(
            "Number of generation slots after the prompt. "
            "Effective per-example length is len(BOS+prompt) + max_new_tokens."
        ),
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
        help="Logits temperature used in the sampler.",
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
        help="Top-k tokens to record per (component, position).",
    )
    p.add_argument(
        "--max_positions",
        type=int,
        default=8,
        help="Maximum number of positions per step to analyze (truncates sequence).",
    )
    p.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of layer indices to analyze. Default: all layers.",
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


def _prepare_countdown_prompts(
    split: str,
    max_examples: int,
    dataset_path: str,
) -> List[str]:
    """
    HF `predibase/countdown` 데이터셋에서 prompt 텍스트 리스트를 추출합니다.
    """
    # 1) 데이터셋 로드: 기본값은 HF Hub `predibase/countdown`,
    #    그렇지 않으면 local HF dataset (load_from_disk) 사용.
    if dataset_path == "predibase/countdown":
        raw = load_dataset("predibase/countdown")
    else:
        raw = load_from_disk(dataset_path)

    if split not in raw:
        raise KeyError(f"Split '{split}' not found in dataset at {dataset_path!r}.")
    ds = raw[split]
    ds = ds.map(_format_countdown)

    num_total = len(ds)
    num_use = min(num_total, int(max_examples))

    texts: List[str] = []
    for i in range(num_use):
        ex = ds[i]
        texts.append(ex["prompt"])
    return texts


def main() -> None:
    args = parse_args()
    device = ioi_ddm._select_device(args.device)

    ddm, tokenizer, _config = ioi_ddm._build_ddm_model(args.model_name, device=device)

    texts = _prepare_countdown_prompts(
        split=args.split,
        max_examples=args.max_examples,
        dataset_path=args.dataset_path,
    )
    num_use = len(texts)

    # DDM backbone 정보
    backbone = ddm.denoise_model
    if not hasattr(backbone, "layers"):
        raise AttributeError(
            "ddm.denoise_model has no `layers` attribute; expected a LLaMA-style backbone "
            "for per-layer component logging."
        )
    n_layers = len(backbone.layers)

    if args.layers is not None and len(args.layers) > 0:
        layer_indices = [i for i in args.layers if 0 <= i < n_layers]
    else:
        layer_indices = list(range(n_layers))

    results: Dict[str, Any] = {
        "mode": "ddm_components_countdown",
        "model": args.model_name,
        "dataset_name": args.dataset_path if args.dataset_path != "predibase/countdown" else "predibase/countdown",
        "split": args.split,
        # gen_len can vary per example; record max_new_tokens globally instead.
        "gen_len": None,
        "diffusion_steps": int(args.diffusion_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "top_k": int(args.top_k),
        "max_positions": int(args.max_positions),
        "num_layers": int(n_layers),
        "layers": layer_indices,
        "num_examples": int(num_use),
        "examples": [],
    }

    for idx, prompt in enumerate(texts):
        ex_payload = ioi_ddm._run_ddm_components_for_prompt(
            ddm=ddm,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            diffusion_steps=args.diffusion_steps,
            logits_temp=args.logits_temp,
            topp_temp=args.topp_temp,
            top_k=args.top_k,
            max_positions=args.max_positions,
            layer_indices=layer_indices,
        )
        ex_payload["index"] = int(idx)
        ex_payload["text"] = prompt
        results["examples"].append(ex_payload)

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, "countdown_logit_lens_ddm_components.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[countdown-logit-lens-ddm] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()



