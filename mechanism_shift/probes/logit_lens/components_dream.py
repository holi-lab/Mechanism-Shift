from __future__ import annotations

"""
Countdown 태스크 기반 Dream diffusion LLM per-head / per-MLP logit lens 스크립트.

- 데이터셋: HuggingFace `predibase/countdown`
- 각 예제의 countdown `prompt` 를 Dream diffusion 모델의 입력으로 사용하여
  IOI용 스크립트(`ioi_logit_lens_dream_components.py`)와 같은 방식으로:

  - diffusion step별 토큰 시퀀스 (x_t) / alive_mask
  - per-layer:
      - resid_in
      - attention sum
      - per-head attention output
      - mlp
      - resid_out

  에 대한 logit-lens top-k 분포를 계산합니다.

구현은:
  1) `datasets.load_dataset("predibase/countdown")` 로 countdown 데이터를 로드하고,
  2) `ioi_logit_lens_dream_components.run_dream_components` 를
     `dataset_path="predibase/countdown"` 인 것처럼 호출하되,
  3) 모듈 내부의 `load_from_disk` 를 countdown 전용 래퍼로 오버라이드하는 방식으로 구성되어 있습니다.
"""

import argparse
import json
import os
from typing import Any, Dict

from datasets import DatasetDict, load_dataset as hf_load_dataset  # type: ignore
from datasets import load_from_disk as hf_load_from_disk  # type: ignore

import ioi_logit_lens_dream_components as ioi_dream  # 같은 디렉터리 내 모듈


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Countdown-based per-head / per-MLP logit lens for Dream diffusion LLMs."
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
        default="Dream-org/Dream-v0-Base-7B",
        help="HF model id (Dream Base), e.g. Dream-org/Dream-v0-Base-7B",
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
        default=64,
        help="Maximum number of countdown examples to process (per run).",
    )
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=8,
        help="Max new tokens for Dream diffusion_generate.",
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
        help="Optional explicit list of layer indices to analyze (0-based). If omitted, all layers.",
    )
    p.add_argument(
        "--max_heads",
        type=int,
        default=8,
        help="Maximum number of heads per layer to analyze (starting from 0).",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-k tokens per component (resid/attn head/mlp/resid_out).",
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
        default="cuda",
        help="cuda | cpu (default: cuda).",
    )
    p.add_argument(
        "--result",
        type=str,
        required=True,
        help="Output directory to save JSON results.",
    )
    return p.parse_args()


def _format_countdown(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    countdown 예제를 Dream logit-lens에서 기대하는 IOI 스타일(text 필드)로 변환.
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
        "text": prompt,
        "label": str(target),
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.result, exist_ok=True)

    # Countdown 데이터셋을 IOI 스타일(text 필드 포함) DatasetDict로 변환해두고,
    # ioi_dream.run_dream_components 내부에서 사용하는 load_from_disk 를 오버라이드한다.
    if args.dataset_path == "predibase/countdown":
        raw_countdown = hf_load_dataset("predibase/countdown")
    else:
        raw_countdown = hf_load_from_disk(args.dataset_path)
    processed_splits: Dict[str, Any] = {}
    for split_name, ds in raw_countdown.items():
        ds_proc = ds.map(_format_countdown)
        processed_splits[split_name] = ds_proc
    processed_dd = DatasetDict(processed_splits)

    def _custom_load_from_disk(path: str):
        if path == args.dataset_path:
            return processed_dd
        return hf_load_from_disk(path)

    # ioi_logit_lens_dream_components 모듈 내부에서 참조하는 load_from_disk 심볼을 교체
    ioi_dream.load_from_disk = _custom_load_from_disk  # type: ignore[assignment]

    inner_args = argparse.Namespace(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        task_name="countdown",
        split=args.split,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens,
        steps=args.steps,
        temperature=args.temperature,
        top_p=args.top_p,
        layers=args.layers,
        max_heads=args.max_heads,
        top_k=args.top_k,
        max_positions=args.max_positions,
        device=args.device,
        result=args.result,
    )

    results: Dict[str, Any] = ioi_dream.run_dream_components(inner_args)

    out_path = os.path.join(args.result, "countdown_logit_lens_dream_components.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[countdown-logit-lens-dream] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()



