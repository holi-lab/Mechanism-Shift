from __future__ import annotations

"""
Countdown 태스크 기반 per-head / per-MLP logit lens (TransformerLens 버전).

- 데이터셋: HuggingFace `predibase/countdown`
- 각 예제의 `prompt` 텍스트를 IOI용 TL 스크립트(`ioi_logit_lens_tl_components.py`)에
  그대로 넘겨서, 다음 컴포넌트에 대한 logit-lens를 계산합니다.

  - resid_in (layer 0 들어가기 전)
  - per-layer:
      - attn.sum
      - attn.heads (per-head)
      - mlp
      - resid_out

내부적으로는:
  1) `predibase/countdown` 에서 prompt 리스트를 수집해
     `countdown_texts.json` (IOI 포맷과 동일한 구조)로 저장한 뒤,
  2) `ioi_logit_lens_tl_components.run_ioi_logitlens_tl` 를 `--texts_json` 모드로 호출합니다.
"""

import argparse
import json
import os
from typing import Any, Dict, List

from datasets import load_dataset, load_from_disk  # type: ignore

import ioi_logit_lens_tl_components as ioi_tl  # 같은 디렉터리 내 모듈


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
        description="Countdown-based per-head / per-MLP logit lens with TransformerLens."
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
        "--model",
        type=str,
        required=True,
        help="HF model id, e.g. meta-llama/Llama-2-7b-hf, Qwen/Qwen2.5-7B-Instruct, diffusionfamily/diffullama.",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        help="Countdown split to use (default: train).",
    )
    p.add_argument(
        "--max_seq_length",
        type=int,
        default=64,
        help="Maximum sequence length for tokenization (pad/truncate).",
    )
    p.add_argument(
        "--max_examples",
        type=int,
        default=200,
        help="Maximum number of countdown examples to process.",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for HookedTransformer.run_with_cache.",
    )
    p.add_argument(
        "--layers",
        nargs="*",
        type=int,
        default=None,
        help="Optional explicit list of layer indices to analyze (0-based). If omitted, all layers are used.",
    )
    p.add_argument(
        "--max_heads",
        type=int,
        default=None,
        help="Optional cap on the number of heads per layer (0..H-1). If None, all heads are used.",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-k tokens per component (resid/attn head/mlp/resid_out).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for TransformerLens model (e.g., cuda or cpu).",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Computation dtype for HookedTransformer.",
    )
    p.add_argument(
        "--result",
        type=str,
        required=True,
        help="Output directory to save JSON results.",
    )
    return p.parse_args()


def _prepare_countdown_texts(
    split: str,
    max_examples: int,
    dataset_path: str,
) -> List[str]:
    """
    HF countdown 데이터셋에서 prompt 텍스트 리스트를 추출합니다.

    - 기본값: HF Hub `predibase/countdown`
    - 그렇지 않으면: `dataset_path` 에서 load_from_disk
    """
    if dataset_path == "predibase/countdown":
        raw = load_dataset("predibase/countdown")
    else:
        raw = load_from_disk(dataset_path)

    if split not in raw:
        raise KeyError(f"Split '{split}' not found in dataset at {dataset_path!r}.")
    ds = raw[split]

    # 로컬 HF-dataset 에 이미 prompt 컬럼이 있으면 그대로 사용,
    # 그렇지 않으면 nums/target 에서 countdown 프롬프트를 생성한다.
    has_prompt = "prompt" in ds.column_names
    if not has_prompt:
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

    os.makedirs(args.result, exist_ok=True)
    texts = _prepare_countdown_texts(
        split=args.split,
        max_examples=args.max_examples,
        dataset_path=args.dataset_path,
    )

    # IOI TL 스크립트가 기대하는 JSON 포맷으로 bridge 파일 생성
    bridge_path = os.path.join(args.result, "countdown_texts.json")
    bridge_obj: Dict[str, Any] = {
        "dataset_name": args.dataset_path,
        "split": args.split,
        "num_examples": len(texts),
        "examples": [
            {
                "index": int(i),
                "text": t,
            }
            for i, t in enumerate(texts)
        ],
    }
    with open(bridge_path, "w", encoding="utf-8") as f:
        json.dump(bridge_obj, f, ensure_ascii=False, indent=2)

    # IOI용 TL 러너를 countdown 텍스트에 대해 실행
    tl_args = argparse.Namespace(
        model=args.model,
        dataset_path="predibase/countdown",
        texts_json=bridge_path,
        task_name="countdown",
        split=args.split,
        max_seq_length=args.max_seq_length,
        max_examples=args.max_examples,
        batch_size=args.batch_size,
        layers=args.layers,
        max_heads=args.max_heads,
        top_k=args.top_k,
        device=args.device,
        dtype=args.dtype,
        result=args.result,
    )

    results = ioi_tl.run_ioi_logitlens_tl(tl_args)

    out_path = os.path.join(args.result, "countdown_logit_lens_tl_components.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[countdown-logit-lens-tl] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()



