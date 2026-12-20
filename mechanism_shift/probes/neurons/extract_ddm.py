from __future__ import annotations

"""
IOI-style neuron activations for DiffuGem-based discrete diffusion LLMs
(e.g. diffusionfamily/diffullama, DDM 모드).

각 IOI 예제에 대해:
- IOI 문장을 prefix 로 사용해 discrete diffusion 샘플링을 돌리고,
- 매 diffusion step 에서 x_t (mask 포함 토큰 시퀀스)를 얻은 뒤,
- mask 가 아닌(alive) 토큰 위치에 대해, 지정한 레이어/뉴런의 activation 을 기록한다.

출력 JSON 구조(요약):
{
  "mode": "ddm_neuron",
  "model": "<hf_id>",
  "dataset_path": "<ioi_save_to_disk_root>",
  "split": "test",
  "gen_len": 8,
  "diffusion_steps": 16,
  "layers": [int, ...],
  "neurons": [int, ...],
  "num_examples": N,
  "examples": [
    {
      "index": 0,
      "text": "<ioi sentence>",
      "prompt": "<prefix prompt>",
      "gen_len": 8,
      "diffusion_steps": 16,
      "steps": [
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
    이 스크립트 위치로부터 repo root 를 추론한다.

    현재 파일 경로:
      <repo_root>/analysis/neuron-visualize/ioi_neuron_activations_ddm.py
    """
    return Path(__file__).resolve().parents[3]


def _add_diffugem_to_syspath() -> Path:
    """
    DiffuGem 소스 디렉토리를 sys.path 에 추가한다.
    (DiscreteDiffusionModel, generate_samples 를 import 하기 위함)
    """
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
    diffusionfamily/diffullama 스타일 체크포인트에 대한 DiscreteDiffusionModel 구성.

    analysis/logit-lens/ioi_logit_lens_ddm.py 의 _build_ddm_model 과 동일한 정책을 따른다.
    """
    _add_diffugem_to_syspath()
    from model import DiscreteDiffusionModel  # type: ignore
    from transformers import AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # backbone CausalLM 로드 (단일 디바이스에 올려서 attention 문제 방지)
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


@torch.no_grad()
def _run_ddm_neuron_for_prompt(
    ddm,
    tokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int,
    diffusion_steps: int,
    logits_temp: float,
    topp_temp: float,
    layer_indices: List[int],
    neurons: List[int],
    max_positions: Optional[int] = None,
) -> Dict[str, Any]:
    """
    한 IOI 프롬프트에 대해:
    - DDM 샘플링으로 각 step 의 x_t 를 얻고,
    - 각 step, 각 alive(token != mask_token_id) 위치에서
      지정한 레이어/뉴런 activation 을 기록한다.
    """
    from model import generate_samples  # type: ignore

    device_str = str(device)
    max_new_tokens = max(int(max_new_tokens), 0)

    # prefix ids (BOS + prompt), gen_len 에 맞게 잘라서 x_0 구성
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "eos_token_id", None)
    if bos_id is None:
        bos_id = tokenizer.pad_token_id or 0

    prefix_ids = [bos_id] + tokenizer.encode(prompt)

    # IOI DDM의 경우, 프롬프트 토큰은 모두 고정(src_mask=1)으로 두고,
    # 그 뒤에 max_new_tokens 개의 "생성 슬롯"(src_mask=0)을 붙이는 형태로 x0를 구성한다.
    total_len = len(prefix_ids) + max_new_tokens
    if max_new_tokens <= 0:
        # 생성 슬롯이 0개이면 prefix 만 사용 (과거 gen_len semantics와 유사)
        total_len = len(prefix_ids)

    src_mask_list = [1] * len(prefix_ids) + [0] * max(0, total_len - len(prefix_ids))
    x0 = prefix_ids + [0] * max(0, total_len - len(prefix_ids))

    inputs = {
        "input_ids": torch.tensor([x0], device=device, dtype=torch.long),
        "src_mask": torch.tensor([src_mask_list], device=device, dtype=torch.long),
    }

    # x_t trajectory 로깅 설정
    diff_args = SimpleNamespace(
        shift=True,
        diffusion_steps=int(diffusion_steps),
        logits_temp=float(logits_temp),
        topp_temp=float(topp_temp),
        record_xt=True,
        xt_trajectory=[],
    )

    _ = generate_samples(ddm, diff_args, tokenizer, inputs, verbose=False)

    # mask token id
    mask_token_id = int(getattr(tokenizer, "mask_token_id", -1))
    if mask_token_id < 0:
        raise RuntimeError("Tokenizer does not define mask_token_id; required for identifying alive tokens.")

    steps_payload: List[Dict[str, Any]] = []

    for step_idx, xt_ids in enumerate(getattr(diff_args, "xt_trajectory", [])):
        # xt_ids: List[int], 이 step 의 x_t 토큰 (mask 포함)
        ids_tensor = torch.tensor([xt_ids], device=device, dtype=torch.long)

        # DDM forward 에서 hidden_states 까지 얻기
        # DiscreteDiffusionModel.forward 는 (logits, hidden_states_tuple) 를 반환한다.
        out_logits, hidden_states = ddm(  # type: ignore[misc]
            input_ids=ids_tensor,
            attention_mask=None,
            output_hidden_states=True,
        )
        _ = out_logits  # 현재는 사용하지 않음

        if not isinstance(hidden_states, (list, tuple)):
            raise RuntimeError("DDM did not return hidden_states tuple; cannot log neuron activations.")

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
        "gen_len": total_len,
        "diffusion_steps": int(diffusion_steps),
        "steps": steps_payload,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="IOI-based diffusion neuron activations for DiffuGem DDM models (e.g., diffusionfamily/diffullama)."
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
        "--gen_len",
        type=int,
        default=8,
        help=(
            "(Deprecated for IOI) Total sequence length for diffusion generation. "
            "For IOI neuron logging, effective length is len(BOS+prompt) + max_new_tokens."
        ),
    )
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=1,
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
        help="Logits temperature used in the sampler (must match DDM config if you want exact trajectories).",
    )
    p.add_argument(
        "--topp_temp",
        type=float,
        default=0.9,
        help="Top-p temperature for nucleus sampling in the sampler.",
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
    return p.parse_args()


def main() -> None:
    args = parse_args()
    task_name = str(getattr(args, "task_name", "ioi"))
    device = _select_device(args.device)

    ddm, tokenizer, config = _build_ddm_model(args.model_name, device=device)
    _ = config  # currently unused, kept for symmetry

    # IOI 데이터셋 로드
    raw = load_from_disk(args.dataset_path)
    if args.split not in raw:
        raise KeyError(f"Split '{args.split}' not found in dataset at {args.dataset_path}.")
    ds = raw[args.split]

    num_total = len(ds)
    num_use = min(num_total, int(args.max_examples))
    text_key = _select_text_key(ds[0])

    # hidden_states 길이 추론용 더미 forward (길이는 아무 양수나 상관 없음)
    dummy_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    dummy_logits, dummy_hs = ddm(  # type: ignore[misc]
        input_ids=dummy_ids,
        attention_mask=None,
        output_hidden_states=True,
    )
    _ = dummy_logits
    if not isinstance(dummy_hs, (list, tuple)):
        raise RuntimeError("DDM did not return hidden_states tuple on dummy forward.")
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

    # 메타데이터 (examples 제외) 구성
    meta: Dict[str, Any] = {
        "mode": "ddm_neuron",
        "task_name": task_name,
        "model": args.model_name,
        "dataset_path": args.dataset_path,
        "split": args.split,
        # gen_len 은 예제별로 달라질 수 있으므로 메타데이터에는 max_new_tokens 만 기록
        "gen_len": None,
        "diffusion_steps": int(args.diffusion_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "layers": layer_indices,
        "neurons": neurons,
        "max_positions": int(args.max_positions),
        "num_examples": int(num_use),
    }

    os.makedirs(args.result, exist_ok=True)
    out_path = os.path.join(args.result, f"{task_name}_neuron_activations_ddm.json")

    # 스트리밍 방식으로 JSON 작성 (메타 + examples 배열을 순차적으로 기록)
    with open(out_path, "w", encoding="utf-8") as f:
        # 메타데이터 부분을 직접 작성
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

            ex_payload = _run_ddm_neuron_for_prompt(
                ddm=ddm,
                tokenizer=tokenizer,
                device=device,
                prompt=text,
                max_new_tokens=args.max_new_tokens,
                diffusion_steps=args.diffusion_steps,
                logits_temp=args.logits_temp,
                topp_temp=args.topp_temp,
                layer_indices=layer_indices,
                neurons=neurons,
                max_positions=args.max_positions,
            )
            ex_payload["index"] = int(idx)
            ex_payload["text"] = text

            if not first:
                f.write(",\n")
            f.write("    ")
            json.dump(ex_payload, f, ensure_ascii=False)
            first = False

            if (idx + 1) % 10 == 0:
                print(f"[{task_name}-neuron-ddm] processed {idx + 1}/{num_use} examples")

        f.write("\n  ]\n}\n")

    print(f"[{task_name}-neuron-ddm] Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()


