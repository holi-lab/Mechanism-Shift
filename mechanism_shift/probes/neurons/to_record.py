from __future__ import annotations

"""
IOI / Countdown neuron JSON (AR / DiffuLLaMA DDM / Dream diffusion)를
automated-interpretability 의 NeuronRecord 포맷으로 변환하는 어댑터.

지원 입력 형식 (mode 필드 기준):
- mode == "ar_neuron":
    - IOI:   analysis/neuron-visualize/ioi_neuron_activations_ar.py 출력
    - Countdown: analysis/neuron-visualize/countdown_neuron_activations_ar.py 출력
- mode == "ddm_neuron":
    - IOI:   analysis/neuron-visualize/ioi_neuron_activations_ddm.py 출력
    - Countdown: analysis/neuron-visualize/countdown_neuron_activations_ddm.py 출력
- mode == "dream_ddm_neuron":
    - IOI:   analysis/neuron-visualize/ioi_neuron_activations_dream.py 출력
    - Countdown: analysis/neuron-visualize/countdown_neuron_activations_dream.py 출력

출력 형식:
- automated-interpretability/neuron-explainer 가 기대하는 형식과 동일:
  <out_dir>/
    neurons/{layer_index}/{neuron_index}.json  (각 파일: NeuronRecord JSON)

현재 구현은 단순화를 위해:
- 각 (레이어, 뉴런)에 대해 ActivationRecord 들을 모두 모아서
  - random_sample: 모든 activation record
  - most_positive_activation_records: activation 값이 큰 순으로 정렬된 상위 K개 (옵션)
- 분산/모멘트는 간단한 통계로 계산.
"""

import argparse
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple, Optional

try:
    from neuron_explainer.activations.activations import (
        ActivationRecord,
        NeuronId,
        NeuronRecord,
    )
except ImportError:
    # Fallback local dataclasses so conversion still works without neuron_explainer package.
    @dataclass
    class ActivationRecord:  # type: ignore[no-redef]
        tokens: List[str]
        activations: List[float]

    @dataclass
    class NeuronId:  # type: ignore[no-redef]
        layer_index: int
        neuron_index: int

    @dataclass
    class NeuronRecord:  # type: ignore[no-redef]
        neuron_id: NeuronId
        random_sample: List[ActivationRecord]
        random_sample_by_quantile: Optional[Any]
        quantile_boundaries: Optional[Any]
        mean: float
        variance: float
        skewness: float
        kurtosis: float
        most_positive_activation_records: List[ActivationRecord]


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _iter_records_ar(
    data: Dict[str, Any],
    layer_filter: Optional[List[int]],
    neuron_filter: Optional[List[int]],
) -> Dict[Tuple[int, int], List[ActivationRecord]]:
    """
    AR IOI neuron JSON (ioi_neuron_activations_ar.json) 에서
    (layer, neuron) -> [ActivationRecord] 목록을 추출한다.
    """
    records: Dict[Tuple[int, int], List[ActivationRecord]] = defaultdict(list)

    examples = data.get("examples", [])
    for ex in examples:
        tokens = ex.get("tokens", [])
        layers = ex.get("layers", [])
        for layer_entry in layers:
            li = int(layer_entry["layer_index"])
            if layer_filter is not None and li not in layer_filter:
                continue
            for neuron_entry in layer_entry.get("neurons", []):
                ni = int(neuron_entry["neuron_index"])
                if neuron_filter is not None and ni not in neuron_filter:
                    continue
                acts = neuron_entry.get("activations", [])
                # ActivationRecord: 전체 토큰 시퀀스에 대한 한 번의 activation 시퀀스
                ar = ActivationRecord(tokens=list(tokens), activations=list(acts))
                records[(li, ni)].append(ar)
    return records


def _iter_records_ddm_or_dream(
    data: Dict[str, Any],
    mode: str,
    layer_filter: Optional[List[int]],
    neuron_filter: Optional[List[int]],
) -> Dict[Tuple[int, int], List[ActivationRecord]]:
    """
    DDM / Dream IOI neuron JSON 에서 (layer, neuron) -> [ActivationRecord] 목록을 추출.

    시간축(time)은 diffusion step, position 축은 토큰 위치.
    ActivationRecord 하나는 "한 step 에서 한 alive 토큰 위치" 에 대한 activation 시퀀스
    (실제로는 뉴런 1개에 대한 scalar 이지만, NeuronRecord 포맷에 맞추기 위해
     길이 1짜리 activations 리스트로 감싼다).
    """
    records: Dict[Tuple[int, int], List[ActivationRecord]] = defaultdict(list)

    examples = data.get("examples", [])
    for ex in examples:
        if mode == "ddm":
            traj = ex.get("steps", [])
        elif mode == "dream":
            traj = ex.get("trajectory", [])
        else:
            raise ValueError(f"Unsupported mode for DDM/Dream: {mode}")

        for step in traj:
            token_ids = step.get("token_ids", [])
            positions = step.get("positions", [])

            # 디코딩된 토큰 문자열이 step["positions"][...]["token"] 에 들어 있으므로,
            # ActivationRecord.tokens 는 그 토큰 한 개만 담긴 리스트로 둔다.
            for pos_entry in positions:
                pos = int(pos_entry.get("position", 0))
                tok_str = pos_entry.get("token", "")
                layers = pos_entry.get("layers", [])
                for layer_entry in layers:
                    li = int(layer_entry["layer_index"])
                    if layer_filter is not None and li not in layer_filter:
                        continue
                    for neuron_entry in layer_entry.get("neurons", []):
                        ni = int(neuron_entry["neuron_index"])
                        if neuron_filter is not None and ni not in neuron_filter:
                            continue
                        act = float(neuron_entry.get("activation", 0.0))
                        # Dream/DDM 의 경우 한 (step, pos) 에서 뉴런 1개의 activation 만 있으므로,
                        # ActivationRecord.tokens/activations 를 길이 1 값으로 구성한다.
                        ar = ActivationRecord(tokens=[tok_str], activations=[act])
                        records[(li, ni)].append(ar)

    return records


def _compute_moments(values: List[float]) -> Tuple[float, float, float, float]:
    """
    주어진 scalar activation 값들에 대해 (mean, var, skew, kurtosis)를 계산.
    값이 너무 적으면 (ex: 0 또는 1개) NaN 을 반환한다.
    """
    n = len(values)
    if n < 2:
        return math.nan, math.nan, math.nan, math.nan
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    if var == 0.0:
        return mean, var, 0.0, 0.0
    std = math.sqrt(var)
    skew = sum(((x - mean) / std) ** 3 for x in values) / n
    kurt = sum(((x - mean) / std) ** 4 for x in values) / n
    return mean, var, skew, kurt


def convert_ioi_neuron_json_to_neuronrecords(
    input_path: str,
    output_dir: str,
    layers: Optional[List[int]],
    neurons: Optional[List[int]],
    top_k_most_positive: int = 50,
) -> None:
    """
    IOI neuron JSON 파일 하나를 읽어서, (layer, neuron) 별 NeuronRecord JSON 을 출력 디렉토리에 쓴다.
    """
    data = _load_json(input_path)
    mode = data.get("mode", "")

    if mode == "ar_neuron":
        # AR (LLaMA / Qwen / diffullama-AR / countdown-AR 등) 경로
        records_by_neuron = _iter_records_ar(
            data=data,
            layer_filter=layers,
            neuron_filter=neurons,
        )
    elif mode == "ddm_neuron":
        # DiffuLLaMA DDM
        records_by_neuron = _iter_records_ddm_or_dream(
            data=data,
            mode="ddm",
            layer_filter=layers,
            neuron_filter=neurons,
        )
    elif mode == "dream_ddm_neuron":
        # Dream diffusion
        records_by_neuron = _iter_records_ddm_or_dream(
            data=data,
            mode="dream",
            layer_filter=layers,
            neuron_filter=neurons,
        )
    else:
        raise ValueError(f"Unsupported IOI neuron JSON mode: {mode}")

    os.makedirs(output_dir, exist_ok=True)
    base_neuron_dir = os.path.join(output_dir, "neurons")

    for (layer_index, neuron_index), activation_records in records_by_neuron.items():
        # 모든 activation 값들을 평탄화해서 통계 계산
        all_values: List[float] = []
        for ar in activation_records:
            all_values.extend(ar.activations)

        mean, var, skew, kurt = _compute_moments(all_values)

        # "가장 큰 activation" 기준 상위 K ActivationRecord 를 고른다.
        # 각 ActivationRecord 의 max activation 을 score 로 사용.
        scored_records = [
            (max(ar.activations) if ar.activations else float("-inf"), ar)
            for ar in activation_records
        ]
        scored_records.sort(key=lambda x: x[0], reverse=True)
        top_records = [ar for _, ar in scored_records[:top_k_most_positive]]

        neuron_id = NeuronId(layer_index=int(layer_index), neuron_index=int(neuron_index))
        neuron_record = NeuronRecord(
            neuron_id=neuron_id,
            random_sample=list(activation_records),
            random_sample_by_quantile=None,
            quantile_boundaries=None,
            mean=mean,
            variance=var,
            skewness=skew,
            kurtosis=kurt,
            most_positive_activation_records=top_records,
        )

        # 파일 경로: <output_dir>/neurons/{layer_index}/{neuron_index}.json
        layer_dir = os.path.join(base_neuron_dir, str(layer_index))
        os.makedirs(layer_dir, exist_ok=True)
        out_path = os.path.join(layer_dir, f"{neuron_index}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(neuron_record), f, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert neuron JSON (IOI/Countdown, AR/DDM/Dream) produced by "
            "analysis/neuron-visualize/*_neuron_activations_*.py to NeuronRecord JSON files."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to IOI neuron JSON file (e.g., ioi_neuron_activations_ar.json).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where NeuronRecord JSON files will be written (neurons/{layer}/{neuron}.json).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=None,
        help="Optional list of layer indices to include. If omitted, use all layers present in the JSON.",
    )
    parser.add_argument(
        "--neurons",
        type=int,
        nargs="*",
        default=None,
        help="Optional list of neuron indices to include. If omitted, use all neurons present in the JSON.",
    )
    parser.add_argument(
        "--top_k_most_positive",
        type=int,
        default=50,
        help="Number of most-positive activation records to keep in `most_positive_activation_records`.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_ioi_neuron_json_to_neuronrecords(
        input_path=args.input,
        output_dir=args.output_dir,
        layers=args.layers,
        neurons=args.neurons,
        top_k_most_positive=int(args.top_k_most_positive),
    )


if __name__ == "__main__":
    main()


