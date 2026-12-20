from __future__ import annotations

"""
NeuronRecord 디렉토리(neurons/{layer}/{neuron}.json)를 입력으로 받아
OpenAI API(neuron-explainer)로 뉴런 설명(interpretation)을 생성해 저장한다.

출력:
  <out_root>/
    explanations/{layer}/{neuron}.txt
    explanations_index.jsonl   (생성 결과 요약/로그)

주의:
- OPENAI_API_KEY 환경변수가 필요합니다.
- 뉴런 개수가 많으면 비용/시간이 매우 커질 수 있으니 --max_neurons / --selection_file 사용을 권장합니다.
- 기본 동작은 "resume" 모드로, 이미 존재하는 out 파일(explanations/{layer}/{neuron}.txt)이 있으면 스킵합니다.
"""

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

_NEURON_EXPLAINER_IMPORT_ERROR: Optional[Exception] = None
try:
    from neuron_explainer.activations.activation_records import calculate_max_activation
    from neuron_explainer.activations.activations import ActivationRecord
    from neuron_explainer.explanations.explainer import (
        ContextSize,
        PromptFormat,
        TokenActivationPairExplainer,
    )
    _NEURON_EXPLAINER_AVAILABLE = True
except Exception as e:  # pragma: no cover
    _NEURON_EXPLAINER_AVAILABLE = False
    _NEURON_EXPLAINER_IMPORT_ERROR = e
    ActivationRecord = Any  # type: ignore[assignment,misc]
    ContextSize = Any  # type: ignore[assignment,misc]
    PromptFormat = Any  # type: ignore[assignment,misc]
    TokenActivationPairExplainer = Any  # type: ignore[assignment,misc]

    def calculate_max_activation(_records):  # type: ignore[override]
        return 0.0


def _load_activation_records_from_neuronrecord(neuron_file: Path) -> List[ActivationRecord]:
    with neuron_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records: List[ActivationRecord] = []
    for src_key in ("most_positive_activation_records", "random_sample"):
        for ar in data.get(src_key, []):
            tokens = ar.get("tokens", [])
            activations = ar.get("activations", [])
            if not tokens or not activations:
                continue
            records.append(ActivationRecord(tokens=list(tokens), activations=list(activations)))
    return records


def _iter_neuron_files(neurons_root: Path) -> Iterable[Path]:
    # neurons_root/ <layer>/ <neuron>.json
    if not neurons_root.exists():
        raise FileNotFoundError(f"neurons_root not found: {neurons_root}")

    layer_dirs = [p for p in neurons_root.iterdir() if p.is_dir() and p.name.isdigit()]
    for layer_dir in sorted(layer_dirs, key=lambda p: int(p.name)):
        neuron_files = [p for p in layer_dir.iterdir() if p.is_file() and p.suffix == ".json" and p.stem.isdigit()]
        for nf in sorted(neuron_files, key=lambda p: int(p.stem)):
            yield nf


def _parse_selection_file(path: Path) -> List[Tuple[int, int]]:
    """
    허용 형식(한 줄에 하나):
    - "layer neuron"  (공백/탭 구분)
    - "layer,neuron"
    - "layer/neuron"
    - "layer:neuron"
    """
    pairs: List[Tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            for sep in (" ", "\t", ",", "/", ":"):
                if sep in s:
                    parts = [p for p in s.replace("\t", " ").replace(",", " ").replace("/", " ").replace(":", " ").split() if p]
                    if len(parts) != 2:
                        continue
                    li = int(parts[0])
                    ni = int(parts[1])
                    pairs.append((li, ni))
                    break
            else:
                # sep를 못 찾은 경우
                raise ValueError(f"Invalid selection line: {s!r}")
    return pairs


def _select_neuron_files(
    neurons_root: Path,
    selection_file: Optional[Path],
    max_neurons: int,
) -> List[Path]:
    if selection_file is not None:
        pairs = _parse_selection_file(selection_file)
        files: List[Path] = []
        for li, ni in pairs:
            nf = neurons_root / str(li) / f"{ni}.json"
            if not nf.exists():
                raise FileNotFoundError(f"Selected neuron file not found: {nf}")
            files.append(nf)
        return files

    files = list(_iter_neuron_files(neurons_root))
    return files[:max_neurons]


@dataclass
class _IndexRow:
    layer: int
    neuron: int
    neuron_file: str
    out_file: str
    model: str
    created_at: str
    ok: bool
    error: Optional[str]


async def _explain_one(
    neuron_file: Path,
    out_txt: Path,
    *,
    explainer: TokenActivationPairExplainer,
    max_tokens: int,
    num_samples: int,
    temperature: float,
    top_p: float,
) -> None:
    activation_records = _load_activation_records_from_neuronrecord(neuron_file)
    if not activation_records:
        raise RuntimeError("No activation records found in NeuronRecord JSON.")

    max_activation = calculate_max_activation(activation_records)
    explanations = await explainer.generate_explanations(
        all_activation_records=activation_records,
        max_activation=max_activation,
        numbered_list_of_n_explanations=1,
        num_samples=num_samples,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as f:
        for i, expl in enumerate(explanations):
            f.write(f"[Explanation {i}]\n")
            f.write(str(expl).strip())
            f.write("\n")


async def _main_async(args: argparse.Namespace) -> int:
    if not _NEURON_EXPLAINER_AVAILABLE:
        raise ModuleNotFoundError(
            "neuron_explainer package is required. "
            f"Import error: {_NEURON_EXPLAINER_IMPORT_ERROR!r}"
        )
    if "OPENAI_API_KEY" not in os.environ:
        raise EnvironmentError("OPENAI_API_KEY 환경 변수가 설정되어 있지 않습니다.")

    neurons_root = Path(args.neurons_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    selection_file = Path(args.selection_file).resolve() if args.selection_file else None
    neuron_files = _select_neuron_files(neurons_root, selection_file, int(args.max_neurons))
    if not neuron_files:
        raise RuntimeError(f"No neuron files selected under: {neurons_root}")

    index_path = out_root / "explanations_index.jsonl"
    created_at = datetime.utcnow().isoformat() + "Z"

    # tqdm는 optional (없으면 간단 출력)
    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        tqdm = None  # type: ignore[assignment]

    # 하나의 explainer/client를 공유해서 실제 병렬(max_concurrent) 요청이 동작하게 함
    explainer = TokenActivationPairExplainer(
        model_name=str(args.model),
        prompt_format=PromptFormat.HARMONY_V4,
        context_size=ContextSize.FOUR_K,
        max_concurrent=int(args.max_concurrent),
        cache=True,
    )

    # 처리 대상/스킵 대상 분리
    to_run: List[Tuple[Path, Path, int, int]] = []
    rows: List[_IndexRow] = []
    for nf in neuron_files:
        layer = int(nf.parent.name) if nf.parent.name.isdigit() else -1
        neuron = int(nf.stem) if nf.stem.isdigit() else -1
        out_txt = out_root / "explanations" / str(layer) / f"{neuron}.txt"
        if (not args.overwrite) and out_txt.exists() and out_txt.stat().st_size > 0:
            rows.append(
                _IndexRow(
                    layer=layer,
                    neuron=neuron,
                    neuron_file=str(nf),
                    out_file=str(out_txt),
                    model=str(args.model),
                    created_at=created_at,
                    ok=True,
                    error="skipped_existing",
                )
            )
            with index_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1].__dict__, ensure_ascii=False) + "\n")
            continue
        to_run.append((nf, out_txt, layer, neuron))

    # 실제 병렬 실행
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(int(args.max_concurrent))

    async def worker(item: Tuple[Path, Path, int, int]) -> bool:
        nf, out_txt, layer, neuron = item
        async with sem:
            try:
                await _explain_one(
                    nf,
                    out_txt,
                    explainer=explainer,
                    max_tokens=int(args.max_tokens),
                    num_samples=int(args.num_samples),
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                )
                row = _IndexRow(
                    layer=layer,
                    neuron=neuron,
                    neuron_file=str(nf),
                    out_file=str(out_txt),
                    model=str(args.model),
                    created_at=created_at,
                    ok=True,
                    error=None,
                )
                ok = True
            except Exception as e:
                row = _IndexRow(
                    layer=layer,
                    neuron=neuron,
                    neuron_file=str(nf),
                    out_file=str(out_txt),
                    model=str(args.model),
                    created_at=created_at,
                    ok=False,
                    error=repr(e),
                )
                ok = False

        async with lock:
            rows.append(row)
            with index_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row.__dict__, ensure_ascii=False) + "\n")
        return ok

    tasks = [asyncio.create_task(worker(item)) for item in to_run]
    ok_cnt = sum(1 for r in rows if r.ok)  # skipped_existing 포함

    if tasks:
        if tqdm is not None:
            pbar = tqdm(total=len(tasks), desc="Generating explanations", unit="neuron")
            try:
                for coro in asyncio.as_completed(tasks):
                    ok = await coro
                    if ok:
                        ok_cnt += 1
                    pbar.update(1)
            finally:
                pbar.close()
        else:
            done = 0
            for coro in asyncio.as_completed(tasks):
                ok = await coro
                done += 1
                if ok:
                    ok_cnt += 1
                if done % 25 == 0 or done == len(tasks):
                    print(f"[neuron-explainer] progress: {done}/{len(tasks)} (this run)")

    total_cnt = len(neuron_files)
    print(f"[neuron-explainer] done: ok={ok_cnt}/{total_cnt} output={out_root}")
    return 0 if ok_cnt == total_cnt else 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate neuron explanations from NeuronRecord JSON files.")
    p.add_argument(
        "--neurons_root",
        type=str,
        required=True,
        help="Path to NeuronRecord root: .../neurons (contains {layer}/{neuron}.json).",
    )
    p.add_argument(
        "--out_root",
        type=str,
        required=True,
        help="Output directory root. Will write explanations/{layer}/{neuron}.txt and explanations_index.jsonl",
    )
    p.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name (must support Harmony v4).")
    p.add_argument("--max_neurons", type=int, default=20, help="Max number of neurons to explain (when selection_file is not set).")
    p.add_argument("--selection_file", type=str, default=None, help="Optional file with lines like 'layer neuron' to select specific neurons.")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite existing explanations instead of skipping them (disables resume behavior).",
    )
    p.add_argument("--max_tokens", type=int, default=60, help="Max tokens for one explanation.")
    p.add_argument("--num_samples", type=int, default=1, help="Number of completions to sample per neuron.")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument(
        "--max_concurrent",
        type=int,
        default=1,
        help="Max concurrent OpenAI requests. (뉴런 1개 = 요청 1개, 따라서 8이면 동시에 최대 8개 뉴런 처리)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()

