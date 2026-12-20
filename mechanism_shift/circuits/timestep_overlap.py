from __future__ import annotations

"""Step-to-step Jaccard overlap across diffusion denoising timesteps."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from mechanism_shift.circuits.metrics import (
    compute_jaccard,
    extract_endpoints_from_edge_name,
    load_edge_list,
)


_STEP_RE = re.compile(r"_step_(\d+)[_.]")


@dataclass(frozen=True)
class StepFile:
    model: str
    step: int
    path: Path


def _parse_step(path: Path) -> Optional[int]:
    m = _STEP_RE.search(path.name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def discover_step_files(root: str | Path) -> Dict[str, List[StepFile]]:
    """Find per-step circuit JSON or CSV files organized under <root>/<model>/*_step_<N>_*."""
    root_p = Path(root)
    by_model: Dict[str, List[StepFile]] = {}
    if not root_p.exists():
        return by_model

    for model_dir in sorted(p for p in root_p.iterdir() if p.is_dir()):
        model = model_dir.name
        found: List[StepFile] = []
        for pattern in ("*_step_*_circuit.json", "*_step_*_edges.json", "*_step_*_top*.csv", "*_step_*.csv"):
            for fp in sorted(model_dir.glob(pattern)):
                step = _parse_step(fp)
                if step is not None:
                    found.append(StepFile(model=model, step=step, path=fp))
            if found:
                break
        if found:
            found.sort(key=lambda s: s.step)
            by_model[model] = found
    return by_model


def compute_timestep_overlap(
    root: str | Path,
    *,
    top_n: int = 100,
) -> List[Dict[str, object]]:
    """Compute consecutive-step (t -> t+1) edge and component Jaccard overlaps per model."""
    rows: List[Dict[str, object]] = []
    by_model = discover_step_files(root)
    for model, step_files in by_model.items():
        step_edges: Dict[int, Set[str]] = {}
        step_comps: Dict[int, Set[str]] = {}
        for sf in step_files:
            edges = load_edge_list(sf.path, top_n=top_n)
            names = [str(e["name"]) for e in edges]
            step_edges[sf.step] = set(names)
            comps: Set[str] = set()
            for name in names:
                for tok in extract_endpoints_from_edge_name(name, strip_ports=False):
                    comps.add(tok)
            step_comps[sf.step] = comps

        steps = sorted(step_edges.keys())
        for t, t1 in zip(steps[:-1], steps[1:]):
            a_e, b_e = step_edges[t], step_edges[t1]
            a_c, b_c = step_comps[t], step_comps[t1]
            rows.append(
                {
                    "model": model,
                    "step_from": t,
                    "step_to": t1,
                    "jaccard_edges": compute_jaccard(a_e, b_e),
                    "jaccard_components": compute_jaccard(a_c, b_c),
                    "edges_size_t": len(a_e),
                    "edges_size_t1": len(b_e),
                    "components_size_t": len(a_c),
                    "components_size_t1": len(b_c),
                }
            )
    return rows


def summarize_timestep_overlap(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Aggregate consecutive-step Jaccard overlaps into per-model means."""
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for r in rows:
        grouped.setdefault(str(r["model"]), []).append(r)

    summary: List[Dict[str, object]] = []
    for model, rs in sorted(grouped.items()):
        j_edges = [float(r["jaccard_edges"]) for r in rs]
        j_comps = [float(r["jaccard_components"]) for r in rs]
        summary.append(
            {
                "model": model,
                "mean_jaccard_edges": sum(j_edges) / len(j_edges) if j_edges else 0.0,
                "mean_jaccard_components": sum(j_comps) / len(j_comps) if j_comps else 0.0,
                "num_step_pairs": len(rs),
            }
        )
    return summary
