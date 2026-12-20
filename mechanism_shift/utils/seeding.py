from __future__ import annotations

import random
from typing import Sequence, Tuple

import numpy as np


def set_seed(seed: int = 0) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def bootstrap_ci(
    values: Sequence[float],
    *,
    num_samples: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float]:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    arr = np.asarray([float(v) for v in values if not np.isnan(float(v))], dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(num_samples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    lo = float(np.percentile(means, alpha * 100.0))
    hi = float(np.percentile(means, (1.0 - alpha) * 100.0))
    return lo, hi
