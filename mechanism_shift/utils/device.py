from __future__ import annotations

import torch


def select_device(device_arg: str = "auto") -> torch.device:
    """Resolve a torch.device from 'auto' or an explicit device string."""
    if not device_arg or device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def select_dtype(precision: str = "auto") -> torch.dtype:
    """Resolve a torch.dtype from {'auto', 'fp32', 'fp16', 'bf16'}."""
    p = str(precision).lower()
    if p == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    if p == "fp32":
        return torch.float32
    if p == "fp16":
        return torch.float16
    if p == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported precision: {precision!r}")
