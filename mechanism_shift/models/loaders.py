from __future__ import annotations

from typing import Optional

import torch

from mechanism_shift.utils.device import select_device, select_dtype


def load_hooked_transformer_for_eap(
    model_name: str,
    *,
    device: Optional[str] = None,
    precision: str = "fp16",
    center_writing_weights: bool = False,
    center_unembed: bool = False,
    fold_ln: bool = False,
):
    """Load a HookedTransformer configured with all hooks required for EAP-IG."""
    from transformer_lens import HookedTransformer

    resolved_device = str(select_device(device or "auto"))
    dtype = select_dtype(precision)
    model = HookedTransformer.from_pretrained(
        model_name,
        center_writing_weights=center_writing_weights,
        center_unembed=center_unembed,
        fold_ln=fold_ln,
        device=resolved_device,
        dtype=dtype,
    )
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    if getattr(model.cfg, "n_key_value_heads", None) is not None:
        model.cfg.ungroup_grouped_query_attention = True
    model.eval()
    return model
