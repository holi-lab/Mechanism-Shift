import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Query per-layer / per-head logit-lens JSON outputs "
            "(IOI / countdown, AR TransformerLens components).\n"
            "Given example index, position, layer, and optional head, "
            "print top tokens for the selected components."
        )
    )
    p.add_argument(
        "--json",
        type=str,
        required=True,
        help="Path to *_logit_lens_tl_components.json (IOI or countdown).",
    )
    p.add_argument(
        "--example",
        type=int,
        default=0,
        help="Example index to inspect (matches 'index' field in JSON).",
    )
    p.add_argument(
        "--position",
        type=int,
        default=0,
        help="Token position index (0-based, including BOS) within the example.",
    )
    p.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Layer index to inspect. If omitted, all layers in this JSON are printed.",
    )
    p.add_argument(
        "--head",
        type=int,
        default=None,
        help=(
            "Attention head index within the selected layer. "
            "If omitted, all heads in that layer are printed."
        ),
    )
    return p.parse_args()


def _find_example(examples: List[Dict[str, Any]], idx: int) -> Dict[str, Any]:
    for ex in examples:
        if int(ex.get("index", -1)) == idx:
            return ex
    if 0 <= idx < len(examples):
        return examples[idx]
    raise IndexError(
        f"Example index {idx} not found and out of range (num_examples={len(examples)})."
    )


def _find_position(pos_list: List[Dict[str, Any]], pos: int) -> Dict[str, Any]:
    for p in pos_list:
        if int(p.get("position", -1)) == pos:
            return p
    raise ValueError(f"Position {pos} not found in positions list.")


def _print_top(name: str, tops: List[Dict[str, Any]], indent: str = "    ") -> None:
    print(f"{indent}{name}:")
    for t in tops:
        print(
            f"{indent}  token_id={t['token_id']:>6}, "
            f"token={repr(t['token'])}, "
            f"logit={t['logit']:.4f}, prob={t['prob']:.4f}"
        )


def query_components(
    data: Dict[str, Any],
    ex_idx: int,
    pos_idx: int,
    layer_idx: Optional[int],
    head_idx: Optional[int],
) -> None:
    examples = data.get("examples", [])
    if not examples:
        raise ValueError("JSON has no 'examples' field or it is empty.")

    ex = _find_example(examples, ex_idx)
    tokens = ex.get("tokens")
    if tokens is None:
        # Some JSONs may not include 'tokens'; this is optional for our purposes.
        tokens = ["<unk>"] * len(ex.get("positions", []))

    positions = ex.get("positions", [])
    pos_entry = _find_position(positions, pos_idx)

    tok_id = pos_entry.get("token_id")
    tok_str = pos_entry.get("token")

    print(f"[components] example={ex_idx}, position={pos_idx}")
    print(f"  token_id={tok_id}, token={repr(tok_str)}")

    comps = pos_entry.get("components", {})

    # 1) resid_in
    resid_in = comps.get("resid_in", {}).get("top", [])
    if resid_in:
        _print_top("resid_in", resid_in, indent="  ")

    # 2) per-layer components
    layers_payload: List[Dict[str, Any]] = comps.get("layers", [])
    if not layers_payload:
        print("  [warn] No 'layers' entry under components; nothing more to show.")
        return

    if layer_idx is not None:
        # Find the specific layer_index
        layer_entry = None
        for l in layers_payload:
            if int(l.get("layer_index", -1)) == layer_idx:
                layer_entry = l
                break
        if layer_entry is None:
            avail = [int(l.get("layer_index", -1)) for l in layers_payload]
            raise ValueError(f"Layer {layer_idx} not found. Available layers: {avail}")
        _print_layer_block(layer_entry, head_idx=head_idx)
    else:
        # Print all layers
        for l in layers_payload:
            _print_layer_block(l, head_idx=head_idx)


def _print_layer_block(layer_entry: Dict[str, Any], head_idx: Optional[int]) -> None:
    layer_id = int(layer_entry.get("layer_index", -1))
    print(f"  --- layer {layer_id} ---")

    attn = layer_entry.get("attn", {})
    attn_sum = attn.get("sum", {}).get("top", [])
    if attn_sum:
        _print_top("attn.sum", attn_sum, indent="    ")

    heads: List[Dict[str, Any]] = attn.get("heads", [])
    if heads:
        if head_idx is not None:
            # Only specific head
            head_entry = None
            for h in heads:
                if int(h.get("head_index", -1)) == head_idx:
                    head_entry = h
                    break
            if head_entry is None:
                avail_heads = [int(h.get("head_index", -1)) for h in heads]
                raise ValueError(
                    f"Head {head_idx} not found in layer {layer_id}. "
                    f"Available heads: {avail_heads}"
                )
            tops = head_entry.get("top", [])
            _print_top(f"attn.head[{head_idx}]", tops, indent="    ")
        else:
            # All heads
            for h in heads:
                h_idx = int(h.get("head_index", -1))
                tops = h.get("top", [])
                _print_top(f"attn.head[{h_idx}]", tops, indent="    ")

    mlp = layer_entry.get("mlp", {}).get("top", [])
    if mlp:
        _print_top("mlp", mlp, indent="    ")

    resid_out = layer_entry.get("resid_out", {}).get("top", [])
    if resid_out:
        _print_top("resid_out", resid_out, indent="    ")


def main() -> None:
    args = parse_args()
    json_path = Path(args.json)
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    query_components(
        data=data,
        ex_idx=int(args.example),
        pos_idx=int(args.position),
        layer_idx=args.layer,
        head_idx=args.head,
    )


if __name__ == "__main__":
    main()



