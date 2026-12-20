import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModel, AutoTokenizer


def _resolve_repo_root() -> Path:
    """
    Resolve repository root from this file's location.

    This file lives at:
        <repo_root>/analysis/circuit-analysis/dream_ioi_single_step_csv.py
    so we go two levels up.
    """
    return Path(__file__).resolve().parents[3]


def _select_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run Dream (Qwen-based diffusion LM) on IOI CSV prompts (clean/corrupt) and\n"
            "save single-step, single-token diffusion trajectories for later EAP-IG analysis.\n"
            "This mirrors diffullama_ioi_single_step_csv.py but uses Dream + ioi_qwen.csv."
        )
    )

    # IOI CSV (Qwen token ids; Dream shares tokenizer/vocab with Qwen)
    parser.add_argument(
        "--csv_path",
        type=str,
        default=str(repo_root / "eap-ig-ar" / "eap-ig" / "ioi_qwen.csv"),
        help="Path to IOI CSV with columns: clean, corrupted, corrupted_hard, correct_idx, incorrect_idx.",
    )
    parser.add_argument(
        "--use_hard",
        action="store_true",
        help="Use 'corrupted_hard' column instead of 'corrupted'.",
    )

    # Dream checkpoint
    parser.add_argument(
        "--model_path",
        type=str,
        default="Dream-org/Dream-v0-Base-7B",
        help="HF model id or local path for Dream (Qwen-based diffusion LM).",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Use only local HF cache; do not reach the network.",
    )

    # Trajectory / generation control
    parser.add_argument(
        "--max_examples",
        type=int,
        default=200,
        help="Maximum number of CSV IOI examples to process.",
    )
    parser.add_argument(
        "--diffusion_steps",
        type=int,
        default=1,
        help="Number of diffusion steps (for single-token IOI, typically 1).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=1,
        help="Number of new tokens to generate (1 for single-token IOI).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
        help="Sampling temperature for Dream diffusion_generate.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p for Dream diffusion_generate (set <=0 to disable).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k for Dream diffusion_generate (None to disable).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(repo_root / "analysis" / "outputs" / "dream_ioi_single_step_csv"),
        help="Directory where per-example trajectory JSON files will be written.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda|cpu, auto if not set).",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    device = _select_device(args.device)
    print(f"[dream-ioi-csv] Using device: {device}")

    # 1) Load Dream model + tokenizer (Qwen-based diffusion LM)
    print(f"[dream-ioi-csv] Loading Dream model from: {args.model_path}")
    tok_cfg = dict(trust_remote_code=True, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **tok_cfg)
    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=args.local_files_only)
    model = model.to(device)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2) Iterate over IOI CSV examples (Qwen-style indices)
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    print(f"[dream-ioi-csv] Loading IOI CSV from: {csv_path}")

    num_written = 0
    max_examples = args.max_examples

    def one_run(text: str) -> Dict[str, Any]:
        """
        Run Dream diffusion_generate on a single prompt string.
        We keep max_new_tokens=1, diffusion_steps=1 by default for IOI.
        """
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.diffusion_generate(  # type: ignore[attr-defined]
                inputs=inputs["input_ids"],
                max_new_tokens=int(args.max_new_tokens),
                steps=int(args.diffusion_steps),
                eps=1e-3,
                alg="origin",
                temperature=float(args.temperature),
                top_p=None if (args.top_p is None or args.top_p <= 0) else float(args.top_p),
                top_k=None if args.top_k is None else int(args.top_k),
                return_dict_in_generate=True,
                output_history=True,
            )
        history = [step.detach().cpu().tolist() for step in (getattr(out, "history", None) or [])]
        return {
            "final_tokens": out.sequences.detach().cpu().tolist(),
            "history": history,
        }

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if max_examples is not None and num_written >= max_examples:
                break

            clean_text = row["clean"]
            corrupt_text = row["corrupted_hard"] if args.use_hard and row.get("corrupted_hard") else row["corrupted"]
            correct_idx = int(row["correct_idx"])
            incorrect_idx = int(row.get("incorrect_idx", -1))

            print(f"[dream-ioi-csv] Example {num_written+1}/{max_examples} (row {row_idx})")
            clean_run = one_run(clean_text)
            corr_run = one_run(corrupt_text)

            out: Dict[str, Any] = {
                "index": num_written,
                "csv_row_index": row_idx,
                "clean_text": clean_text,
                "corrupt_text": corrupt_text,
                "correct_idx": correct_idx,
                "incorrect_idx": incorrect_idx,
                "clean": clean_run,
                "corr": corr_run,
            }

            out_path = output_dir / f"ioi_dream_example_{num_written:05d}.json"
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)

            num_written += 1

    print(f"[dream-ioi-csv] Saved {num_written} trajectories to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


