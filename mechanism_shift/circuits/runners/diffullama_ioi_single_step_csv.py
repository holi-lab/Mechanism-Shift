import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from huggingface_hub import snapshot_download


def _resolve_repo_root() -> Path:
    """
    Resolve repository root from this file's location.

    This file lives at:
        <repo_root>/analysis/circuit-analysis/diffullama_ioi_single_step_csv.py
    so we go two levels up.
    """
    return Path(__file__).resolve().parents[3]


def _download_checkpoint(
    repo_id: str,
    subfolder: str,
    local_dir: Path,
    local_files_only: bool,
) -> Path:
    """
    Same snapshot policy as other DiffuGem utilities in this repo.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[
            f"{subfolder}/*",
            "*.py",
            "src/**/*.py",
            "tokenization_*.py",
            "configuration_*.py",
            "modeling_*.py",
        ],
        local_files_only=local_files_only,
    )
    snapshot_root = Path(cache_dir)
    ckpt_dir = snapshot_root / subfolder if subfolder else snapshot_root
    if not ckpt_dir.exists():
        candidates = list(snapshot_root.rglob(subfolder)) if subfolder else [snapshot_root]
        if not candidates:
            raise FileNotFoundError(f"Subfolder not found in snapshot: {subfolder} (root={snapshot_root})")
        ckpt_dir = candidates[0]
    return ckpt_dir


def _load_tokenizer_and_config(
    ckpt_dir: Path,
    repo_id: str,
    subfolder: str,
    local_files_only: bool,
):
    from transformers import AutoConfig, AutoTokenizer

    tokenizer_dir: Path = ckpt_dir
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        config = AutoConfig.from_pretrained(tokenizer_dir, trust_remote_code=True)
    except Exception as e_token_local:  # noqa: BLE001
        print("Local tokenizer/config load failed, attempting fallbacks:", repr(e_token_local))
        tokenizer = None
        config = None

        if tokenizer is None or config is None:
            tokenizer = AutoTokenizer.from_pretrained(
                repo_id,
                subfolder=subfolder or None,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            config = AutoConfig.from_pretrained(
                repo_id,
                subfolder=subfolder or None,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )

    return tokenizer, config


def _select_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run DiffuLLaMA (DiffuGem DDM) on IOI CSV prompts (clean/corrupt) and\n"
            "save single-step, single-token diffusion trajectories for later EAP-IG circuit analysis.\n"
            "This is CSV-based counterpart of diffullama_ioi_trajectory.py, tailored for step=1."
        )
    )

    # IOI CSV (Llama-2 token ids; DiffuLLaMA shares the same tokenizer/vocab)
    parser.add_argument(
        "--csv_path",
        type=str,
        default=str(repo_root / "eap-ig-ar" / "eap-ig" / "ioi_llama_l2_hf.csv"),
        help="Path to IOI CSV with columns: clean, corrupted, corrupted_hard, correct_idx, incorrect_idx.",
    )
    parser.add_argument(
        "--use_hard",
        action="store_true",
        help="Use 'corrupted_hard' column instead of 'corrupted'.",
    )

    # Checkpoint selection
    parser.add_argument(
        "--repo_id",
        type=str,
        default="diffusionfamily/diffullama",
        help="HF repository id that hosts the DiffuLLaMA checkpoints.",
    )
    parser.add_argument(
        "--subfolder",
        type=str,
        default="",
        help="Subfolder inside the HF repo for the diffullama model (often empty for this repo).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional nested checkpoint directory inside subfolder (e.g., checkpoint-120000).",
    )
    parser.add_argument(
        "--download_dir",
        type=str,
        default=str(repo_root / "model-weight" / "hf-cache"),
        help="Where to cache HF snapshots.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Use only local HF cache; do not reach the network.",
    )

    # Trajectory logging / subset control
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
        help="Number of diffusion steps to run (for single-token IOI, typically 1).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(repo_root / "analysis" / "outputs" / "diffullama_ioi_single_step_csv"),
        help="Directory where per-example trajectory JSON files will be written.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda|cpu, auto if not set).",
    )

    return parser.parse_args()


def _build_sequences_for_example(
    tokenizer,
    clean_text: str,
    corrupt_text: str,
    correct_idx: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Build target sequences and src_mask for a single IOI example.

    - clean/corrupt: full IOI prompts (prefix).
    - correct_idx: vocab id of the correct IOI name (shared between Llama-2 and DiffuLLaMA).
    - We append correct_idx as the final position, and only that position is maskable.
    """
    clean_ids = tokenizer.encode(clean_text, add_special_tokens=True)
    corr_ids = tokenizer.encode(corrupt_text, add_special_tokens=True)

    name_id = int(correct_idx)

    clean_raw = clean_ids + [name_id]
    corr_raw = corr_ids + [name_id]

    len_clean = len(clean_raw)
    len_corr = len(corr_raw)
    gen_len = max(len_clean, len_corr)

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    def _pad(seq: List[int]) -> List[int]:
        if len(seq) >= gen_len:
            return seq[:gen_len]
        return seq + [pad_id] * (gen_len - len(seq))

    clean_seq = _pad(clean_raw)
    corr_seq = _pad(corr_raw)

    # src_mask: 1 for fixed prefix (including pads), 0 only at the answer token position (last index)
    src_mask = [1] * (gen_len - 1) + [0]

    return clean_seq, corr_seq, src_mask


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    # Ensure DiffuGem sources (DiscreteDiffusionModel, generate_samples, etc.) are importable
    diffugem_dir = repo_root / "model-pretraining" / "DiffuGem"
    if diffugem_dir.exists() and str(diffugem_dir) not in sys.path:
        sys.path.append(str(diffugem_dir))

    device = _select_device(args.device)
    print(f"[diffullama-ioi-csv] Using device: {device}")

    # 1) Load DiffuLLaMA checkpoint as DiffuGem DDM
    download_dir = Path(args.download_dir)
    ckpt_dir = _download_checkpoint(
        repo_id=args.repo_id,
        subfolder=args.subfolder,
        local_dir=download_dir,
        local_files_only=args.local_files_only,
    )
    if args.checkpoint:
        nested = ckpt_dir / args.checkpoint
        if not nested.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {nested}")
        ckpt_dir = nested

    print(f"[diffullama-ioi-csv] Using checkpoint dir: {ckpt_dir}")

    tokenizer, config = _load_tokenizer_and_config(
        ckpt_dir=ckpt_dir,
        repo_id=args.repo_id,
        subfolder=args.subfolder,
        local_files_only=args.local_files_only,
    )

    from model import DiscreteDiffusionModel, generate_samples  # type: ignore
    from transformers import AutoModelForCausalLM

    base_backbone = AutoModelForCausalLM.from_config(config)
    ddm = DiscreteDiffusionModel(  # type: ignore[call-arg]
        model=base_backbone,
        config=config,
        tokenizer=tokenizer,
        device=str(device),
    ).to(device)
    ddm.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2) Iterate over CSV IOI examples
    csv_path = Path(args.csv_path)
    print(f"[diffullama-ioi-csv] Loading IOI CSV from: {csv_path}")

    num_written = 0
    max_examples = args.max_examples

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if max_examples is not None and num_written >= max_examples:
                break

            clean_text = row["clean"]
            corrupt_text = row["corrupted_hard"] if args.use_hard and row.get("corrupted_hard") else row["corrupted"]
            correct_idx = int(row["correct_idx"])

            clean_seq, corr_seq, src_mask = _build_sequences_for_example(
                tokenizer=tokenizer,
                clean_text=clean_text,
                corrupt_text=corrupt_text,
                correct_idx=correct_idx,
            )

            gen_len = len(clean_seq)

            def run_once(name: str, token_ids: List[int]) -> Dict[str, Any]:
                input_ids = torch.tensor([token_ids], device=device, dtype=torch.long)
                src = torch.tensor([src_mask], device=device, dtype=torch.long)

                diff_args = argparse.Namespace(
                    shift=True,
                    diffusion_steps=int(args.diffusion_steps),
                    logits_temp=0.95,
                    topp_temp=0.9,
                    record_trajectory=True,
                    trajectory=[],
                    record_xt=True,
                    xt_trajectory=[],
                    record_activations=True,
                    activations=[],  # filled by generate_samples via newly_fixed positions
                )

                inputs = {"input_ids": input_ids, "src_mask": src}
                res = generate_samples(ddm, diff_args, tokenizer, inputs, verbose=False)

                return {
                    "name": name,
                    "gen_len": gen_len,
                    "final_tokens": res[0].detach().cpu().tolist(),
                    "trajectory_tokens": diff_args.trajectory,
                    "xt_trajectory": diff_args.xt_trajectory,
                    "activations": diff_args.activations,
                }

            print(f"[diffullama-ioi-csv] Example {num_written+1}/{max_examples} (row {idx})")
            clean_run = run_once("clean", clean_seq)
            corr_run = run_once("corr", corr_seq)

            out: Dict[str, Any] = {
                "index": num_written,
                "csv_row_index": idx,
                "clean_text": clean_text,
                "corrupt_text": corrupt_text,
                "correct_idx": correct_idx,
                "clean": clean_run,
                "corr": corr_run,
            }

            out_path = output_dir / f"ioi_diffullama_example_{num_written:05d}.json"
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)

            num_written += 1

    print(f"[diffullama-ioi-csv] Saved {num_written} trajectories to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



