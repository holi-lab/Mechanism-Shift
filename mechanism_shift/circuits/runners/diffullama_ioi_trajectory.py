import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer


def _resolve_repo_root() -> Path:
    """
    Resolve repository root from this file's location.

    This file lives at:
        <repo_root>/analysis/circuit-analysis/diffullama_ioi_trajectory.py
    so we go three levels up.
    """
    return Path(__file__).resolve().parents[3]


def _download_checkpoint(
    repo_id: str,
    subfolder: str,
    local_dir: Path,
    local_files_only: bool,
) -> Path:
    """
    Same snapshot policy as model-weight/inference.py / neuron_visualize.py.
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
    ckpt_dir = snapshot_root / subfolder
    if not ckpt_dir.exists():
        candidates = list(snapshot_root.rglob(subfolder))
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

        if "gpt2" in subfolder.lower() and (
            "MaskTokenWrapper" in repr(e_token_local) or "vocab_file" in repr(e_token_local)
        ):
            try:
                from transformers import GPT2TokenizerFast  # type: ignore

                tokenizer = GPT2TokenizerFast.from_pretrained(tokenizer_dir)
                config = AutoConfig.from_pretrained(tokenizer_dir, trust_remote_code=True)
                print("Loaded GPT2TokenizerFast directly, bypassing MaskTokenWrapper.")
            except Exception as e_gpt2:  # noqa: BLE001
                print("GPT2TokenizerFast fallback failed:", repr(e_gpt2))

        if tokenizer is None or config is None:
            tokenizer = AutoTokenizer.from_pretrained(
                repo_id,
                subfolder=subfolder,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            config = AutoConfig.from_pretrained(
                repo_id,
                subfolder=subfolder,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )

    return tokenizer, config


def parse_args() -> argparse.Namespace:
    repo_root = _resolve_repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Run diffullama (DiffuGem DDM) on IOI clean/corrupted sentences and "
            "save per-diffusion-step trajectories for later circuit analysis."
        )
    )

    # IOI dataset (already prepared for diffullama)
    parser.add_argument(
        "--ioi_dataset_dir",
        type=str,
        default=str(
            repo_root
            / "circuit-finding"
            / "data"
            / "datasets"
            / "ioi"
            / "diffusionfamily__diffullama"
        ),
        help="Path to the IOI dataset directory (load_from_disk).",
    )

    # Checkpoint selection
    parser.add_argument(
        "--repo_id",
        type=str,
        default="diffusionfamily/diffullama",
        help="HF repository id that hosts the diffullama checkpoints.",
    )
    parser.add_argument(
        "--subfolder",
        type=str,
        default="diffullama",
        help="Subfolder inside the HF repo for the diffullama model.",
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
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Which IOI split to use.",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=100,
        help="Maximum number of IOI examples to process (per split).",
    )
    parser.add_argument(
        "--diffusion_steps",
        type=int,
        default=64,
        help="Number of diffusion steps to run (must match training/inference config).",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(repo_root / "analysis" / "outputs" / "diffullama_ioi_trajectories"),
        help="Directory where per-example trajectory JSON files will be written.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda|cpu, auto if not set).",
    )

    return parser.parse_args()


def _select_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    args = parse_args()
    repo_root = _resolve_repo_root()

    # Ensure DiffuGem sources (DiscreteDiffusionModel, generate_samples, etc.) are importable
    diffugem_dir = repo_root / "model-pretraining" / "DiffuGem"
    if diffugem_dir.exists() and str(diffugem_dir) not in sys.path:
        sys.path.append(str(diffugem_dir))

    device = _select_device(args.device)
    print(f"[diffullama-ioi] Using device: {device}")

    # 1) Load IOI dataset (already includes clean + corrupted sentences for diffullama)
    ds_root = Path(args.ioi_dataset_dir)
    print(f"[diffullama-ioi] Loading IOI dataset from: {ds_root}")
    ds = load_from_disk(str(ds_root))
    if args.split not in ds:
        raise KeyError(f"Split '{args.split}' not found in dataset at {ds_root}")
    split_ds = ds[args.split]

    if args.max_examples is not None and args.max_examples < len(split_ds):
        split_ds = split_ds.select(range(args.max_examples))
    print(f"[diffullama-ioi] Split '{args.split}' size: {len(split_ds)}")

    # 2) Resolve and load diffullama checkpoint as a DiffuGem DDM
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

    print(f"[diffullama-ioi] Using checkpoint dir: {ckpt_dir}")

    tokenizer, config = _load_tokenizer_and_config(
        ckpt_dir=ckpt_dir,
        repo_id=args.repo_id,
        subfolder=args.subfolder,
        local_files_only=args.local_files_only,
    )
    from model import DiscreteDiffusionModel  # type: ignore

    # Create an "empty" AR backbone from config, then wrap it as DDM.
    from transformers import AutoModelForCausalLM

    base_backbone = AutoModelForCausalLM.from_config(config)
    ddm = DiscreteDiffusionModel(  # type: ignore[call-arg]
        model=base_backbone,
        config=config,
        tokenizer=tokenizer,
        device=str(device),
    ).to(device)
    ddm.eval()

    # Import sampling function from DiffuGem
    from model import generate_samples  # type: ignore

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3) Iterate IOI examples and run diffusion (clean + corrupted)
    for idx, ex in enumerate(split_ds):
        clean_sent: str = ex["ioi_sentences"]
        corr_sent: str = ex["corr_ioi_sentences"]

        # Tokenize; we keep BOS + text
        clean_ids = tokenizer.encode(clean_sent, add_special_tokens=True)
        corr_ids = tokenizer.encode(corr_sent, add_special_tokens=True)

        # Use a fixed generation length = max(len(clean), len(corr))
        gen_len = max(len(clean_ids), len(corr_ids))

        def _pad_to_len(ids: List[int], length: int) -> List[int]:
            if len(ids) >= length:
                return ids[:length]
            return ids + [tokenizer.pad_token_id or 0] * (length - len(ids))

        clean_ids = _pad_to_len(clean_ids, gen_len)
        corr_ids = _pad_to_len(corr_ids, gen_len)

        # Build src_mask to keep the entire prefix fixed (IOI sentence) and
        # let the rest be denoised. For now we assume full-sentence denoising,
        # so src_mask == 0 everywhere (no fixed context).
        src_mask = [0] * gen_len

        def run_once(name: str, token_ids: List[int]) -> Dict[str, Any]:
            input_ids = torch.tensor([token_ids], device=device, dtype=torch.long)
            src = torch.tensor([src_mask], device=device, dtype=torch.long)

            # Diffusion arguments with logging enabled.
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
                activations=[],
            )

            inputs = {"input_ids": input_ids, "src_mask": src}
            res = generate_samples(ddm, diff_args, tokenizer, inputs, verbose=False)

            return {
                "final_tokens": res[0].detach().cpu().tolist(),
                "trajectory_tokens": diff_args.trajectory,
                "xt_trajectory": diff_args.xt_trajectory,
                "activations": diff_args.activations,
            }

        print(f"[diffullama-ioi] Example {idx+1}/{len(split_ds)}")
        clean_run = run_once("clean", clean_ids)
        corr_run = run_once("corr", corr_ids)

        out: Dict[str, Any] = {
            "index": idx,
            "ioi_sentences": clean_sent,
            "corr_ioi_sentences": corr_sent,
            "clean": clean_run,
            "corr": corr_run,
        }

        out_path = output_dir / f"ioi_diffullama_example_{idx:05d}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[diffullama-ioi] Saved trajectories to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


