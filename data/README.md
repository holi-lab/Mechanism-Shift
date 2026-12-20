# Data Directory

This folder stores raw diagnostic benchmark CSV files. Generated HuggingFace datasets (`save_to_disk`) should be written to `data/processed/` (git-ignored).

## Bundled Files

- `greater_than_data.csv`: Clean–corrupted Greater-Than year comparison prompts (`clean`, `corrupted`, `label`).
- `perfectly_aligned_infilling.csv`: Clean–corrupted Semantic Infilling prompts (`clean`, `corrupted`, `label`).

## Building Token-Group-Disjoint Datasets

```bash
python scripts/prepare_dataset.py \
  --csv data/greater_than_data.csv \
  --out-dir data/processed/greater_than_qwen \
  --tokenizer Qwen/Qwen2.5-7B

python scripts/prepare_dataset.py \
  --csv data/perfectly_aligned_infilling.csv \
  --out-dir data/processed/si_qwen \
  --tokenizer Qwen/Qwen2.5-7B
```

Replace `--tokenizer` with `meta-llama/Llama-2-7b-hf` for the LLaMA-2 / DiffuLLaMA model family. See [`docs/data.md`](../docs/data.md) for full details on IOI and Countdown formatting.
