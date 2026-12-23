# ANJ-1 Progress Log

| Date | Phase | Status | Commit | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Phase 0: Environment, Repo & Hygiene | Done | pending | Git repo, `MITNC-1.0` `LICENSE`, `.gitignore`, `pyproject.toml`, `README.md`, `check_env.py` verified |
| 2026-12-23 | Phase 1: Turkish Data ETL & 16K BPE Tokenizer | Code & Smoke Done | pending | `src/anj/data/` (`etl.py`, `tokenizer.py`, `dataset.py`), scripts, configs, `test_etl.py` (4/4 pass), 1,000-doc smoke test verified |

## Environment Verification (`scripts/check_env.py`)
- Python: `3.14.3` (`.venv`)
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5060 Ti` (`15.90 GB VRAM`, CC `12.0`)
- BF16 supported: `True`
- Matmul (`torch.bfloat16`, 4096x4096): `46.71 TFLOPS`
- `tokenizers`: `0.23.3` (pinned `>=0.20.0,<1.0.0`)

## Phase 1 Smoke Test (`run_etl.py --smoke-test --offline-smoke`)
- `kept_docs`: `1000`, `dropped_docs`: `0`
- `train_tokens`: `29,863`
- `val_tokens`: `437` (`val_ratio_actual`: `0.0144`)
- Output: `data/shards_smoke/train_0000.bin`, `data/shards_smoke/val.bin`
- `pytest`: `4 passed in 1.53s`

## Next Step
- Human runs full tokenizer training and 1B-token ETL streaming command, then proceed to Phase 2 (`classic_ar` and `block_mdlm` ~50M baselines).
