# ANJ-1

**Organization:** I&Others  
**Hugging Face Namespace:** `i-and-others`  
**Model Series:** `ANJ-1` (`ANJ-1-Base`, `ANJ-1-Instruct`, `ANJ-1-Karar`)  
**Scale:** ~50M parameters (strictly matched across experiments)  
**Primary Language:** Turkish (`tr`)  
**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`)

## Overview

ANJ-1 is an open, reproducible, from-scratch ~50M-parameter Turkish language model research repository comparing non-standard architectures against a standard autoregressive baseline under identical data (`1B` decontaminated Turkish tokens) and parameter budgets:

1. **`classic_ar`:** Standard causal Transformer control baseline (`50,148,864` params).
2. **`block_mdlm`:** Block Diffusion / Masked Diffusion Language Model (`block_size=32`, `50,148,864` params).
3. **`tucker_3d`:** `block_mdlm` with Tucker-decomposed 3D bilinear core FFN (`50,362,701` params).
4. **`complex_phase`:** `block_mdlm` with paired `bf16` real/imaginary `ComplexLinear` + modReLU `ComplexSwiGLU` (`50,172,288` params).
5. **WFC + Backtracking Solver:** Training-free entropy-ordered Wave Function Collapse decoding with confidence-drop re-masking.

## Data Hygiene & Zero Benchmark Leakage

Pre-training corpus: `999,791,442` Turkish tokens (`train`: `979,708,641`, `val`: `20,082,801` / `2.01%`), mixed with weighted streaming quotas (`60%` `epfml/FineWeb2-HQ`, `25%` `HuggingFaceFW/finepdfs-edu`, `15%` `wikimedia/wikipedia`) and persistent paragraph deduplication.

Audited with [`scripts/audit_decontamination.py`](scripts/audit_decontamination.py) and cleaned with [`scripts/decontaminate_shards.py`](scripts/decontaminate_shards.py) (removed 84 overlapping spans, `0.021%` of corpus):
- **`0 / 9,030` (`0.000%`)** exact 16-token probe hits across `ufakai/HakemBench` (`canary` + `state`) and all 7 `tr-eval-harness` suites (`gsm8k_tr`, `arc_tr`, `olympiad_tr`, `belebele_tr`, `xquad_tr`, `humanevalplus_tr`, `bilmecebench_tr`).

## Verified Results (Colab A100-SXM4-40GB, 1B Tokens, `seed=42`)

| Run | Params | Tokens | Elapsed | Throughput | Peak VRAM | Best Val Loss | Val PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `50,148,864` | `1,000,013,824` | `64.8m` | `257,291 tok/s` | `11.17 GB` | **`3.3257`** | **`27.83`** |
| `block_mdlm_1b` | `50,148,864` | `1,000,013,824` | `140.0m` | `119,054 tok/s` | `9.85 GB` | **`4.7708`** | **`118.05`** |
| `tucker_3d_1b` | `50,362,701` | `1,000,013,824` | `170.9m` | `97,548 tok/s` | `13.31 GB` | **`4.7808`** | **`119.20`** |
| `quantum_phase_1b` | `50,172,288` | `1,000,013,824` | `~5.5h` (2 sessions)* | `~50,787 tok/s`* | `10.69 GB` | **`4.8031`** | **`121.95`** |

*(\*Note: `classic_ar` predicts next tokens from 100% clean prefixes; `block_mdlm` variants reconstruct blocks with average 52.5% masking, so raw losses are directly comparable across the 3 diffusion variants. `quantum_phase_1b` resumed at step 18,000 (`8,076.6s` for the final `410.2M` tokens ≈ `50,787 tok/s` true steady-state throughput).)*

## Reproduce (Local or Colab)

```bash
uv venv
uv pip install -e .
python scripts/check_env.py
pytest -v
```

For zero-touch Colab training (auto-detects `80/40/24/16 GB` GPU VRAM, resumes automatically from Google Drive):
open [`notebooks/01_local_or_colab_train.ipynb`](notebooks/01_local_or_colab_train.ipynb) and click **Runtime → Run All**.

## Repository Structure

- `src/anj/data/`: weighted ETL, persistent dedup, 16K Turkish BPE tokenizer, memmap loader
- `src/anj/models/`: `ClassicARModel`, `BlockMDLMModel`, `ComplexLinear`/`ComplexSwiGLU`, `Tucker3DFFN`
- `src/anj/inference/`: `WFCSolver` (`random`, `wfc_entropy`, `wfc_backtrack`) + Rich/HTML visualizer
- `src/anj/training/`: shared BF16/FP16 `Trainer` + `sft.py` (`ANJ-1-Instruct` & `ANJ-1-Karar`)
- `src/anj/eval/`: `HakemBenchAdapter` & `TREvalAdapter`
- `notebooks/`: thin wrappers for Colab/local training, WFC visualization, and 4-way experiment reporting

## License

Licensed under [MITNC-1.0](LICENSE). Copyright (c) 2026 I&Others.
