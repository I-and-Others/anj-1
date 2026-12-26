# ANJ-1

**Organization:** I&Others  
**Hugging Face Namespace:** `i-and-others`  
**Model Series:** `ANJ-1` (`ANJ-1-Base`, `ANJ-1-Instruct`)  
**Scale:** ~50M parameters (strictly matched across all experiments)  
**Primary Language:** Turkish (`tr`)  
**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`)

## Overview

ANJ-1 is an open, reproducible, from-scratch ~50M-parameter Turkish language model research repository comparing non-standard architectures against a standard autoregressive baseline under identical data (`1B` decontaminated Turkish tokens) and parameter budgets:

1. **`classic_ar`:** Standard causal Transformer control baseline (`50,148,864` params).
2. **`block_mdlm`:** Block Diffusion / Masked Diffusion Language Model (`block_size=32`, `50,148,864` params).
3. **`tucker_3d`:** `block_mdlm` with Tucker-decomposed 3D bilinear core FFN (`50,362,701` params).
4. **`complex_phase`:** `block_mdlm` with paired `bf16` real/imaginary `ComplexLinear` + modReLU `ComplexSwiGLU` (`50,172,288` params).
5. **WFC + Backtracking Solver:** Training-free entropy-ordered Wave Function Collapse decoding with confidence-drop re-masking.

Full findings, honest caveats, and plots: **[`reports/final_report.md`](reports/final_report.md)**.

## Data Hygiene & Zero Benchmark Leakage

Pre-training corpus: `999,791,442` Turkish tokens (`train`: `979,708,641`, `val`: `20,082,801` / `2.01%`), mixed with weighted streaming quotas (`60%` `epfml/FineWeb2-HQ`, `25%` `HuggingFaceFW/finepdfs-edu`, `15%` `wikimedia/wikipedia`) and persistent paragraph deduplication.

Audited with [`scripts/audit_decontamination.py`](scripts/audit_decontamination.py) and cleaned with [`scripts/decontaminate_shards.py`](scripts/decontaminate_shards.py) (removed 84 overlapping spans, `0.021%` of corpus):
- **`0 / 9,030` (`0.000%`)** exact 16-token probe hits across `ufakai/HakemBench` (`canary` + `state`) and all 7 `tr-eval-harness` suites.
- **`HakemBench` v1.0:** evaluated **100% pure zero-shot** (zero training on either `public` or `private` split).

## Verified Pre-Training Results (Colab A100-SXM4-40GB, 1B Tokens, `seed=42`)

![Phase 4 Comparison](reports/phase4_comparison.png)

| Run | Params | Tokens | Elapsed | Steady-State tok/s | Peak VRAM | Best Val Loss | Val PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `50,148,864` | `1,000,013,824` | `64.8m` | `257,291` | `11.17 GB` | **`3.3257`** | **`27.83`** |
| `block_mdlm_1b` | `50,148,864` | `1,000,013,824` | `140.0m` | `119,054` | `9.85 GB` | **`4.7708`** | **`118.05`** |
| `tucker_3d_1b` | `50,362,701` | `1,000,013,824` | `170.9m` | `97,548` | `13.31 GB` | **`4.7808`** | **`119.20`** |
| `quantum_phase_1b` | `50,172,288` | `1,000,013,824` | `~5.5h`* | `~50,787`* | `10.69 GB` | **`4.8031`** | **`121.95`** |

*(\*`quantum_phase_1b` resumed at step 18,000; `~50,787 tok/s` reflects true steady-state throughput.)*

## Verified Zero-Shot Benchmark Results (TR-Eval & HakemBench v1.0)

![Phase 5 Benchmarks](reports/phase5_benchmarks.png)

| Model | `Belebele-TR` `acc_norm` | `ARC-TR` `acc_norm` | `HakemBench` Overall | `HB noul` Brier↓ | `HB noul` ECE↓ | `HB choice` Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `26.89%` | `21.25%` | **`38.71%`** | `0.6151` | `0.2008` | `12.50%` |
| `block_mdlm_1b` | **`30.56%`** | `22.10%` | `34.11%` | `0.5237` | `0.1478` | `50.31%` |
| `tucker_3d_1b` | `29.11%` | **`22.95%`** | `33.43%` | **`0.5173`** | `0.1411` | `49.38%` |
| `quantum_phase_1b` | `28.89%` | `22.35%` | `36.28%` | `0.5177` | **`0.1364`** | **`61.88%`** |

## Reproduce (Local or Colab)

```bash
uv venv
uv pip install -e .
python scripts/check_env.py
pytest -v
```

For zero-touch Colab training (auto-detects `80/40/24/16 GB` GPU VRAM, auto-skips finished runs, auto-resumes from Drive):
open [`notebooks/01_local_or_colab_train.ipynb`](notebooks/01_local_or_colab_train.ipynb) and click **Runtime → Run All**.

## License

Licensed under [MITNC-1.0](LICENSE). Copyright (c) 2026 I&Others.
