# ANJ-1.1 Report — Attention-Only `ComplexLinear`, Probe Calibration & Learned WFC Verifier

**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`), Copyright (c) 2026 I&Others  
**Authors:** Muhammet Arslan, Umut Yanık  
**Data & Fairness:** Exact `999.8M` decontaminated Turkish tokens (`0 / 9,030` probe hits), `16,384` BPE vocab, **0% HakemBench training** (100% zero-shot).

![ANJ-1.1 Calibration & Selective Abstention](anj1_1_calibration.png)

---

## 1. Hypothesis 1 — Attention-Only `ComplexLinear` (`attn_complex_s42_1b`)

**Change:** Keep fast real-valued `SwiGLU` FFN; apply paired `ComplexLinear` only to Attention (`Q, K, V, O`). `n_layers=14, d_ff=1600` yields **`50,149,888` parameters** (`+1,024` / `+0.002%` vs. `block_mdlm_1b` `50,148,864`).

### Pre-Training & Zero-Shot `TR-Eval` (`50M × 1B`, `seed=42`)
| Model | Params | Val Loss ↓ | Val PPL ↓ | Belebele-TR `acc_norm` ↑ | ARC-TR `acc_norm` ↑ | Relative Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `50,148,864` | `3.3257` | `27.83` | `26.89%` | `21.25%` | Fastest |
| `block_mdlm_1b` | `50,148,864` | **`4.7708`** | **`118.05`** | **`30.56%`** | `22.10%` | `1.00×` |
| `tucker_3d_1b` | `50,362,701` | `4.7808` | `119.20` | `29.11%` | **`22.95%`** | `0.82×` |
| `attn_complex_s42_1b` | `50,149,888` | `4.7924` | `120.84` | `30.00%` | `20.65%` | `0.80×` (T4x2 FP16) |
| `quantum_phase_1b` | `50,172,288` | `4.8031` | `121.95` | `28.89%` | `22.35%` | `~0.43×` |

- Trained across two Kaggle `GPU T4 x2` (`FP16 + DDP`) sessions (`17,273` / `15,443 tok/s`, peak VRAM `5.28 GB`, zero NaNs).
- **Positive:** Outperformed full `quantum_phase_1b` in both `val_loss` (`-0.0107`) and throughput (`~2×` faster), and beat `182.5M ufakzeka-1-base` (`29.67%`) on `Belebele-TR` `acc_norm` (`30.00%`).
- **Negative (honest):** Trailed `block_mdlm_1b` on `val_loss` (`+0.0216`) and single-pass `ARC-TR` (`-1.45 pp`).

### 5-Way `HakemBench v1.0` Zero-Shot (`n=4,275`, 0% Training)
| Model | Overall ↑ | `noul` (`n=1,715`) ECE ↓ | `score` (`n=620`) Acc / ECE ↓ | `choice` (`n=320`) Acc / ECE ↓ |
| --- | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | **`38.71%`** | `0.2008` | `26.29%` / `0.1274` | `12.50%` / `0.2717` |
| `block_mdlm_1b` | `34.11%` | `0.1478` | `29.68%` / `0.0973` | `50.31%` / `0.2769` |
| `tucker_3d_1b` | `33.43%` | `0.1411` | `25.32%` / `0.1296` | `49.38%` / `0.2774` |
| `quantum_phase_1b` | `36.28%` | **`0.1364`** | `27.74%` / `0.1352` | **`61.88%`** / `0.4041` |
| `attn_complex_s42_1b` | `34.78%` | `0.1428` | **`31.29%` / `0.0637`** | `37.50%` / **`0.1519`** |

- All 4 diffusion models beat both `classic_ar_1b` (`0.2008`) and `182.5M ufakzeka-1-base` (`0.2190`) on `noul` ECE.
- `attn_complex_s42_1b` ranked **#1** on `score` (`acc=31.29%`, `ECE=0.0637`), `choice` `ECE` (`0.1519`), `dogrulama` (`34.72%`), and `sss` (`32.01%`).
- On `HakemBench v1.0` selective prediction (`attn_complex_s42_1b`), `acc` rose from `34.78%` (100% coverage) to `41.81%` (50%) and `45.84%` (25%); `noul` rose `41.87% → 47.09% → 52.91%`.

### Probes (`paraphrase` `n=162`, `slots` `n=423`) & Selective Abstention (`AURC`)
| Model | `paraphrase` `noul` ECE (CV) ↓ | `paraphrase` flip ↓ | `slots` Acc / flip ↓ | `paired_base` `noul` AUROC ↑ | `slots` `noul` AUROC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `0.2152` (`0.0785`) | **`8.64%`** | **`40.43%` / `0.71%`** | `0.4355` | `0.4100` |
| `block_mdlm_1b` | `0.0897` (`0.0468`) | `9.26%` | `27.90%` / `3.31%` | `0.5225` | `0.4418` |
| `tucker_3d_1b` | `0.1112` (`0.1211`) | `14.81%` | `30.50%` / `3.55%` | **`0.6758`** | `0.6602` |
| `quantum_phase_1b` | **`0.0131`** (`0.0303`) | `14.20%` | `29.31%` / `4.02%` | `0.6444` | `0.6452` |
| `attn_complex_s42_1b` | `0.0312` (**`0.0148`**) | `16.05%` | `26.00%` / `4.96%` | `0.6415` | **`0.6692`** |

**Key scientific insights:**
1. **Temperature scaling matters (honest caveat):** Out-of-fold temperature scaling narrows `classic_ar_1b`'s raw `noul` ECE gap substantially (`0.2152 → 0.0785` on `paraphrase`; `0.1833 → 0.0504` on `paired_base`).
2. **Temperature-invariant ranking gap (`noul conf_auroc`):** Temperature scaling cannot fix ranking. On binary `noul` questions, `classic_ar_1b` is **anti-correlated / worse than random** (`0.410–0.436`), plain `block_mdlm_1b` is near random (`0.442–0.523`), while **all three structured diffusion models** (`tucker_3d`, `quantum_phase`, `attn_complex`) achieve **`0.642–0.676`**.
3. **Trade-off (honest negative):** `classic_ar_1b` leads `slots` accuracy (`40.43%`), flip stability (`0.71%`), and combined-qtype `conf_auroc` (`0.688–0.698`).
4. **Permutations (`attn_complex_s42_1b`, `n=10,038`):** Option-order `flip_rate=69.67%` (`pairwise_agreement=70.44%`, `mean_gold_prob_std=0.0116`), confirming substantial order sensitivity at the `50M` scale.

---

## 2. Hypothesis 2 — Learned WFC Backtrack Verifier Head (`133,633` params)

![ANJ-1.1 WFC Verifier](anj1_1_verifier.png)

Trained strictly on masked-block self-consistency errors from `train_*.bin` (`46,814` tokens) and calibrated on `val.bin` (`12,924` tokens), `0%` benchmark data.

| Metric | `block_mdlm_1b` Heuristic (`conf<0.08`) | `block_mdlm_1b` Verifier (`tau=0.902`) | `attn_complex_s42_1b` Heuristic (`conf<0.08`) | `attn_complex_s42_1b` Verifier (`tau=0.947`) |
| --- | ---: | ---: | ---: | ---: |
| `val.bin` Precision (matched budget) | `0.9397` | **`0.9637`** | `0.9307` | **`0.9594`** |
| `val.bin` Recall (matched budget) | `0.3051` | **`0.3130`** | `0.2481` | **`0.2556`** |
| `val.bin` F1 (matched budget) | `0.4606` | **`0.4725`** | `0.3918` | **`0.4036`** |
| `val.bin` **AUROC** | `0.7920` | **`0.8437` (`+0.052`)** | `0.7667` | **`0.8353` (`+0.069`)** |
| Decode steps (`+rp=1.15`) | `77.33` | **`66.67`** | `68.00` | **`65.33`** |
| Backtracks (`+rp=1.15`) | `13.33` | **`2.67` (`5.0×` fewer)** | `4.00` | **`1.33` (`3.0×` fewer)** |
| Unique ratio / Bigram rep (`+rp=1.15`) | `0.807` / `0.026` | **`0.833` / `0.011`** | `0.776` / `0.069` | **`0.839` / `0.016`** |
| `Belebele-TR` `acc_norm` (refinement) | `29.56%` *(base `30.56%`)* | **`31.00%`** | **`31.00%`** *(base `30.00%`)* | `29.56%` |
| `ARC-TR` `acc_norm` (refinement) | `22.10%` *(base `22.10%`)* | **`22.87%`** | **`21.59%`** *(base `20.65%`)* | **`21.59%`** |

- **Verified 2-for-2:** Learned verifier significantly outperforms fixed `threshold=0.08` on `val.bin` error detection (`+0.052` to `+0.069` AUROC) and cuts wasted re-masking steps `3×–5×` with lower bigram repetition when paired with `rp=1.15`.
- **Honest caveat:** Without `rp=1.15`, the budget-matched threshold is conservative on free decoding (`bt=2.0` on `block_mdlm_1b`, `bt=1.0` on `attn_complex_s42_1b`).

---

## Reproducible Local Logs
- `logs/hakembench_zeroshot_attn_complex_s42_1b.json`
- `logs/hakembench_probes_5models_aurc.json`
- `logs/wfc_verifier_block_mdlm_1b.json`
- `scripts/build_anj1_1_charts.py`, `scripts/eval_anj1_1_local.py`
