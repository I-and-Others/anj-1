# ANJ-1 — Open-Science Final Research Report (Phases 0–5)

**Organization:** I&Others  
**Model Series:** `ANJ-1` (`50M` parameters, Turkish)  
**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`)  
**Date:** 2026-12-26

---

## 1. Research Integrity & Data Hygiene

- **Pre-training Corpus:** `999,791,442` Turkish tokens (`train`: `979,708,641`, `val`: `20,082,801` = `2.01%`), weighted streaming mixture (`60%` `epfml/FineWeb2-HQ`, `25%` `HuggingFaceFW/finepdfs-edu`, `15%` `wikimedia/wikipedia`) with persistent paragraph deduplication (`dedup_hashes.bin`).
- **Tokenizer:** Custom `16,384`-vocab byte-level Turkish BPE (`data/tokenizer/tokenizer.json`).
- **Decontamination Audit (`scripts/audit_decontamination.py`, `scripts/decontaminate_shards.py`):**
  - Pre-cleanup multi-window scan detected `84` overlapping spans (`208,576` tokens, `0.021%` of corpus — primarily TÜBİTAK PDFs inside `finepdfs-edu` overlapping `olympiad_tr`).
  - Post-cleanup audit: **`0 / 9,030` (`0.000%`)** exact 16-token probe hits across `ufakai/HakemBench` (`canary` + `state`) and all 7 `tr-eval-harness` suites (`gsm8k_tr`, `arc_tr`, `olympiad_tr`, `belebele_tr`, `xquad_tr`, `humanevalplus_tr`, `bilmecebench_tr`).
- **Zero Benchmark Training:** `ufakai/HakemBench` v1.0 explicitly states *"This is a test set. Do not train on it."* All HakemBench results below are **100% pure zero-shot** with zero fine-tuning on any split (`public` or `private`).

---

## 2. Phase 4 — Matched 50M × 1B-Token Pre-Training (`NVIDIA A100-SXM4-40GB`)

All four models were trained on the exact same `1B` Turkish tokens, `seq_len=512`, `effective_batch=64` (`32,768 tok/step`), `seed=42`, `lr=6e-4` cosine schedule.

![Phase 4 Comparison](phase4_comparison.png)

| Run | Variant | Params | Tokens | Wall Time | Steady-State tok/s | Peak VRAM | Best Val Loss | Val PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `classic_ar` | `50,148,864` | `1,000,013,824` | `64.8m` | `257,291` | `11.17 GB` | **`3.3257`** | **`27.83`** |
| `block_mdlm_1b` | `block_mdlm` | `50,148,864` | `1,000,013,824` | `140.0m` | `119,054` | `9.85 GB` | **`4.7708`** | **`118.05`** |
| `tucker_3d_1b` | `tucker_3d` | `50,362,701` | `1,000,013,824` | `170.9m` | `97,548` | `13.31 GB` | **`4.7808`** | **`119.20`** |
| `quantum_phase_1b` | `complex_phase` | `50,172,288` | `1,000,013,824` | `~5.5h`* | `~50,787`* | `10.69 GB` | **`4.8031`** | **`121.95`** |

*(\*`quantum_phase_1b` resumed from step `18,000`; the trainer's raw resumed metric divided total `1B` tokens by only the final `8,076.6s` segment (`410.2M` tokens). Reported `~50,787 tok/s` reflects true steady-state throughput.)*

### Pre-Training Takeaways
- `classic_ar_1b` achieved **`val_ppl = 27.83`** on a 16K vocab (strong baseline for a 50M from-scratch Turkish LM).
- Across the three matched block-diffusion variants (`avg 52.5%` masked objective), **`block_mdlm_1b` (`4.7708`)** won on both loss and speed (`119k tok/s`).
- **`tucker_3d_1b` (`4.7808`, `+0.010`)** and **`quantum_phase_1b` (`4.8031`, `+0.032`)** trained across the full 1B tokens with zero NaN/divergence and finished within **`0.2%–0.7%`** of standard SwiGLU.

---

## 3. Phase 3 — WFC + Backtracking Decoding Ablation (1B Checkpoints)

Comparing pure entropy collapse (`wfc_entropy`) vs. confidence-drop backtracking + repetition penalty (`wfc_backtrack_rp`, `rp=1.15`, `threshold=0.08`) on 2 blocks (64 tokens) across 3 Turkish prompts:

- **`block_mdlm_1b`:**
  - `Ankara'da bugün hava`: `wfc_entropy` (`uniq=0.33, birep=0.56`) → **`wfc_backtrack_rp`** (`bt=19, uniq=0.92, birep=0.00`).
  - `Osmanlı Devleti tarihinde önemli bir`: `wfc_entropy` (`uniq=0.61, birep=0.17`) → **`wfc_backtrack_rp`** (`bt=5, uniq=0.72, birep=0.08`).
  - `Yapay zeka ve bilgisayar bilimleri alanında`: `wfc_entropy` (`uniq=0.48, birep=0.30`) → **`wfc_backtrack_rp`** (`bt=16, uniq=0.78, birep=0.00`).
- **`tucker_3d_1b`:** `birep` dropped `0.36→0.21`, `0.21→0.03`, `0.11→0.02`; `uniq` rose up to `0.89`.
- **`quantum_phase_1b`:** `birep` dropped `0.43→0.11`, `0.19→0.08`, `0.10→0.00`; `uniq` rose up to `0.86`.

---

## 4. Phase 5 — External Zero-Shot Benchmarks

![Phase 5 Benchmarks](phase5_benchmarks.png)

### A) `TR-Eval` Zero-Shot (`belebele_tr` n=900, `arc_tr` n=1,172)

| Model | `belebele_tr` `acc_raw` | `belebele_tr` **`acc_norm`** | `arc_tr` `acc_raw` | `arc_tr` **`acc_norm`** |
| --- | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | **`29.44%`** | `26.89%` | `18.69%` | `21.25%` |
| `block_mdlm_1b` | `28.67%` | **`30.56%`** | `19.11%` | `22.10%` |
| `tucker_3d_1b` | `28.56%` | `29.11%` | `18.77%` | **`22.95%`** |
| `quantum_phase_1b` | `27.67%` | `28.89%` | **`19.54%`** | `22.35%` |

- **Observation:** On length-normalized reading comprehension (`belebele_tr`, random=`25%`), **all three block-diffusion variants outperformed `classic_ar_1b`**, led by `block_mdlm_1b` at **`30.56%` (`+3.67 pts` over AR, `+5.56 pts` over random)**.
- **Honest Caveat:** On `arc_tr` (hard 4-choice science questions), all 50M base models remain slightly below the 25% random baseline.

### B) `ufakai/HakemBench` v1.0 Zero-Shot (`n=4,275` questions, 0% training)

| Model | Overall Acc | `noul` Acc (n=1,715) | `noul` **Brier↓** | `noul` **ECE↓** | `score` Acc (n=620) | `score` **ECE↓** | `choice` Acc (n=320) | `choice` **Brier↓** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | **`38.71%`** | **`55.69%`** | `0.6151` | `0.2008` | `26.29%` | `0.1274` | `12.50%` | `0.8807` |
| `block_mdlm_1b` | `34.11%` | `41.57%` | `0.5237` | `0.1478` | **`29.68%`** | **`0.0973`** | `50.31%` | `0.7552` |
| `tucker_3d_1b` | `33.43%` | `41.81%` | **`0.5173`** | `0.1411` | `25.32%` | `0.1296` | `49.38%` | `0.7536` |
| **`quantum_phase_1b`** | `36.28%` | `42.62%` | `0.5177` | **`0.1364`** | `27.74%` | `0.1352` | **`61.88%`** | **`0.7426`** |

- **Key Finding:** Despite having the highest diffusion `val_loss` (`4.8031`), **`quantum_phase_1b` led all diffusion variants on `HakemBench` overall (`36.28%`), achieved the best `noul` calibration (`ECE=0.1364`), and scored `61.88%` on uniform 4-way `choice`.**
- **All three diffusion models achieved substantially better `noul` probability calibration (`Brier 0.517–0.524`, `ECE 0.136–0.148`) than `classic_ar_1b` (`Brier 0.615`, `ECE 0.201`).**
- **Honest Caveat:** These are raw **unfinetuned 50M base models** evaluated zero-shot without option-order permutation averaging or post-hoc temperature scaling. Notably, `classic_ar_1b`'s `12.50%` on `choice` indicates strong label/prior bias under length-normalized causal scoring.

---

## 5. Phase 5 — `ANJ-1-Instruct` Chat SFT (Local RTX 5060 Ti, 4m37s)

Fine-tuned on `8,000` short Turkish instruction/chat pairs (`3,656` `CohereForAI/aya_dataset` `tur` + `4,344` short `TFLai/Turkish-Alpaca`, strictly post-training only, 2 epochs, `lr=5e-5`).

- `classic_ar_1b` SFT loss: `2.8519` (ep 1) → `2.2641` (ep 2)
- `block_mdlm_1b` SFT loss (diffusion strictly on `<|assistant|>`): `4.1788` (ep 1) → `3.9555` (ep 2)
- **Honest Qualitative Result:** At 50M scale with 2 epochs of SFT, both models generate grammatical Turkish definitions (e.g. explaining AI) but still hallucinate facts (e.g. capital city) and lack reliable EOS stopping — confirming that factual assistant chat benefits strongly from scaling beyond 50M parameters (`ANJ-2`).

---

## 6. Reproducibility & Next Milestones (`ANJ-2`)

1. Publish the 4 `best.pt` weights + tokenizer + eval logs under `i-and-others` on Hugging Face with full model cards.
2. Run HakemBench probe sets (option permutation, paraphrase) + temperature calibration on `block_mdlm_1b` and `quantum_phase_1b` to verify whether diffusion's calibration edge holds under adversarial perturbations.
3. Scale the winning architecture (`block_mdlm` + optional attention-only `complex_phase` hybrid for faster throughput) to `150M–250M` parameters on a larger Turkish corpus (`3B–5B` tokens).
