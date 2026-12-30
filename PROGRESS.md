# ANJ-1 Progress Log

| Date | Phase | Status | Commit | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Phase 0: Environment, Repo & Hygiene | Done | `bec55ec` | Git repo, `MITNC-1.0` `LICENSE`, `.gitignore`, `pyproject.toml`, `README.md`, `check_env.py` verified |
| 2026-12-23 | Phase 1: Turkish Data ETL & 16K BPE Tokenizer | Done | `c31261f` | Clean 1B-token ETL: weighted 60/25/15 mixing, persistent dedup, resumable state, 2.01% val; 20 train shards + `val.bin`; integrity check passed; `pytest` 9/9 |
| 2026-12-24 | Phase 1B: Decontamination & Val Audit | Done | `6064e8f` | Audited `val.bin` (500/500 Turkish, 0 short/noisy) + scanned all 1B tokens vs HakemBench & 7 TR-Eval datasets; removed 84 contaminated spans (208,576 tok, 0.021%); post-clean audit 0/9,030 hits (0.000%) |
| 2026-12-25 | Phase 2: Baseline 50M Models (`classic_ar` & `block_mdlm`) | Done (`block_mdlm` 200M PoC) | `a57825b` | Exact param parity `50,148,864` each; `pytest` 15/15; `block_mdlm_poc_200m` finished (exit 0, 2h49m, `val_loss=5.2557`, `val_ppl=191.66`, readable Turkish verified) |
| 2026-12-25 | Phase 3: WFC + Backtracking Inference Engine | Done | `4af9022` | `wfc_solver.py`, `visualizer.py` (Rich + HTML), `demo_wfc.py`, `test_wfc.py`; `pytest` 20/20; live benchmark shows backtracking fires (2–16/64 tok) and `wfc_backtrack_rp` raises unique ratio to `0.75–0.84` |
| 2026-12-26 | Phase 4: Experimental Motors & Colab Runner | Done (4/4 1B Completed) | `927170f` | All 4×1B A100-40GB runs complete (`classic_ar`: `3.3257`, `block_mdlm`: `4.7708`, `tucker_3d`: `4.7808`, `quantum_phase`: `4.8031`); all 4 `best.pt` verified locally (`strict=True`) |
| 2026-12-26 | Phase 5: Benchmarks, WFC 1B, SFT & Report | Done | `c8218a2` | Full `TR-Eval` (`belebele_tr`, `arc_tr`), pure zero-shot `HakemBench v1.0` (`n=4,275`, 0% training), 1B WFC demos, `ANJ-1-Instruct` SFT, charts + `reports/final_report.md` |
| 2026-12-26 | Phase 5B: 10-Model Comparison vs `ufakzeka-1` (182.5M) | Done | `9f40f5e` | Measured `ufakzeka-1-base`/`ufakzeka-1` + 4×`ANJ-1-Instruct v2` (30K SFT) on identical harness; generated `reports/vs_ufakzeka.png` |
| 2026-12-26 | Phase 5C: Docs, Interactive HTML, Roadmap & Grants | Done | `f0b78b3` | EOS-stopped `ask_all.py`, interactive visualizer, `docs/ROADMAP.md`, `docs/COMPUTE_GRANTS.md`, `CITATION.cff`, upgraded `README.md` |
| 2026-12-26 | ANJ-1.1 Prep: `attn_complex`, DDP, Probes, WFC Verifier & Kaggle Runner | Code & Local Tests Done | `d079357` | `attn_complex` (`50,149,888` params), DDP/wall-clock resume trainer, zero-shot `HakemBench` probes, `WFCVerifierHead`, `04_kaggle_anj1_1.ipynb`; `pytest` 42/42 |
| 2026-12-28 | ANJ-1.1 Results: `attn_complex_s42_1b`, 5-Model Probes/AURC & WFC Verifier | Done | `5eb1203` | `attn_complex_s42_1b` `4.7924` (`Belebele-TR 30.00%`, `score ECE=0.0637`, `choice ECE=0.1519`), structured diffusion `noul AUROC 0.642-0.676` vs `classic_ar 0.410-0.436`, `WFCVerifier` 2/2 (`AUROC +0.052/+0.069`, `bt 3-5x` fewer, `block_mdlm` `Belebele 31.00% / ARC 22.87%`); see `reports/anj1_1_report.md` |
| 2026-12-30 | ANJ-1.2 Prep: `LieRE`, `Multi-Geometry` (Lorentz+Complex), `Muon` & 200M Kaggle Funnel | Code & Local Tests Done | pending | `liere_mdlm` (`50,150,912`, `0.92x` speed), `multigeom_mdlm` (`50,149,944`), `muon_mdlm` (`50,148,864`); `pytest` 51/51, FP16 stable, `05_kaggle_anj1_2.ipynb` ready |
| 2026-12-25 | Phase 5: SFT & External Eval Prep | Code & Tests Done | pending | `sft.py` (assistant-only masking + `DecisionHeadModel`), read-only `HakemBenchAdapter` (Brier/ECE) & `TREvalAdapter`, updated open-science `README.md`; `pytest` 32/32 |

## Environment Verification (`scripts/check_env.py`)
- Python: `3.14.3` (`.venv`)
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5060 Ti` (`15.90 GB VRAM`, CC `12.0`)
- BF16 supported: `True`
- Matmul (`torch.bfloat16`, 4096x4096): `46.71 TFLOPS`
- `tokenizers`: `0.23.3` (pinned `>=0.20.0,<1.0.0`)

## Phase 1 Tokenizer
- File: `data/tokenizer/tokenizer.json` (vocab `16,384`), `meta.json` special tokens: `<|pad|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|mask|>=3`, `<|user|>=4`, `<|assistant|>=5`
- Turkish sanity words tested in `tests/test_etl.py` (`Ankara'da`, `evlerimizdekiler`, `gelmeyeceğim`)

## Phase 1 Final ETL (clean full run, `logs/etl.log`)
- Command: `scripts/run_etl.py` (fresh run, old shards deleted first)
- Mixer: weighted quota mixer (`SourceMixer`), relative-deficit scheduling; exhausted sources are never rewound, remaining quota splits proportionally over active sources
- Sources (target / actual tokens):
  - `epfml/FineWeb2-HQ` (`tur_Latn`, 60%): `599,999,781`
  - `HuggingFaceFW/finepdfs-edu` (`tur_Latn`, 25%): `250,000,106`
  - `wikimedia/wikipedia` (`20231101.tr`, 15%): `150,000,131`
- Documents: processed `1,758,206`, kept `1,642,260`, dropped `115,946`
- Tokens: train `979,917,217`, val `20,082,801`, total `1,000,000,018`, `val_ratio_actual=0.0201`
- Shards: `data/shards/train_0000.bin`–`train_0019.bin` (0–18: 50,000,000 tokens; `train_0019.bin`: 29,917,217 tokens) + `val.bin` (20,082,801 tokens)
- Persistence: `data/shards/dedup_hashes.bin` (paragraph hashes), `data/shards/etl_state.json` (per-source offsets/counters), `data/shards/stats.json`
- Resume behavior: `run_etl.py --resume` continues from saved source offsets, appends to `val.bin`, never overwrites existing shards; covered by `test_resume_no_duplicates_and_val_append`
- Elapsed: `3415.02s` (~292k tok/s), exit code `0`

## Phase 1 Integrity Check (`scripts/verify_shards.py`, `logs/verify_shards.json`)
- Errors: none. 20 train shards + `val.bin` all non-empty, even byte size, token IDs in `[1, 16383]` (< 16384)
- Totals match: train `979,917,217`, val `20,082,801`, total `1,000,000,018`, `val_ratio_actual=0.0201`
- Random decoded samples:
  - train (`train_0003.bin`): "ya takılmıştı. Trump söz konusu mahkeme kararlarını ‘kötü kararlar’ olarak değerlendirdi, ‘Kararname kötü değil, mahkemeler kötü’ dedi. ..."
  - train (`train_0008.bin`): "yerinde, Adnan Bey, iki bacağınız taşır geniş kalçalarınızı, iki bacağınızla çıkarsınız huzuruna Eisenhower'in, ..."
  - val (`val.bin`): "yargılanacaktı. - Osmanlı Devleti Müttefik Devletlere kaldırdığı kapitülasyonları yeniden tanıyacaktı. ... Sevr Antlaşması 10 Ağustos 1920 tarihinde ..."
  - val (`val.bin`): "adet döngünüzü etkileyerek adet sürenizde dengesizliğe neden olabilir ... Anksiyete hamile kalmanızı da zorlaştırabilir. ..."

## Phase 1B Decontamination & Val Audit (`scripts/audit_decontamination.py`, `scripts/decontaminate_shards.py`)
- `val.bin` quality (500 random docs): `500/500` (100%) Turkish diacritics, `0` short (`<120` chars), `0` weird-char (`>2%`), `0` leaked special tokens (`<|pad|>`, `<|mask|>`, `<|user|>`, `<|assistant|>`).
- Pre-clean hits detected across 1B tokens (16-token exact probes, multi-window removal): `olympiad_tr` (105/2,672 = 3.93% via `finepdfs-edu` TÜBİTAK PDFs), `bilmecebench_tr` (2/269), `belebele_tr` (1/1,261).
- Surgical cleanup removed **84 document spans** (`208,576` tokens, `0.021%` of corpus): `olympiad_tr: 77`, `belebele_tr: 2`, `bilmecebench_tr: 2`, `xquad_tr: 2`, `hakembench_state: 1`. (`val.bin` had 0 hits.)
- Post-clean audit (`logs/decontamination_audit.json`): **0 / 9,030 unique probes (0.000%)** across `hakembench_canary`, `hakembench_state`, `gsm8k_tr`, `arc_tr`, `olympiad_tr`, `belebele_tr`, `xquad_tr`, `humanevalplus_tr`, `bilmecebench_tr`.
- Final corpus counts (`verify_shards.json`, `errors: []`): train `979,708,641`, val `20,082,801`, total `999,791,442`, `val_ratio_actual=0.0201`.

## Phase 2 Baseline Models & GPU Benchmark (`src/anj/models/`, `src/anj/training/`, `scripts/train.py`)
- Exact parameter parity (`vocab_size=16,384`, `d_model=512`, `n_heads=8`, `n_layers=13`, `d_ff=1408`, tied embeddings):
  - `ClassicARModel`: `50,148,864` params
  - `BlockMDLMModel` (`block_size=32`, BD3LM concatenated `[x_0 | x_t]`): `50,148,864` params
- Verified invariants (`tests/test_models.py`): zero clean-from-noisy leakage, exact KV-cache train/inference parity, 50-step single-batch overfit for both models.
- RTX 5060 Ti 16 GB BF16 benchmark (`seq_len=512`, `tok/step=32,768`):
  - `classic_ar` (`bs=32, ga=2`): `45,500 tok/s`, peak VRAM `9.16 GB` (~73 min for 200M tok)
  - `block_mdlm` (`bs=16, ga=4`): `20,400 tok/s`, peak VRAM `7.72 GB` (~163 min for 200M tok)
- Tests: `.venv/Scripts/python.exe -m pytest -v`: `15 passed in 14.49s`.

## Phase 2B PoC Run (`block_mdlm_poc_200m`, `logs/train_block_mdlm_poc.log`)
- Config: `configs/model_block_mdlm.yaml` (`50,148,864` params, `block_size=32`, `seq_len=512`, `bs=16`, `ga=4`, `tok/step=32,768`, `lr=6e-4` cosine)
- Runtime: `6,104` steps, `200,015,872` tokens, `10,144.08s` (`2h49m`), avg `19,717.5 tok/s`, peak VRAM `7.91 GB`, exit `0`
- Validation curve: `7.8132` (250) → `6.9791` (500) → `6.3725` (1000) → `5.8017` (2000) → `5.5565` (3000) → `5.4049` (4000) → `5.3083` (5000) → `5.2577` (6000) → **`5.2557` (6104, `val_ppl=191.66`)** — monotonic improvement across all 25 eval checkpoints
- Checkpoints: `checkpoints/block_mdlm_poc_200m/best.pt`, `last.pt`, `summary.json`; logged to `experiments/runs.jsonl`
- Turkish WFC entropy-collapse sample (`best.pt`):
  - `"Osmanlı Devleti tarihinde önemli bir"` → `"Osmanlı Devleti tarihinde önemli bir yere sahip olan Osmanlı Devleti..."`
  - `"Yapay zeka ve bilgisayar bilimleri alanında"` → `"Yapay zeka ve bilgisayar bilimleri alanında bilim ve teknoloji alanında..."`
  - Observation: grammatical Turkish roots/phrases emerge clearly; entropy-only greedy collapse exhibits repetition (ideal motivation for Phase 3 WFC backtracking).

## Phase 3 WFC + Backtracking Engine (`src/anj/inference/`, `scripts/demo_wfc.py`, `tests/test_wfc.py`)
- Implemented 3 strategies (`random`, `wfc_entropy`, `wfc_backtrack`) with KV-cache progression, confidence-drop re-masking, `max_backtracks_per_block` guard, and optional repetition penalty.
- Visualizers: `render_step_rich` / `run_rich_live_demo` (terminal) and `render_trace_html` (notebooks) using dim gray (`<|mask|>`), green (collapsed), yellow (backtracked).
- Tests: `.venv/Scripts/python.exe -m pytest -v`: **`20 passed in 4.79s`** (termination, KV progression, deterministic backtrack trigger + bound, Rich/HTML rendering).
- Live benchmark on `checkpoints/block_mdlm_poc_200m/best.pt` (2 blocks / 64 tokens, `logs/wfc_demo.json`, `logs/wfc_trace.html`):
  - `"Ankara'da bugün hava"`: `random` (`uniq=0.61, birep=0.06`), `wfc_entropy` (`uniq=0.62, birep=0.14`), `wfc_backtrack` (`bt=6, uniq=0.62, birep=0.21`), `wfc_backtrack_rp` (`bt=5, uniq=0.84, birep=0.03`, `1.63s`).
  - `"Osmanlı Devleti tarihinde önemli bir"`: `random` (`uniq=0.62, birep=0.08`), `wfc_entropy` (`uniq=0.59, birep=0.19`), `wfc_backtrack` (`bt=9, uniq=0.56, birep=0.29`), `wfc_backtrack_rp` (`bt=16, uniq=0.75, birep=0.11`, `1.85s`).
  - `"Yapay zeka ve bilgisayar bilimleri alanında"`: `random` (`uniq=0.30, birep=0.46`), `wfc_entropy` (`uniq=0.52, birep=0.25`), `wfc_backtrack` (`bt=5, uniq=0.36, birep=0.54`), `wfc_backtrack_rp` (`bt=2, uniq=0.84, birep=0.03`, `1.52s`).
- Key finding: pure backtracking detects low-confidence contradictions on real logits, and pairing it with `repetition_penalty=1.15` prevents re-picking the same loop token, lifting `uniq` from `0.30–0.62` to `0.75–0.84` and cutting `birep` to `0.03–0.11`.

## Phase 4 Experimental Motors & Colab Runner (`src/anj/models/layers.py`, `notebooks/`)
- **4-Way 50M Parameter Parity (`pytest` 28/28 passed):**
  - `classic_ar`: `50,148,864`
  - `block_mdlm`: `50,148,864`
  - `complex_phase` (`n_layers=14, d_ff=3200`, `ComplexLinear` + modReLU `ComplexSwiGLU`): `50,172,288` (`+0.047%`)
  - `tucker_3d` (`n_layers=13, d_ff=1184, tucker_rank=64`, `Tucker3DFFN` 3D core): `50,362,701` (`+0.426%`)
- **RTX 5060 Ti 15-step BF16 GPU Check (`tok/step=32,768`, `bs=8, ga=8`):**
  - `complex_phase`: `6,721–6,796 tok/s`, peak VRAM `10.50 GB`, loss `9.8061 → 8.6906` (`val=8.6172`), `gnorm=1.46` (finite & stable)
  - `tucker_3d`: **`20,041–20,248 tok/s`** (matches baseline speed!), peak VRAM **`5.45 GB`**, loss `9.7985 → 8.2873` (`val=8.2493`), `gnorm=0.44`
- **Auto VRAM Scaling (`recommend_batch_config` + `notebooks/01_local_or_colab_train.ipynb`):**
  - Automatically adapts micro-batch size for `80 GB` A100, `40 GB` A100, `24 GB` L4, and `16 GB` T4/RTX 5060 Ti while preserving exact `effective_batch = 64` seqs (`32,768 tok/step`).
  - Includes dynamic OOM fallback (halve `batch_size`, double `grad_accum`, auto `--resume`), `torch.compile` on Colab Linux, FP16 `GradScaler` fallback for T4, and Drive-backed checkpoints every `250` steps + `runs.jsonl`.
- **Notebooks:** `01_local_or_colab_train.ipynb`, `02_wfc_visualizer.ipynb`, `03_experiment_report.ipynb`.

## Phase 4 Colab A100-40GB 1B-Token Results (live)
| Run | Variant | Params | Tokens | Elapsed | Avg tok/s | Peak VRAM | Best Val Loss | Final Val PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `classic_ar` | `50,148,864` | `1,000,013,824` | `3,886.7s` (`64.8m`) | `257,291.4` | `11.17 GB` | **`3.3257`** | **`27.83`** |
| `block_mdlm_1b` | `block_mdlm` | `50,148,864` | `1,000,013,824` | `8,399.7s` (`140.0m`) | `119,054.1` | `9.85 GB` | **`4.7708`** | **`118.05`** |
| `tucker_3d_1b` | `tucker_3d` | `50,362,701` | `1,000,013,824` | `10,251.5s` (`170.9m`) | `97,547.7` | `13.31 GB` | **`4.7808`** | **`119.20`** |
| `quantum_phase_1b` | `complex_phase` | `50,172,288` | `1,000,013,824` | `8,076.6s` (resumed from 18k) | `~50,787` (steady-state)* | `10.69 GB` | **`4.8031`** | **`121.95`** |

*(\*Trainer's raw `avg_tok_per_sec=123,816.3` divided total `1B` tokens by only the resumed segment `8,076.6s` (`12,518` steps = `410.2M` tokens). True steady-state throughput is `~50.8k tok/s`, ~`5.5h` total.)*

## Phase 5 Final Results (Local RTX 5060 Ti, `0 CU`)
- **Checkpoint verification (`strict=True`):** all 4 `best.pt` loaded cleanly with exact param counts and `best_val_loss`.
- **1B WFC + Backtracking Demo (`logs/phase5_generation_1b.json`):** `wfc_backtrack_rp` slashed bigram repetition (`0.56→0.00`, `0.30→0.00` on `block_mdlm_1b`; `0.43→0.11`, `0.10→0.00` on `quantum_phase_1b`).
- **`TR-Eval` Zero-Shot (`logs/treval_results.json`, `belebele_tr` n=900, `arc_tr` n=1,172):**
  - `classic_ar_1b`: `belebele_tr` `acc_norm=26.89%` (`raw=29.44%`), `arc_tr` `acc_norm=21.25%`
  - `block_mdlm_1b`: `belebele_tr` **`acc_norm=30.56%`** (`raw=28.67%`), `arc_tr` `acc_norm=22.10%`
  - `tucker_3d_1b`: `belebele_tr` `acc_norm=29.11%`, `arc_tr` **`acc_norm=22.95%`**
  - `quantum_phase_1b`: `belebele_tr` `acc_norm=28.89%`, `arc_tr` `acc_norm=22.35%`
- **`HakemBench v1.0` Pure Zero-Shot (`logs/hakembench_zeroshot.json`, `n=4,275`, 0% benchmark training):**
  - `classic_ar_1b`: overall **`38.71%`**, `noul` `acc=55.69% brier=0.6151 ece=0.2008`, `score=26.29%`, `choice=12.50%`
  - `block_mdlm_1b`: overall `34.11%`, `noul` `brier=0.5237 ece=0.1478`, `score` **`29.68%` (`ece=0.0973`)**, `choice=50.31%`
  - `tucker_3d_1b`: overall `33.43%`, `noul` **`brier=0.5173`** `ece=0.1411`, `score=25.32%`, `choice=49.38%`
  - `quantum_phase_1b`: overall **`36.28%`**, `noul` `brier=0.5177` **`ece=0.1364`**, `score=27.74%`, `choice` **`61.88%`**
- **`ANJ-1-Instruct` SFT (`logs/sft_results.json`, 8K pairs, 2 epochs, `4m37s`):**
  - `classic_ar_1b`: `2.8519 → 2.2641`; `block_mdlm_1b`: `4.1788 → 3.9555`
  - Saved `checkpoints/anj-1-instruct-classic_ar_1b/best.pt` and `checkpoints/anj-1-instruct-block_mdlm_1b/best.pt`
- **Charts & Report:** `reports/phase4_comparison.png`, `reports/phase5_benchmarks.png`, `reports/final_report.md`.

## Next Step
- Publish weights + model cards to Hugging Face (`i-and-others`), run HakemBench probe robustness sets (permutation/paraphrase), and plan `ANJ-2` (150M–250M scale with winning diffusion + optional attention-only complex-phase hybrid).

## ANJ-1.1 Local Verification (`attn_complex`, Probes, WFC Verifier, Kaggle Runner)
- **Model parity:** `configs/model_attn_complex.yaml` (`n_layers=14, d_ff=1600`, `use_complex_attn=true`, real `SwiGLU` FFN) = `50,149,888` params (`+1,024` / `+0.002%` vs `block_mdlm` `50,148,864`).
- **Trainer DDP & resume:** Added `torchrun` DDP support (`DistributedSampler`, `no_sync()`, rank-0 saves), `--seed`, `--max-wall-seconds`, `rng_cpu`/`scaler_state`/`elapsed_total_s`, and `segment_tok_per_sec` in `summary.json`.
- **Tests:** `.venv/Scripts/python.exe -m pytest -q`: **`42 passed in 6.29s`** (32 existing + 10 ANJ-1.1 tests covering parity, leakage, KV/hidden parity, 50-step overfit, DDP batch sizing, verifier roundtrip/solver, probe metrics, and notebook JSON/AST).
- **RTX 5060 Ti benchmark (`bs=16, seq_len=512`):**
  - `block_mdlm`: `20,575 tok/s` (`BF16`), `21,111 tok/s` (`FP16`), VRAM `7.72 GB`.
  - `attn_complex`: `17,021 tok/s` (`BF16`), VRAM `9.15 GB` (`0.827x` baseline throughput vs `quantum_phase` `~6.7k tok/s`). *(FP16 variance observed locally: `17,576` vs `5,928 tok/s`; Kaggle micro-benchmark measures real T4x2 FP16 throughput.)*
- **Smoke tests (temp logs cleaned):**
  - `train.py --resume` (`attn_complex`, `seed=42`): `step 3 (val_loss=9.1405) -> step 6 (val_loss=8.9739)`, `completed=true`.
  - `scripts/run_hakembench_probes.py` (`block_mdlm_1b`, 16/probe, zero-shot): verified option-order sensitivity on `permutations` (`flip=100.00%`), `paraphrase` (`noul_ece=0.0656`, `temp_cv=0.0116`, `flip_vs_base=0.00%`), `slots` (`flip_vs_base=6.25%`).
  - `scripts/train_wfc_verifier.py` (`block_mdlm_1b`): 256-block run beat fixed `conf<0.08` at matched backtrack budget (`flagged=0.1839`: `prec 0.9387 vs 0.9057`, `f1 0.3820 vs 0.3685`, `auroc 0.7939 vs 0.7706`); `--eval-mc --max-mc-items 6` (`Belebele-TR`/`ARC-TR`) verified end-to-end (`exit 0`). *(Smaller 128-block smoke had lower verifier AUROC `0.7534 vs 0.7838`; Kaggle uses `4096/1024` blocks, `15` epochs.)*
- **Kaggle runner:** `notebooks/04_kaggle_anj1_1.ipynb` ready for `GPU T4 x2` (`FP16 + DDP`, `anj1-turkish-shards`, auto-skip/resume, wall-clock guard, optional private HF backup, `/kaggle/working/anj1_1_summary.json` + `anj1_1_comparison.md`).

## ANJ-1.1 Completed Results (`reports/anj1_1_report.md`)
- **`attn_complex_s42_1b` (Kaggle `T4 x2` FP16 DDP, `1B` tok, `seed=42`):** `best_val_loss=4.7924` (`val_ppl=120.84`, `~0.80x` `block_mdlm` speed, `5.28 GB` VRAM) — beat `quantum_phase_1b` (`4.8031`, `~2x` slower) and `ufakzeka-1-base` (`Belebele-TR 30.00%` vs `29.67%`).
- **`HakemBench v1.0` zero-shot (`n=4,275`):** `noul ECE=0.1428` (4th diffusion model beating `classic_ar 0.2008` and `ufakzeka-1-base 0.2190`), **#1 `score`** (`acc=31.29%`, `ECE=0.0637`), **#1 `choice ECE`** (`0.1519`).
- **Probes (`paraphrase`/`slots`) & Selective Abstention (`AURC`):** Temperature scaling narrows raw `classic_ar` `noul` ECE gap (`0.2152 -> 0.0785`), but temperature-invariant `noul conf_auroc` separates architectures cleanly: `classic_ar` `0.410-0.436`, `block_mdlm` `0.442-0.523`, structured diffusion (`tucker_3d` / `quantum_phase` / `attn_complex`) **`0.642-0.676`**. Honest trade-off: `classic_ar` leads `slots` acc (`40.43%`) and flip (`0.71%`).
- **`WFCVerifierHead` (`133,633` params, 2/2 verified):** On `block_mdlm_1b`, matched-budget `val.bin` `AUROC 0.7920 -> 0.8437` (`prec 0.9397 -> 0.9637`); `rp=1.15` decode cuts `bt 13.33 -> 2.67` (`steps 77.33 -> 66.67`, `birep 0.026 -> 0.011`); MC refinement lifts `Belebele-TR 30.56% -> 31.00%` and `ARC-TR 22.10% -> 22.87%`.
- **Charts:** `reports/anj1_1_calibration.png`, `reports/anj1_1_verifier.png`.
