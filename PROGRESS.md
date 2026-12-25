# ANJ-1 Progress Log

| Date | Phase | Status | Commit | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Phase 0: Environment, Repo & Hygiene | Done | `bec55ec` | Git repo, `MITNC-1.0` `LICENSE`, `.gitignore`, `pyproject.toml`, `README.md`, `check_env.py` verified |
| 2026-12-23 | Phase 1: Turkish Data ETL & 16K BPE Tokenizer | Done | `c31261f` | Clean 1B-token ETL: weighted 60/25/15 mixing, persistent dedup, resumable state, 2.01% val; 20 train shards + `val.bin`; integrity check passed; `pytest` 9/9 |
| 2026-12-24 | Phase 1B: Decontamination & Val Audit | Done | `6064e8f` | Audited `val.bin` (500/500 Turkish, 0 short/noisy) + scanned all 1B tokens vs HakemBench & 7 TR-Eval datasets; removed 84 contaminated spans (208,576 tok, 0.021%); post-clean audit 0/9,030 hits (0.000%) |
| 2026-12-25 | Phase 2: Baseline 50M Models (`classic_ar` & `block_mdlm`) | Done (`block_mdlm` 200M PoC) | `a57825b` | Exact param parity `50,148,864` each; `pytest` 15/15; `block_mdlm_poc_200m` finished (exit 0, 2h49m, `val_loss=5.2557`, `val_ppl=191.66`, readable Turkish verified) |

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

## Next Step
- Phase 3: implement WFC + backtracking solver (`src/anj/inference/wfc_solver.py`, `visualizer.py`, `scripts/demo_wfc.py`, `tests/test_wfc.py`). Optionally run `classic_ar_poc_200m` (~73 min) for a direct 200M-token AR vs. block-diffusion comparison.
