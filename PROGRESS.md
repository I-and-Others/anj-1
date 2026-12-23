# ANJ-1 Progress Log

| Date | Phase | Status | Commit | Notes |
| --- | --- | --- | --- | --- |
| 2026-12-23 | Phase 0: Environment, Repo & Hygiene | Done | `bec55ec` | Git repo, `MITNC-1.0` `LICENSE`, `.gitignore`, `pyproject.toml`, `README.md`, `check_env.py` verified |
| 2026-12-23 | Phase 1: Turkish Data ETL & 16K BPE Tokenizer | Done | `<etl-fix>` | Clean 1B-token ETL: weighted 60/25/15 mixing, persistent dedup, resumable state, 2.01% val; 20 train shards + `val.bin`; integrity check passed; `pytest` 9/9 |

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

## Tests
- `.venv/Scripts/python.exe -m pytest tests/test_etl.py -q`: `9 passed`

## Next Step
- Phase 2 is not started (on hold by user request).
