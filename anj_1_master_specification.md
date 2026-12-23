# ANJ-1 — Master Project Specification & Agent Playbook

**Organization:** I&Others (`I&Others AI`)  
**Hugging Face Namespace:** `i-and-others`  
**Model Series / Name:** `ANJ` / `ANJ-1` (Variants: `ANJ-1-Base`, `ANJ-1-Instruct`, `ANJ-1-Karar`)  
**Target Scale:** ~50M Parameters (strictly matched across all architectural experiments)  
**Primary Language:** Turkish (`tr`)  
**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`) — MIT + NO CLAUDE License  

---

## 1. Mission & Research Objective

Build a clean, reproducible, from-scratch ~50M parameter Turkish language model research repository to test whether experimental non-standard architectures can rival or outperform a standard autoregressive baseline under identical data and parameter budgets:

1. **Control Baseline (`classic_ar`):** Standard causal left-to-right Transformer (~50M params).
2. **Diffusion Baseline (`block_mdlm`):** Block Diffusion / Masked Diffusion Language Model (`block_size=32`, bidirectional within blocks, KV-cacheable across blocks, ~50M params).
3. **WFC + Backtracking Solver:** Training-free Wave Function Collapse decoding with entropy-ordered collapse and confidence-drop backtracking (re-masking).
4. **Experimental Motors (Feature-flagged inside `block_mdlm`, ~50M params):**
   - **Quantum-Inspired Phase Interference (`complex_phase`):** Complex-valued linear/attention projections implemented via paired `bf16` real/imaginary matrices for constructive/destructive interference.
   - **Compressed 3D Tensor Interaction (`tucker_3d`):** Factorized bilinear / Tucker-decomposed 3D tensor layers.
5. **External Evaluation:** Fair adapter-based evaluation on `ufakai/hakembench` (compared against `ufakzeka-karar` 150M) and `tr-eval/tr-eval-harness` (strictly zero benchmark contamination in training data).

---

## 2. Strict Agent Rules & Repository Hygiene

1. **License (`MITNC-1.0`):**
   - Fetch the official `LICENSE` from `https://raw.githubusercontent.com/the-shop/mitnc/main/LICENSE` and replace `Copyright (c) 2026 The Shop` with `Copyright (c) 2026 I&Others`.
   - In `pyproject.toml`, set:
     ```toml
     license = "LicenseRef-MITNC-1.0"
     license-files = ["LICENSE"]
     ```
2. **Zero AI / Claude Attribution:**
   - Never add `Co-Authored-By:` trailers, AI credits, or Claude references in git commits, code comments, docstrings, or `README.md`.
   - Use clean Conventional Commits (`feat:`, `fix:`, `exp:`, `docs:`, `chore:`, `test:`).
3. **Progress & Experiment Logging (No Lost State):**
   - After every completed task or phase, update `PROGRESS.md` with: date, phase/step status, git commit hash, key metrics (VRAM, tokens/sec, train/val loss), known issues, and exact next step.
   - Log every training/eval run as a single JSON line in `experiments/runs.jsonl`.
4. **Execution Boundary (Agent-Driven Execution):**
   - **Agent executes ALL commands:** Project setup, dependency install, code implementation, `pytest` unit tests, smoke tests, full ETL/sharding, full GPU training runs, and evaluation runs. Never ask the user to manually run PowerShell/CMD commands unless explicitly blocked by external credentials/hardware.
   - Always report a concise summary to the user at the end of each phase with verified metrics.
5. **Code + Notebook Architecture:**
   - All core logic MUST live in modular Python files under `src/anj/`.
   - Jupyter notebooks under `notebooks/` MUST be thin wrappers importing `src/anj/` so they run identically both locally in VS Code (Jupyter extension) and on Google Colab A100.

---

## 3. Hardware & Compute Budget

- **Local Dev Machine:** Single 16 GB VRAM NVIDIA GPU (BF16 supported). Used for all development, ETL, tokenizer training, smoke tests, 200M–300M token PoC runs, WFC demos, and SFT (<1 hr).
- **Cloud Compute:** Google Colab (~200 compute units, A100/L4). Reserved strictly for Phase 4 full 1B-token comparative training runs once code is 100% verified locally.

---

## 4. Target Repository Structure

```text
anj-1/
├── anj_1_master_specification.md  # This specification
├── PROGRESS.md               # Living progress log updated every phase
├── LICENSE                   # MITNC-1.0 (Copyright (c) 2026 I&Others)
├── README.md                 # Project overview, usage, results table
├── pyproject.toml            # Dependencies, build config, LicenseRef-MITNC-1.0
├── .gitignore                # Ignore data/, checkpoints/, *.bin, __pycache__, .venv
├── configs/
│   ├── tokenizer.yaml
│   ├── data_etl.yaml
│   ├── model_classic_ar.yaml
│   ├── model_block_mdlm.yaml
│   ├── model_quantum_phase.yaml
│   └── model_tucker_3d.yaml
├── src/anj/
│   ├── __init__.py
│   ├── data/
│   │   ├── etl.py            # Streaming fetch, cleaning, dedup, shard writer
│   │   ├── tokenizer.py      # 16,384 Turkish BPE training & wrapper
│   │   └── dataset.py        # Memory-mapped (.bin) dataset loader
│   ├── models/
│   │   ├── config.py         # Unified ModelConfig dataclass
│   │   ├── layers.py         # RMSNorm, RoPE, SwiGLU, ComplexLinear, Tucker3DLinear
│   │   ├── classic_ar.py     # Control Group: Standard Causal Transformer (~50M)
│   │   └── block_mdlm.py     # Block Diffusion Transformer (~50M, pluggable layers)
│   ├── inference/
│   │   ├── wfc_solver.py     # Random, Low-Entropy WFC, Backtracking WFC decoders
│   │   └── visualizer.py     # Live terminal (Rich) & notebook step visualizer
│   ├── training/
│   │   ├── trainer.py        # Shared BF16, AdamW, Cosine/WSD LR, grad accum, checkpointing
│   │   └── sft.py            # Chat SFT & Decision Head (HakemBench) fine-tuning
│   └── eval/
│       ├── hakembench_adapter.py
│       └── treval_adapter.py
├── scripts/
│   ├── check_env.py          # CUDA, BF16, VRAM benchmark
│   ├── run_etl.py
│   ├── train_tokenizer.py
│   ├── verify_shards.py      # Shard integrity check and random decode samples
│   ├── train.py
│   └── demo_wfc.py
├── notebooks/
│   ├── 01_local_or_colab_train.ipynb
│   ├── 02_wfc_visualizer.ipynb
│   └── 03_experiment_report.ipynb
├── experiments/
│   └── runs.jsonl            # Append-only structured metrics log
└── tests/
    ├── test_etl.py
    ├── test_models.py        # Param count parity (~50M), forward/backward shapes
    └── test_wfc.py           # Backtracking & masking invariants
```

---

## 5. Phase-by-Phase Implementation Plan

### Phase 0: Environment, Repo & Hygiene
**Goal:** Clean git repo, reproducible Python environment, verified GPU/BF16, `MITNC-1.0` license.
- Initialize git repository with `.gitignore`.
- Download and configure `MITNC-1.0` `LICENSE` for `I&Others`.
- Create `pyproject.toml` using `uv` or `venv` (PyTorch with CUDA, `tokenizers`, `datasets`, `pyyaml`, `rich`, `numpy`, `pytest`, `ipykernel`).
- Implement `scripts/check_env.py` to verify PyTorch version, CUDA device, BF16 support, and a quick matmul TFLOPS check.
- Create initial `PROGRESS.md` and `experiments/runs.jsonl`.
- **Acceptance Criteria:** `check_env.py` passes with BF16 enabled; `pytest` runs cleanly; `LICENSE` is valid `MITNC-1.0`.

---

### Phase 1: Turkish Data ETL & 16K BPE Tokenizer
**Goal:** Build a clean, fixed, deduplicated **1B-token Turkish pre-training corpus** (with a locked 2% validation split) and a dedicated **16,384-vocab Turkish BPE tokenizer**.
- **Data Sources (Streaming via Hugging Face `datasets`, NEVER include any TR-Eval or HakemBench data):**
  - `60%` `epfml/FineWeb2-HQ` (Turkish subset `tur_Latn`, high-quality filtered web)
  - `25%` `HuggingFaceFW/finepdfs-edu` (Turkish subset `tur_Latn`, educational PDFs)
  - `15%` `wikimedia/wikipedia` (`20231101.tr`, Turkish)
  - Sources are streamed with a weighted quota mixer. If a source is exhausted before its quota, the remaining quota is split over the active sources in proportion to their weights; an exhausted source is never rewound or repeated.
- **Cleaning & Deduplication (`src/anj/data/etl.py`):**
  - Normalize Unicode (NFC), strip HTML/URLs/emails/boilerplate, filter non-Turkish/noisy lines, enforce min/max document length and punctuation ratio.
  - Persistent paragraph deduplication: 64-bit paragraph hashes are written to `dedup_hashes.bin` and reloaded on resume.
  - Per-source offsets and token counters are checkpointed in `etl_state.json`. `--resume` continues from the saved source offsets, appends to `val.bin`, and does not rewrite existing shards or `val.bin`.
  - Reserve a deterministic **2% validation split** (`val.bin`, ~20M tokens) before sharding `train_*.bin` (`uint16` numpy memmap shards).
- **Tokenizer (`src/anj/data/tokenizer.py`):**
  - Train a byte-level BPE tokenizer with `vocab_size = 16384`.
  - Special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|mask|>`, `<|user|>`, `<|assistant|>`.
  - Include Turkish apostrophe/suffix sanity tests (`Ankara'da`, `evlerimizdekiler`, `gelmeyeceğim`).
- **Agent Smoke Test:** Run ETL + tokenizer on a 1,000-document sample (`--smoke-test`) and verify shard integrity + Turkish tokenization fertility.
- **Agent Full Run:** Agent runs `scripts/run_etl.py` to generate the full 1B-token shards and logs to `logs/etl.log` (local Phase 2 runs can slice the first 200M–300M tokens; Phase 4 Colab runs use the full 1B tokens).
- **Agent Integrity Check:** Run `scripts/verify_shards.py` over every `train_*.bin` and `val.bin` (non-empty, token IDs < 16384, decoded Turkish samples recorded in `PROGRESS.md`).
- **Acceptance Criteria:** `test_etl.py` passes; `val.bin` and `train_*.bin` load via memmap with zero corruption; tokenizer report logged in `PROGRESS.md`.

---

### Phase 2: Baseline 50M Models (`classic_ar` & `block_mdlm`)
**Goal:** Implement and verify both ~50M baselines on the exact same training loop and data loader.
- **Parameter Budget Parity:** Both models must land within `50M ± 2M` total parameters (tied input/output embeddings with `vocab_size=16384`, `d_model=512`, `n_heads=8`, `n_layers=12`–`14`, adjusted to match exact parameter count).
- **Model 2A (`classic_ar`):** Standard causal decoder-only Transformer (RMSNorm, RoPE, SwiGLU).
- **Model 2B (`block_mdlm`):** Block Diffusion Transformer:
  - Splits sequence into blocks of `block_size = 32`.
  - Attention mask: **causal across blocks** (previous blocks are clean and KV-cacheable), **bidirectional within the active noisy block**.
  - Training objective: sample mask ratio $t \sim \mathcal{U}(0.05, 1.0)$ per block, replace masked tokens with `<|mask|>`, compute weighted cross-entropy loss strictly on masked positions.
- **Shared Trainer (`src/anj/training/trainer.py`):**
  - `bf16` mixed precision, `AdamW`, gradient clipping (`1.0`), gradient accumulation, WSD/Cosine LR schedule, periodic validation loss on locked `val.bin`, checkpointing, and auto-logging to `experiments/runs.jsonl`.
- **Agent Smoke Test:** `test_models.py` verifies exact param counts, forward/backward passes, and a 50-step overfit test on 1 batch (loss must drop sharply).
- **Agent PoC Run:** Agent runs a local 200M-token PoC run of `block_mdlm` (and optionally `classic_ar`) on the 16 GB GPU.
- **Acceptance Criteria:** Both models pass `test_models.py`; PoC run produces readable Turkish tokens and logs val loss to `experiments/runs.jsonl`.

---

### Phase 3: WFC + Backtracking Inference Engine
**Goal:** Build the training-free Wave Function Collapse decoding engine on top of the Phase 2B `block_mdlm` checkpoint.
- Implement 3 pluggable decoding strategies in `src/anj/inference/wfc_solver.py`:
  1. `random`: Unmask $k$ random positions per step.
  2. `wfc_entropy`: Compute Shannon entropy $H(p_i) = -\sum p_i \log p_i$ for all `<|mask|>` positions in the active block; collapse the lowest-entropy positions first.
  3. `wfc_backtrack`: After collapsing new tokens, re-evaluate confidence of previously collapsed tokens in the active block; if any token's probability drops below `backtrack_threshold` (contradiction detected), re-mask it back to `<|mask|>` (with a max-backtrack guard to guarantee termination).
- Implement `src/anj/inference/visualizer.py` using `rich` (terminal) and HTML/IPython display (notebook):
  - Dim gray: `<|mask|>`
  - Green: newly collapsed tokens
  - Yellow: backtracked / re-masked tokens
- **Acceptance Criteria:** `test_wfc.py` verifies termination, KV-cache block progression, and backtracking triggers; `scripts/demo_wfc.py` renders live WFC collapse.

---

### Phase 4: Experimental Motors (`complex_phase` & `tucker_3d`) + Colab 1B Benchmark
**Goal:** Swap internal projection/FFN layers inside `block_mdlm` via config feature flags while keeping total parameters at ~50M, then run a fair 1B-token comparison on Colab A100.
- **Model 4A (`complex_phase` — Quantum-Inspired Phase Interference):**
  - Implement `ComplexLinear` using paired `bf16` real and imaginary weight matrices:
    $$(W_r + i W_i)(x_r + i x_i) = (W_r x_r - W_i x_i) + i(W_r x_i + W_i x_r)$$
  - Phase-aware activation (modReLU / split-complex SwiGLU) so constructive/destructive interference is preserved without slow `complex64` kernels.
- **Model 4B (`tucker_3d` — Compressed 3D Tensor Interaction):**
  - Implement factorized bilinear / Tucker-decomposed 3D interaction layers inside the FFN/attention projection so two representations interact multiplicatively without $O(d^3)$ parameter explosion.
- **Colab Runner (`notebooks/01_local_or_colab_train.ipynb`):**
  - Mounts Google Drive for checkpoints/shards, pulls repo, runs `scripts/train.py --config configs/model_*.yaml`, syncs `experiments/runs.jsonl`.
- **Acceptance Criteria:** Both experimental models match `50M ± 2M` params, pass gradient stability checks locally, and complete 1B-token runs on Colab A100 with a 4-way comparison table in `notebooks/03_experiment_report.ipynb`.

---

### Phase 5: Post-Training (`ANJ-1-Instruct` & `ANJ-1-Karar`) & External Benchmarks
**Goal:** Turn the winning `ANJ-1-Base` checkpoint into a conversational Turkish model and a HakemBench decision model.
- **5A — Chat SFT (`ANJ-1-Instruct`):**
  - Curate 5K–15K short, natural Turkish dialogues (`CohereForAI/aya_dataset` `tur` + filtered short Turkish chat pairs).
  - For `block_mdlm`, keep `<|user|> ...` unmasked and apply diffusion masking strictly to `<|assistant|> ...`.
- **5B — Decision Fine-Tune (`ANJ-1-Karar`) & HakemBench Adapter:**
  - Implement `src/anj/eval/hakembench_adapter.py` compatible with `ufakai/hakembench` (returns calibrated class probability distributions).
  - Compare `ANJ-1-Karar` (50M) directly against `ufakzeka-karar` (150M) and other published HakemBench baselines.
- **5C — TR-Eval Adapter:**
  - Implement `src/anj/eval/treval_adapter.py` (`lm-evaluation-harness` `LM` subclass) to run `tr-eval/tr-eval-harness` without modifying any benchmark code.
- **Acceptance Criteria:** Interactive Turkish chat works locally; HakemBench and TR-Eval scores are recorded in `README.md` and `PROGRESS.md`.