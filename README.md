# ANJ-1 — Matched 50M Turkish Block-Diffusion & Experimental Architectures

![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-0F766E)
![Scale: 50M Params](https://img.shields.io/badge/params-~50M%20matched-1D4ED8)
![Data: 1B Turkish](https://img.shields.io/badge/corpus-1B%20Turkish%20tokens-B45309)
![Leakage: 0.000%](https://img.shields.io/badge/benchmark%20leakage-0%20%2F%209%2C030%20(0%25)-16A34A)
![Tests: 32 passed](https://img.shields.io/badge/pytest-32%20passed-6D28D9)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Research-FFDD00?logo=buymeacoffee&logoColor=000000)](https://buymeacoffee.com/iandothers)

**Organization:** I&Others  
**Hugging Face Organization:** **[`huggingface.co/i-and-others`](https://huggingface.co/i-and-others)**  
**Interactive Architecture Visualizer (Live):** **[`i-and-others.github.io/anj-1/reports/anj1_interactive.html`](https://i-and-others.github.io/anj-1/reports/anj1_interactive.html)** *(live animated Classic AR vs. Block MDLM + WFC Backtracking, clickable attention masks, Tucker 3D core, and Quantum Phase wave interference!)*  
**Full Research Report:** **[`reports/final_report.md`](reports/final_report.md)**  
**Roadmap (`ANJ-1.1` → `ANJ-2`):** **[`docs/ROADMAP.md`](docs/ROADMAP.md)**  
**Compute Grant Guide:** **[`docs/COMPUTE_GRANTS.md`](docs/COMPUTE_GRANTS.md)**

---

## Why ANJ-1 Exists

ANJ-1 is **not** a chatbot product claim — it is an **honest, reproducible, from-scratch ~50M-parameter Turkish architecture experiment**. Under identical data (`999.8M` decontaminated Turkish tokens) and matched `~50M` parameter budgets, we compare:

1. **`classic_ar`:** Standard causal Transformer control baseline (`50,148,864` params).
2. **`block_mdlm`:** Block Diffusion / Masked Diffusion Language Model (`block_size=32`, `50,148,864` params).
3. **`tucker_3d`:** `block_mdlm` + Tucker-decomposed 3D bilinear core FFN (`50,362,701` params).
4. **`quantum_phase`:** `block_mdlm` + paired `bf16` real/imaginary `ComplexLinear` & modReLU `ComplexSwiGLU` (`50,172,288` params).
5. **WFC + Backtracking Solver:** Training-free entropy-ordered Wave Function Collapse decoding with confidence-drop re-masking.

---

## Key Verified Findings (Honest Summary)

- **Zero Benchmark Leakage:** Audited against `ufakai/HakemBench` (`canary` + `state`) and all 7 `tr-eval-harness` suites — **`0 / 9,030` (`0.000%`)** exact 16-token probe hits after surgical cleanup (`84` overlapping spans / `0.021%` removed). `HakemBench` was evaluated **100% zero-shot** (never trained on any split).
- **WFC + Backtracking Kills Repetition:** On `block_mdlm_1b`, adding confidence-drop backtracking + `rp=1.15` cut bigram repetition from **`0.56 → 0.00`** and lifted unique token ratio from **`0.33 → 0.92`**.
- **50M Diffusion Beats 182.5M `ufakzeka-1` on Calibration & Reading Comprehension:**
  - `block_mdlm_1b` (`50.1M`) outperformed `ufakzeka-1-base` (`182.5M`, **3.64× larger**) on `Belebele-TR` `acc_norm` (**`30.56%`** vs `29.67%`).
  - **All three `50M` diffusion models** outperformed both `50M classic_ar` and `182.5M ufakzeka-1` on `HakemBench noul` probability calibration (**`ECE 0.136–0.148`** vs `0.201–0.219`) in both Base and Instruct regimes — with **`quantum_phase_1b` #1 in both**.
- **Known Limitations (No Hype):** Raw chat fluency at `50M` / `1B` tokens is limited — factual recall and reliable multi-turn stopping require scaling (`ANJ-2`, `150M–250M` params, `3B–5B+` tokens) and native non-translated Turkish dialogue data.

---

## Phase 4 — Pre-Training Results (`50M × 1B Tokens`, `A100-SXM4-40GB`)

![Phase 4 Comparison](reports/phase4_comparison.png)

<details>
<summary><b>Click to expand full pre-training metrics table</b></summary>

| Run | Params | Tokens | Wall Time | Steady-State tok/s ↑ | Peak VRAM ↓ | Best Val Loss ↓ | Val PPL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classic_ar_1b` | `50,148,864` | `1,000,013,824` | `64.8m` | `257,291` | `11.17 GB` | **`3.3257`** | **`27.83`** |
| `block_mdlm_1b` | `50,148,864` | `1,000,013,824` | `140.0m` | `119,054` | `9.85 GB` | **`4.7708`** | **`118.05`** |
| `tucker_3d_1b` | `50,362,701` | `1,000,013,824` | `170.9m` | `97,548` | `13.31 GB` | **`4.7808`** | **`119.20`** |
| `quantum_phase_1b` | `50,172,288` | `1,000,013,824` | `~5.5h`* | `~50,787`* | `10.69 GB` | **`4.8031`** | **`121.95`** |

*(\*`quantum_phase_1b` resumed from step 18,000; `~50,787 tok/s` reflects true steady-state throughput.)*

</details>

---

## Phase 5 — Head-to-Head vs. `ufakai/ufakzeka-1` (`182.5M`, 3.64× Larger)

![ANJ-1 vs ufakzeka-1](reports/vs_ufakzeka.png)

<details>
<summary><b>Click to expand full 10-model benchmark table (Base &amp; Instruct)</b></summary>

| Regime | Model | Params | `Belebele-TR` `acc_norm`↑ | `ARC-TR` `acc_norm`↑ | `HakemBench` Overall↑ | `HB noul` Brier↓ | `HB noul` ECE↓ | `HB score` Acc↑ | `HB choice` Acc↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | `ufakzeka-1-base` | `182.5M` | `29.67%` | `22.78%` | **`38.74%`** | `0.5978` | `0.2190` | `18.71%` | `37.19%` |
| Base | `classic_ar_1b` | `50.1M` | `26.89%` | `21.25%` | `38.71%` | `0.6151` | `0.2008` | `26.29%` | `12.50%` |
| Base | `block_mdlm_1b` | `50.1M` | **`30.56%`** | `22.10%` | `34.11%` | `0.5237` | `0.1478` | **`29.68%`** | `50.31%` |
| Base | `tucker_3d_1b` | `50.4M` | `29.11%` | **`22.95%`** | `33.43%` | **`0.5173`** | `0.1411` | `25.32%` | `49.38%` |
| Base | `quantum_phase_1b` | `50.2M` | `28.89%` | `22.35%` | `36.28%` | `0.5177` | **`0.1364`** | `27.74%` | **`61.88%`** |
| Instruct | `ufakzeka-1` *(Chat)* | `182.5M` | **`29.78%`** | `20.48%` | `38.46%` | `0.6236` | `0.1999` | `24.03%` | `24.69%` |
| Instruct | `classic_ar_1b` *(SFT v2)* | `50.1M` | `27.44%` | `19.88%` | **`38.62%`** | `0.6353` | `0.2425` | `19.68%` | `12.19%` |
| Instruct | `block_mdlm_1b` *(SFT v2)* | `50.1M` | `29.33%` | `22.10%` | `33.38%` | `0.5582` | `0.1860` | `25.65%` | `39.69%` |
| Instruct | `tucker_3d_1b` *(SFT v2)* | `50.4M` | `27.33%` | **`23.29%`** | `35.93%` | `0.5558` | `0.1771` | `25.97%` | **`57.50%`** |
| Instruct | `quantum_phase_1b` *(SFT v2)* | `50.2M` | `27.78%` | `21.42%` | `36.09%` | **`0.5313`** | **`0.1564`** | **`29.84%`** | `53.75%` |

*Methodological note: `ufakzeka-1` uses a 40,960-vocab Qwen3 tokenizer vs. our 16,384-vocab BPE; chat models were scored with identical raw continuation log-likelihood without chat templates for apples-to-apples comparison.*

</details>

---

## Roadmap: What Comes Next?

Full plan: **[`docs/ROADMAP.md`](docs/ROADMAP.md)**

- **`ANJ-1.1` (Same `50M` Scale — Confirming the 2 Strongest Signals):**
  1. **Attention-only `ComplexLinear`:** Keep fast real `SwiGLU`, move complex phase strictly into Attention (`~100k+ tok/s`) across **3 random seeds** + `HakemBench` **permutation / paraphrase / slot probes**.
  2. **Learned WFC Backtrack Verifier Head:** Replace the fixed `0.08` confidence threshold with a lightweight per-token verifier head predicting contradictions directly.
- **`ANJ-2` (`150M–250M` Scale, `3B–5B+` Turkish Tokens):**
  - Scale whichever architecture wins `ANJ-1.1` into an over-trained regime with native multi-turn Turkish dialogue SFT, calibrated abstention, and reliable `<|eos|>` stopping.

---

## Support Open Turkish AI Research

I&Others is an independent, self-funded open-science effort — every experiment, negative result, and evaluation harness is released openly. If you want to help fund GPU compute for **`ANJ-1.1`** (3-seed calibration verification) and **`ANJ-2`** (`150M–250M` scaling):

- **Compute Grants / Research Collaboration:** See ready-to-send templates in [`docs/COMPUTE_GRANTS.md`](docs/COMPUTE_GRANTS.md).

<p align="left">
  <a href="https://buymeacoffee.com/iandothers" target="_blank">
    <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="52" width="217" />
  </a>
</p>

---

## Reproduce (Local or Colab)

```bash
uv venv
uv pip install -e .
python scripts/check_env.py
pytest -v
```

- **Zero-touch Colab training** (auto-detects `80/40/24/16 GB` GPU VRAM, auto-skips finished runs, auto-resumes from Drive): [`notebooks/01_local_or_colab_train.ipynb`](notebooks/01_local_or_colab_train.ipynb)
- **Interactive WFC & Architecture Visualizer:** [`reports/anj1_interactive.html`](reports/anj1_interactive.html)
- **CLI Side-by-Side Tester:** `python scripts/ask_all.py` (Base) or `python scripts/ask_all.py --instruct` (SFT v2)

## Citation

Authors: **Muhammet Arslan**, **Umut Yanık** (`I&Others`). See also [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{anj1_2026,
  title        = {ANJ-1: Matched 50M Turkish Block-Diffusion and Experimental Architecture Comparisons},
  author       = {Arslan, Muhammet and Yan{\i}k, Umut},
  year         = {2026},
  howpublished = {I\&Others, GitHub and Hugging Face},
  url          = {https://github.com/I-and-Others/anj-1}
}
```

## License

Licensed under [MITNC-1.0](LICENSE). Copyright (c) 2026 I&Others.
