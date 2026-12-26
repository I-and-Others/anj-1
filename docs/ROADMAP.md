# ANJ Research Roadmap (`ANJ-1` → `ANJ-1.1` → `ANJ-2`)

**Organization:** I&Others  
**Principle:** Follow verified quantitative signals across matched budgets, seeds, and scales — report negative and positive findings equally transparently.

---

## Completed: `ANJ-1` (`50M` × `1B` Turkish tokens)
- Verified `0 / 9,030` (`0.000%`) benchmark-decontaminated `1B` Turkish corpus (`60%` FineWeb2-HQ, `25%` finepdfs-edu, `15%` Wikipedia) + `16K` byte-level Turkish BPE tokenizer.
- Exact `50M`-parameter 4-way pre-training comparison on `A100-SXM4-40GB` (`classic_ar`, `block_mdlm`, `tucker_3d`, `quantum_phase`).
- Training-free **WFC + Backtracking** decoding (`birep: 0.56 → 0.00`, `uniq: 0.33 → 0.92` on `block_mdlm_1b`).
- 10-model zero-shot evaluation (`TR-Eval` + `HakemBench v1.0`) against `182.5M ufakzeka-1-base` and `ufakzeka-1`.
- **Two strongest signals discovered:**
  1. All 3 diffusion models beat both `50M classic_ar` and `182.5M ufakzeka-1` on `HakemBench noul` probability calibration (`ECE: 0.136–0.148` vs `0.201–0.219`), with `quantum_phase_1b` #1 in both Base (`0.1364`) and Instruct (`0.1564`).
  2. `block_mdlm_1b` (`50.1M`) beat `182.5M ufakzeka-1-base` on `Belebele-TR` `acc_norm` (`30.56%` vs `29.67%`).

---

## Next: `ANJ-1.1` (Same `50M` Scale — Isolating the 2 Signals)

Why **`ANJ-1.1`** (and not `ANJ-2` yet)? Because both hypotheses keep the exact `50M` parameter scale and focus strictly on **confirming or falsifying** the signals found in `ANJ-1` before investing larger compute.

### Hypothesis 1 — Attention-Only `ComplexLinear` Calibration Study
- **Problem:** Full `complex_phase` (`ComplexLinear` + `ComplexSwiGLU`) ran at `~50.8k tok/s` (`2.3×` slower than `block_mdlm`).
- **Change:** Keep fast real-valued `SwiGLU` FFN, apply paired `bf16` `ComplexLinear` **only inside Attention (`Q, K, V, O`)** — targeting `~100k+ tok/s` on A100-40GB.
- **Validation Protocol:**
  - Train across **3 independent random seeds** (`42, 123, 777`) vs. matched `block_mdlm` baseline (`50M`, `1B` tokens).
  - Run `ufakai/HakemBench` **probe robustness suites** (`permutations`, `paraphrase`, `slots`) to test whether the `ECE` / `Brier` calibration advantage holds under option-order perturbations and temperature scaling.
- **Success Criterion:** Statistically significant lower `ECE` / `Brier` across all 3 seeds and probe sets at `<= 1.15×` baseline training time.

### Hypothesis 2 — Learned WFC Backtrack / Verifier Head
- **Problem:** Heuristic confidence-drop backtracking (`threshold=0.08`) adds extra forward passes and still relies on a fixed scalar threshold.
- **Change:** Attach a lightweight per-token binary verifier head (trained on masked-block self-consistency errors) to predict *which* already-collapsed token contradicts the active block.
- **Validation Protocol:**
  - Measure decoding steps, backtrack precision, bigram repetition, and downstream `Belebele-TR` / `ARC-TR` accuracy vs. fixed-threshold `wfc_backtrack`.
- **Success Criterion:** Lower repetition and higher coherence/accuracy with fewer wasted re-masking steps.

---

## Future: `ANJ-2` (`150M–250M` Parameters, `3B–5B` Turkish Tokens)
- Only launch once `ANJ-1.1` selects the winning architecture.
- Scale from `50M` / `1B` (`20 tok/param`, Chinchilla-optimal) to **`150M–250M` / `3B–5B+` tokens** (`over-trained` regime for sharper factual recall).
- Clean, native (non-translation) Turkish multi-turn chat SFT + calibrated abstention examples + explicit `<|eos|>` stopping alignment.
- Optional companion experiment: **`AR → Diffusion Adaptation`** on an open Turkish base model (e.g., `ufakzeka-1-base`, `182.5M`) to compare from-scratch vs. adapted block diffusion under matched compute.
