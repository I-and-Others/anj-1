"""Generate publication-quality matplotlib charts for ANJ-1.1 verified findings."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    hb_v1 = json.loads(Path("logs/hakembench_zeroshot.json").read_text(encoding="utf-8"))
    hb_ac = json.loads(Path("logs/hakembench_zeroshot_attn_complex_s42_1b.json").read_text(encoding="utf-8"))
    probes = json.loads(Path("logs/hakembench_probes_5models_aurc.json").read_text(encoding="utf-8"))["models"]
    wf_bm = json.loads(Path("logs/wfc_verifier_block_mdlm_1b.json").read_text(encoding="utf-8"))

    hb = {**hb_v1, "attn_complex_s42_1b": hb_ac}
    models = [
        "classic_ar_1b",
        "block_mdlm_1b",
        "tucker_3d_1b",
        "quantum_phase_1b",
        "attn_complex_s42_1b",
    ]
    labels = ["classic_ar", "block_mdlm", "tucker_3d", "quantum_phase", "attn_complex"]
    palette = ["#64748b", "#16a34a", "#d97706", "#7c3aed", "#2563eb"]

    # Chart 1: 5-Model HakemBench v1.0 Calibration & noul Selective Abstention (AUROC)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    fig.suptitle(
        "ANJ-1.1: 5-Way Matched 50M Turkish Pre-Training — Calibration & Selective Abstention (0% Eval Training)",
        fontsize=12.5,
        fontweight="bold",
    )

    x = np.arange(len(labels))
    w = 0.25
    noul_ece = [hb[m]["by_qtype"]["noul"]["ece"] for m in models]
    score_ece = [hb[m]["by_qtype"]["score"]["ece"] for m in models]
    choice_ece = [hb[m]["by_qtype"]["choice"]["ece"] for m in models]

    b0 = axes[0].bar(x - w, noul_ece, w, label="noul (n=1,715)", color="#2563eb")
    b1 = axes[0].bar(x, score_ece, w, label="score (n=620)", color="#16a34a")
    b2 = axes[0].bar(x + w, choice_ece, w, label="choice (n=320)", color="#d97706")
    axes[0].set_title("HakemBench v1.0 ECE (lower is better)")
    axes[0].set_ylabel("ECE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right")
    axes[0].set_ylim(0, 0.47)
    axes[0].legend(fontsize=8, loc="upper left")
    for bars in (b0, b1, b2):
        axes[0].bar_label(bars, fmt="%.2f", padding=2, fontsize=6.8)

    # Panel 2: noul Selective-Abstention AUROC (temperature-invariant ranking quality)
    base_auroc = [probes[m]["paired_base"]["aurc_noul"]["conf_auroc"] for m in models]
    slots_auroc = [probes[m]["slots"]["aurc_noul"]["conf_auroc"] for m in models]
    w2 = 0.34
    p0 = axes[1].bar(x - w2 / 2, base_auroc, w2, label="paired_base noul (n=225)", color="#0ea5e9")
    p1 = axes[1].bar(x + w2 / 2, slots_auroc, w2, label="slots noul (n=165)", color="#7c3aed")
    axes[1].axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.2, label="Random (0.50)")
    axes[1].set_title("noul Confidence AUROC (higher is better)")
    axes[1].set_ylabel("AUROC (conf -> correct)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right")
    axes[1].set_ylim(0.32, 0.78)
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].bar_label(p0, fmt="%.3f", padding=2, fontsize=7.2)
    axes[1].bar_label(p1, fmt="%.3f", padding=2, fontsize=7.2)

    # Panel 3: Paraphrase noul ECE (raw vs cross-validated temp scaling)
    para_raw = [probes[m]["paraphrase"]["noul"]["ece"] for m in models]
    para_cv = [probes[m]["paraphrase"]["noul"]["ece_temp_cv"] for m in models]
    q0 = axes[2].bar(x - w2 / 2, para_raw, w2, label="Raw ECE (T=1.0)", color="#f59e0b")
    q1 = axes[2].bar(x + w2 / 2, para_cv, w2, label="OOF Temp-Scaled ECE", color="#0f766e")
    axes[2].set_title("Paraphrase Probe noul ECE (n=67, lower is better)")
    axes[2].set_ylabel("ECE")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=18, ha="right")
    axes[2].set_ylim(0, 0.26)
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].bar_label(q0, fmt="%.3f", padding=2, fontsize=7.0)
    axes[2].bar_label(q1, fmt="%.3f", padding=2, fontsize=7.0)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "anj1_1_calibration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Hypothesis 2 — Learned WFC Verifier Head (block_mdlm_1b)
    vc = wf_bm["val_classification"]
    dec = wf_bm["wfc_decoding"]["means"]
    mc = wf_bm["mc_refinement"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    fig.suptitle(
        "ANJ-1.1 Hypothesis 2: Learned WFC Verifier Head (133K params) vs Fixed Heuristic (block_mdlm_1b)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Held-out val.bin error detection at exact matched backtrack budget (flagged=0.245)
    m_labels = ["Precision", "Recall", "F1", "AUROC"]
    mx = np.arange(len(m_labels))
    h_vals = [
        vc["heuristic_wfc_backtrack"]["precision"],
        vc["heuristic_wfc_backtrack"]["recall"],
        vc["heuristic_wfc_backtrack"]["f1"],
        vc["heuristic_wfc_backtrack"]["auroc"],
    ]
    v_vals = [
        vc["verifier_budget_matched"]["precision"],
        vc["verifier_budget_matched"]["recall"],
        vc["verifier_budget_matched"]["f1"],
        vc["verifier_budget_matched"]["auroc"],
    ]
    mb0 = axes[0].bar(mx - 0.18, h_vals, 0.36, label="Heuristic (conf<0.08)", color="#94a3b8")
    mb1 = axes[0].bar(mx + 0.18, v_vals, 0.36, label="Verifier (tau=0.902)", color="#16a34a")
    axes[0].set_title("val.bin Error Detection (flagged=0.245)")
    axes[0].set_xticks(mx)
    axes[0].set_xticklabels(m_labels)
    axes[0].set_ylim(0, 1.12)
    axes[0].legend(fontsize=8)
    axes[0].bar_label(mb0, fmt="%.3f", padding=2, fontsize=7.5)
    axes[0].bar_label(mb1, fmt="%.3f", padding=2, fontsize=7.5)

    # Panel 2: WFC generation metrics (steps & bigram repetition with rp=1.15)
    d_names = ["wfc_entropy", "wfc_backtrack_rp", "wfc_verifier_rp"]
    d_short = ["entropy", "backtrack+rp", "verifier+rp"]
    dx = np.arange(len(d_short))
    bireps = [dec[k]["mean_bigram_rep"] for k in d_names]
    uniqs = [dec[k]["mean_unique_ratio"] for k in d_names]
    db0 = axes[1].bar(dx - 0.18, uniqs, 0.36, label="Unique Ratio (up)", color="#2563eb")
    db1 = axes[1].bar(dx + 0.18, bireps, 0.36, label="Bigram Rep (down)", color="#dc2626")
    axes[1].set_title("3-Prompt Turkish Decode (avg bt: 0 / 13.3 / 2.7)")
    axes[1].set_xticks(dx)
    axes[1].set_xticklabels(d_short)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8)
    axes[1].bar_label(db0, fmt="%.3f", padding=2, fontsize=7.5)
    axes[1].bar_label(db1, fmt="%.3f", padding=2, fontsize=7.5)

    # Panel 3: Downstream MC refinement (Belebele-TR n=900, ARC-TR n=1,172)
    mc_modes = ["single_pass", "wfc_backtrack", "wfc_verifier"]
    mc_short = ["single_pass", "backtrack\n(conf<0.08)", "verifier\n(learned)"]
    cx = np.arange(len(mc_short))
    bele = [mc["belebele_tr"][k]["acc_norm"] for k in mc_modes]
    arc = [mc["arc_tr"][k]["acc_norm"] for k in mc_modes]
    cb0 = axes[2].bar(cx - 0.18, bele, 0.36, label="Belebele-TR (n=900)", color="#0f766e")
    cb1 = axes[2].bar(cx + 0.18, arc, 0.36, label="ARC-TR (n=1,172)", color="#f59e0b")
    axes[2].set_title("MC Refinement acc_norm (%)")
    axes[2].set_ylabel("acc_norm (%)")
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(mc_short)
    axes[2].set_ylim(18, 35)
    axes[2].legend(fontsize=8)
    axes[2].bar_label(cb0, fmt="%.2f", padding=2, fontsize=7.5)
    axes[2].bar_label(cb1, fmt="%.2f", padding=2, fontsize=7.5)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "anj1_1_verifier.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Saved reports/anj1_1_calibration.png and reports/anj1_1_verifier.png")


if __name__ == "__main__":
    main()
