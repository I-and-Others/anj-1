"""Generate publication-quality matplotlib charts for ANJ-1 Phase 4 & Phase 5 results."""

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

    # 1. Phase 4: Pre-training metrics (strictly the 4 matched 50M × 1B A100-40GB runs)
    all_runs = [
        json.loads(line)
        for line in Path("experiments/runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    runs = [r for r in all_runs if int(r.get("tokens_seen", 0)) >= 900_000_000]
    labels = [r["run_name"].replace("_1b", "") for r in runs]
    val_losses = [r["best_val_loss"] for r in runs]
    tok_s = [r["avg_tok_per_sec"] / 1000.0 for r in runs]
    vram = [r["peak_vram_gb"] for r in runs]
    colors = ["#2563eb", "#16a34a", "#d97706", "#7c3aed"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle("ANJ-1 Phase 4: 50M x 1B Token Turkish Pre-Training (A100-40GB)", fontsize=13, fontweight="bold")

    bars0 = axes[0].bar(labels, val_losses, color=colors)
    axes[0].set_title("Best Val Loss (lower is better)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].bar_label(bars0, fmt="%.3f", padding=3, fontsize=9)
    axes[0].set_ylim(0, max(val_losses) * 1.18)

    bars1 = axes[1].bar(labels, tok_s, color=colors)
    axes[1].set_title("Steady-State Throughput (k tok/s)")
    axes[1].set_ylabel("k tokens / sec")
    axes[1].bar_label(bars1, fmt="%.1f", padding=3, fontsize=9)
    axes[1].set_ylim(0, max(tok_s) * 1.18)

    bars2 = axes[2].bar(labels, vram, color=colors)
    axes[2].set_title("Peak VRAM Usage (GB)")
    axes[2].set_ylabel("GB")
    axes[2].bar_label(bars2, fmt="%.2f", padding=3, fontsize=9)
    axes[2].set_ylim(0, max(vram) * 1.2)

    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "phase4_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Phase 5: Downstream Zero-Shot TR-Eval & HakemBench
    treval = json.loads(Path("logs/treval_results.json").read_text(encoding="utf-8"))
    hb = json.loads(Path("logs/hakembench_zeroshot.json").read_text(encoding="utf-8"))
    keys = ["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"]
    short = [k.replace("_1b", "") for k in keys]

    bele_norm = [treval[k]["belebele_tr"]["acc_norm"] for k in keys]
    arc_norm = [treval[k]["arc_tr"]["acc_norm"] for k in keys]
    hb_all = [hb[k]["acc_overall"] for k in keys]
    hb_noul_ece = [hb[k]["by_qtype"]["noul"]["ece"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    fig.suptitle("ANJ-1 Phase 5: Zero-Shot Turkish Benchmarks (0% Leakage, 0% Eval Training)", fontsize=13, fontweight="bold")

    x = np.arange(len(short))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, bele_norm, w, label="Belebele-TR (n=900)", color="#16a34a")
    b2 = axes[0].bar(x + w / 2, arc_norm, w, label="ARC-TR (n=1,172)", color="#2563eb")
    axes[0].axhline(25.0, color="#6b7280", linestyle=":", linewidth=1.2, label="Random (25%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=18)
    axes[0].set_title("TR-Eval Accuracy (acc_norm %)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
    axes[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
    axes[0].set_ylim(0, 39)
    axes[0].legend(fontsize=8, frameon=False)

    bars_hb = axes[1].bar(short, hb_all, color=colors)
    axes[1].set_title("HakemBench v1.0 Overall Acc (%, n=4,275)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].bar_label(bars_hb, fmt="%.2f", padding=3, fontsize=9)
    axes[1].set_ylim(0, max(hb_all) * 1.2)
    axes[1].tick_params(axis="x", rotation=18)

    bars_ece = axes[2].bar(short, hb_noul_ece, color=colors)
    axes[2].set_title("HakemBench Noul ECE (lower better)")
    axes[2].set_ylabel("ECE")
    axes[2].bar_label(bars_ece, fmt="%.3f", padding=3, fontsize=9)
    axes[2].set_ylim(0, max(hb_noul_ece) * 1.25)
    axes[2].tick_params(axis="x", rotation=18)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "phase5_benchmarks.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Saved reports/phase4_comparison.png and reports/phase5_benchmarks.png")


if __name__ == "__main__":
    main()
