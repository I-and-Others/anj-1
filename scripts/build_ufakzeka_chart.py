"""Generate Base-vs-Base and Instruct-vs-Instruct comparison chart against ufakzeka-1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    treval = json.loads(Path("logs/treval_results.json").read_text(encoding="utf-8"))
    hb = json.loads(Path("logs/hakembench_zeroshot.json").read_text(encoding="utf-8"))
    uf = json.loads(Path("logs/ufakzeka_baselines.json").read_text(encoding="utf-8"))
    inst = json.loads(Path("logs/instruct_v2_eval.json").read_text(encoding="utf-8"))

    labels = ["ufakzeka-1\n(182.5M)", "classic_ar\n(50.1M)", "block_mdlm\n(50.1M)", "tucker_3d\n(50.4M)", "quantum_phase\n(50.2M)"]
    colors = ["#6b7280", "#2563eb", "#16a34a", "#d97706", "#7c3aed"]

    # Base vs Base
    base_bele = [uf["ufakai/ufakzeka-1-base"]["belebele_tr"]["acc_norm"]] + [treval[k]["belebele_tr"]["acc_norm"] for k in ("classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b")]
    base_arc = [uf["ufakai/ufakzeka-1-base"]["arc_tr"]["acc_norm"]] + [treval[k]["arc_tr"]["acc_norm"] for k in ("classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b")]
    base_hb = [uf["ufakai/ufakzeka-1-base"]["hakembench"]["acc_overall"]] + [hb[k]["acc_overall"] for k in ("classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b")]
    base_ece = [uf["ufakai/ufakzeka-1-base"]["hakembench"]["by_qtype"]["noul"]["ece"]] + [hb[k]["by_qtype"]["noul"]["ece"] for k in ("classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b")]

    # Instruct vs Instruct
    inst_keys = [f"anj-1-instruct-v2-{k}" for k in ("classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b")]
    inst_bele = [uf["ufakai/ufakzeka-1"]["belebele_tr"]["acc_norm"]] + [inst[k]["belebele_tr"]["acc_norm"] for k in inst_keys]
    inst_arc = [uf["ufakai/ufakzeka-1"]["arc_tr"]["acc_norm"]] + [inst[k]["arc_tr"]["acc_norm"] for k in inst_keys]
    inst_hb = [uf["ufakai/ufakzeka-1"]["hakembench"]["acc_overall"]] + [inst[k]["hakembench"]["acc_overall"] for k in inst_keys]
    inst_ece = [uf["ufakai/ufakzeka-1"]["hakembench"]["by_qtype"]["noul"]["ece"]] + [inst[k]["hakembench"]["by_qtype"]["noul"]["ece"] for k in inst_keys]

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    fig.suptitle("ANJ-1 (50M) vs. ufakzeka-1 (182.5M, 3.64x larger) — Identical Harness, 0% Leakage", fontsize=14, fontweight="bold")

    panels = [
        (0, 0, base_bele, "BASE: Belebele-TR acc_norm (% ↑)", "%.1f", 38, 25.0),
        (0, 1, base_arc, "BASE: ARC-TR acc_norm (% ↑)", "%.1f", 30, 25.0),
        (0, 2, base_hb, "BASE: HakemBench Overall (% ↑)", "%.1f", 46, None),
        (0, 3, base_ece, "BASE: HakemBench Noul ECE (↓ better)", "%.3f", 0.28, None),
        (1, 0, inst_bele, "INSTRUCT: Belebele-TR acc_norm (% ↑)", "%.1f", 38, 25.0),
        (1, 1, inst_arc, "INSTRUCT: ARC-TR acc_norm (% ↑)", "%.1f", 30, 25.0),
        (1, 2, inst_hb, "INSTRUCT: HakemBench Overall (% ↑)", "%.1f", 46, None),
        (1, 3, inst_ece, "INSTRUCT: HakemBench Noul ECE (↓ better)", "%.3f", 0.30, None),
    ]

    x = np.arange(len(labels))
    for r, c, vals, title, fmt, ymax, ref in panels:
        ax = axes[r, c]
        bars = ax.bar(x, vals, color=colors)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=16)
        ax.bar_label(bars, fmt=fmt, padding=2, fontsize=8)
        ax.set_ylim(0, ymax)
        if ref is not None:
            ax.axhline(ref, color="#374151", linestyle=":", linewidth=1.1, label="Random (25%)")
            ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path("reports/vs_ufakzeka.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
