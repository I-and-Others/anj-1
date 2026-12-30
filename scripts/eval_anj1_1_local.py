"""Local Paket 2 evaluator for ANJ-1.1 (zero-shot, non-destructive to v1.0.0 logs).

Runs:
1. Full HakemBench v1.0 (n=4,275) on attn_complex_s42_1b with per-item AURC stats.
2. HakemBench v1.0 paraphrase + slots probes + Selective Abstention (AURC / E-AURC /
   AUROC(conf->correct) / acc@50% coverage) across all 5 matched 50M 1B models.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import importlib.util
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from anj.eval import TREvalAdapter, brier_score, expected_calibration_error
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig


def _load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_aurc_metrics(confs: np.ndarray, corrects: np.ndarray) -> dict[str, float]:
    """Compute Risk-Coverage / Selective Abstention metrics (lower AURC is better)."""
    c = np.asarray(confs, dtype=np.float64)
    y = np.asarray(corrects, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"n": 0}

    # Sort descending by confidence; stable ties keep deterministic order.
    order = np.argsort(-c, kind="mergesort")
    err = 1.0 - y[order]
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = np.cumsum(err) / ks
    aurc = float(np.mean(risks))

    base_acc = float(y.mean())
    base_risk = 1.0 - base_acc

    # Oracle ordering (all correct first, then all wrong).
    n_correct = int(y.sum())
    oracle_err = np.zeros(n, dtype=np.float64)
    oracle_err[n_correct:] = 1.0
    oracle_aurc = float(np.mean(np.cumsum(oracle_err) / ks))

    # Selective accuracy at fixed coverages.
    k50 = max(1, int(round(0.50 * n)))
    k25 = max(1, int(round(0.25 * n)))
    acc50 = float(y[order[:k50]].mean())
    acc25 = float(y[order[:k25]].mean())

    # Rank-based AUROC of confidence predicting correctness.
    n_pos = n_correct
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        conf_auroc = 0.5
    else:
        asc = np.argsort(c)
        ranks = np.empty(n, dtype=np.float64)
        c_sorted = c[asc]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and c_sorted[j + 1] == c_sorted[i]:
                j += 1
            ranks[asc[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        conf_auroc = float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    return {
        "n": int(n),
        "acc": round(100.0 * base_acc, 2),
        "risk_full": round(base_risk, 4),
        "aurc": round(aurc, 4),
        "aurc_vs_random": round(aurc - base_risk, 4),
        "oracle_aurc": round(oracle_aurc, 4),
        "e_aurc": round(aurc - oracle_aurc, 4),
        "conf_auroc": round(conf_auroc, 4),
        "acc_at_50pct": round(100.0 * acc50, 2),
        "acc_at_25pct": round(100.0 * acc25, 2),
    }


def load_model_adapter(
    run_name: str,
    enc,
    dec,
    bos_id: int,
    device: torch.device,
) -> tuple[torch.nn.Module, TREvalAdapter]:
    ckpt_path = Path("checkpoints") / run_name / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
    model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    adapter = TREvalAdapter(model, enc, dec, bos_id=bos_id, device=device)
    return model, adapter


def eval_full_hakembench_with_aurc(
    run_name: str,
    hb_mod,
    enc,
    dec,
    bos_id: int,
    device: torch.device,
    out_path: Path,
) -> dict[str, Any]:
    print(f"\n=== [A] HAKEMBENCH v1.0 FULL ZERO-SHOT: {run_name} ===", flush=True)
    questions = hb_mod.load_hakembench_questions()
    model, adapter = load_model_adapter(run_name, enc, dec, bos_id, device)
    t0 = time.perf_counter()

    correct = 0
    total = 0
    by_qtype: dict[str, dict[str, Any]] = {}
    by_track: dict[str, list[int]] = {}
    all_confs: list[float] = []
    all_hits: list[int] = []
    noul_confs: list[float] = []
    noul_hits: list[int] = []

    for q in questions:
        raw_lps = []
        for opt in q["options"]:
            lp, _ = adapter.loglikelihood(q["prompt"], opt)
            tok_len = max(1, len(adapter.encode_fn(opt)))
            raw_lps.append(lp / tok_len)
        probs = F.softmax(torch.tensor(raw_lps, dtype=torch.float64), dim=-1).numpy()
        pred = int(probs.argmax())
        conf = float(probs.max())
        gold = int(q["gold_idx"])
        hit = int(pred == gold)

        correct += hit
        total += 1
        all_confs.append(conf)
        all_hits.append(hit)
        by_track.setdefault(q["track"], []).append(hit)

        qt = q["qtype"]
        if qt == "noul":
            noul_confs.append(conf)
            noul_hits.append(hit)
        # Keep exact v1.0.0 bucketing rule for direct apples-to-apples comparison.
        bucket = by_qtype.setdefault(qt, {"probs": [], "labels": [], "k": len(q["options"])})
        if len(probs) == bucket["k"]:
            bucket["probs"].append(probs)
            bucket["labels"].append(gold)

    qtype_metrics = {}
    for qt, b in by_qtype.items():
        if not b["probs"]:
            continue
        p_arr = np.asarray(b["probs"], dtype=np.float64)
        l_arr = np.asarray(b["labels"], dtype=np.int64)
        qtype_metrics[qt] = {
            "n": len(l_arr),
            "acc": round(100.0 * float((p_arr.argmax(axis=1) == l_arr).mean()), 2),
            "brier": round(brier_score(p_arr, l_arr), 4),
            "ece": round(expected_calibration_error(p_arr, l_arr), 4),
        }

    track_acc = {tr: round(100.0 * sum(v) / max(len(v), 1), 2) for tr, v in sorted(by_track.items())}
    result = {
        "run_name": run_name,
        "n_questions": total,
        "acc_overall": round(100.0 * correct / max(total, 1), 2),
        "by_qtype": qtype_metrics,
        "by_track": track_acc,
        "aurc_all": compute_aurc_metrics(np.array(all_confs), np.array(all_hits)),
        "aurc_noul": compute_aurc_metrics(np.array(noul_confs), np.array(noul_hits)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    print(
        f"  overall acc={result['acc_overall']:5.2f}% (n={total}, {result['elapsed_s']}s) | "
        f"aurc_all={result['aurc_all']['aurc']:.4f} (e_aurc={result['aurc_all']['e_aurc']:.4f}, "
        f"conf_auroc={result['aurc_all']['conf_auroc']:.4f})",
        flush=True,
    )
    for qt, qm in qtype_metrics.items():
        print(
            f"    {qt:8s}: acc={qm['acc']:5.2f}% | brier={qm['brier']:.4f} | ece={qm['ece']:.4f} (n={qm['n']})",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    del model, adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def eval_5model_probes_and_aurc(
    runs: list[str],
    pr_mod,
    enc,
    dec,
    bos_id: int,
    device: torch.device,
    cache_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    print("\n=== [B] 5-MODEL HAKEMBENCH PROBES (paraphrase + slots) & AURC ===", flush=True)
    probe_names = ["paraphrase", "slots"]
    probe_data: dict[str, list[dict[str, Any]]] = {}
    needed_pairs: set[tuple[str, str]] = set()
    for pname in probe_names:
        qs = pr_mod.load_probe_questions(pname, prompt_mode="auto", cache_dir=cache_dir, max_items=0)
        probe_data[pname] = qs
        print(f"  [LOAD] {pname}: {len(qs)} questions", flush=True)
        for q in qs:
            needed_pairs.add((q["base_id"], q["qid"]))

    base_map = pr_mod.load_base_items_map(needed_pairs, cache_dir=cache_dir)
    base_list = list(base_map.values())
    print(f"  [LOAD] paired base items: {len(base_list)}", flush=True)

    results: dict[str, Any] = {
        "meta": {
            "source": "ufakai/HakemBench v1.0 probes (read-only, zero-shot, 0% training)",
            "probes": probe_names,
            "runs": runs,
        },
        "models": {},
    }

    for run_name in runs:
        t_m = time.perf_counter()
        model, adapter = load_model_adapter(run_name, enc, dec, bos_id, device)
        print(f"\n--- {run_name} ---", flush=True)
        mres: dict[str, Any] = {}

        base_recs = pr_mod.score_questions(adapter, base_list)
        base_rec_map = {(r["item_id"], r["qid"]): r for r in base_recs}
        mres["paired_base"] = pr_mod.summarize_probe(base_recs, probe_name="paired_base", n_bins=10)
        mres["paired_base"]["aurc_all"] = compute_aurc_metrics(
            np.array([float(r["probs"].max()) for r in base_recs]),
            np.array([r["correct"] for r in base_recs]),
        )
        noul_base = [r for r in base_recs if r["qtype"] == "noul"]
        mres["paired_base"]["aurc_noul"] = compute_aurc_metrics(
            np.array([float(r["probs"].max()) for r in noul_base]),
            np.array([r["correct"] for r in noul_base]),
        )

        for pname in probe_names:
            t0 = time.perf_counter()
            recs = pr_mod.score_questions(adapter, probe_data[pname])
            summary = pr_mod.summarize_probe(recs, probe_name=pname, base_records=base_rec_map, n_bins=10)
            summary["aurc_all"] = compute_aurc_metrics(
                np.array([float(r["probs"].max()) for r in recs]),
                np.array([r["correct"] for r in recs]),
            )
            noul_r = [r for r in recs if r["qtype"] == "noul"]
            summary["aurc_noul"] = compute_aurc_metrics(
                np.array([float(r["probs"].max()) for r in noul_r]),
                np.array([r["correct"] for r in noul_r]),
            )
            summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
            mres[pname] = summary
            noul_ece = summary["noul"]["ece"] if "noul" in summary else None
            noul_cv = summary["noul"]["ece_temp_cv"] if "noul" in summary else None
            print(
                f"  {pname:11s}: acc={summary['acc']:5.2f}% top1_ece={summary['top1_ece']:.4f} "
                f"(cv={summary['top1_ece_temp_cv']:.4f}) noul_ece={noul_ece} (cv={noul_cv}) "
                f"flip={summary['vs_base']['flip_rate']:5.2f}% "
                f"aurc={summary['aurc_all']['aurc']:.4f} e_aurc={summary['aurc_all']['e_aurc']:.4f} "
                f"conf_auroc={summary['aurc_all']['conf_auroc']:.4f} ({summary['elapsed_s']}s)",
                flush=True,
            )

        mres["total_elapsed_s"] = round(time.perf_counter() - t_m, 1)
        results["models"][run_name] = mres
        del model, adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return results


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = int(tok.token_to_id("<|bos|>"))

    hb_mod = _load_mod("scripts/run_hakembench_zeroshot.py", "hb_zeroshot_mod")
    pr_mod = _load_mod("scripts/run_hakembench_probes.py", "hb_probes_mod")

    eval_full_hakembench_with_aurc(
        "attn_complex_s42_1b",
        hb_mod,
        enc,
        dec,
        bos_id,
        device,
        Path("logs/hakembench_zeroshot_attn_complex_s42_1b.json"),
    )

    runs = [
        "classic_ar_1b",
        "block_mdlm_1b",
        "tucker_3d_1b",
        "quantum_phase_1b",
        "attn_complex_s42_1b",
    ]
    eval_5model_probes_and_aurc(
        runs,
        pr_mod,
        enc,
        dec,
        bos_id,
        device,
        Path("logs/hakembench_cache"),
        Path("logs/hakembench_probes_5models_aurc.json"),
    )


if __name__ == "__main__":
    main()
