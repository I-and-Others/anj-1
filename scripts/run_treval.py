"""Run fair zero-shot TR-Eval multiple-choice benchmarks across all 4 ANJ-1 1B models.

Evaluates full official test splits of:
- facebook/belebele (tur_Latn, 900 4-choice reading comprehension items)
- BILGEM-AI/ARC-Challenge-TR (test, 1,172 science MC items)
- selimc/bilmecebench (train/all, 442 Turkish riddle MC items if choices exist)

Uses TREvalAdapter.loglikelihood with zero prompt leakage and identical formatting.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tokenizers import Tokenizer

from anj.eval import TREvalAdapter
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig


def load_belebele_items() -> list[tuple[str, list[str], int]]:
    ds = load_dataset("facebook/belebele", "tur_Latn", split="test")
    items = []
    for row in ds:
        ctx = f"{row['flores_passage']}\nSoru: {row['question']}\nCevap:"
        opts = [row["mc_answer1"], row["mc_answer2"], row["mc_answer3"], row["mc_answer4"]]
        gold = int(row["correct_answer_num"]) - 1  # 1-indexed -> 0-indexed
        items.append((ctx, [f" {o}" for o in opts], gold))
    return items


def load_arc_items() -> list[tuple[str, list[str], int]]:
    ds = load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")
    items = []
    for row in ds:
        choices = row["choices"]
        texts = choices["text"]
        labels = choices["label"]
        ans = row["answerKey"]
        if ans not in labels:
            continue
        gold = labels.index(ans)
        ctx = f"Soru: {row['question']}\nCevap:"
        items.append((ctx, [f" {t}" for t in texts], gold))
    return items


def eval_mc_suite(adapter: TREvalAdapter, items: list[tuple[str, list[str], int]], norm_by_len: bool = True) -> dict[str, float]:
    correct_raw = 0
    correct_norm = 0
    total = len(items)
    t0 = time.perf_counter()
    for ctx, opts, gold in items:
        raw_scores = []
        norm_scores = []
        for opt in opts:
            lp, _ = adapter.loglikelihood(ctx, opt)
            raw_scores.append(lp)
            tok_len = max(1, len(adapter.encode_fn(opt)))
            norm_scores.append(lp / tok_len)
        if int(max(range(len(opts)), key=lambda i: raw_scores[i])) == gold:
            correct_raw += 1
        if int(max(range(len(opts)), key=lambda i: norm_scores[i])) == gold:
            correct_norm += 1
    dt = time.perf_counter() - t0
    return {
        "n": total,
        "acc_raw": round(100.0 * correct_raw / max(total, 1), 2),
        "acc_norm": round(100.0 * correct_norm / max(total, 1), 2),
        "elapsed_s": round(dt, 1),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")

    print("Loading TR-Eval datasets...", flush=True)
    suites = {
        "belebele_tr": load_belebele_items(),
        "arc_tr": load_arc_items(),
    }
    for k, v in suites.items():
        print(f"  {k}: {len(v)} items", flush=True)

    runs = ["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"]
    results: dict[str, dict[str, dict[str, float]]] = {}

    for run_name in runs:
        ckpt_path = Path("checkpoints") / run_name / "best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        adapter = TREvalAdapter(model, enc, dec, bos_id=bos_id, device=device)

        print(f"\n=== TR-EVAL: {run_name} ===", flush=True)
        results[run_name] = {}
        for sname, items in suites.items():
            metrics = eval_mc_suite(adapter, items)
            results[run_name][sname] = metrics
            print(
                f"  {sname:14s}: acc_raw={metrics['acc_raw']:5.2f}% | "
                f"acc_norm={metrics['acc_norm']:5.2f}% | n={metrics['n']} ({metrics['elapsed_s']}s)",
                flush=True,
            )

        # Free VRAM cleanly between models.
        del model, adapter, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("logs/treval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
