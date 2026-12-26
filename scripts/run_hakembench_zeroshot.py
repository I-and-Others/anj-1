"""Pure zero-shot, zero-training evaluation on ufakai/HakemBench v1.0.

Strictly follows HakemBench's rule ("This is a test set. Do not train on it."):
all 4 ANJ-1 1B base models are evaluated zero-shot using calibrated softmax
option probabilities from exact conditional log-likelihoods.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from anj.eval import TREvalAdapter, brier_score, expected_calibration_error
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig


def load_hakembench_questions() -> list[dict]:
    base = "https://huggingface.co/datasets/ufakai/HakemBench/resolve/main/data/v1.0"
    splits = json.loads(urllib.request.urlopen(f"{base}/splits.json", timeout=20).read().decode("utf-8"))
    raw_lines = urllib.request.urlopen(f"{base}/items.jsonl", timeout=30).read().decode("utf-8").splitlines()

    questions = []
    for line in raw_lines:
        if not line.strip():
            continue
        item = json.loads(line)
        item_id = item["id"]
        split = splits.get(item_id, "unknown")
        track = item["track"]
        state = item["state"]
        gold_map = item.get("gold", {})

        for qk, qv in item.get("questions", {}).items():
            if qk not in gold_map:
                continue
            qtype = qv.get("type")
            inst = qv.get("instructions", "")
            criteria = qv.get("criteria", {})
            gold = gold_map[qk]

            if qtype == "noul":
                keys = ["true", "false"]
                labels_text = [
                    f" Evet: {criteria.get('true', 'Evet')}",
                    f" Hayır: {criteria.get('false', 'Hayır')}",
                ]
                gold_idx = 0 if gold is True else 1
            elif qtype == "choice":
                if isinstance(criteria, dict):
                    keys = list(criteria.keys())
                    labels_text = [f" {k}: {criteria[k]}" for k in keys]
                else:
                    continue
                if str(gold) not in keys:
                    continue
                gold_idx = keys.index(str(gold))
            elif qtype == "score":
                if isinstance(criteria, dict):
                    keys = list(criteria.keys())
                    labels_text = [f" {k}: {criteria[k]}" for k in keys]
                elif isinstance(criteria, list):
                    keys = [str(i) for i in range(len(criteria))]
                    labels_text = [f" {i}: {c}" for i, c in enumerate(criteria)]
                else:
                    continue
                gold_str = str(gold)
                if gold_str not in keys:
                    continue
                gold_idx = keys.index(gold_str)
            else:
                continue

            prompt = f"Metin: {state}\nSoru: {inst}\nKarar:"
            questions.append(
                {
                    "item_id": item_id,
                    "split": split,
                    "track": track,
                    "qkey": qk,
                    "qtype": qtype,
                    "prompt": prompt,
                    "options": labels_text,
                    "gold_idx": gold_idx,
                }
            )
    return questions


def evaluate_model(adapter: TREvalAdapter, questions: list[dict]) -> dict[str, object]:
    t0 = time.perf_counter()
    # Group metrics by qtype and split while keeping exact per-class probabilities.
    correct = 0
    total = 0
    by_qtype: dict[str, dict[str, list]] = {}
    by_track: dict[str, list[int]] = {}

    for q in questions:
        raw_lps = []
        for opt in q["options"]:
            lp, _ = adapter.loglikelihood(q["prompt"], opt)
            tok_len = max(1, len(adapter.encode_fn(opt)))
            raw_lps.append(lp / tok_len)
        probs = F.softmax(torch.tensor(raw_lps, dtype=torch.float64), dim=-1).numpy()
        pred = int(probs.argmax())
        gold = int(q["gold_idx"])

        hit = int(pred == gold)
        correct += hit
        total += 1
        by_track.setdefault(q["track"], []).append(hit)

        qt = q["qtype"]
        bucket = by_qtype.setdefault(qt, {"probs": [], "labels": [], "k": len(q["options"])})
        if len(probs) == bucket["k"]:
            bucket["probs"].append(probs)
            bucket["labels"].append(gold)

    qtype_metrics = {}
    # Compute Brier/ECE per question type (uniform K across questions) — specifically noul (K=2) exact.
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
    return {
        "n_questions": total,
        "acc_overall": round(100.0 * correct / max(total, 1), 2),
        "by_qtype": qtype_metrics,
        "by_track": track_acc,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")

    print("Loading HakemBench v1.0 questions (read-only, zero-shot)...", flush=True)
    questions = load_hakembench_questions()
    print(f"Loaded {len(questions)} scored questions.", flush=True)

    runs = ["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"]
    results: dict[str, object] = {}

    for run_name in runs:
        ckpt_path = Path("checkpoints") / run_name / "best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        adapter = TREvalAdapter(model, enc, dec, bos_id=bos_id, device=device)

        print(f"\n=== HAKEMBENCH ZERO-SHOT: {run_name} ===", flush=True)
        metrics = evaluate_model(adapter, questions)
        results[run_name] = metrics
        print(
            f"  overall acc={metrics['acc_overall']:5.2f}% (n={metrics['n_questions']}, {metrics['elapsed_s']}s)",
            flush=True,
        )
        for qt, qm in metrics["by_qtype"].items():
            print(
                f"    {qt:8s}: acc={qm['acc']:5.2f}% | brier={qm['brier']:.4f} | ece={qm['ece']:.4f} (n={qm['n']})",
                flush=True,
            )

        del model, adapter, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("logs/hakembench_zeroshot.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
