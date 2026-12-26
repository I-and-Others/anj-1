"""Evaluate external Hugging Face CausalLM baselines (ufakzeka-1-base / ufakzeka-1)
on the EXACT same TR-Eval and HakemBench v1.0 zero-shot prompts and scoring logic.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hakembench_zeroshot import load_hakembench_questions
from run_treval import load_arc_items, load_belebele_items

from anj.eval import brier_score, expected_calibration_error


class HFCausalAdapter:
    """Thin scoring wrapper matching TREvalAdapter.loglikelihood semantics."""

    def __init__(self, model_id: str, device: torch.device, max_len: int = 1024) -> None:
        self.model_id = model_id
        self.device = device
        self.max_len = max_len
        print(f"Loading {model_id}...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Loaded {model_id} ({self.n_params:,} params, dtype={dtype})", flush=True)

    def encode_fn(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
        ctx_ids = self.encode_fn(context)
        if self.tok.bos_token_id is not None:
            ctx_ids = [self.tok.bos_token_id] + ctx_ids
        cont_ids = self.encode_fn(continuation)
        if not cont_ids:
            return 0.0, True

        full = (ctx_ids + cont_ids)[-self.max_len :]
        cont_len = min(len(cont_ids), len(full) - 1)
        if cont_len <= 0:
            return 0.0, True
        ctx_len = len(full) - cont_len

        inp = torch.tensor([full], dtype=torch.long, device=self.device)
        logits = self.model(inp[:, :-1]).logits[0].float()
        targets = inp[0, ctx_len:]
        cont_logits = logits[ctx_len - 1 : len(full) - 1]
        log_probs = F.log_softmax(cont_logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        is_greedy = bool((cont_logits.argmax(dim=-1) == targets).all().item())
        return float(tok_lp.sum().item()), is_greedy


def eval_mc(adapter: HFCausalAdapter, items: list[tuple[str, list[str], int]]) -> dict[str, float]:
    c_raw = 0
    c_norm = 0
    t0 = time.perf_counter()
    for ctx, opts, gold in items:
        raw_s = []
        norm_s = []
        for opt in opts:
            lp, _ = adapter.loglikelihood(ctx, opt)
            raw_s.append(lp)
            norm_s.append(lp / max(1, len(adapter.encode_fn(opt))))
        if int(max(range(len(opts)), key=lambda i: raw_s[i])) == gold:
            c_raw += 1
        if int(max(range(len(opts)), key=lambda i: norm_s[i])) == gold:
            c_norm += 1
    n = len(items)
    return {
        "n": n,
        "acc_raw": round(100.0 * c_raw / max(n, 1), 2),
        "acc_norm": round(100.0 * c_norm / max(n, 1), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def eval_hb(adapter: HFCausalAdapter, questions: list[dict]) -> dict[str, object]:
    t0 = time.perf_counter()
    correct = 0
    total = 0
    by_qtype: dict[str, dict[str, list]] = {}
    by_track: dict[str, list[int]] = {}
    for q in questions:
        raw_lps = []
        for opt in q["options"]:
            lp, _ = adapter.loglikelihood(q["prompt"], opt)
            raw_lps.append(lp / max(1, len(adapter.encode_fn(opt))))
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

    qm = {}
    for qt, b in by_qtype.items():
        if not b["probs"]:
            continue
        p_arr = np.asarray(b["probs"], dtype=np.float64)
        l_arr = np.asarray(b["labels"], dtype=np.int64)
        qm[qt] = {
            "n": len(l_arr),
            "acc": round(100.0 * float((p_arr.argmax(axis=1) == l_arr).mean()), 2),
            "brier": round(brier_score(p_arr, l_arr), 4),
            "ece": round(expected_calibration_error(p_arr, l_arr), 4),
        }
    return {
        "n_questions": total,
        "acc_overall": round(100.0 * correct / max(total, 1), 2),
        "by_qtype": qm,
        "by_track": {k: round(100.0 * sum(v) / max(len(v), 1), 2) for k, v in sorted(by_track.items())},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["ufakai/ufakzeka-1-base", "ufakai/ufakzeka-1"])
    parser.add_argument("--out", default="logs/ufakzeka_baselines.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading shared TR-Eval & HakemBench v1.0 suites...", flush=True)
    belebele = load_belebele_items()
    arc = load_arc_items()
    hb_qs = load_hakembench_questions()
    print(f"Loaded belebele={len(belebele)}, arc={len(arc)}, hakembench={len(hb_qs)}", flush=True)

    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for mid in args.models:
        adapter = HFCausalAdapter(mid, device=device)
        print(f"\n=== EVAL: {mid} ===", flush=True)
        b_res = eval_mc(adapter, belebele)
        print(f"  belebele_tr: raw={b_res['acc_raw']}% | norm={b_res['acc_norm']}% ({b_res['elapsed_s']}s)", flush=True)
        a_res = eval_mc(adapter, arc)
        print(f"  arc_tr     : raw={a_res['acc_raw']}% | norm={a_res['acc_norm']}% ({a_res['elapsed_s']}s)", flush=True)
        h_res = eval_hb(adapter, hb_qs)
        print(f"  hakembench : overall={h_res['acc_overall']}% ({h_res['elapsed_s']}s) | {h_res['by_qtype']}", flush=True)

        results[mid] = {
            "params": adapter.n_params,
            "belebele_tr": b_res,
            "arc_tr": a_res,
            "hakembench": h_res,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
