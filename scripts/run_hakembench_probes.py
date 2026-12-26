"""Zero-shot robustness evaluation on ufakai/HakemBench v1.0 probes.

Evaluates probe suites (permutations, paraphrase, slots) strictly read-only
with zero benchmark training. Computes:
- Exact multi-class Brier, ECE, and cross-validated temperature-scaled ECE/Brier
  grouped by (qtype, num_options) so no item count is silently dropped.
- Top-1 calibration (ECE / Brier / temperature-scaled ECE) across all items.
- Consistency metrics: permutation flip rate & probability variance, plus
  paraphrase/slots flip rate relative to the base item in v1.0/items.jsonl.

Note on permutations:
Independent option scoring without listing options in the prompt is trivially
order-invariant (0% flip rate). By default (--prompt-mode auto), permutations
lists the ordered option names inside the prompt so true option-order
sensitivity is measured, while paraphrase/slots keep v1.0 prompt formatting.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from anj.eval import TREvalAdapter, brier_score, expected_calibration_error
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig

HAKEMBENCH_BASE = "https://huggingface.co/datasets/ufakai/HakemBench/resolve/main/data/v1.0"


def _fetch_text(rel_path: str, cache_dir: Path | None = None) -> str:
    if cache_dir is not None:
        local = cache_dir / rel_path
        if local.exists():
            return local.read_text(encoding="utf-8")
    url = f"{HAKEMBENCH_BASE}/{rel_path}"
    text = urllib.request.urlopen(url, timeout=45).read().decode("utf-8")
    if cache_dir is not None:
        local = cache_dir / rel_path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(text, encoding="utf-8")
    return text


def _build_question_prompt(
    state: str,
    instructions: str,
    keys: list[str],
    qtype: str,
    prompt_mode: str,
) -> str:
    if prompt_mode == "with_options" and qtype in ("choice", "score"):
        opts_line = " | ".join(keys)
        return f"Metin: {state}\nSoru: {instructions}\nSeçenekler: {opts_line}\nKarar:"
    return f"Metin: {state}\nSoru: {instructions}\nKarar:"


def _parse_item_questions(
    item: dict[str, Any],
    meta: dict[str, Any] | None = None,
    prompt_mode: str = "match_v1",
) -> list[dict[str, Any]]:
    gold_map = item.get("gold", {})
    state = item["state"]
    item_id = item["id"]
    track = item.get("track", "unknown")
    out: list[dict[str, Any]] = []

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
            gold_key = keys[gold_idx]
        elif qtype == "choice":
            if not isinstance(criteria, dict):
                continue
            keys = list(criteria.keys())
            labels_text = [f" {k}: {criteria[k]}" for k in keys]
            gold_key = str(gold)
            if gold_key not in keys:
                continue
            gold_idx = keys.index(gold_key)
        elif qtype == "score":
            if isinstance(criteria, dict):
                keys = list(criteria.keys())
                labels_text = [f" {k}: {criteria[k]}" for k in keys]
            elif isinstance(criteria, list):
                keys = [str(i) for i in range(len(criteria))]
                labels_text = [f" {i}: {c}" for i, c in enumerate(criteria)]
            else:
                continue
            gold_key = str(gold)
            if gold_key not in keys:
                continue
            gold_idx = keys.index(gold_key)
        else:
            continue

        prompt = _build_question_prompt(state, inst, keys, qtype, prompt_mode)
        slots_meta = (meta or {}).get("slots")
        gold_dep = None
        if isinstance(slots_meta, list) and slots_meta:
            gold_dep = any(bool(s.get("gold_dependent", False)) for s in slots_meta)

        out.append(
            {
                "item_id": item_id,
                "base_id": (meta or {}).get("base_id", item_id),
                "qid": (meta or {}).get("qid", qk),
                "half": (meta or {}).get("half", "unknown"),
                "track": track,
                "qtype": qtype,
                "k": len(keys),
                "keys": keys,
                "prompt": prompt,
                "options": labels_text,
                "gold_idx": gold_idx,
                "gold_key": gold_key,
                "gold_dependent": gold_dep,
            }
        )
    return out


def load_probe_questions(
    probe_name: str,
    prompt_mode: str = "auto",
    cache_dir: Path | None = None,
    max_items: int = 0,
) -> list[dict[str, Any]]:
    eff_mode = (
        ("with_options" if probe_name == "permutations" else "match_v1")
        if prompt_mode == "auto"
        else prompt_mode
    )
    items_raw = _fetch_text(f"probes/{probe_name}.jsonl", cache_dir).splitlines()
    meta_raw = _fetch_text(f"probes/{probe_name}.meta.jsonl", cache_dir).splitlines()
    meta_map = {}
    for line in meta_raw:
        if line.strip():
            m = json.loads(line)
            meta_map[m["id"]] = m

    questions: list[dict[str, Any]] = []
    for line in items_raw:
        if not line.strip():
            continue
        item = json.loads(line)
        questions.extend(_parse_item_questions(item, meta_map.get(item["id"]), prompt_mode=eff_mode))
        if max_items > 0 and len(questions) >= max_items:
            questions = questions[:max_items]
            break
    return questions


def load_base_items_map(
    needed_pairs: set[tuple[str, str]],
    cache_dir: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    if not needed_pairs:
        return {}
    lines = _fetch_text("items.jsonl", cache_dir).splitlines()
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        if item["id"] not in {b for b, _ in needed_pairs}:
            continue
        for q in _parse_item_questions(item, meta=None, prompt_mode="match_v1"):
            pair = (q["item_id"], q["qid"])
            if pair in needed_pairs:
                result[pair] = q
    return result


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-3)
    scaled = logits / t
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    ex = np.exp(scaled)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multi-class NLL via bounded grid + refine."""
    if len(labels) < 4:
        return 1.0

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        p = _softmax_np(logits, t)
        idx = np.arange(len(labels))
        return float(-np.mean(np.log(np.clip(p[idx, labels], 1e-12, 1.0))))

    # Coarse grid on log(T) in [-3, 3] (T in [0.05, 20.0]), then golden-section refinement.
    grid = np.linspace(-3.0, 3.0, 61)
    best_x = float(grid[int(np.argmin([nll(x) for x in grid]))])
    lo = max(-3.5, best_x - 0.25)
    hi = min(3.5, best_x + 0.25)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(30):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    return round(math.exp(0.5 * (lo + hi)), 4)


def cross_validated_temp_probs(
    logits: np.ndarray,
    labels: np.ndarray,
    halves: list[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Produce out-of-fold temperature-scaled probabilities (no leakage into ECE/Brier)."""
    n = len(labels)
    if n < 8:
        t = fit_temperature(logits, labels)
        return _softmax_np(logits, t), t

    if halves and len(set(halves)) == 2 and all(h in ("public", "private") for h in halves):
        fold_a = np.array([h == "public" for h in halves], dtype=bool)
    else:
        fold_a = (np.arange(n) % 2) == 0

    if fold_a.sum() < 4 or (~fold_a).sum() < 4:
        fold_a = (np.arange(n) % 2) == 0

    oof_probs = np.zeros_like(logits, dtype=np.float64)
    t_a = fit_temperature(logits[fold_a], labels[fold_a])
    t_b = fit_temperature(logits[~fold_a], labels[~fold_a])
    oof_probs[~fold_a] = _softmax_np(logits[~fold_a], t_a)
    oof_probs[fold_a] = _softmax_np(logits[fold_a], t_b)
    return oof_probs, round(0.5 * (t_a + t_b), 4)


def top1_calibration(probs_list: list[np.ndarray], labels: list[int], n_bins: int = 10) -> dict[str, float]:
    confs = np.array([float(p.max()) for p in probs_list], dtype=np.float64)
    correct = np.array([int(int(p.argmax()) == y) for p, y in zip(probs_list, labels)], dtype=np.float64)
    brier = float(np.mean((confs - correct) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / max(n, 1)) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return {"top1_brier": round(brier, 4), "top1_ece": round(float(ece), 4)}


def score_questions(adapter: TREvalAdapter, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for q in questions:
        raw_lps = []
        for opt in q["options"]:
            lp, _ = adapter.loglikelihood(q["prompt"], opt)
            tok_len = max(1, len(adapter.encode_fn(opt)))
            raw_lps.append(lp / tok_len)
        logits_arr = np.asarray(raw_lps, dtype=np.float64)
        probs = _softmax_np(logits_arr, 1.0)
        pred_idx = int(probs.argmax())
        records.append(
            {
                **q,
                "logits": logits_arr,
                "probs": probs,
                "pred_idx": pred_idx,
                "pred_key": q["keys"][pred_idx],
                "gold_prob": float(probs[q["gold_idx"]]),
                "correct": int(pred_idx == q["gold_idx"]),
            }
        )
    return records


def summarize_probe(
    records: list[dict[str, Any]],
    probe_name: str,
    base_records: dict[tuple[str, str], dict[str, Any]] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    if not records:
        return {"n": 0}

    n = len(records)
    acc = 100.0 * sum(r["correct"] for r in records) / n
    top1_raw = top1_calibration([r["probs"] for r in records], [r["gold_idx"] for r in records], n_bins=n_bins)

    # Group by (qtype, k) for exact uniform-K Brier, ECE, and CV temperature scaling.
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["qtype"], r["k"])].append(r)

    by_group: dict[str, dict[str, Any]] = {}
    oof_probs_all: list[np.ndarray] = []
    oof_labels_all: list[int] = []
    for (qt, k), items in sorted(grouped.items()):
        logits = np.stack([x["logits"] for x in items], axis=0)
        labels = np.asarray([x["gold_idx"] for x in items], dtype=np.int64)
        halves = [x["half"] for x in items]
        raw_p = _softmax_np(logits, 1.0)
        oof_p, mean_t = cross_validated_temp_probs(logits, labels, halves=halves)
        t_oracle = fit_temperature(logits, labels)
        oracle_p = _softmax_np(logits, t_oracle)

        oof_probs_all.extend(list(oof_p))
        oof_labels_all.extend(labels.tolist())

        key = f"{qt}_k{k}"
        by_group[key] = {
            "n": len(items),
            "acc": round(100.0 * float((raw_p.argmax(axis=1) == labels).mean()), 2),
            "brier": round(brier_score(raw_p, labels), 4),
            "ece": round(expected_calibration_error(raw_p, labels, n_bins=n_bins), 4),
            "temp_cv": mean_t,
            "brier_temp_cv": round(brier_score(oof_p, labels), 4),
            "ece_temp_cv": round(expected_calibration_error(oof_p, labels, n_bins=n_bins), 4),
            "temp_oracle": t_oracle,
            "ece_temp_oracle": round(expected_calibration_error(oracle_p, labels, n_bins=n_bins), 4),
        }

    top1_cv = top1_calibration(oof_probs_all, oof_labels_all, n_bins=n_bins)

    summary: dict[str, Any] = {
        "n": n,
        "acc": round(acc, 2),
        **top1_raw,
        "top1_brier_temp_cv": top1_cv["top1_brier"],
        "top1_ece_temp_cv": top1_cv["top1_ece"],
        "by_group": by_group,
    }

    # Aggregate noul (K=2) directly at top level for fast comparison vs v1.0.0.
    if "noul_k2" in by_group:
        summary["noul"] = by_group["noul_k2"]

    if probe_name == "permutations":
        perm_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            perm_groups[(r["base_id"], r["qid"])].append(r)
        valid_groups = [g for g in perm_groups.values() if len(g) >= 2]
        if valid_groups:
            flips = [1.0 if len({x["pred_key"] for x in g}) > 1 else 0.0 for g in valid_groups]
            stds = [float(np.std([x["gold_prob"] for x in g])) for g in valid_groups]
            agrees = []
            for g in valid_groups:
                preds = [x["pred_key"] for x in g]
                pairs = 0
                same = 0
                for i in range(len(preds)):
                    for j in range(i + 1, len(preds)):
                        pairs += 1
                        if preds[i] == preds[j]:
                            same += 1
                agrees.append(same / max(pairs, 1))
            summary["consistency"] = {
                "n_groups": len(valid_groups),
                "flip_rate": round(100.0 * float(np.mean(flips)), 2),
                "pairwise_agreement": round(100.0 * float(np.mean(agrees)), 2),
                "mean_gold_prob_std": round(float(np.mean(stds)), 4),
            }

    if base_records:
        paired = [r for r in records if (r["base_id"], r["qid"]) in base_records]
        if paired:
            flips = [int(r["pred_key"] != base_records[(r["base_id"], r["qid"])]["pred_key"]) for r in paired]
            deltas = [abs(r["gold_prob"] - base_records[(r["base_id"], r["qid"])]["gold_prob"]) for r in paired]
            base_acc = 100.0 * sum(base_records[(r["base_id"], r["qid"])]["correct"] for r in paired) / len(paired)
            probe_acc = 100.0 * sum(r["correct"] for r in paired) / len(paired)
            summary["vs_base"] = {
                "n_paired": len(paired),
                "base_acc": round(base_acc, 2),
                "probe_acc": round(probe_acc, 2),
                "flip_rate": round(100.0 * float(np.mean(flips)), 2),
                "mean_abs_delta_gold_prob": round(float(np.mean(deltas)), 4),
            }
            if probe_name == "slots":
                for dep_flag, label in ((False, "gold_invariant"), (True, "gold_dependent")):
                    sub = [r for r in paired if r["gold_dependent"] is dep_flag]
                    if sub:
                        sub_flips = [
                            int(r["pred_key"] != base_records[(r["base_id"], r["qid"])]["pred_key"]) for r in sub
                        ]
                        summary["vs_base"][label] = {
                            "n": len(sub),
                            "flip_rate": round(100.0 * float(np.mean(sub_flips)), 2),
                            "probe_acc": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 2),
                        }

    return summary


def _resolve_checkpoint(spec: str) -> tuple[str, Path]:
    p = Path(spec)
    if p.exists():
        name = p.parent.name if p.name in ("best.pt", "last.pt") else p.stem
        return name, p
    candidate = Path("checkpoints") / spec / "best.pt"
    if candidate.exists():
        return spec, candidate
    raise FileNotFoundError(f"Checkpoint not found for spec: {spec}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot HakemBench v1.0 probe robustness suites.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"],
        help="Run names under checkpoints/ or direct paths to .pt checkpoints.",
    )
    parser.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    parser.add_argument("--probes", default="permutations,paraphrase,slots")
    parser.add_argument("--prompt-mode", choices=["auto", "match_v1", "with_options"], default="auto")
    parser.add_argument("--max-items-per-probe", type=int, default=0, help="0 = full official probe set.")
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--cache-dir", type=str, default="", help="Optional local cache dir for downloaded JSONL.")
    parser.add_argument("--output", default="logs/hakembench_probes.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    probe_names = [p.strip() for p in args.probes.split(",") if p.strip()]
    probe_data: dict[str, list[dict[str, Any]]] = {}
    needed_base_pairs: set[tuple[str, str]] = set()
    for pname in probe_names:
        qs = load_probe_questions(
            pname,
            prompt_mode=args.prompt_mode,
            cache_dir=cache_dir,
            max_items=args.max_items_per_probe,
        )
        probe_data[pname] = qs
        print(f"[LOAD] probe={pname} questions={len(qs)}", flush=True)
        if pname in ("paraphrase", "slots"):
            for q in qs:
                needed_base_pairs.add((q["base_id"], q["qid"]))

    base_questions_map = load_base_items_map(needed_base_pairs, cache_dir=cache_dir)
    base_questions_list = list(base_questions_map.values())
    if base_questions_list:
        print(f"[LOAD] paired base items={len(base_questions_list)}", flush=True)

    results: dict[str, Any] = {
        "meta": {
            "source": "ufakai/HakemBench v1.0 probes (read-only, zero-shot, 0% training)",
            "prompt_mode": args.prompt_mode,
            "max_items_per_probe": args.max_items_per_probe,
            "n_bins": args.n_bins,
        },
        "models": {},
    }

    for spec in args.checkpoints:
        run_name, ckpt_path = _resolve_checkpoint(spec)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        adapter = TREvalAdapter(model, enc, dec, bos_id=bos_id, device=device)

        print(f"\n=== HAKEMBENCH PROBES: {run_name} ({ckpt_path}) ===", flush=True)
        model_res: dict[str, Any] = {}

        base_rec_map: dict[tuple[str, str], dict[str, Any]] = {}
        if base_questions_list:
            for rec in score_questions(adapter, base_questions_list):
                base_rec_map[(rec["item_id"], rec["qid"])] = rec

        for pname in probe_names:
            t0 = time.perf_counter()
            recs = score_questions(adapter, probe_data[pname])
            summary = summarize_probe(
                recs,
                probe_name=pname,
                base_records=base_rec_map if pname in ("paraphrase", "slots") else None,
                n_bins=args.n_bins,
            )
            summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
            model_res[pname] = summary
            extra = ""
            if "noul" in summary:
                extra += (
                    f" | noul_ece={summary['noul']['ece']:.4f}"
                    f" (temp_cv={summary['noul']['ece_temp_cv']:.4f}, T={summary['noul']['temp_cv']})"
                )
            if "consistency" in summary:
                extra += f" | flip={summary['consistency']['flip_rate']:.2f}%"
            if "vs_base" in summary:
                extra += f" | flip_vs_base={summary['vs_base']['flip_rate']:.2f}%"
            print(
                f"  {pname:14s}: n={summary['n']:5d} acc={summary['acc']:5.2f}% "
                f"top1_ece={summary['top1_ece']:.4f} (cv={summary['top1_ece_temp_cv']:.4f}) "
                f"brier={summary['top1_brier']:.4f}{extra} ({summary['elapsed_s']}s)",
                flush=True,
            )

        results["models"][run_name] = model_res
        del model, adapter, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
