"""Fast vectorized decontamination audit against HakemBench and TR-Eval."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


def collect_benchmark_items() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []

    hb_url = "https://huggingface.co/datasets/ufakai/HakemBench/resolve/main/data/v1.0/items.jsonl"
    req = urllib.request.Request(hb_url, headers={"User-Agent": "anj-1-audit"})
    with urllib.request.urlopen(req, timeout=30) as r:
        for line in r.read().decode("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            state = obj.get("state")
            if isinstance(state, str) and len(state) >= 60:
                items.append(("hakembench_state", state))
            canary = obj.get("canary")
            if isinstance(canary, str) and len(canary) >= 12:
                items.append(("hakembench_canary", canary))

    print(f"Loaded HakemBench texts: {len(items)}", flush=True)

    treval_specs = [
        ("gsm8k_tr", "BILGEM-AI/GSM8K-TR", None, ["question"]),
        ("arc_tr", "BILGEM-AI/ARC-Challenge-TR", None, ["question"]),
        ("olympiad_tr", "ytu-ce-cosmos/tubitak-science-olympiad-tr", None, ["question", "question_latex", "problem", "text"]),
        ("belebele_tr", "facebook/belebele", "tur_Latn", ["question", "flores_passage"]),
        ("xquad_tr", "google/xquad", "xquad.tr", ["question", "context"]),
        ("humanevalplus_tr", "DogukanUrker/HumanEvalPlus-TR", None, ["prompt"]),
        ("bilmecebench_tr", "selimc/bilmecebench", None, ["question", "riddle", "text"]),
    ]

    for suite, path, cfg, fields in treval_specs:
        try:
            ds_obj = load_dataset(path, cfg) if cfg else load_dataset(path)
        except Exception as exc:
            print(f"[WARN] Could not load {suite} ({path}): {exc}", flush=True)
            continue

        # Prefer test split when available; for multi-subject datasets scan all splits.
        if hasattr(ds_obj, "keys"):
            split_names = ["test"] if "test" in ds_obj else list(ds_obj.keys())
            splits = [ds_obj[s] for s in split_names]
        else:
            split_names = ["default"]
            splits = [ds_obj]

        added = 0
        used_fields: set[str] = set()
        for ds in splits:
            cols = set(ds.column_names)
            use_fields = [f for f in fields if f in cols]
            if not use_fields:
                continue
            used_fields.update(use_fields)
            # Only read text columns to avoid decoding image columns.
            text_ds = ds.select_columns(use_fields)
            for row in text_ds:
                for f in use_fields:
                    val = row.get(f)
                    if isinstance(val, str) and len(val) >= 60:
                        items.append((suite, val))
                        added += 1
        print(f"Loaded {suite}: {added} texts (splits={split_names}, fields={sorted(used_fields)})", flush=True)

    return items


def main() -> None:
    t0 = time.perf_counter()
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    items = collect_benchmark_items()

    probes: list[tuple[str, np.ndarray, int, str]] = []
    suite_totals: dict[str, int] = defaultdict(int)
    for suite, text in items:
        ids = tok.encode(text, add_special_tokens=False).ids
        min_len = 8 if "canary" in suite else 16
        if len(ids) < min_len:
            continue
        if len(ids) > 16:
            mid = (len(ids) - 16) // 2
            win = ids[mid : mid + 16]
        else:
            win = ids
        arr = np.asarray(win, dtype=np.uint16)
        anchor = int(arr[:4].view(np.uint64)[0])
        probes.append((suite, arr, anchor, text[:100].replace("\n", " ")))
        suite_totals[suite] += 1

    seen_p: set[bytes] = set()
    unique_probes = []
    for p in probes:
        key = p[1].tobytes()
        if key not in seen_p:
            seen_p.add(key)
            unique_probes.append(p)

    by_anchor: dict[int, list[tuple[str, np.ndarray, int, str]]] = defaultdict(list)
    for p in unique_probes:
        by_anchor[p[2]].append(p)

    anchors_arr = np.sort(np.fromiter(by_anchor.keys(), dtype=np.uint64))
    print(f"\nScanning {len(unique_probes)} unique probes ({len(anchors_arr)} anchors) across 1B tokens...", flush=True)

    shard_paths = sorted(Path("data/shards").glob("train_*.bin")) + [Path("data/shards/val.bin")]
    hits: dict[str, set[str]] = defaultdict(set)
    examples: list[dict[str, str]] = []

    for sp in shard_paths:
        raw = np.fromfile(sp, dtype=np.uint16)
        n = len(raw)
        for offset in range(4):
            end = n - ((n - offset) % 4)
            if end - offset < 4:
                continue
            view = raw[offset:end].view(np.uint64)
            idx = np.searchsorted(anchors_arr, view)
            valid = idx < len(anchors_arr)
            cand_pos = np.nonzero(valid)[0]
            cand_pos = cand_pos[anchors_arr[idx[cand_pos]] == view[cand_pos]]
            for vp in cand_pos:
                anchor = int(view[vp])
                tok_pos = offset + int(vp) * 4
                for suite, parr, _, preview in by_anchor[anchor]:
                    plen = len(parr)
                    if tok_pos + plen <= n and np.array_equal(raw[tok_pos : tok_pos + plen], parr):
                        if preview not in hits[suite]:
                            hits[suite].add(preview)
                            if len(examples) < 15:
                                examples.append({"suite": suite, "shard": sp.name, "preview": preview})

    elapsed = time.perf_counter() - t0
    report = {
        "elapsed_seconds": round(elapsed, 2),
        "probe_window_tokens": 16,
        "shards_scanned": len(shard_paths),
        "results": {},
        "examples": examples,
    }
    print(f"\n=== DECONTAMINATION AUDIT COMPLETE ({elapsed:.1f}s) ===", flush=True)
    for suite in sorted(suite_totals.keys()):
        total = suite_totals[suite]
        h = len(hits.get(suite, set()))
        pct = round(100.0 * h / max(total, 1), 3)
        report["results"][suite] = {"hits": h, "total": total, "pct": pct}
        print(f"  {suite:22s}: {h:4d} / {total:4d} ({pct:.3f}%)", flush=True)

    out_path = Path("logs/decontamination_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if examples:
        print("\nSample exact 16-token matches:", flush=True)
        for ex in examples:
            print(" ", ex, flush=True)


if __name__ == "__main__":
    main()
