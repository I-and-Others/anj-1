"""Surgically remove documents matching HakemBench or TR-Eval probes from uint16 shards."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from audit_decontamination import collect_benchmark_items


def build_anchor_index(items: list[tuple[str, str]], tok: Tokenizer):
    by_anchor: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    seen: set[bytes] = set()
    for suite, text in items:
        ids = tok.encode(text, add_special_tokens=False).ids
        min_len = 8 if "canary" in suite else 16
        if len(ids) < min_len:
            continue
        windows: list[list[int]] = []
        if len(ids) <= 16:
            windows.append(ids)
        else:
            # Middle window plus start/end windows for stronger recall on long benchmark items.
            mid = (len(ids) - 16) // 2
            windows.append(ids[mid : mid + 16])
            if suite in ("olympiad_tr", "hakembench_state", "belebele_tr", "bilmecebench_tr", "xquad_tr"):
                windows.append(ids[:16])
                windows.append(ids[-16:])
        for win in windows:
            arr = np.asarray(win, dtype=np.uint16)
            key = arr.tobytes()
            if key in seen:
                continue
            seen.add(key)
            anchor = int(arr[:4].view(np.uint64)[0])
            by_anchor[anchor].append((suite, arr))
    anchors = np.sort(np.fromiter(by_anchor.keys(), dtype=np.uint64))
    return by_anchor, anchors


def find_hit_positions(raw: np.ndarray, by_anchor: dict, anchors: np.ndarray) -> list[tuple[int, str]]:
    n = len(raw)
    hits: list[tuple[int, str]] = []
    for offset in range(4):
        end = n - ((n - offset) % 4)
        if end - offset < 4:
            continue
        view = raw[offset:end].view(np.uint64)
        idx = np.searchsorted(anchors, view)
        valid = idx < len(anchors)
        cand_pos = np.nonzero(valid)[0]
        cand_pos = cand_pos[anchors[idx[cand_pos]] == view[cand_pos]]
        for vp in cand_pos:
            anchor = int(view[vp])
            tok_pos = offset + int(vp) * 4
            for suite, parr in by_anchor[anchor]:
                plen = len(parr)
                if tok_pos + plen <= n and np.array_equal(raw[tok_pos : tok_pos + plen], parr):
                    hits.append((tok_pos, suite))
                    break
    return hits


def main() -> None:
    t0 = time.perf_counter()
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    assert bos_id is not None and eos_id is not None

    items = collect_benchmark_items()
    by_anchor, anchors = build_anchor_index(items, tok)
    print(f"Built multi-window index: {len(anchors)} unique 4-token anchors", flush=True)

    shard_dir = Path("data/shards")
    shard_paths = sorted(shard_dir.glob("train_*.bin")) + [shard_dir / "val.bin"]

    total_docs_removed = 0
    total_tokens_removed = 0
    suite_doc_hits: dict[str, int] = defaultdict(int)
    modified_shards: dict[str, dict[str, int]] = {}

    for sp in shard_paths:
        raw = np.fromfile(sp, dtype=np.uint16)
        hits = find_hit_positions(raw, by_anchor, anchors)
        if not hits:
            continue

        # Locate document spans containing any hit position using <|bos|>/<|eos|>.
        bos_pos = np.nonzero(raw == bos_id)[0]
        eos_pos = np.nonzero(raw == eos_id)[0]
        remove_ranges: list[tuple[int, int]] = []
        seen_ranges: set[tuple[int, int]] = set()
        for pos, suite in hits:
            b_idx = int(np.searchsorted(bos_pos, pos, side="right")) - 1
            start = int(bos_pos[b_idx]) if b_idx >= 0 else 0
            e_idx = int(np.searchsorted(eos_pos, pos, side="left"))
            end = int(eos_pos[e_idx]) + 1 if e_idx < len(eos_pos) else len(raw)
            rng = (start, end)
            if rng not in seen_ranges:
                seen_ranges.add(rng)
                remove_ranges.append(rng)
                suite_doc_hits[suite] += 1

        # Merge overlapping ranges and keep everything else.
        remove_ranges.sort()
        merged: list[tuple[int, int]] = []
        for s, e in remove_ranges:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        keep_chunks: list[np.ndarray] = []
        cursor = 0
        removed_here = 0
        for s, e in merged:
            if s > cursor:
                keep_chunks.append(raw[cursor:s])
            removed_here += e - s
            cursor = e
        if cursor < len(raw):
            keep_chunks.append(raw[cursor:])

        clean = np.concatenate(keep_chunks) if keep_chunks else np.empty(0, dtype=np.uint16)
        tmp = sp.with_suffix(".bin.tmp")
        clean.tofile(tmp)
        tmp.replace(sp)

        total_docs_removed += len(merged)
        total_tokens_removed += removed_here
        modified_shards[sp.name] = {
            "docs_removed": len(merged),
            "tokens_removed": removed_here,
            "new_tokens": int(len(clean)),
        }
        print(
            f"[CLEANED] {sp.name}: removed {len(merged)} spans ({removed_here:,} tokens), remaining={len(clean):,}",
            flush=True,
        )

    # Update stats.json with exact post-decontamination token counts.
    train_tokens = sum(p.stat().st_size // 2 for p in sorted(shard_dir.glob("train_*.bin")))
    val_tokens = (shard_dir / "val.bin").stat().st_size // 2
    total_tokens = train_tokens + val_tokens
    stats_path = shard_dir / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["train_tokens"] = train_tokens
        stats["val_tokens"] = val_tokens
        stats["total_tokens"] = total_tokens
        stats["val_ratio_actual"] = round(val_tokens / max(total_tokens, 1), 4)
        stats["decontamination"] = {
            "docs_removed": total_docs_removed,
            "tokens_removed": total_tokens_removed,
            "suite_hits_removed": dict(sorted(suite_doc_hits.items())),
        }
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_docs_removed": total_docs_removed,
        "total_tokens_removed": total_tokens_removed,
        "suite_hits_removed": dict(sorted(suite_doc_hits.items())),
        "modified_shards": len(modified_shards),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "total_tokens": total_tokens,
        "val_ratio_actual": round(val_tokens / max(total_tokens, 1), 4),
    }
    Path("logs/decontamination_clean.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== DECONTAMINATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
