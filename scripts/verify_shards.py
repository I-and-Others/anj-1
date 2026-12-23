"""Verify integrity of uint16 token shards and decode random samples."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from anj.data.tokenizer import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify train shards and val.bin.")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--sample-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    tokenizer = load_tokenizer(args.tokenizer)
    train_files = sorted(shards_dir.glob("train_*.bin"))
    val_file = shards_dir / "val.bin"
    files = train_files + ([val_file] if val_file.exists() else [])

    report: dict[str, object] = {
        "vocab_limit": args.vocab_size,
        "num_train_shards": len(train_files),
        "files": {},
        "errors": [],
    }
    errors: list[str] = report["errors"]  # type: ignore[assignment]
    total_tokens = 0
    total_train = 0
    total_val = 0

    for path in files:
        size = path.stat().st_size if path.exists() else 0
        if size == 0:
            errors.append(f"{path.name}: empty or missing")
            continue
        if size % 2 != 0:
            errors.append(f"{path.name}: odd byte size {size} (not uint16)")
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        n = len(arr)
        max_id = int(arr.max()) if n else -1
        min_id = int(arr.min()) if n else -1
        if n == 0:
            errors.append(f"{path.name}: zero tokens")
        if max_id >= args.vocab_size:
            errors.append(f"{path.name}: token id {max_id} >= {args.vocab_size}")
        if min_id < 0:
            errors.append(f"{path.name}: negative token id")
        report["files"][path.name] = {  # type: ignore[index]
            "tokens": n,
            "bytes": size,
            "min_id": min_id,
            "max_id": max_id,
        }
        total_tokens += n
        if path.name == "val.bin":
            total_val += n
        else:
            total_train += n

    report["train_tokens"] = total_train
    report["val_tokens"] = total_val
    report["total_tokens"] = total_tokens
    report["val_ratio_actual"] = round(total_val / max(total_tokens, 1), 4)

    rng = random.Random(args.seed)
    samples: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    for split, candidates in (("train", train_files), ("val", [val_file] if val_file.exists() else [])):
        if not candidates:
            continue
        for _ in range(args.samples):
            path = rng.choice(candidates)
            arr = np.memmap(path, dtype=np.uint16, mode="r")
            n = len(arr)
            if n <= args.sample_tokens + 1:
                start = 0
            else:
                start = rng.randint(0, n - args.sample_tokens - 1)
            ids = arr[start : start + args.sample_tokens].astype(int).tolist()
            samples[split].append(
                {
                    "file": path.name,
                    "start_token": start,
                    "text": tokenizer.decode(ids, skip_special_tokens=False),
                }
            )
    report["samples"] = samples

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
