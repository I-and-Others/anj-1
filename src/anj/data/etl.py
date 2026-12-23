"""Streaming Turkish ETL: weighted mixing, cleaning, deduplication, and uint16 shards."""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
from tokenizers import Tokenizer

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_BOILERPLATE_RE = re.compile(
    r"(çerezleri kabul|tüm hakları saklıdır|gizlilik politikası|"
    r"kullanım koşulları|abone ol|paylaşın|cookie policy|all rights reserved)",
    re.IGNORECASE,
)


@dataclass
class CleanConfig:
    min_chars: int = 120
    max_chars: int = 40000
    max_punct_ratio: float = 0.35
    min_alpha_ratio: float = 0.55
    min_paragraph_chars: int = 40


def normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and strip HTML, URLs, emails, and excess whitespace."""
    if not text:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def is_clean_line(line: str, min_alpha_ratio: float = 0.55) -> bool:
    """Reject boilerplate or heavily noisy lines."""
    if not line:
        return False
    if _BOILERPLATE_RE.search(line):
        return False
    alpha = sum(1 for ch in line if ch.isalpha())
    if alpha / len(line) < min_alpha_ratio:
        return False
    return True


def _paragraph_is_new(digest: str, seen: object) -> bool:
    """Check and register a paragraph digest in a set or a DiskHashSet."""
    if seen is None:
        return True
    add_new = getattr(seen, "add_new", None)
    if add_new is not None:
        return bool(add_new(digest))
    if digest in seen:  # type: ignore[operator]
        return False
    seen.add(digest)  # type: ignore[attr-defined]
    return True


def clean_document(
    text: str,
    cfg: CleanConfig | None = None,
    seen_hashes: object = None,
) -> str | None:
    """Clean, filter, and paragraph-deduplicate a single document."""
    c = cfg or CleanConfig()
    norm = normalize_text(text)
    if not norm:
        return None

    kept_paragraphs: list[str] = []
    for para in norm.splitlines():
        para = para.strip()
        if len(para) < c.min_paragraph_chars:
            continue
        if not is_clean_line(para, min_alpha_ratio=c.min_alpha_ratio):
            continue
        if seen_hashes is not None:
            digest = hashlib.blake2b(para.lower().encode("utf-8"), digest_size=8).hexdigest()
            if not _paragraph_is_new(digest, seen_hashes):
                continue
        kept_paragraphs.append(para)

    if not kept_paragraphs:
        return None

    doc = "\n".join(kept_paragraphs)
    if len(doc) < c.min_chars or len(doc) > c.max_chars:
        return None

    punct = sum(1 for ch in doc if not ch.isalnum() and not ch.isspace())
    if punct / max(len(doc), 1) > c.max_punct_ratio:
        return None

    return doc


class DiskHashSet:
    """Persistent set of 64-bit paragraph hashes stored as a raw binary file.

    Hashes are loaded into memory on open for fast lookups and appended to
    disk in batches, so deduplication state survives restarts.
    """

    def __init__(self, path: str | Path, flush_every: int = 100_000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush_every = flush_every
        self._set: set[int] = set()
        if self.path.exists():
            data = self.path.read_bytes()
            n = len(data) // 8
            for i in range(n):
                self._set.add(int.from_bytes(data[i * 8 : (i + 1) * 8], "little"))
        self._fh = open(self.path, "ab")
        self._buf = bytearray()
        self._buf_count = 0

    def add_new(self, digest_hex: str) -> bool:
        key = int(digest_hex, 16)
        if key in self._set:
            return False
        self._set.add(key)
        self._buf += key.to_bytes(8, "little")
        self._buf_count += 1
        if self._buf_count >= self._flush_every:
            self.flush()
        return True

    def flush(self) -> None:
        if self._buf:
            self._fh.write(bytes(self._buf))
            self._fh.flush()
            self._buf.clear()
            self._buf_count = 0

    def close(self) -> None:
        self.flush()
        self._fh.close()

    def __len__(self) -> int:
        return len(self._set)


def _load_streaming_with_retry(
    name: str,
    config: str | None,
    split: str,
    max_retries: int = 5,
    base_backoff: float = 5.0,
):
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    for attempt in range(1, max_retries + 1):
        try:
            return load_dataset(name, config, **kwargs) if config else load_dataset(name, **kwargs)
        except Exception as exc:
            wait = base_backoff * (2 ** (attempt - 1))
            print(
                f"[WARN] load_dataset failed for {name} ({config}) "
                f"(attempt {attempt}/{max_retries}): {exc}",
                flush=True,
            )
            if attempt == max_retries:
                return None
            time.sleep(wait)
    return None


def default_source_loader(
    name: str,
    config: str | None,
    split: str,
    text_field: str = "text",
    max_retries: int = 5,
    base_backoff: float = 5.0,
) -> Iterator[str]:
    """Yield non-empty text documents from one Hugging Face streaming dataset."""
    ds = _load_streaming_with_retry(
        name=name,
        config=config,
        split=split,
        max_retries=max_retries,
        base_backoff=base_backoff,
    )
    if ds is None:
        print(f"[WARN] Skipping source {name} ({config}) after retries.", flush=True)
        return

    it = iter(ds)
    consecutive_errors = 0
    while True:
        try:
            row = next(it)
            consecutive_errors = 0
        except StopIteration:
            break
        except Exception as exc:
            consecutive_errors += 1
            wait = min(120.0, base_backoff * (2 ** (consecutive_errors - 1)))
            print(
                f"[WARN] Stream error on {name} ({consecutive_errors}/{max_retries}): "
                f"{exc}. Backing off {wait:.1f}s...",
                flush=True,
            )
            if consecutive_errors >= max_retries:
                print(f"[WARN] Stopping source {name} due to repeated errors.", flush=True)
                break
            time.sleep(wait)
            continue

        text = row.get(text_field)
        if isinstance(text, str) and text.strip():
            yield text


class SourceMixer:
    """Weighted document mixer over streaming sources with quota redistribution.

    Each active source gets a token (or document) quota proportional to its
    weight. Documents are served to the source that is furthest below its
    quota. If a source is exhausted, its remaining quota is spread over the
    still-active sources in proportion to their weights; an exhausted source
    is never rewound or repeated.

    Iteration yields ``(source_name, text)`` pairs. Call ``report_tokens``
    after tokenizing each document so quotas follow real token counts.
    """

    def __init__(
        self,
        sources: list[dict],
        target_tokens: int | None = None,
        max_docs: int | None = None,
        loader: Callable[..., Iterator[str]] | None = None,
        max_retries: int = 5,
        base_backoff: float = 5.0,
    ) -> None:
        if target_tokens is None and max_docs is None:
            raise ValueError("Provide target_tokens or max_docs")
        self.mode = "tokens" if target_tokens is not None else "docs"
        self.target = int(target_tokens) if target_tokens is not None else int(max_docs)  # type: ignore[arg-type]
        self.loader = loader or default_source_loader
        self.max_retries = max_retries
        self.base_backoff = base_backoff

        self.sources: list[dict] = []
        for src in sources:
            weight = float(src.get("weight", 1.0))
            if weight <= 0:
                continue
            self.sources.append(
                {
                    "name": src["name"],
                    "config": src.get("config"),
                    "split": src.get("split", "train"),
                    "text_field": src.get("text_field", "text"),
                    "weight": weight,
                    "produced": 0,
                    "docs_consumed": 0,
                    "exhausted": False,
                }
            )
        if not self.sources:
            raise ValueError("No source with positive weight")

        self._iterators: dict[str, Iterator[str]] = {}
        self._pending_skip: dict[str, int] = {s["name"]: 0 for s in self.sources}

    # ---- checkpoint helpers -------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "sources": {
                s["name"]: {
                    "produced": s["produced"],
                    "docs_consumed": s["docs_consumed"],
                    "exhausted": s["exhausted"],
                }
                for s in self.sources
            }
        }

    def load_checkpoint(self, state: dict) -> None:
        saved = (state or {}).get("sources", {})
        for s in self.sources:
            entry = saved.get(s["name"])
            if not entry:
                continue
            s["produced"] = int(entry.get("produced", 0))
            s["docs_consumed"] = int(entry.get("docs_consumed", 0))
            s["exhausted"] = bool(entry.get("exhausted", False))
            self._pending_skip[s["name"]] = s["docs_consumed"]
            self._iterators.pop(s["name"], None)

    def report_tokens(self, name: str, n_tokens: int) -> None:
        if self.mode != "tokens":
            return
        for s in self.sources:
            if s["name"] == name:
                s["produced"] += int(n_tokens)
                return

    # ---- streaming ----------------------------------------------------------
    def _iterator_for(self, src: dict) -> Iterator[str]:
        name = src["name"]
        it = self._iterators.get(name)
        if it is None:
            raw = self.loader(
                name=name,
                config=src["config"],
                split=src["split"],
                text_field=src["text_field"],
                max_retries=self.max_retries,
                base_backoff=self.base_backoff,
            )
            skip = self._pending_skip.get(name, 0)
            self._pending_skip[name] = 0
            it = self._skip_first(raw, skip)
            self._iterators[name] = it
        return it

    @staticmethod
    def _skip_first(it: Iterator[str], skip: int) -> Iterator[str]:
        skipped = 0
        for text in it:
            if skipped < skip:
                skipped += 1
                continue
            yield text

    def _weights(self, active: list[dict]) -> float:
        return sum(s["weight"] for s in active)

    def _choose_source(self, active: list[dict]) -> dict:
        # Quota of each active source is its weight share of the full target,
        # so quota left behind by an exhausted source is redistributed to the
        # remaining active sources in proportion to their weights.
        weight_sum = self._weights(active)
        best = active[0]
        best_deficit = None
        for s in active:
            quota_i = self.target * (s["weight"] / weight_sum)
            # Relative deficit: normalizes for different quota sizes so every
            # source advances at its weight-proportional share.
            deficit = (quota_i - s["produced"]) / max(quota_i, 1e-9)
            if best_deficit is None or deficit > best_deficit:
                best, best_deficit = s, deficit
        return best

    def __iter__(self) -> Iterator[tuple[str, str]]:
        active = [s for s in self.sources if not s["exhausted"]]
        while active:
            if sum(s["produced"] for s in self.sources) >= self.target:
                break
            src = self._choose_source(active)
            it = self._iterator_for(src)
            try:
                text = next(it)
            except StopIteration:
                src["exhausted"] = True
                print(
                    f"[SOURCE] {src['name']} exhausted after {src['docs_consumed']:,} docs "
                    f"({src['produced']:,} {self.mode}). Redistributing quota to active sources.",
                    flush=True,
                )
                active = [s for s in active if not s["exhausted"]]
                continue
            src["docs_consumed"] += 1
            if self.mode == "docs":
                src["produced"] += 1
            yield src["name"], text


def iter_hf_documents(
    sources: list[dict],
    max_docs: int | None = None,
    max_retries: int = 5,
    base_backoff: float = 5.0,
    target_tokens: int | None = None,
    loader: Callable[..., Iterator[str]] | None = None,
) -> Iterator[str]:
    """Yield documents from weighted, quota-balanced Hugging Face sources."""
    if target_tokens is None and max_docs is None:
        raise ValueError("Provide max_docs or target_tokens")
    mixer = SourceMixer(
        sources=sources,
        target_tokens=target_tokens,
        max_docs=max_docs if target_tokens is None else None,
        loader=loader,
        max_retries=max_retries,
        base_backoff=base_backoff,
    )
    for _, text in mixer:
        yield text


def is_validation_doc(doc_text: str, val_ratio: float = 0.02, seed: int = 42) -> bool:
    """Deterministic hash-based split assignment."""
    h = hashlib.blake2b(f"{seed}:{doc_text}".encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(h, "little") / float(1 << 64)
    return val < val_ratio


def _write_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_shards(
    docs: Iterable[str] | Iterable[tuple[str, str]],
    tokenizer: Tokenizer,
    output_dir: str | Path,
    shard_size_tokens: int = 50_000_000,
    val_ratio: float = 0.02,
    seed: int = 42,
    target_tokens: int | None = None,
    clean_cfg: CleanConfig | None = None,
    log_every_docs: int = 10_000,
    resume: bool = False,
    flush_val_tokens: int = 1_000_000,
) -> dict[str, object]:
    """Clean, deduplicate, split val/train, tokenize, and write uint16 shards.

    State is kept on disk in ``output_dir``:
    - ``dedup_hashes.bin``: persistent paragraph dedup hashes (appended).
    - ``etl_state.json``: token/doc counters and per-source checkpoints.
    - ``val.bin``: appended on resume, never overwritten.
    - ``train_XXXX.bin``: only complete shards are written.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "etl_state.json"
    dedup_path = out / "dedup_hashes.bin"
    stats_path = out / "stats.json"
    val_path = out / "val.bin"

    resuming = resume and state_path.exists()
    if resuming:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        train_shard_idx = int(state["train_shard_idx"])
        total_train_tokens = int(state["train_tokens"])
        total_val_tokens = int(state["val_tokens"])
        kept_docs = int(state["kept_docs"])
        dropped_docs = int(state["dropped_docs"])
        processed_docs = int(state["processed_docs"])
        if hasattr(docs, "load_checkpoint"):
            docs.load_checkpoint(state)  # type: ignore[attr-defined]
        # Drop an incomplete trailing shard if one exists.
        last = out / f"train_{train_shard_idx - 1:04d}.bin"
        if train_shard_idx > 0 and last.exists():
            expected = shard_size_tokens * 2
            size = last.stat().st_size
            if size != expected:
                print(
                    f"[RESUME] Removing incomplete shard {last.name} ({size} bytes).",
                    flush=True,
                )
                tokens_removed = size // 2
                last.unlink()
                train_shard_idx -= 1
                total_train_tokens -= tokens_removed
        print(
            f"[RESUME] train_tokens={total_train_tokens:,} val_tokens={total_val_tokens:,} "
            f"shards={train_shard_idx} docs={processed_docs:,}",
            flush=True,
        )
    else:
        for f in list(out.glob("train_*.bin")) + [val_path, state_path, dedup_path, stats_path]:
            if f.exists():
                f.unlink()
        train_shard_idx = 0
        total_train_tokens = 0
        total_val_tokens = 0
        kept_docs = 0
        dropped_docs = 0
        processed_docs = 0
        state = {}

    seen = DiskHashSet(dedup_path)
    val_fh = open(val_path, "ab" if resuming else "wb")

    eos_id = tokenizer.token_to_id("<|eos|>")
    bos_id = tokenizer.token_to_id("<|bos|>")
    train_buf: list[int] = []
    val_buf: list[int] = []
    written_files: list[str] = []
    t0 = time.perf_counter()
    initial_total = total_train_tokens + total_val_tokens

    def _current_state() -> dict:
        base = {
            "version": 1,
            "train_shard_idx": train_shard_idx,
            "train_tokens": total_train_tokens,
            "val_tokens": total_val_tokens,
            "kept_docs": kept_docs,
            "dropped_docs": dropped_docs,
            "processed_docs": processed_docs,
            "target_tokens": target_tokens,
        }
        if hasattr(docs, "snapshot"):
            base.update(docs.snapshot())  # type: ignore[attr-defined]
        return base

    def _flush_val() -> None:
        nonlocal val_buf
        if val_buf:
            val_fh.write(np.asarray(val_buf, dtype=np.uint16).tobytes())
            val_fh.flush()
            val_buf = []

    def _flush_train(buf: list[int], idx: int) -> str:
        arr = np.asarray(buf, dtype=np.uint16)
        path = out / f"train_{idx:04d}.bin"
        tmp = path.with_suffix(".bin.tmp")
        arr.tofile(tmp)
        tmp.replace(path)
        print(
            f"[SHARD] Wrote {path.name} ({len(arr):,} tokens) | "
            f"total={total_train_tokens + total_val_tokens:,}",
            flush=True,
        )
        return str(path)

    try:
        for item in docs:
            if isinstance(item, tuple):
                src_name, raw = item
            else:
                src_name, raw = "unknown", item
            processed_docs += 1
            doc = clean_document(raw, cfg=clean_cfg, seen_hashes=seen)
            if doc is None:
                dropped_docs += 1
            else:
                enc = tokenizer.encode(doc, add_special_tokens=False)
                ids = enc.ids
                if not ids:
                    dropped_docs += 1
                else:
                    if bos_id is not None:
                        ids = [bos_id] + ids
                    if eos_id is not None:
                        ids = ids + [eos_id]

                    kept_docs += 1
                    if hasattr(docs, "report_tokens"):
                        docs.report_tokens(src_name, len(ids))  # type: ignore[attr-defined]

                    if is_validation_doc(doc, val_ratio=val_ratio, seed=seed):
                        val_buf.extend(ids)
                        total_val_tokens += len(ids)
                        if len(val_buf) >= flush_val_tokens:
                            _flush_val()
                    else:
                        train_buf.extend(ids)
                        total_train_tokens += len(ids)
                        while len(train_buf) >= shard_size_tokens:
                            chunk = train_buf[:shard_size_tokens]
                            del train_buf[:shard_size_tokens]
                            written_files.append(_flush_train(chunk, train_shard_idx))
                            train_shard_idx += 1

            if log_every_docs > 0 and processed_docs % log_every_docs == 0:
                _flush_val()
                seen.flush()
                _write_state(state_path, _current_state())
                elapsed = max(time.perf_counter() - t0, 1e-6)
                total_tok = total_train_tokens + total_val_tokens
                added = total_tok - initial_total
                tok_s = added / elapsed
                pct = (100.0 * total_tok / target_tokens) if target_tokens else 0.0
                src_info = ""
                if hasattr(docs, "sources"):
                    src_info = " | " + " ".join(
                        f"{s['name'].split('/')[-1]}={s['produced']:,}"
                        for s in docs.sources  # type: ignore[attr-defined]
                    )
                print(
                    f"[PROGRESS] docs={processed_docs:,} (kept={kept_docs:,}, dropped={dropped_docs:,}) | "
                    f"tokens={total_tok:,} ({pct:.2f}%) | val={total_val_tokens:,} | "
                    f"speed={tok_s:,.0f} tok/s | shards={train_shard_idx} | elapsed={elapsed:.1f}s"
                    f"{src_info}",
                    flush=True,
                )

            if target_tokens is not None and (total_train_tokens + total_val_tokens) >= target_tokens:
                break
    finally:
        _flush_val()
        val_fh.close()
        if train_buf:
            written_files.append(_flush_train(train_buf, train_shard_idx))
            train_buf = []
            train_shard_idx += 1
        seen.flush()
        seen.close()
        _write_state(state_path, _current_state())

    stats = {
        "processed_docs": processed_docs,
        "kept_docs": kept_docs,
        "dropped_docs": dropped_docs,
        "train_tokens": total_train_tokens,
        "val_tokens": total_val_tokens,
        "total_tokens": total_train_tokens + total_val_tokens,
        "val_ratio_actual": round(
            total_val_tokens / max(total_train_tokens + total_val_tokens, 1), 4
        ),
        "num_shards": train_shard_idx,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "files": written_files,
    }
    if hasattr(docs, "snapshot"):
        stats["sources"] = docs.snapshot()["sources"]  # type: ignore[attr-defined]
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
