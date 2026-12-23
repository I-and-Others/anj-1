"""Unit tests for Phase 1 ETL, tokenizer, and memmap dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from anj.data.dataset import MemmapTokenDataset
from anj.data.etl import (
    CleanConfig,
    DiskHashSet,
    SourceMixer,
    clean_document,
    normalize_text,
    write_shards,
)
from anj.data.tokenizer import SPECIAL_TOKENS, build_tokenizer, turkish_sanity_report


def test_normalize_strips_html_urls_emails() -> None:
    raw = "<p>Merhaba!</p> Ziyaret et: https://example.com ve test@example.com"
    out = normalize_text(raw)
    assert "<p>" not in out
    assert "https://" not in out
    assert "test@example.com" not in out
    assert "Merhaba!" in out


def test_clean_document_deduplicates_paragraphs() -> None:
    para = "Ankara'da bugün bilimsel araştırma toplantısı düzenlendi ve tüm katılımcılar sonuçları paylaştı."
    doc1 = clean_document(para, cfg=CleanConfig(min_chars=40, min_paragraph_chars=20), seen_hashes=set())
    assert doc1 is not None
    seen: set[str] = set()
    first = clean_document(f"{para}\n{para}", cfg=CleanConfig(min_chars=40, min_paragraph_chars=20), seen_hashes=seen)
    assert first is not None
    assert first.count("Ankara'da") == 1


def test_tokenizer_special_tokens_and_sanity() -> None:
    corpus = [
        "Ankara'da bugün hava oldukça güneşli ve serin.",
        "Evlerimizdekiler hafta sonu köye gidecek.",
        "Bu toplantıya gelmeyeceğim ama notlarımı ileteceğim.",
    ] * 10
    tok = build_tokenizer(corpus, vocab_size=512, min_frequency=1)
    for st in SPECIAL_TOKENS:
        assert tok.token_to_id(st) is not None
    report = turkish_sanity_report(tok)
    assert report["avg_tokens_per_word"] >= 1.0


def test_write_shards_and_memmap_dataset(tmp_path: Path) -> None:
    docs = [
        f"Belge {i}: Ankara'da bugün bilimsel araştırma toplantısı düzenlendi ve Türkçe dil modelleri üzerine detaylı sunumlar yapıldı."
        for i in range(120)
    ]
    tok = build_tokenizer(docs, vocab_size=512, min_frequency=1)
    stats = write_shards(
        docs=docs,
        tokenizer=tok,
        output_dir=tmp_path,
        shard_size_tokens=500,
        val_ratio=0.1,
        seed=42,
        clean_cfg=CleanConfig(min_chars=40, min_paragraph_chars=20),
    )
    assert stats["kept_docs"] == 120
    assert stats["train_tokens"] > 0
    assert (tmp_path / "val.bin").exists()
    train_shards = sorted(tmp_path.glob("train_*.bin"))
    assert len(train_shards) >= 1

    ds = MemmapTokenDataset(train_shards, seq_len=16)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    assert np.all(x[1:].numpy() == y[:-1].numpy())


def _fake_loader_factory(doc_counts: dict[str, int], calls: dict[str, int]):
    def loader(name, config, split, text_field="text", max_retries=5, base_backoff=5.0):
        for i in range(doc_counts[name]):
            calls[name] = calls.get(name, 0) + 1
            yield f"{name} belge {i}: Türkçe bilimsel bir metin burada uzun bir cümleyle devam ediyor ve içerik olarak yeterince uzun."

    return loader


def test_source_mixer_weights_and_exhaustion_redistribution() -> None:
    sources = [
        {"name": "a", "weight": 0.6},
        {"name": "b", "weight": 0.25},
        {"name": "c", "weight": 0.5},
    ]
    doc_counts = {"a": 10000, "b": 10000, "c": 1}  # c runs out immediately
    loader = _fake_loader_factory(doc_counts, {})
    mixer = SourceMixer(sources=sources, target_tokens=100, loader=loader)
    seen_names = []
    for name, text in mixer:
        mixer.report_tokens(name, 10)  # each doc = 10 tokens, target 100 tokens
        seen_names.append(name)
        if len(seen_names) >= 200:
            break
    counts = {n: seen_names.count(n) for n in "abc"}
    assert len(seen_names) == 10
    assert counts["c"] == 1  # exhausted source is not repeated
    # Remaining docs go only to a and b, in proportion 0.6/0.25
    assert mixer.snapshot()["sources"]["c"]["exhausted"] is True
    assert counts["a"] + counts["b"] == 9
    assert counts["a"] > counts["b"]


def test_source_mixer_proportional_shares() -> None:
    sources = [{"name": "a", "weight": 0.75}, {"name": "b", "weight": 0.25}]
    loader = _fake_loader_factory({"a": 10000, "b": 10000}, {})
    mixer = SourceMixer(sources=sources, max_docs=400, loader=loader)
    names = [n for n, _ in mixer]
    assert len(names) == 400
    assert names.count("a") == 300
    assert names.count("b") == 100


def test_source_mixer_token_mode_proportional_shares() -> None:
    sources = [
        {"name": "a", "weight": 0.6},
        {"name": "b", "weight": 0.25},
        {"name": "c", "weight": 0.15},
    ]
    loader = _fake_loader_factory({"a": 10000, "b": 10000, "c": 10000}, {})
    mixer = SourceMixer(sources=sources, target_tokens=1000, loader=loader)
    names = []
    for name, _ in mixer:
        mixer.report_tokens(name, 10)
        names.append(name)
    assert len(names) == 100
    assert names.count("a") == 60
    assert names.count("b") == 25
    assert names.count("c") == 15


def test_disk_hash_set_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "hashes.bin"
    s1 = DiskHashSet(path, flush_every=2)
    assert s1.add_new("00000000000000ff") is True
    assert s1.add_new("00000000000000ff") is False
    s1.close()
    s2 = DiskHashSet(path)
    assert s2.add_new("00000000000000ff") is False
    assert s2.add_new("0000000000000100") is True
    s2.close()


def test_resume_no_duplicates_and_val_append(tmp_path: Path) -> None:
    sources = [{"name": "a", "weight": 1.0}]
    calls: dict[str, int] = {}
    loader = _fake_loader_factory({"a": 100}, calls)
    tok = build_tokenizer(
        ["Türkçe bilimsel bir metin burada uzun bir cümleyle devam ediyor ve içerik olarak yeterince uzun."],
        vocab_size=256,
        min_frequency=1,
    )
    cfg = CleanConfig(min_chars=40, min_paragraph_chars=20)

    mixer1 = SourceMixer(sources=sources, target_tokens=1000, loader=loader)
    stats1 = write_shards(
        docs=mixer1,
        tokenizer=tok,
        output_dir=tmp_path,
        shard_size_tokens=500,
        val_ratio=0.2,
        seed=7,
        target_tokens=1000,
        clean_cfg=cfg,
        log_every_docs=5,
    )
    val_before = (tmp_path / "val.bin").stat().st_size
    assert stats1["total_tokens"] >= 1000

    mixer2 = SourceMixer(sources=sources, target_tokens=3000, loader=loader)
    stats2 = write_shards(
        docs=mixer2,
        tokenizer=tok,
        output_dir=tmp_path,
        shard_size_tokens=500,
        val_ratio=0.2,
        seed=7,
        target_tokens=3000,
        clean_cfg=cfg,
        log_every_docs=5,
        resume=True,
    )
    assert stats2["val_tokens"] >= stats1["val_tokens"]
    assert (tmp_path / "val.bin").stat().st_size >= val_before
    assert stats2["total_tokens"] >= 3000

    # Resume must continue source offsets, not reread from doc 0.
    assert mixer1.snapshot()["sources"]["a"]["docs_consumed"] == stats1["kept_docs"] + stats1["dropped_docs"]
    assert mixer2.snapshot()["sources"]["a"]["docs_consumed"] == (
        stats2["kept_docs"] + stats2["dropped_docs"]
    )
    assert stats2["kept_docs"] > stats1["kept_docs"]

    # All tokens across shards + val are unique sequential docs, no duplicate doc text.
    all_tokens = np.concatenate(
        [np.fromfile(p, dtype=np.uint16) for p in sorted(tmp_path.glob("train_*.bin"))]
        + [np.fromfile(tmp_path / "val.bin", dtype=np.uint16)]
    )
    text = tok.decode(all_tokens.tolist())
    assert text.count("belge 0:") == 1
    assert text.count("belge 1:") == 1
