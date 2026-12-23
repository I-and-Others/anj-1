"""Unit tests for Phase 1 ETL, tokenizer, and memmap dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from anj.data.dataset import MemmapTokenDataset
from anj.data.etl import CleanConfig, clean_document, normalize_text, write_shards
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
