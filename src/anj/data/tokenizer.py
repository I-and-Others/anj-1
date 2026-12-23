"""Byte-level BPE tokenizer training and wrapper for ANJ-1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|mask|>",
    "<|user|>",
    "<|assistant|>",
]


def build_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 16384,
    min_frequency: int = 2,
    special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an iterable of Turkish strings."""
    tokens = special_tokens if special_tokens is not None else list(SPECIAL_TOKENS)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    bos_id = tokenizer.token_to_id("<|bos|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    if bos_id is not None and eos_id is not None:
        tokenizer.post_processor = processors.TemplateProcessing(
            single="<|bos|> $A <|eos|>",
            special_tokens=[("<|bos|>", bos_id), ("<|eos|>", eos_id)],
        )

    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, output_dir: str | Path) -> Path:
    """Save tokenizer.json and metadata under output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    tokenizer.save(str(tok_path))

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {
            tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS
        },
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return tok_path


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a trained tokenizer.json file."""
    return Tokenizer.from_file(str(path))


def turkish_sanity_report(
    tokenizer: Tokenizer,
    words: list[str] | None = None,
) -> dict[str, object]:
    """Compute tokenization pieces and fertility stats on Turkish sanity words."""
    targets = words or ["Ankara'da", "evlerimizdekiler", "gelmeyeceğim"]
    results: dict[str, dict[str, object]] = {}
    total_tokens = 0
    total_chars = 0

    for word in targets:
        enc = tokenizer.encode(word, add_special_tokens=False)
        pieces = enc.tokens
        results[word] = {"ids": enc.ids, "tokens": pieces, "count": len(pieces)}
        total_tokens += len(pieces)
        total_chars += len(word)

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "words": results,
        "avg_tokens_per_word": round(total_tokens / max(len(targets), 1), 3),
        "avg_chars_per_token": round(total_chars / max(total_tokens, 1), 3),
    }
