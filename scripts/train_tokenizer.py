"""Train the 16,384-vocab Turkish byte-level BPE tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from anj.data.etl import CleanConfig, clean_document, iter_hf_documents
from anj.data.tokenizer import build_tokenizer, save_tokenizer, turkish_sanity_report


def _synthetic_turkish_corpus(n: int = 1000) -> list[str]:
    base = [
        "Ankara'da bugün hava oldukça güneşli ve serin geçiyor. Parklarda yürüyüş yapan insanlar sonbaharın tadını çıkarıyor.",
        "Evlerimizdekiler bu hafta sonu köye gitmek için hazırlık yapıyor. Sabah erken saatlerde yola çıkacağız.",
        "Bu konuyu daha ayrıntılı incelemek için toplantıya gelmeyeceğim, ancak notlarımı ekip arkadaşlarımla paylaşacağım.",
        "Çalışkanlığımızın karşılığını almak için düzenli araştırma yapmak ve deney sonuçlarını titizlikle kaydetmek gerekiyor.",
        "Yapay zeka modelleri Türkçe gibi eklemeli dillerde alt-kelime bölümlemesinin kalitesinden büyük ölçüde etkilenir.",
        "Gözlüksüzlük bazen günlük okumaları zorlaştırsa da doğru ışıklandırma ile metinler daha rahat takip edilir.",
        "İstanbul'un tarihi yarımadasında yer alan kütüphaneler, araştırmacılara zengin bir arşiv sunmaktadır.",
        "Bilimsel yöntem, hipotez kurma, kontrollü deney yapma ve elde edilen verileri nesnel biçimde değerlendirme adımlarından oluşur.",
    ]
    return [base[i % len(base)] for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANJ-1 Turkish BPE tokenizer.")
    parser.add_argument("--config", default="configs/tokenizer.yaml")
    parser.add_argument("--etl-config", default="configs/data_etl.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Train on a 1,000-doc sample.")
    parser.add_argument("--max-docs", type=int, default=200_000, help="Max docs for tokenizer training.")
    parser.add_argument("--local-jsonl", type=str, default=None, help="Optional JSONL with {'text': ...}.")
    args = parser.parse_args()

    tok_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["tokenizer"]
    etl_cfg = yaml.safe_load(Path(args.etl_config).read_text(encoding="utf-8"))["etl"]

    clean_cfg = CleanConfig(
        min_chars=etl_cfg["min_chars"],
        max_chars=etl_cfg["max_chars"],
        max_punct_ratio=etl_cfg["max_punct_ratio"],
        min_alpha_ratio=etl_cfg["min_alpha_ratio"],
        min_paragraph_chars=etl_cfg["min_paragraph_chars"],
    )

    if args.local_jsonl:
        raw_docs = [
            json.loads(line)["text"]
            for line in Path(args.local_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif args.smoke_test:
        docs = list(iter_hf_documents(etl_cfg["sources"], max_docs=200))
        if len(docs) < 50:
            docs = _synthetic_turkish_corpus(1000)
        raw_docs = docs
    else:
        raw_docs = list(iter_hf_documents(etl_cfg["sources"], max_docs=args.max_docs))

    cleaned = []
    for d in raw_docs:
        c = clean_document(d, cfg=clean_cfg)
        if c is not None:
            cleaned.append(c)

    if not cleaned:
        cleaned = _synthetic_turkish_corpus(1000)

    tokenizer = build_tokenizer(
        cleaned,
        vocab_size=int(tok_cfg["vocab_size"]),
        min_frequency=int(tok_cfg["min_frequency"]),
        special_tokens=list(tok_cfg["special_tokens"]),
    )
    tok_path = save_tokenizer(tokenizer, tok_cfg["output_dir"])
    report = turkish_sanity_report(tokenizer, words=tok_cfg.get("sanity_words"))

    print(f"Saved tokenizer to {tok_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
