"""Run Turkish ETL pipeline to produce train_*.bin and val.bin uint16 shards."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
from pathlib import Path

import yaml

from anj.data.etl import CleanConfig, SourceMixer, iter_hf_documents, write_shards
from anj.data.tokenizer import build_tokenizer, load_tokenizer, save_tokenizer


def _synthetic_smoke_docs(n: int = 1000) -> list[str]:
    templates = [
        "Ankara'da bugün bilimsel araştırma toplantısı düzenlendi. Katılımcılar Türkçe doğal dil işleme modellerinin eğitim süreçlerini değerlendirdi ve veri kalitesinin önemini vurguladı.",
        "Evlerimizdekiler hafta sonu için uzun bir yolculuk planlıyor. Hava durumunu kontrol ettikten sonra sabah erken saatlerde yola çıkmaya karar verdik.",
        "Yeni deney düzeneğinde tüm parametreler sabit tutularak adil bir karşılaştırma yapılması hedefleniyor. Sonuçlar doğrulama kümesi üzerinde düzenli olarak kaydedilecek.",
        "Türkçe eklemeli bir dil olduğu için kelime kökleri ve eklerin doğru biçimde bölünmesi model performansını doğrudan etkiler. Gelmeyeceğim ve çalışkanlığımızın gibi örnekler iyi test senaryolarıdır.",
    ]
    return [f"[Belge {i}] {templates[i % len(templates)]}" for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ANJ-1 Turkish ETL pipeline.")
    parser.add_argument("--config", default="configs/data_etl.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run on a 1,000-doc sample.")
    parser.add_argument("--offline-smoke", action="store_true", help="Use synthetic Turkish docs for offline smoke test.")
    parser.add_argument("--target-tokens", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from etl_state.json (per-source offsets, dedup, append val.bin).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["etl"]
    output_dir = Path(args.output_dir or ("data/shards_smoke" if args.smoke_test else cfg["output_dir"]))
    target_tokens = (
        args.target_tokens
        if args.target_tokens is not None
        else (None if args.smoke_test else int(cfg["target_tokens"]))
    )
    log_every_docs = int(cfg.get("log_every_docs", 10_000))

    tok_path = Path(cfg["tokenizer_path"])
    if tok_path.exists():
        tokenizer = load_tokenizer(tok_path)
        print(f"[INIT] Loaded tokenizer from {tok_path} (vocab={tokenizer.get_vocab_size():,})", flush=True)
    else:
        print(f"[INIT] Tokenizer not found at {tok_path}; training a temporary tokenizer on sample docs.", flush=True)
        sample = _synthetic_smoke_docs(200)
        tokenizer = build_tokenizer(sample, vocab_size=16384, min_frequency=1)
        save_tokenizer(tokenizer, tok_path.parent)

    clean_cfg = CleanConfig(
        min_chars=cfg["min_chars"],
        max_chars=cfg["max_chars"],
        max_punct_ratio=cfg["max_punct_ratio"],
        min_alpha_ratio=cfg["min_alpha_ratio"],
        min_paragraph_chars=cfg["min_paragraph_chars"],
    )

    if args.offline_smoke:
        docs = _synthetic_smoke_docs(1000)
    elif args.smoke_test:
        docs = list(iter_hf_documents(cfg["sources"], max_docs=1000))
        if not docs:
            print("[WARN] No streaming docs fetched; falling back to synthetic smoke docs.", flush=True)
            docs = _synthetic_smoke_docs(1000)
    else:
        active_sources = [s for s in cfg["sources"] if float(s.get("weight", 0)) > 0]
        total_weight = sum(float(s["weight"]) for s in active_sources)
        print(
            f"[INIT] Starting weighted streaming ETL target={target_tokens:,} tokens | "
            + ", ".join(f"{s['name']}={100 * float(s['weight']) / total_weight:.0f}%" for s in active_sources),
            flush=True,
        )
        docs = SourceMixer(sources=active_sources, target_tokens=target_tokens)

    stats = write_shards(
        docs=docs,
        tokenizer=tokenizer,
        output_dir=output_dir,
        shard_size_tokens=int(cfg["shard_size_tokens"]),
        val_ratio=float(cfg["val_ratio"]),
        seed=int(cfg["seed"]),
        target_tokens=target_tokens,
        clean_cfg=clean_cfg,
        log_every_docs=log_every_docs,
        resume=args.resume,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
