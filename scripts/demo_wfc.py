"""Compare random, wfc_entropy, and wfc_backtrack decoding on a BlockMDLMModel checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from anj.inference import WFCConfig, WFCSolver, render_trace_html, run_rich_live_demo
from anj.models import BlockMDLMModel, ModelConfig


def _repetition_metrics(token_ids: list[int]) -> dict[str, float]:
    if not token_ids:
        return {"unique_ratio": 0.0, "bigram_rep_ratio": 0.0}
    uniq_ratio = len(set(token_ids)) / len(token_ids)
    bigrams = list(zip(token_ids[:-1], token_ids[1:]))
    bigram_rep = 1.0 - (len(set(bigrams)) / max(len(bigrams), 1)) if bigrams else 0.0
    return {
        "unique_ratio": round(uniq_ratio, 3),
        "bigram_rep_ratio": round(bigram_rep, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ANJ-1 Phase 3 WFC decoding comparison.")
    parser.add_argument("--checkpoint", default="checkpoints/block_mdlm_poc_200m/best.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--backtrack-threshold", type=float, default=0.08)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--live", action="store_true", help="Play Rich terminal animation for wfc_backtrack.")
    parser.add_argument("--save-json", type=str, default="logs/wfc_demo.json")
    parser.add_argument("--save-html", type=str, default="logs/wfc_trace.html")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    model = BlockMDLMModel(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    solver = WFCSolver(model)
    decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

    prompts = [
        "Ankara'da bugün hava",
        "Osmanlı Devleti tarihinde önemli bir",
        "Yapay zeka ve bilgisayar bilimleri alanında",
    ]
    configs = [
        ("random", WFCConfig(strategy="random", temperature=args.temperature, top_k=args.top_k, repetition_penalty=1.0, seed=42)),
        ("wfc_entropy", WFCConfig(strategy="wfc_entropy", temperature=args.temperature, top_k=args.top_k, repetition_penalty=1.0, seed=42)),
        ("wfc_backtrack", WFCConfig(strategy="wfc_backtrack", temperature=args.temperature, top_k=args.top_k, repetition_penalty=1.0, backtrack_threshold=args.backtrack_threshold, seed=42)),
        ("wfc_backtrack_rp", WFCConfig(strategy="wfc_backtrack", temperature=args.temperature, top_k=args.top_k, repetition_penalty=args.repetition_penalty, backtrack_threshold=args.backtrack_threshold, seed=42)),
    ]

    report: dict[str, object] = {"checkpoint": args.checkpoint, "prompts": {}}
    first_bt_result = None

    for prompt in prompts:
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        print(f"\n=== PROMPT: {prompt} ===", flush=True)
        prompt_entries = {}
        for label, cfg in configs:
            t0 = time.perf_counter()
            res = solver.generate(
                p_ids,
                num_blocks=args.blocks,
                cfg=cfg,
                bos_token_id=tok.token_to_id("<|bos|>"),
                device=device,
            )
            dt = time.perf_counter() - t0
            text = decode_fn(res.prompt_tokens + res.generated_tokens)
            metrics = _repetition_metrics(res.generated_tokens)
            entry = {
                "strategy": cfg.strategy,
                "repetition_penalty": cfg.repetition_penalty,
                "steps": res.total_steps,
                "backtracks": res.total_backtracks,
                "elapsed_s": round(dt, 3),
                **metrics,
                "output": text,
            }
            prompt_entries[label] = entry
            print(
                f"[{label:16s}] steps={res.total_steps:2d} bt={res.total_backtracks:2d} "
                f"uniq={metrics['unique_ratio']:.2f} birep={metrics['bigram_rep_ratio']:.2f} "
                f"({dt:.2f}s)\n  -> {text}",
                flush=True,
            )
            if first_bt_result is None and label == "wfc_backtrack":
                first_bt_result = res
        report["prompts"][prompt] = prompt_entries

    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.save_html and first_bt_result is not None:
        html_out = render_trace_html(first_bt_result, model_cfg.mask_token_id, decode_fn, max_steps=16)
        p = Path(args.save_html)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_out, encoding="utf-8")

    if args.live and first_bt_result is not None:
        run_rich_live_demo(first_bt_result, model_cfg.mask_token_id, decode_fn, delay=0.04)


if __name__ == "__main__":
    main()
