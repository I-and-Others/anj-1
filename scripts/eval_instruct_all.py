"""Evaluate all 4 ANJ-1-Instruct v2 checkpoints on identical TR-Eval and HakemBench v1.0 suites."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_hakembench_zeroshot import evaluate_model, load_hakembench_questions
from run_treval import eval_mc_suite, load_arc_items, load_belebele_items

from anj.eval import TREvalAdapter
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")

    belebele = load_belebele_items()
    arc = load_arc_items()
    hb_qs = load_hakembench_questions()

    base_runs = ["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"]
    results = {}

    for base in base_runs:
        name = f"anj-1-instruct-v2-{base}"
        ckpt_path = Path("checkpoints") / name / "best.pt"
        if not ckpt_path.exists():
            print(f"[SKIP] Missing {ckpt_path}", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        adapter = TREvalAdapter(model, enc, dec, bos_id=bos_id, device=device)

        print(f"\n=== EVAL INSTRUCT v2: {name} ===", flush=True)
        b_res = eval_mc_suite(adapter, belebele)
        print(f"  belebele_tr: raw={b_res['acc_raw']}% | norm={b_res['acc_norm']}% ({b_res['elapsed_s']}s)", flush=True)
        a_res = eval_mc_suite(adapter, arc)
        print(f"  arc_tr     : raw={a_res['acc_raw']}% | norm={a_res['acc_norm']}% ({a_res['elapsed_s']}s)", flush=True)
        h_res = evaluate_model(adapter, hb_qs)
        print(f"  hakembench : overall={h_res['acc_overall']}% ({h_res['elapsed_s']}s) | {h_res['by_qtype']}", flush=True)

        results[name] = {
            "params": model.count_parameters(),
            "belebele_tr": b_res,
            "arc_tr": a_res,
            "hakembench": h_res,
        }
        del model, adapter, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("logs/instruct_v2_eval.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
