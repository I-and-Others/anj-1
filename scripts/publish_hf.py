"""Publish the 4 matched ANJ-1 50M checkpoints, tokenizer, LICENSE, and model cards to Hugging Face.

Requires a Write token via HF_TOKEN env var or prior `hf auth login` / `huggingface-cli login`.
Never hardcode tokens in this repository.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, whoami

REPO_ROOT = Path(__file__).resolve().parent.parent

MODELS = [
    {
        "run_name": "classic_ar_1b",
        "repo_id": "i-and-others/anj-1-classic-ar-50m",
        "title": "ANJ-1 Classic AR (50M, Turkish)",
        "arch_desc": "Standard causal left-to-right Transformer (RMSNorm, RoPE, SwiGLU, tied embeddings).",
        "params": "50,148,864",
        "val_loss": "3.3257",
        "val_ppl": "27.83",
        "belebele": "26.89%",
        "arc": "21.25%",
        "hb_overall": "38.71%",
        "hb_brier": "0.6151",
        "hb_ece": "0.2008",
        "hb_choice": "12.50%",
    },
    {
        "run_name": "block_mdlm_1b",
        "repo_id": "i-and-others/anj-1-block-mdlm-50m",
        "title": "ANJ-1 Block MDLM (50M, Turkish)",
        "arch_desc": "Block Diffusion / Masked Diffusion Language Model (block_size=32, causal across blocks, bidirectional inside active block, KV-cacheable, supports WFC + backtracking decoding).",
        "params": "50,148,864",
        "val_loss": "4.7708",
        "val_ppl": "118.05",
        "belebele": "30.56%",
        "arc": "22.10%",
        "hb_overall": "34.11%",
        "hb_brier": "0.5237",
        "hb_ece": "0.1478",
        "hb_choice": "50.31%",
    },
    {
        "run_name": "tucker_3d_1b",
        "repo_id": "i-and-others/anj-1-tucker-3d-50m",
        "title": "ANJ-1 Tucker 3D (50M, Turkish)",
        "arch_desc": "Block Diffusion Transformer augmented with a factorized Tucker-decomposed 3D bilinear interaction core FFN (rank=64).",
        "params": "50,362,701",
        "val_loss": "4.7808",
        "val_ppl": "119.20",
        "belebele": "29.11%",
        "arc": "22.95%",
        "hb_overall": "33.43%",
        "hb_brier": "0.5173",
        "hb_ece": "0.1411",
        "hb_choice": "49.38%",
    },
    {
        "run_name": "quantum_phase_1b",
        "repo_id": "i-and-others/anj-1-quantum-phase-50m",
        "title": "ANJ-1 Quantum Phase (50M, Turkish)",
        "arch_desc": "Block Diffusion Transformer with paired bf16 real/imaginary ComplexLinear projections and modReLU ComplexSwiGLU (phase-aware constructive/destructive interference).",
        "params": "50,172,288",
        "val_loss": "4.8031",
        "val_ppl": "121.95",
        "belebele": "28.89%",
        "arc": "22.35%",
        "hb_overall": "36.28%",
        "hb_brier": "0.5177",
        "hb_ece": "0.1364",
        "hb_choice": "61.88%",
    },
]


def render_model_card(m: dict[str, str]) -> str:
    return f"""---
language:
- tr
license: other
license_name: mitnc-1.0
license_link: LICENSE
tags:
- turkish
- small-language-model
- block-diffusion
- research
- anj-1
- open-science
library_name: pytorch
---

# {m['title']}

**Organization:** [I&Others](https://huggingface.co/i-and-others) · **Code:** [GitHub](https://github.com/I-and-Others/anj-1) · **Interactive Visualizer:** [Live Demo](https://i-and-others.github.io/anj-1/reports/anj1_interactive.html)

{m['arch_desc']}

## Model & Training Summary
- **Parameters:** `{m['params']}` (matched across the 4-model ANJ-1 suite)
- **Corpus:** `999,791,442` Turkish tokens (`60%` `epfml/FineWeb2-HQ`, `25%` `HuggingFaceFW/finepdfs-edu`, `15%` `wikimedia/wikipedia`)
- **Tokenizer:** Custom `16,384`-vocab byte-level Turkish BPE (`tokenizer.json`)
- **Hardware:** `NVIDIA A100-SXM4-40GB`, BF16, `seq_len=512`, `effective_batch=64` (`32,768 tok/step`), `seed=42`
- **Decontamination:** `0 / 9,030` (`0.000%`) exact 16-token probe hits across `ufakai/HakemBench` and all 7 `tr-eval-harness` benchmarks.

## Verified Zero-Shot Results

| Metric | Score |
| --- | ---: |
| Best Validation Loss (1B tok) | `{m['val_loss']}` (`ppl={m['val_ppl']}`) |
| `Belebele-TR` (`n=900`, `acc_norm` ↑) | `{m['belebele']}` |
| `ARC-TR` (`n=1,172`, `acc_norm` ↑) | `{m['arc']}` |
| `HakemBench v1.0` Overall (`n=4,275`, 0% training ↑) | `{m['hb_overall']}` |
| `HakemBench noul` Brier ↓ | `{m['hb_brier']}` |
| `HakemBench noul` ECE ↓ | `{m['hb_ece']}` |
| `HakemBench choice` Acc (`n=320` ↑) | `{m['hb_choice']}` |

## Honest Limitations
- This is a **50M-parameter Base research model** intended for reproducible architecture comparison, calibration studies, and WFC decoding research — **not** a production Turkish chatbot.
- Full report, caveats, and 10-model comparison vs. `ufakai/ufakzeka-1` (182.5M): [`reports/final_report.md`](https://github.com/I-and-Others/anj-1/blob/master/reports/final_report.md).

## Support Open Turkish AI Research
[![Buy Me a Coffee](https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png)](https://buymeacoffee.com/iandothers)

## Citation

Authors: **Muhammet Arslan**, **Umut Yanık** (`I&Others`).

```bibtex
@misc{{anj1_2026,
  title        = {{ANJ-1: Matched 50M Turkish Block-Diffusion and Experimental Architecture Comparisons}},
  author       = {{Arslan, Muhammet and Yan{{\\i}}k, Umut}},
  year         = {{2026}},
  howpublished = {{I\\&Others, GitHub and Hugging Face}},
  url          = {{https://github.com/I-and-Others/anj-1}}
}}
```

## License
Licensed under **MITNC-1.0** (`LicenseRef-MITNC-1.0`). Copyright (c) 2026 I&Others. See `LICENSE`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload ANJ-1 models to Hugging Face (i-and-others).")
    parser.add_argument("--dry-run", action="store_true", help="Generate cards and verify files without uploading.")
    parser.add_argument("--cards-only", action="store_true", help="Update only README.md model cards on Hugging Face.")
    args = parser.parse_args()

    tok_path = REPO_ROOT / "data" / "tokenizer" / "tokenizer.json"
    tok_meta = REPO_ROOT / "data" / "tokenizer" / "meta.json"
    lic_path = REPO_ROOT / "LICENSE"

    if args.dry_run:
        for m in MODELS:
            ckpt = REPO_ROOT / "checkpoints" / m["run_name"] / "best.pt"
            assert ckpt.exists(), f"Missing {ckpt}"
            card = render_model_card(m)
            print(f"[DRY-RUN OK] {m['repo_id']} | ckpt={ckpt.stat().st_size / 1e6:.1f}MB | card={len(card)} chars")
        return

    token = os.environ.get("HF_TOKEN")
    user_info = whoami(token=token)
    print(f"Authenticated as: {user_info.get('name')}", flush=True)

    api = HfApi(token=token)
    for m in MODELS:
        if args.cards_only:
            print(f"\n=== UPDATING MODEL CARD {m['repo_id']} ===", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                readme_path = Path(tmp) / "README.md"
                readme_path.write_text(render_model_card(m), encoding="utf-8")
                api.upload_file(
                    path_or_fileobj=str(readme_path),
                    path_in_repo="README.md",
                    repo_id=m["repo_id"],
                    commit_message="docs: add citation to model card",
                )
            print(f"[DONE] https://huggingface.co/{m['repo_id']}", flush=True)
            continue

        ckpt_path = REPO_ROOT / "checkpoints" / m["run_name"] / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        print(f"\n=== UPLOADING {m['repo_id']} ===", flush=True)
        api.create_repo(repo_id=m["repo_id"], repo_type="model", exist_ok=True, private=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Extract lightweight model_cfg JSON cleanly for inspection.
            import torch

            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            (tmp_dir / "config.json").write_text(
                json.dumps(payload["model_cfg"], indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (tmp_dir / "README.md").write_text(render_model_card(m), encoding="utf-8")

            api.upload_file(path_or_fileobj=str(tmp_dir / "README.md"), path_in_repo="README.md", repo_id=m["repo_id"])
            api.upload_file(path_or_fileobj=str(tmp_dir / "config.json"), path_in_repo="config.json", repo_id=m["repo_id"])
            api.upload_file(path_or_fileobj=str(lic_path), path_in_repo="LICENSE", repo_id=m["repo_id"])
            api.upload_file(path_or_fileobj=str(tok_path), path_in_repo="tokenizer.json", repo_id=m["repo_id"])
            if tok_meta.exists():
                api.upload_file(path_or_fileobj=str(tok_meta), path_in_repo="tokenizer_meta.json", repo_id=m["repo_id"])
            api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo="best.pt", repo_id=m["repo_id"])

            for chart in ("phase4_comparison.png", "vs_ufakzeka.png"):
                cpath = REPO_ROOT / "reports" / chart
                if cpath.exists():
                    api.upload_file(path_or_fileobj=str(cpath), path_in_repo=chart, repo_id=m["repo_id"])

        print(f"[DONE] https://huggingface.co/{m['repo_id']}", flush=True)


if __name__ == "__main__":
    main()
