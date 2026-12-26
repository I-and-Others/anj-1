"""Train stronger ANJ-1-Instruct v2 (Chat SFT) across all 4 ANJ-1 1B base models.

Uses 30,000 short, clean Turkish instruction/chat pairs (CohereForAI/aya_dataset tur
+ TFLai/Turkish-Alpaca, strictly post-training only, zero benchmark overlap).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import math
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_instruct_sft import load_turkish_chat_examples

from anj.inference import WFCConfig, WFCSolver
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig
from anj.training.sft import compute_sft_loss, iter_chat_batches


def train_one(
    base_run: str,
    examples,
    tok: Tokenizer,
    device: torch.device,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 4e-5,
) -> dict[str, object]:
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)

    pairs = iter_chat_batches(examples, enc, max_len=256, pad_id=tok.token_to_id("<|pad|>"))
    x_all = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    m_all = torch.tensor([p[1] for p in pairs], dtype=torch.bool)
    loader = DataLoader(TensorDataset(x_all, m_all), batch_size=batch_size, shuffle=True, drop_last=True)

    ckpt_path = Path("checkpoints") / base_run / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
    model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.train()

    total_steps = epochs * len(loader)
    warmup = max(1, int(total_steps * 0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=(device.type == "cuda"))

    t0 = time.perf_counter()
    step = 0
    losses = []
    print(f"\n=== SFT v2: {base_run} ({len(examples)} dialogs, {epochs} ep, {total_steps} steps) ===", flush=True)

    for ep in range(epochs):
        ep_loss = 0.0
        n_batches = 0
        for x, m in loader:
            if step < warmup:
                cur_lr = lr * float(step + 1) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(total_steps - warmup, 1))
                cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = compute_sft_loss(model, x, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
            step += 1

        avg = ep_loss / max(n_batches, 1)
        losses.append(round(avg, 4))
        print(f"  epoch {ep + 1}/{epochs} | avg_sft_loss={avg:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_dir = Path("checkpoints") / f"anj-1-instruct-v2-{base_run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "model_cfg": mcfg.to_dict(), "sft_losses": losses, "base_run": base_run},
        out_dir / "best.pt",
    )

    model.eval()
    user_id = tok.token_to_id("<|user|>")
    asst_id = tok.token_to_id("<|assistant|>")
    bos_id = tok.token_to_id("<|bos|>")
    prompts = [
        "Merhaba, kendini kısaca tanıtır mısın?",
        "Türkiye'nin başkenti neresidir?",
        "Yapay zeka nedir, bir cümleyle açıkla.",
    ]
    samples = []
    for q in prompts:
        p_ids = [user_id] + enc(q) + [asst_id]
        if isinstance(model, ClassicARModel):
            inp = torch.tensor([[bos_id] + p_ids], dtype=torch.long, device=device)
            out = model.generate(inp, max_new_tokens=64, temperature=0.6, top_k=30)
            ans = dec(out[0, inp.size(1) :].tolist()).split("<|eos|>")[0].strip()
        else:
            solver = WFCSolver(model)
            res = solver.generate(
                p_ids,
                num_blocks=2,
                cfg=WFCConfig(strategy="wfc_backtrack", temperature=0.6, top_k=30, repetition_penalty=1.15, backtrack_threshold=0.08, seed=42),
                bos_token_id=bos_id,
                device=device,
            )
            ans = dec(res.generated_tokens).strip()
        samples.append({"user": q, "assistant": ans})
        print(f"  Q: {q}\n  A: {ans}", flush=True)

    return {
        "base_run": base_run,
        "arch": mcfg.arch,
        "examples": len(examples),
        "epochs": epochs,
        "epoch_losses": losses,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "checkpoint": str(out_dir / "best.pt"),
        "samples": samples,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    examples = load_turkish_chat_examples(max_examples=30000)
    print(f"Total clean Turkish SFT dialogs: {len(examples)}", flush=True)

    runs = ["classic_ar_1b", "block_mdlm_1b", "tucker_3d_1b", "quantum_phase_1b"]
    results = {}
    for base_run in runs:
        bs = 8 if base_run == "quantum_phase_1b" else 16
        results[base_run] = train_one(base_run, examples, tok, device=device, epochs=2, batch_size=bs, lr=4e-5)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("logs/sft_v2_results.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
