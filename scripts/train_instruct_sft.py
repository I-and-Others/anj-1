"""Fine-tune ANJ-1-Instruct (Chat SFT) on short Turkish dialogues.

- For BlockMDLMModel: keeps <|user|> ... clean and applies diffusion masking strictly to <|assistant|> ...
- For ClassicARModel: computes causal CE loss strictly on <|assistant|> ... tokens.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, TensorDataset

from anj.inference import WFCConfig, WFCSolver
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig
from anj.training.sft import ChatExample, compute_sft_loss, iter_chat_batches


def load_turkish_chat_examples(max_examples: int = 8000) -> list[ChatExample]:
    """Load short, clean Turkish instruction/chat pairs (zero benchmark overlap)."""
    examples: list[ChatExample] = []

    # 1. CohereForAI/aya_dataset (Turkish subset, human-curated)
    try:
        ds = load_dataset("CohereForAI/aya_dataset", split="train")
        for row in ds:
            lang = str(row.get("language_code", "")).lower()
            if lang not in ("tur", "tr"):
                continue
            u = (row.get("inputs") or "").strip()
            a = (row.get("targets") or "").strip()
            if 10 <= len(u) <= 500 and 10 <= len(a) <= 700:
                examples.append(ChatExample(user_text=u, assistant_text=a))
            if len(examples) >= max_examples:
                break
        print(f"Loaded {len(examples)} examples from CohereForAI/aya_dataset (tur).", flush=True)
    except Exception as exc:
        print(f"[WARN] aya_dataset unavailable: {exc}", flush=True)

    # 2. Top up with TFLai/Turkish-Alpaca (short clean pairs only, strictly SFT stage — never pre-training!)
    if len(examples) < max_examples:
        try:
            ds2 = load_dataset("TFLai/Turkish-Alpaca", split="train")
            added = 0
            for row in ds2:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                u = f"{inst}\n{inp}".strip() if inp else inst
                if 10 <= len(u) <= 450 and 15 <= len(out) <= 600:
                    examples.append(ChatExample(user_text=u, assistant_text=out))
                    added += 1
                if len(examples) >= max_examples:
                    break
            print(f"Added {added} short examples from TFLai/Turkish-Alpaca (total={len(examples)}).", flush=True)
        except Exception as exc:
            print(f"[WARN] Turkish-Alpaca unavailable: {exc}", flush=True)

    return examples


def train_sft_for_model(
    base_run: str,
    examples: list[ChatExample],
    tok: Tokenizer,
    device: torch.device,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 5e-5,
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

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=(device.type == "cuda"))
    t0 = time.perf_counter()
    losses = []

    print(f"\n=== SFT: {base_run} ({len(examples)} dialogs, {epochs} epochs) ===", flush=True)
    for ep in range(epochs):
        ep_loss = 0.0
        steps = 0
        for x, m in loader:
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = compute_sft_loss(model, x, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        avg_loss = ep_loss / max(steps, 1)
        losses.append(round(avg_loss, 4))
        print(f"  epoch {ep+1}/{epochs} | avg_sft_loss={avg_loss:.4f} ({steps} steps)", flush=True)

    out_dir = Path("checkpoints") / f"anj-1-instruct-{base_run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "model_cfg": mcfg.to_dict(), "sft_losses": losses, "base_run": base_run},
        out_dir / "best.pt",
    )

    # Run interactive Turkish chat sanity checks.
    model.eval()
    test_prompts = [
        "Merhaba, kendini kısaca tanıtır mısın?",
        "Türkiye'nin başkenti neresidir?",
        "Yapay zeka nedir, bir cümleyle açıkla.",
    ]
    user_id = tok.token_to_id("<|user|>")
    asst_id = tok.token_to_id("<|assistant|>")
    bos_id = tok.token_to_id("<|bos|>")

    samples = []
    for q in test_prompts:
        prompt_ids = [user_id] + enc(q) + [asst_id]
        if isinstance(model, ClassicARModel):
            inp = torch.tensor([[bos_id] + prompt_ids], dtype=torch.long, device=device)
            out = model.generate(inp, max_new_tokens=64, temperature=0.7, top_k=30)
            ans = dec(out[0, inp.size(1):].tolist()).split("<|eos|>")[0].strip()
        else:
            solver = WFCSolver(model)
            res = solver.generate(
                prompt_ids,
                num_blocks=2,
                cfg=WFCConfig(strategy="wfc_backtrack", temperature=0.7, top_k=30, repetition_penalty=1.15, backtrack_threshold=0.08, seed=42),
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
    examples = load_turkish_chat_examples(max_examples=8000)
    assert len(examples) >= 500, f"Too few chat examples loaded: {len(examples)}"

    results = {}
    for base_run in ["classic_ar_1b", "block_mdlm_1b"]:
        results[base_run] = train_sft_for_model(base_run, examples, tok, device=device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("logs/sft_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
