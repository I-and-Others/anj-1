"""Ask all 4 ANJ-1 1B models (Base or Instruct v2) the exact same Turkish prompt."""

from __future__ import annotations

import sys

import torch
from tokenizers import Tokenizer

from anj.inference import WFCConfig, WFCSolver
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig

BASE_MODELS = [
    ("classic_ar_1b", "checkpoints/classic_ar_1b/best.pt"),
    ("block_mdlm_1b", "checkpoints/block_mdlm_1b/best.pt"),
    ("tucker_3d_1b", "checkpoints/tucker_3d_1b/best.pt"),
    ("quantum_phase_1b", "checkpoints/quantum_phase_1b/best.pt"),
]
INSTRUCT_MODELS = [
    ("instruct_classic_ar_1b", "checkpoints/anj-1-instruct-v2-classic_ar_1b/best.pt"),
    ("instruct_block_mdlm_1b", "checkpoints/anj-1-instruct-v2-block_mdlm_1b/best.pt"),
    ("instruct_tucker_3d_1b", "checkpoints/anj-1-instruct-v2-tucker_3d_1b/best.pt"),
    ("instruct_quantum_phase_1b", "checkpoints/anj-1-instruct-v2-quantum_phase_1b/best.pt"),
]


def _trim_at_stop(ids: list[int], stop_ids: set[int]) -> list[int]:
    out: list[int] = []
    for tid in ids:
        if tid in stop_ids:
            break
        out.append(tid)
    return out


def _generate_ar_with_eos(
    model: ClassicARModel,
    inp: torch.Tensor,
    stop_ids: set[int],
    max_new_tokens: int = 64,
    temperature: float = 0.6,
    top_k: int = 30,
) -> list[int]:
    idx = inp.clone()
    generated: list[int] = []
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.max_seq_len :]
        logits = model(idx_cond)["logits"][:, -1, :].float()
        if temperature <= 0:
            nxt = int(logits.argmax(dim=-1).item())
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        if nxt in stop_ids:
            break
        generated.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=idx.device)], dim=1)
    return generated


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")
    user_id = tok.token_to_id("<|user|>")
    asst_id = tok.token_to_id("<|assistant|>")
    stop_ids = {t for t in (eos_id, pad_id, user_id) if t is not None}

    args = sys.argv[1:]
    use_instruct = False
    if "--instruct" in args:
        use_instruct = True
        args.remove("--instruct")

    models = INSTRUCT_MODELS if use_instruct else BASE_MODELS
    if args:
        prompt = " ".join(args)
    else:
        label = "INSTRUCT (sohbet)" if use_instruct else "BASE (metin tamamlama)"
        print(f"Mod: {label} — Sorunu / metnini yaz (bitirmek için Enter'a bas):")
        prompt = input("> ").strip()

    if not prompt:
        print("Boş soru girildi, çıkılıyor.")
        return

    p_ids = ([user_id] + enc(prompt) + [asst_id]) if use_instruct else enc(prompt)
    print(f"\nCihaz: {device} | Prompt: {prompt}\n" + "=" * 70)

    for name, ckpt_path in models:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
        model = (ClassicARModel(mcfg) if mcfg.arch == "classic_ar" else BlockMDLMModel(mcfg)).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()

        if mcfg.arch == "classic_ar":
            torch.manual_seed(42)
            inp = torch.tensor([[bos_id] + p_ids], dtype=torch.long, device=device)
            gen_ids = _generate_ar_with_eos(
                model,
                inp,
                stop_ids=stop_ids if use_instruct else {eos_id},
                max_new_tokens=64,
                temperature=0.6 if use_instruct else 0.7,
                top_k=30 if use_instruct else 40,
            )
            ans = dec(gen_ids).strip()
        else:
            solver = WFCSolver(model)
            wcfg = WFCConfig(
                strategy="wfc_backtrack",
                temperature=0.6 if use_instruct else 0.7,
                top_k=30 if use_instruct else 40,
                repetition_penalty=1.15,
                backtrack_threshold=0.08,
                seed=42,
            )
            res = solver.generate(p_ids, num_blocks=2, cfg=wcfg, bos_token_id=bos_id, device=device)
            gen_ids = _trim_at_stop(res.generated_tokens, stop_ids) if use_instruct else _trim_at_stop(res.generated_tokens, {eos_id})
            ans = dec(gen_ids).strip()

        print(f"\n[{name}]\n{ans}\n" + "-" * 70)
        del model, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
