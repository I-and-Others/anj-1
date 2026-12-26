"""Ask all 4 ANJ-1 1B models the exact same Turkish prompt interactively."""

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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    bos_id = tok.token_to_id("<|bos|>")
    user_id = tok.token_to_id("<|user|>")
    asst_id = tok.token_to_id("<|assistant|>")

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
            gen = model.generate(inp, max_new_tokens=64, temperature=0.7, top_k=40)
            ans = dec(gen[0, inp.size(1) :].tolist()).strip()
        else:
            solver = WFCSolver(model)
            wcfg = WFCConfig(
                strategy="wfc_backtrack",
                temperature=0.7,
                top_k=40,
                repetition_penalty=1.15,
                backtrack_threshold=0.08,
                seed=42,
            )
            res = solver.generate(p_ids, num_blocks=2, cfg=wcfg, bos_token_id=bos_id, device=device)
            ans = dec(res.generated_tokens).strip()

        print(f"\n[{name}]\n{ans}\n" + "-" * 70)
        del model, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
