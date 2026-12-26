"""Train & evaluate a lightweight learned WFC backtrack verifier head.

Trains strictly on masked-block self-consistency errors generated from
data/shards/train_*.bin and calibrates/evaluates strictly on data/shards/val.bin
(0% HakemBench / 0% TR-Eval training). Compares the learned verifier head
against fixed-threshold wfc_backtrack (threshold=0.08) on:
1. Held-out val.bin backtrack precision, recall, F1, AUROC, and AP.
2. WFC decoding steps, backtracks, unique ratio, and bigram repetition.
3. Optional Belebele-TR and ARC-TR accuracy (single-pass baseline vs.
   heuristic re-mask refinement vs. learned verifier re-mask refinement).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from anj.inference import (
    WFCConfig,
    WFCSolver,
    WFCVerifierHead,
    binary_classification_metrics,
    calibrate_verifier_threshold,
    extract_verifier_features,
)
from anj.models import BlockMDLMModel, ModelConfig

DEFAULT_PROMPTS = [
    "Ankara'da bugün hava",
    "Osmanlı Devleti tarihinde önemli bir",
    "Yapay zeka ve bilgisayar bilimleri alanında",
]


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


def _sample_chunk_batch(
    arrays: list[np.ndarray],
    batch_size: int,
    total_len: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    rows = []
    for _ in range(batch_size):
        arr = arrays[int(rng.integers(0, len(arrays)))]
        max_start = max(1, len(arr) - total_len)
        start = int(rng.integers(0, max_start))
        rows.append(np.asarray(arr[start : start + total_len], dtype=np.int64))
    return torch.from_numpy(np.stack(rows, axis=0))


@torch.no_grad()
def collect_self_consistency_features(
    model: BlockMDLMModel,
    shard_paths: list[Path],
    n_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Generate realistic mid-block WFC self-collapse errors using a frozen model."""
    arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
    blk_size = int(model.cfg.block_size)
    mask_id = int(model.cfg.mask_token_id)
    max_seq = int(model.cfg.max_seq_len)
    ctx_choices = [c for c in (blk_size, 2 * blk_size, 4 * blk_size, 6 * blk_size, 8 * blk_size) if c + blk_size <= max_seq]
    if not ctx_choices:
        ctx_choices = [max(blk_size, max_seq - blk_size)]

    rng = np.random.default_rng(seed)
    tgen = torch.Generator(device=device)
    tgen.manual_seed(seed)

    feat_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    prob_chunks: list[np.ndarray] = []

    collected = 0
    while collected < n_samples:
        cur_bs = min(batch_size, n_samples - collected)
        ctx_len = int(ctx_choices[int(rng.integers(0, len(ctx_choices)))])
        seq = _sample_chunk_batch(arrays, cur_bs, ctx_len + blk_size, rng).to(device)
        ctx = seq[:, :ctx_len]
        x_true = seq[:, ctx_len:]

        # Commit clean prefix KV cache.
        _, kv = model.forward_block(ctx, start_pos=0, kv_caches=None, update_cache=True)

        # Mask a realistic portion of the active block (mid-block WFC state).
        mask_ratio = float(rng.uniform(0.25, 0.95))
        init_mask = torch.rand((cur_bs, blk_size), device=device, generator=tgen) < mask_ratio
        # Ensure at least 2 masked positions per row so collapse leaves context realistic.
        for b in range(cur_bs):
            if int(init_mask[b].sum().item()) < 2:
                init_mask[b, : min(2, blk_size)] = True

        blk_in = x_true.clone()
        blk_in[init_mask] = mask_id

        # Step 1: predict tokens for masked positions (mix greedy + T=0.85 sampling).
        logits_1, _ = model.forward_block(blk_in, start_pos=ctx_len, kv_caches=kv, update_cache=False)
        logits_f = logits_1.float()
        if 0 <= mask_id < logits_f.size(-1):
            logits_f[:, :, mask_id] = float("-inf")

        greedy_ids = logits_f.argmax(dim=-1)
        probs_s = F.softmax(logits_f / 0.85, dim=-1)
        top_vals, top_idx = torch.topk(probs_s, k=min(40, probs_s.size(-1)), dim=-1)
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_local = torch.multinomial(top_vals.view(-1, top_vals.size(-1)), num_samples=1, generator=tgen)
        sampled_ids = top_idx.view(-1, top_idx.size(-1)).gather(-1, sampled_local).view(cur_bs, blk_size)

        use_sample = (torch.rand((cur_bs, 1), device=device, generator=tgen) < 0.6).expand(cur_bs, blk_size)
        pred_ids = torch.where(use_sample, sampled_ids, greedy_ids)

        # Collapse a subset of masked positions with model predictions; leave others masked.
        fill_frac = float(rng.uniform(0.30, 0.90))
        fill_rand = torch.rand((cur_bs, blk_size), device=device, generator=tgen)
        filled_mask = init_mask & (fill_rand < fill_frac)
        for b in range(cur_bs):
            if not filled_mask[b].any():
                first_m = int(torch.nonzero(init_mask[b], as_tuple=False)[0].item())
                filled_mask[b, first_m] = True

        blk_mid = blk_in.clone()
        blk_mid[filled_mask] = pred_ids[filled_mask]
        is_masked_mid = init_mask & (~filled_mask)

        # Step 2: run verifier backbone forward on self-collapsed block.
        logits_2, hidden_2, _ = model.forward_block_with_hidden(
            blk_mid, start_pos=ctx_len, kv_caches=kv, update_cache=False
        )
        feats = extract_verifier_features(hidden_2, logits_2, blk_mid, is_masked=is_masked_mid)
        probs_2 = F.softmax(logits_2.float(), dim=-1)
        self_prob = probs_2.gather(-1, blk_mid.unsqueeze(-1)).squeeze(-1)

        y_err = (blk_mid != x_true).long()
        sel = filled_mask
        if sel.any():
            feat_chunks.append(feats[sel].cpu().numpy().astype(np.float32))
            label_chunks.append(y_err[sel].cpu().numpy().astype(np.int64))
            prob_chunks.append(self_prob[sel].cpu().numpy().astype(np.float32))

        collected += cur_bs

    return {
        "features": np.concatenate(feat_chunks, axis=0),
        "labels": np.concatenate(label_chunks, axis=0),
        "self_probs": np.concatenate(prob_chunks, axis=0),
    }


def train_verifier_head(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    d_model: int,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    backtrack_threshold: float,
    seed: int,
    device: torch.device,
) -> tuple[WFCVerifierHead, dict[str, Any]]:
    torch.manual_seed(seed)
    head = WFCVerifierHead(d_model=d_model, hidden_dim=hidden_dim, dropout=0.1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)

    x_tr = torch.from_numpy(train_data["features"])
    y_tr = torch.from_numpy(train_data["labels"]).float()
    x_va = torch.from_numpy(val_data["features"]).to(device)
    y_va_np = val_data["labels"]

    pos_rate = float(y_tr.mean().item())
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], device=device, dtype=torch.float32)
    # Mild dampening keeps predicted probabilities reasonably calibrated.
    pos_weight = pos_weight.clamp(min=0.5, max=4.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n_tr = x_tr.size(0)
    best_auroc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_tr)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        head.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(head(x_va)).cpu().numpy()
        val_m = binary_classification_metrics(val_probs, y_va_np, threshold=0.5)
        if val_m["auroc"] > best_auroc:
            best_auroc = val_m["auroc"]
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(
                f"[VERIFIER EPOCH {epoch:2d}/{epochs}] loss={epoch_loss / max(n_batches, 1):.4f} "
                f"val_auroc={val_m['auroc']:.4f} val_ap={val_m['ap']:.4f} val_f1@0.5={val_m['f1']:.4f}",
                flush=True,
            )

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(head(x_va)).cpu().numpy()

    # Exact apples-to-apples baseline: heuristic confidence score (1 - self_prob >= 1 - threshold).
    heur_err_score = 1.0 - val_data["self_probs"]
    heur_thr = 1.0 - backtrack_threshold
    heur_metrics = binary_classification_metrics(heur_err_score, y_va_np, threshold=heur_thr)
    heur_metrics["confidence_threshold"] = backtrack_threshold

    tau_f1 = calibrate_verifier_threshold(val_probs, y_va_np)
    ver_f1_metrics = binary_classification_metrics(val_probs, y_va_np, threshold=tau_f1)

    tau_matched = calibrate_verifier_threshold(
        val_probs, y_va_np, target_flagged_rate=heur_metrics["flagged_rate"]
    )
    ver_matched_metrics = binary_classification_metrics(val_probs, y_va_np, threshold=tau_matched)

    return head, {
        "train_tokens": int(n_tr),
        "val_tokens": int(len(y_va_np)),
        "train_error_rate": round(pos_rate, 4),
        "val_error_rate": round(float(y_va_np.mean()), 4),
        "calibrated_threshold": tau_f1,
        "budget_matched_threshold": tau_matched,
        "heuristic_wfc_backtrack": heur_metrics,
        "verifier_best_f1": ver_f1_metrics,
        "verifier_budget_matched": ver_matched_metrics,
    }


def eval_wfc_decoding(
    model: BlockMDLMModel,
    verifier: WFCVerifierHead,
    tok: Tokenizer,
    verifier_threshold: float,
    backtrack_threshold: float,
    num_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    solver_plain = WFCSolver(model)
    solver_ver = WFCSolver(model, verifier=verifier)
    bos_id = tok.token_to_id("<|bos|>")
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)

    configs = [
        ("wfc_entropy", solver_plain, WFCConfig(strategy="wfc_entropy", temperature=0.85, top_k=40, repetition_penalty=1.0, seed=42)),
        ("wfc_backtrack", solver_plain, WFCConfig(strategy="wfc_backtrack", temperature=0.85, top_k=40, repetition_penalty=1.0, backtrack_threshold=backtrack_threshold, seed=42)),
        ("wfc_backtrack_rp", solver_plain, WFCConfig(strategy="wfc_backtrack", temperature=0.85, top_k=40, repetition_penalty=1.15, backtrack_threshold=backtrack_threshold, seed=42)),
        ("wfc_verifier", solver_ver, WFCConfig(strategy="wfc_verifier", temperature=0.85, top_k=40, repetition_penalty=1.0, verifier_threshold=verifier_threshold, seed=42)),
        ("wfc_verifier_rp", solver_ver, WFCConfig(strategy="wfc_verifier", temperature=0.85, top_k=40, repetition_penalty=1.15, verifier_threshold=verifier_threshold, seed=42)),
    ]

    per_prompt: dict[str, dict[str, Any]] = {}
    agg: dict[str, dict[str, list[float]]] = {label: {"steps": [], "bt": [], "uniq": [], "birep": [], "s": []} for label, _, _ in configs}

    for prompt in DEFAULT_PROMPTS:
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        print(f"\n=== WFC COMPARE: {prompt} ===", flush=True)
        entry_map: dict[str, Any] = {}
        for label, solver, cfg in configs:
            t0 = time.perf_counter()
            res = solver.generate(p_ids, num_blocks=num_blocks, cfg=cfg, bos_token_id=bos_id, device=device)
            dt = time.perf_counter() - t0
            rep = _repetition_metrics(res.generated_tokens)
            text = dec(res.prompt_tokens + res.generated_tokens)
            entry_map[label] = {
                "steps": res.total_steps,
                "backtracks": res.total_backtracks,
                "elapsed_s": round(dt, 3),
                **rep,
                "output": text,
            }
            agg[label]["steps"].append(res.total_steps)
            agg[label]["bt"].append(res.total_backtracks)
            agg[label]["uniq"].append(rep["unique_ratio"])
            agg[label]["birep"].append(rep["bigram_rep_ratio"])
            agg[label]["s"].append(dt)
            print(
                f"  [{label:16s}] steps={res.total_steps:2d} bt={res.total_backtracks:2d} "
                f"uniq={rep['unique_ratio']:.2f} birep={rep['bigram_rep_ratio']:.2f} ({dt:.2f}s)",
                flush=True,
            )
        per_prompt[prompt] = entry_map

    means = {
        label: {
            "mean_steps": round(float(np.mean(v["steps"])), 2),
            "mean_backtracks": round(float(np.mean(v["bt"])), 2),
            "mean_unique_ratio": round(float(np.mean(v["uniq"])), 3),
            "mean_bigram_rep": round(float(np.mean(v["birep"])), 3),
            "mean_elapsed_s": round(float(np.mean(v["s"])), 3),
        }
        for label, v in agg.items()
    }
    return {"means": means, "prompts": per_prompt}


@torch.no_grad()
def _score_option_with_refinement(
    model: BlockMDLMModel,
    verifier: WFCVerifierHead | None,
    kv_caches: list,
    ctx_len: int,
    opt_ids: list[int],
    mode: str,
    backtrack_threshold: float,
    verifier_threshold: float,
    device: torch.device,
) -> tuple[float, float]:
    """Score option continuation tokens with optional re-mask & re-score refinement.

    Returns ``(sum_logprob, remasked_fraction)``.
    """
    m = len(opt_ids)
    if m == 0:
        return 0.0, 0.0
    mask_id = int(model.cfg.mask_token_id)
    opt_t = torch.tensor([opt_ids], dtype=torch.long, device=device)

    # Single-pass masked conditional log-prob (exact TREvalAdapter baseline).
    noisy = torch.full((1, m), mask_id, dtype=torch.long, device=device)
    logits_base, _ = model.forward_block(noisy, start_pos=ctx_len, kv_caches=kv_caches, update_cache=False)
    lp_base = F.log_softmax(logits_base[0].float(), dim=-1).gather(-1, opt_t[0].unsqueeze(-1)).squeeze(-1)
    if mode == "single_pass" or m == 1:
        return float(lp_base.sum().item()), 0.0

    # Check which option tokens are flagged by the backtrack policy under full bidirectional option context.
    logits_ctx, hidden_ctx, _ = model.forward_block_with_hidden(
        opt_t, start_pos=ctx_len, kv_caches=kv_caches, update_cache=False
    )
    if mode == "wfc_backtrack":
        probs_ctx = F.softmax(logits_ctx[0].float(), dim=-1)
        tok_conf = probs_ctx.gather(-1, opt_t[0].unsqueeze(-1)).squeeze(-1)
        remask = tok_conf < backtrack_threshold
    elif mode == "wfc_verifier":
        assert verifier is not None
        feats = extract_verifier_features(hidden_ctx, logits_ctx, opt_t, is_masked=torch.zeros((1, m), dtype=torch.bool, device=device))
        err_p = torch.sigmoid(verifier(feats)[0])
        remask = err_p >= verifier_threshold
    else:
        raise ValueError(f"Unknown refinement mode: {mode}")

    frac = float(remask.float().mean().item())
    if not remask.any():
        return float(lp_base.sum().item()), 0.0

    # Re-mask flagged tokens and re-score them from the surviving unflagged option context.
    opt_ref = opt_t.clone()
    opt_ref[0, remask] = mask_id
    logits_ref, _ = model.forward_block(opt_ref, start_pos=ctx_len, kv_caches=kv_caches, update_cache=False)
    lp_ref = F.log_softmax(logits_ref[0].float(), dim=-1).gather(-1, opt_t[0].unsqueeze(-1)).squeeze(-1)
    combined = torch.where(remask, lp_ref, lp_base)
    return float(combined.sum().item()), frac


@torch.no_grad()
def eval_mc_refinement(
    model: BlockMDLMModel,
    verifier: WFCVerifierHead,
    tok: Tokenizer,
    backtrack_threshold: float,
    verifier_threshold: float,
    max_items: int,
    device: torch.device,
) -> dict[str, Any]:
    from datasets import load_dataset

    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    bos_id = int(tok.token_to_id("<|bos|>"))
    max_len = int(model.cfg.max_seq_len)

    suites: dict[str, list[tuple[str, list[str], int]]] = {}
    ds_b = load_dataset("facebook/belebele", "tur_Latn", split="test")
    items_b = []
    for row in ds_b:
        ctx = f"{row['flores_passage']}\nSoru: {row['question']}\nCevap:"
        opts = [f" {row['mc_answer1']}", f" {row['mc_answer2']}", f" {row['mc_answer3']}", f" {row['mc_answer4']}"]
        items_b.append((ctx, opts, int(row["correct_answer_num"]) - 1))
    suites["belebele_tr"] = items_b[:max_items] if max_items > 0 else items_b

    ds_a = load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")
    items_a = []
    for row in ds_a:
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            continue
        ctx = f"Soru: {row['question']}\nCevap:"
        opts = [f" {t}" for t in row["choices"]["text"]]
        items_a.append((ctx, opts, labels.index(row["answerKey"])))
    suites["arc_tr"] = items_a[:max_items] if max_items > 0 else items_a

    modes = ["single_pass", "wfc_backtrack", "wfc_verifier"]
    out: dict[str, Any] = {}
    for sname, items in suites.items():
        print(f"\n=== MC REFINEMENT: {sname} (n={len(items)}) ===", flush=True)
        out[sname] = {}
        for mode in modes:
            t0 = time.perf_counter()
            raw_hit = 0
            norm_hit = 0
            remask_fracs: list[float] = []
            for ctx, opts, gold in items:
                raw_scores = []
                norm_scores = []
                ctx_base = [bos_id] + enc(ctx)
                for opt in opts:
                    opt_ids = enc(opt)
                    full = (ctx_base + opt_ids)[-max_len:]
                    m = min(len(opt_ids), max(0, len(full) - 1))
                    if m <= 0:
                        raw_scores.append(0.0)
                        norm_scores.append(0.0)
                        continue
                    ctx_len = len(full) - m
                    inp_ctx = torch.tensor([full[:ctx_len]], dtype=torch.long, device=device)
                    _, kv = model.forward_block(inp_ctx, start_pos=0, kv_caches=None, update_cache=True)
                    lp, frac = _score_option_with_refinement(
                        model,
                        verifier,
                        kv,
                        ctx_len,
                        full[ctx_len:],
                        mode=mode,
                        backtrack_threshold=backtrack_threshold,
                        verifier_threshold=verifier_threshold,
                        device=device,
                    )
                    remask_fracs.append(frac)
                    raw_scores.append(lp)
                    norm_scores.append(lp / max(1, m))
                if int(np.argmax(raw_scores)) == gold:
                    raw_hit += 1
                if int(np.argmax(norm_scores)) == gold:
                    norm_hit += 1
            dt = time.perf_counter() - t0
            metrics = {
                "n": len(items),
                "acc_raw": round(100.0 * raw_hit / max(len(items), 1), 2),
                "acc_norm": round(100.0 * norm_hit / max(len(items), 1), 2),
                "mean_remasked_frac": round(float(np.mean(remask_fracs)) if remask_fracs else 0.0, 4),
                "elapsed_s": round(dt, 1),
            }
            out[sname][mode] = metrics
            print(
                f"  [{mode:14s}] acc_raw={metrics['acc_raw']:5.2f}% acc_norm={metrics['acc_norm']:5.2f}% "
                f"remasked={metrics['mean_remasked_frac']:.3f} ({dt:.1f}s)",
                flush=True,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark learned WFC backtrack verifier head.")
    parser.add_argument("--checkpoint", default="checkpoints/block_mdlm_1b/best.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--val-path", default="data/shards/val.bin")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--save-json", default="")
    parser.add_argument("--train-samples", type=int, default=2048, help="Number of train blocks simulated.")
    parser.add_argument("--val-samples", type=int, default=512, help="Number of val blocks simulated.")
    parser.add_argument("--sim-batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backtrack-threshold", type=float, default=0.08)
    parser.add_argument(
        "--threshold-mode",
        choices=["budget_matched", "max_f1"],
        default="budget_matched",
        help="Auto-calibration mode when --verifier-threshold is 0 (default matches heuristic backtrack budget).",
    )
    parser.add_argument("--verifier-threshold", type=float, default=0.0, help="0 = use val-calibrated threshold.")
    parser.add_argument("--decode-blocks", type=int, default=2)
    parser.add_argument("--eval-mc", action="store_true", help="Also run Belebele-TR & ARC-TR refinement comparison.")
    parser.add_argument("--max-mc-items", type=int, default=0, help="0 = full official test splits when --eval-mc is set.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    run_tag = ckpt_path.parent.name if ckpt_path.name in ("best.pt", "last.pt") else ckpt_path.stem
    out_dir = Path(args.output_dir) if args.output_dir else Path("checkpoints") / f"wfc_verifier_{run_tag}"
    out_json = Path(args.save_json) if args.save_json else Path("logs") / f"wfc_verifier_{run_tag}.json"

    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt["model_cfg"])
    if mcfg.arch != "block_mdlm":
        raise ValueError(f"WFC verifier requires a block_mdlm checkpoint, got arch={mcfg.arch}")
    model = BlockMDLMModel(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_shards = sorted(Path(args.shards_dir).glob("train_*.bin"))
    val_path = Path(args.val_path)
    if not train_shards:
        raise FileNotFoundError(f"No train_*.bin shards in {args.shards_dir}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation shard not found: {val_path}")

    print(f"[COLLECT] Simulating train={args.train_samples} val={args.val_samples} blocks for {run_tag}...", flush=True)
    t0 = time.perf_counter()
    tr_data = collect_self_consistency_features(
        model, train_shards, args.train_samples, args.sim_batch_size, seed=args.seed, device=device
    )
    va_data = collect_self_consistency_features(
        model, [val_path], args.val_samples, args.sim_batch_size, seed=args.seed + 10_000, device=device
    )
    print(
        f"[COLLECT DONE] train_toks={len(tr_data['labels']):,} (err={tr_data['labels'].mean():.3f}) "
        f"val_toks={len(va_data['labels']):,} (err={va_data['labels'].mean():.3f}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    head, val_report = train_verifier_head(
        tr_data,
        va_data,
        d_model=mcfg.d_model,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        backtrack_threshold=args.backtrack_threshold,
        seed=args.seed,
        device=device,
    )
    if args.verifier_threshold > 0:
        eff_tau = float(args.verifier_threshold)
    elif args.threshold_mode == "budget_matched":
        eff_tau = float(val_report["budget_matched_threshold"])
    else:
        eff_tau = float(val_report["calibrated_threshold"])
    verifier_path = head.save(
        out_dir / "verifier.pt",
        metadata={
            "base_checkpoint": str(ckpt_path),
            "run_tag": run_tag,
            "threshold_mode": args.threshold_mode,
            "effective_threshold": eff_tau,
            "calibrated_threshold": val_report["calibrated_threshold"],
            "budget_matched_threshold": val_report["budget_matched_threshold"],
            "val_report": val_report,
        },
    )
    hm = val_report["heuristic_wfc_backtrack"]
    vm = val_report["verifier_budget_matched"]
    vf = val_report["verifier_best_f1"]
    print(
        f"[SAVED] {verifier_path} | mode={args.threshold_mode} tau={eff_tau:.4f}\n"
        f"  heuristic(conf<{args.backtrack_threshold}): prec={hm['precision']:.4f} rec={hm['recall']:.4f} f1={hm['f1']:.4f} flagged={hm['flagged_rate']:.4f} auroc={hm['auroc']:.4f}\n"
        f"  verifier(matched): prec={vm['precision']:.4f} rec={vm['recall']:.4f} f1={vm['f1']:.4f} flagged={vm['flagged_rate']:.4f} auroc={vm['auroc']:.4f}\n"
        f"  verifier(max_f1):  prec={vf['precision']:.4f} rec={vf['recall']:.4f} f1={vf['f1']:.4f} flagged={vf['flagged_rate']:.4f}",
        flush=True,
    )

    decoding_report = eval_wfc_decoding(
        model,
        head,
        tok,
        verifier_threshold=eff_tau,
        backtrack_threshold=args.backtrack_threshold,
        num_blocks=args.decode_blocks,
        device=device,
    )

    mc_report: dict[str, Any] | None = None
    if args.eval_mc:
        mc_report = eval_mc_refinement(
            model,
            head,
            tok,
            backtrack_threshold=args.backtrack_threshold,
            verifier_threshold=eff_tau,
            max_items=args.max_mc_items,
            device=device,
        )

    result = {
        "checkpoint": str(ckpt_path),
        "run_tag": run_tag,
        "verifier_path": str(verifier_path),
        "threshold_mode": args.threshold_mode,
        "effective_verifier_threshold": eff_tau,
        "verifier_params": sum(p.numel() for p in head.parameters()),
        "val_classification": val_report,
        "wfc_decoding": decoding_report,
        "mc_refinement": mc_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
