"""Training-free Wave Function Collapse (WFC) + Backtracking solver for BlockMDLMModel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn.functional as F


from .verifier import WFCVerifierHead, extract_verifier_features


class BlockScoringModel(Protocol):
    """Minimal protocol implemented by BlockMDLMModel (and mock test doubles)."""

    cfg: object

    def forward_block(
        self,
        block_tokens: torch.Tensor,
        start_pos: int,
        kv_caches: list | None = None,
        update_cache: bool = False,
    ) -> tuple[torch.Tensor, list | None]: ...


@dataclass
class WFCConfig:
    strategy: str = "wfc_backtrack"  # "random" | "wfc_entropy" | "wfc_backtrack" | "wfc_verifier"
    tokens_per_step: int = 1
    temperature: float = 0.85
    top_k: int = 40
    repetition_penalty: float = 1.0
    backtrack_threshold: float = 0.08
    verifier_threshold: float = 0.5
    max_backtracks_per_block: int = 16
    max_steps_per_block: int = 128
    seed: int = 42


@dataclass
class SolveStep:
    block_idx: int
    step_idx: int
    tokens: list[int]
    masked_positions: list[int]
    collapsed_positions: list[int]
    backtracked_positions: list[int]
    mean_entropy: float


@dataclass
class SolveResult:
    prompt_tokens: list[int]
    generated_tokens: list[int]
    strategy: str
    total_steps: int
    total_backtracks: int
    blocks_generated: int
    steps: list[SolveStep] = field(default_factory=list)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    seen_tokens: list[int],
    penalty: float,
) -> torch.Tensor:
    if penalty == 1.0 or not seen_tokens:
        return logits
    out = logits.clone()
    unique_ids = torch.tensor(sorted(set(seen_tokens)), dtype=torch.long, device=logits.device)
    vals = out[unique_ids]
    out[unique_ids] = torch.where(vals < 0, vals * penalty, vals / penalty)
    return out


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    generator: torch.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        return int(logits.argmax().item())
    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.size(-1):
        vals, _ = torch.topk(scaled, top_k)
        scaled = scaled.masked_fill(scaled < vals[-1], float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


class WFCSolver:
    """Block-wise WFC decoder supporting random, entropy-ordered, and backtracking modes."""

    def __init__(self, model: BlockScoringModel, verifier: WFCVerifierHead | None = None) -> None:
        self.model = model
        self.verifier = verifier
        self.mask_token_id = int(getattr(model.cfg, "mask_token_id", 3))
        self.block_size = int(getattr(model.cfg, "block_size", 32))

    @torch.no_grad()
    def solve_block(
        self,
        start_pos: int,
        kv_caches: list | None,
        cfg: WFCConfig,
        block_idx: int = 0,
        context_tokens: list[int] | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | None = None,
    ) -> tuple[list[int], list | None, list[SolveStep], int]:
        """Iteratively unmask a single block of length ``block_size`` and commit it to KV cache."""
        if cfg.strategy not in ("random", "wfc_entropy", "wfc_backtrack", "wfc_verifier"):
            raise ValueError(f"Unknown strategy: {cfg.strategy}")
        if cfg.strategy == "wfc_verifier" and self.verifier is None:
            raise ValueError("strategy='wfc_verifier' requires passing a WFCVerifierHead to WFCSolver")

        dev = device
        if dev is None:
            try:
                dev = next(self.model.parameters()).device  # type: ignore[attr-defined]
            except Exception:
                dev = torch.device("cpu")

        blk = torch.full((1, self.block_size), self.mask_token_id, dtype=torch.long, device=dev)
        is_masked = torch.ones(self.block_size, dtype=torch.bool, device=dev)
        history_tokens = list(context_tokens or [])

        steps: list[SolveStep] = []
        backtracks_used = 0
        step_idx = 0
        max_steps = max(cfg.max_steps_per_block, self.block_size + cfg.max_backtracks_per_block + 4)

        while is_masked.any() and step_idx < max_steps:
            logits, _ = self.model.forward_block(
                blk, start_pos=start_pos, kv_caches=kv_caches, update_cache=False
            )
            logits_f = logits[0].float()
            probs = F.softmax(logits_f, dim=-1)
            entropies = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

            masked_idx = torch.nonzero(is_masked, as_tuple=False).squeeze(-1)
            mean_ent = float(entropies[masked_idx].mean().item()) if masked_idx.numel() > 0 else 0.0

            k = min(max(1, cfg.tokens_per_step), int(masked_idx.numel()))
            if cfg.strategy == "random":
                perm = torch.randperm(masked_idx.numel(), device=dev, generator=generator)[:k]
                chosen_positions = masked_idx[perm].tolist()
            else:
                masked_ent = entropies[masked_idx]
                _, top_local = torch.topk(-masked_ent, k)
                chosen_positions = masked_idx[top_local].tolist()

            previously_collapsed = torch.nonzero(~is_masked, as_tuple=False).squeeze(-1).tolist()
            collapsed_now: list[int] = []
            for pos in chosen_positions:
                tok_logits = _apply_repetition_penalty(
                    logits_f[pos], history_tokens + blk[0, ~is_masked].tolist(), cfg.repetition_penalty
                )
                # Never emit the mask token itself as a collapsed token.
                if 0 <= self.mask_token_id < tok_logits.numel():
                    tok_logits = tok_logits.clone()
                    tok_logits[self.mask_token_id] = float("-inf")
                nxt = _sample_token(tok_logits, cfg.temperature, cfg.top_k, generator=generator)
                blk[0, pos] = nxt
                is_masked[pos] = False
                collapsed_now.append(pos)

            backtracked_now: list[int] = []
            if (
                cfg.strategy in ("wfc_backtrack", "wfc_verifier")
                and backtracks_used < cfg.max_backtracks_per_block
                and previously_collapsed
            ):
                if cfg.strategy == "wfc_backtrack":
                    # Re-evaluate confidence of previously collapsed tokens under the updated block.
                    re_logits, _ = self.model.forward_block(
                        blk, start_pos=start_pos, kv_caches=kv_caches, update_cache=False
                    )
                    re_probs = F.softmax(re_logits[0].float(), dim=-1)
                    for pos in previously_collapsed:
                        if backtracks_used >= cfg.max_backtracks_per_block:
                            break
                        tok_id = int(blk[0, pos].item())
                        conf = float(re_probs[pos, tok_id].item())
                        if conf < cfg.backtrack_threshold:
                            blk[0, pos] = self.mask_token_id
                            is_masked[pos] = True
                            backtracked_now.append(pos)
                            backtracks_used += 1
                else:
                    assert self.verifier is not None
                    re_logits, re_hidden, _ = self.model.forward_block_with_hidden(  # type: ignore[attr-defined]
                        blk, start_pos=start_pos, kv_caches=kv_caches, update_cache=False
                    )
                    feats = extract_verifier_features(
                        re_hidden, re_logits, blk, is_masked=is_masked.unsqueeze(0), context_tokens=history_tokens
                    )
                    err_probs = torch.sigmoid(self.verifier(feats)[0]).tolist()
                    # Prioritize highest predicted error probabilities within backtrack budget.
                    candidates = [
                        (float(err_probs[pos]), pos)
                        for pos in previously_collapsed
                        if float(err_probs[pos]) >= cfg.verifier_threshold
                    ]
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    for _, pos in candidates:
                        if backtracks_used >= cfg.max_backtracks_per_block:
                            break
                        blk[0, pos] = self.mask_token_id
                        is_masked[pos] = True
                        backtracked_now.append(pos)
                        backtracks_used += 1

            steps.append(
                SolveStep(
                    block_idx=block_idx,
                    step_idx=step_idx,
                    tokens=blk[0].tolist(),
                    masked_positions=torch.nonzero(is_masked, as_tuple=False).squeeze(-1).tolist(),
                    collapsed_positions=collapsed_now,
                    backtracked_positions=backtracked_now,
                    mean_entropy=round(mean_ent, 4),
                )
            )
            step_idx += 1

        # Safety fallback: if max_steps was hit, force-fill remaining masks greedily.
        if is_masked.any():
            logits, _ = self.model.forward_block(
                blk, start_pos=start_pos, kv_caches=kv_caches, update_cache=False
            )
            logits_f = logits[0].float()
            for pos in torch.nonzero(is_masked, as_tuple=False).squeeze(-1).tolist():
                if 0 <= self.mask_token_id < logits_f.size(-1):
                    logits_f[pos, self.mask_token_id] = float("-inf")
                blk[0, pos] = int(logits_f[pos].argmax().item())
                is_masked[pos] = False

        # Commit the clean block into KV cache for subsequent blocks.
        _, new_caches = self.model.forward_block(
            blk, start_pos=start_pos, kv_caches=kv_caches, update_cache=True
        )
        return blk[0].tolist(), new_caches, steps, backtracks_used

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        num_blocks: int = 2,
        cfg: WFCConfig | None = None,
        bos_token_id: int | None = 1,
        device: torch.device | None = None,
    ) -> SolveResult:
        """Generate ``num_blocks`` blocks conditioned on ``prompt_ids``."""
        c = cfg or WFCConfig()
        dev = device
        if dev is None:
            try:
                dev = next(self.model.parameters()).device  # type: ignore[attr-defined]
            except Exception:
                dev = torch.device("cpu")

        gen = torch.Generator(device=dev)
        gen.manual_seed(c.seed)

        prefix = ([bos_token_id] if bos_token_id is not None else []) + list(prompt_ids)
        prefix_t = torch.tensor([prefix], dtype=torch.long, device=dev)
        _, kv_caches = self.model.forward_block(
            prefix_t, start_pos=0, kv_caches=None, update_cache=True
        )
        cur_pos = len(prefix)

        generated: list[int] = []
        all_steps: list[SolveStep] = []
        total_backtracks = 0

        for b_idx in range(num_blocks):
            blk_tokens, kv_caches, blk_steps, b_bt = self.solve_block(
                start_pos=cur_pos,
                kv_caches=kv_caches,
                cfg=c,
                block_idx=b_idx,
                context_tokens=list(prompt_ids) + generated,
                generator=gen,
                device=dev,
            )
            generated.extend(blk_tokens)
            all_steps.extend(blk_steps)
            total_backtracks += b_bt
            cur_pos += self.block_size

        return SolveResult(
            prompt_tokens=list(prompt_ids),
            generated_tokens=generated,
            strategy=c.strategy,
            total_steps=len(all_steps),
            total_backtracks=total_backtracks,
            blocks_generated=num_blocks,
            steps=all_steps,
        )
