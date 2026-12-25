"""Lightweight adapter for tr-eval/tr-eval-harness (lm-evaluation-harness interface).

Supports exact next-token loglikelihood for ClassicARModel and masked conditional
pseudo-loglikelihood / WFC generation for BlockMDLMModel without modifying any benchmark code.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from anj.inference import WFCConfig, WFCSolver
from anj.models import BlockMDLMModel, ClassicARModel


class TREvalAdapter:
    """Minimal lm-evaluation-harness-compatible scoring wrapper for ANJ-1 models."""

    def __init__(
        self,
        model: torch.nn.Module,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        bos_id: int = 1,
        device: torch.device | str = "cuda",
        wfc_cfg: WFCConfig | None = None,
    ) -> None:
        self.model = model
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.bos_id = bos_id
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_len = int(getattr(model.cfg, "max_seq_len", 512))  # type: ignore[attr-defined]
        self.wfc_cfg = wfc_cfg or WFCConfig(strategy="wfc_backtrack", temperature=0.0, seed=42)

    @torch.no_grad()
    def loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
        """Compute (sum_logprob, is_greedy_exact) for continuation given context."""
        ctx_ids = [self.bos_id] + self.encode_fn(context)
        cont_ids = self.encode_fn(continuation)
        if not cont_ids:
            return 0.0, True

        full = (ctx_ids + cont_ids)[-self.max_len :]
        cont_len = min(len(cont_ids), len(full) - 1)
        if cont_len <= 0:
            return 0.0, True
        ctx_len = len(full) - cont_len

        inp = torch.tensor([full], dtype=torch.long, device=self.device)

        if isinstance(self.model, ClassicARModel):
            logits = self.model(inp[:, :-1])["logits"][0].float()
            targets = inp[0, ctx_len:]
            cont_logits = logits[ctx_len - 1 : len(full) - 1]
            log_probs = F.log_softmax(cont_logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            is_greedy = bool((cont_logits.argmax(dim=-1) == targets).all().item())
            return float(tok_lp.sum().item()), is_greedy

        if isinstance(self.model, BlockMDLMModel):
            # Masked conditional log-prob using prefix KV cache (all continuation masked).
            mask_id = self.model.cfg.mask_token_id
            _, kv = self.model.forward_block(inp[:, :ctx_len], start_pos=0, kv_caches=None, update_cache=True)
            noisy = torch.full((1, cont_len), mask_id, dtype=torch.long, device=self.device)
            logits, _ = self.model.forward_block(noisy, start_pos=ctx_len, kv_caches=kv, update_cache=False)
            cont_logits = logits[0].float()
            targets = inp[0, ctx_len:]
            log_probs = F.log_softmax(cont_logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            is_greedy = bool((cont_logits.argmax(dim=-1) == targets).all().item())
            return float(tok_lp.sum().item()), is_greedy

        raise TypeError(f"Unsupported model type: {type(self.model)}")

    @torch.no_grad()
    def generate_until(self, context: str, max_new_tokens: int = 64) -> str:
        ctx_ids = self.encode_fn(context)
        if isinstance(self.model, ClassicARModel):
            inp = torch.tensor([[self.bos_id] + ctx_ids], dtype=torch.long, device=self.device)
            out = self.model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0)
            return self.decode_fn(out[0, inp.size(1) :].tolist())
        if isinstance(self.model, BlockMDLMModel):
            blk_sz = self.model.cfg.block_size
            n_blocks = max(1, (max_new_tokens + blk_sz - 1) // blk_sz)
            solver = WFCSolver(self.model)
            res = solver.generate(
                ctx_ids,
                num_blocks=n_blocks,
                cfg=self.wfc_cfg,
                bos_token_id=self.bos_id,
                device=self.device,
            )
            return self.decode_fn(res.generated_tokens[:max_new_tokens])
        raise TypeError(f"Unsupported model type: {type(self.model)}")
