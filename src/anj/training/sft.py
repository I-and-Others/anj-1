"""Post-training utilities for ANJ-1-Instruct (Chat SFT) and ANJ-1-Karar (Decision Head)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from anj.models import BlockMDLMModel, ClassicARModel


@dataclass
class ChatExample:
    user_text: str
    assistant_text: str


def format_chat_tokens(
    user_ids: list[int],
    assistant_ids: list[int],
    bos_id: int = 1,
    eos_id: int = 2,
    user_tok_id: int = 4,
    assistant_tok_id: int = 5,
    pad_id: int = 0,
    max_len: int = 512,
) -> tuple[list[int], list[bool]]:
    """Build token sequence and boolean assistant_mask (True ONLY on assistant response tokens).

    Layout: ``<|bos|> <|user|> ...user... <|assistant|> ...assistant... <|eos|>``
    For ``block_mdlm`` SFT, user tokens stay unmasked and diffusion masking applies
    strictly where ``assistant_mask`` is True.
    """
    prefix = [bos_id, user_tok_id] + list(user_ids) + [assistant_tok_id]
    target = list(assistant_ids) + [eos_id]
    seq = prefix + target
    mask = [False] * len(prefix) + [True] * len(target)

    if len(seq) > max_len:
        seq = seq[:max_len]
        mask = mask[:max_len]
    else:
        pad_n = max_len - len(seq)
        seq = seq + [pad_id] * pad_n
        mask = mask + [False] * pad_n

    return seq, mask


def compute_sft_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    min_mask_ratio: float = 0.05,
    max_mask_ratio: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute SFT loss strictly on assistant tokens for both ClassicAR and BlockMDLM."""
    if isinstance(model, ClassicARModel):
        labels = input_ids[:, 1:].clone()
        target_mask = assistant_mask[:, 1:]
        labels[~target_mask] = -100
        out = model(input_ids[:, :-1], labels=labels)
        return out["loss"]

    if isinstance(model, BlockMDLMModel):
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        t_rows = torch.empty((bsz, 1), device=device, dtype=torch.float32).uniform_(
            min_mask_ratio, max_mask_ratio, generator=generator
        ).expand(bsz, seq_len)
        rand = torch.rand((bsz, seq_len), device=device, generator=generator)
        # Mask strictly within assistant_mask; user prompt stays 100% clean.
        diff_mask = assistant_mask & (rand < t_rows)

        # Ensure any row with assistant tokens has at least 1 masked assistant token.
        has_asst = assistant_mask.any(dim=1)
        empty = has_asst & (~diff_mask.any(dim=1))
        if empty.any():
            for row_i in torch.nonzero(empty, as_tuple=False).squeeze(-1).tolist():
                pos_candidates = torch.nonzero(assistant_mask[row_i], as_tuple=False).squeeze(-1)
                pick = pos_candidates[torch.randint(0, pos_candidates.numel(), (1,), device=device, generator=generator)]
                diff_mask[row_i, pick] = True

        out = model(input_ids, compute_loss=True, mask_bool=diff_mask, t_per_token=t_rows)
        return out["loss"]

    raise TypeError(f"Unsupported model type for SFT: {type(model)}")


class DecisionHeadModel(nn.Module):
    """Lightweight classification/decision head attached to an ANJ-1 backbone (ANJ-1-Karar)."""

    def __init__(self, backbone: nn.Module, d_model: int, num_classes: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if isinstance(self.backbone, ClassicARModel):
            x = self.backbone.tok_emb(input_ids)
            positions = torch.arange(input_ids.size(1), device=input_ids.device)
            cos, sin = self.backbone.rope.get(positions, dtype=x.dtype)
            for blk in self.backbone.blocks:
                x, _ = blk(x, cos=cos, sin=sin, is_causal=True)
            hidden = self.backbone.norm_f(x)
        elif isinstance(self.backbone, BlockMDLMModel):
            x = self.backbone.tok_emb(input_ids)
            positions = torch.arange(input_ids.size(1), device=input_ids.device)
            cos, sin = self.backbone.rope.get(positions, dtype=x.dtype)
            for blk in self.backbone.blocks:
                x, _ = blk(x, cos=cos, sin=sin, attn_mask=None, is_causal=False)
            hidden = self.backbone.norm_f(x)
        else:
            raise TypeError(f"Unsupported backbone: {type(self.backbone)}")

        if attention_mask is not None:
            weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        else:
            pooled = hidden.mean(dim=1)

        return self.classifier(self.drop(pooled))

    @torch.no_grad()
    def predict_probs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.eval()
        logits = self.forward(input_ids, attention_mask=attention_mask)
        return F.softmax(logits.float(), dim=-1)


def iter_chat_batches(
    examples: Iterable[ChatExample],
    encode_fn,
    max_len: int = 512,
    pad_id: int = 0,
) -> list[tuple[list[int], list[bool]]]:
    """Encode ChatExample records into padded token sequences and assistant masks."""
    items = []
    for ex in examples:
        u_ids = encode_fn(ex.user_text)
        a_ids = encode_fn(ex.assistant_text)
        items.append(format_chat_tokens(u_ids, a_ids, pad_id=pad_id, max_len=max_len))
    return items
