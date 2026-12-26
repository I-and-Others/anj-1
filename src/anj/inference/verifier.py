"""Lightweight per-token self-consistency verifier head for WFC backtracking."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXTRA_FEATURE_DIM = 6


class WFCVerifierHead(nn.Module):
    """Binary token-level MLP predicting P(collapsed_token contradicts true block).

    Takes concatenated ``[norm_hidden, self_prob, self_logp, entropy_norm, margin_norm,
    is_top1, is_dup]`` of dimension ``d_model + 6`` and returns a single error logit.
    """

    def __init__(self, d_model: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.input_dim = d_model + EXTRA_FEATURE_DIM
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float()).squeeze(-1)

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "input_dim": self.input_dim,
            "metadata": metadata or {},
        }
        tmp = out.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> tuple["WFCVerifierHead", dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        head = cls(
            d_model=int(payload["d_model"]),
            hidden_dim=int(payload.get("hidden_dim", 256)),
        ).to(device)
        head.load_state_dict(payload["state_dict"], strict=True)
        head.eval()
        return head, dict(payload.get("metadata", {}))


@torch.no_grad()
def extract_verifier_features(
    hidden: torch.Tensor,
    logits: torch.Tensor,
    block_tokens: torch.Tensor,
    is_masked: torch.Tensor | None = None,
    context_tokens: list[int] | None = None,
) -> torch.Tensor:
    """Compute per-token verifier features of shape ``(B, L, d_model + 6)``.

    Args:
        hidden: Final normalized hidden states ``(B, L, d_model)``.
        logits: Token logits ``(B, L, V)``.
        block_tokens: Active block token IDs ``(B, L)``.
        is_masked: Optional boolean mask ``(B, L)`` (True where token is still ``<|mask|>``).
        context_tokens: Optional preceding clean context IDs for batch size 1 duplicate checks.
    """
    bsz, blk_len, vocab_size = logits.shape
    h_f = hidden.float()
    logits_f = logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()

    gather_idx = block_tokens.unsqueeze(-1).clamp(min=0, max=vocab_size - 1)
    self_logp = log_probs.gather(-1, gather_idx).squeeze(-1)
    self_prob = probs.gather(-1, gather_idx).squeeze(-1)

    ent = -(probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
    ent_norm = ent / max(math.log(max(vocab_size, 2)), 1.0)

    top1_vals, top1_ids = logits_f.max(dim=-1)
    tok_logits = logits_f.gather(-1, gather_idx).squeeze(-1)
    margin_norm = (top1_vals - tok_logits).clamp(min=0.0, max=20.0) / 10.0
    is_top1 = (block_tokens == top1_ids).float()

    # Duplicate indicator: appears elsewhere in the block (among unmasked tokens) or recent context.
    eq = block_tokens.unsqueeze(2) == block_tokens.unsqueeze(1)
    eye = torch.eye(blk_len, device=logits.device, dtype=torch.bool).unsqueeze(0)
    if is_masked is not None:
        m_bool = is_masked.unsqueeze(0) if is_masked.ndim == 1 else is_masked
        valid_other = ~m_bool.unsqueeze(1)
        dup_in_blk = (eq & (~eye) & valid_other).any(dim=2).float()
    else:
        dup_in_blk = (eq & (~eye)).any(dim=2).float()

    if context_tokens and bsz == 1:
        recent = set(context_tokens[-64:])
        dup_ctx = torch.tensor(
            [[1.0 if int(t) in recent else 0.0 for t in block_tokens[0].tolist()]],
            device=logits.device,
            dtype=torch.float32,
        )
        is_dup = torch.maximum(dup_in_blk, dup_ctx)
    else:
        is_dup = dup_in_blk

    extras = torch.stack(
        [
            self_prob,
            self_logp.clamp(min=-20.0, max=0.0) / 10.0,
            ent_norm.clamp(min=0.0, max=2.0),
            margin_norm,
            is_top1,
            is_dup,
        ],
        dim=-1,
    )
    return torch.cat([h_f, extras], dim=-1)


def binary_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute precision, recall, F1, flagged rate, AUROC, and AP without sklearn dependency."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"n": 0, "pos_rate": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "flagged_rate": 0.0, "auroc": 0.5, "ap": 0.0}

    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    flagged_rate = float(pred.mean())
    pos_rate = float(y.mean())

    # Exact rank-based AUROC (handles ties with average rank via sorting).
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
        ap = pos_rate
    else:
        order = np.argsort(p)
        ranks = np.empty(n, dtype=np.float64)
        p_sorted = p[order]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and p_sorted[j + 1] == p_sorted[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        sum_pos_ranks = float(ranks[y == 1].sum())
        auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

        # Average precision (descending score order).
        desc = np.argsort(-p, kind="mergesort")
        y_desc = y[desc]
        cum_tp = np.cumsum(y_desc)
        prec_at_k = cum_tp / np.arange(1, n + 1, dtype=np.float64)
        ap = float((prec_at_k * y_desc).sum() / n_pos)

    return {
        "n": n,
        "threshold": round(float(threshold), 4),
        "pos_rate": round(pos_rate, 4),
        "flagged_rate": round(flagged_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "auroc": round(float(auroc), 4),
        "ap": round(float(ap), 4),
    }


def calibrate_verifier_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_flagged_rate: float | None = None,
) -> float:
    """Select threshold strictly on held-out val set (max F1, or match flagged rate if set)."""
    if len(labels) == 0:
        return 0.5
    if target_flagged_rate is not None:
        q = float(np.clip(1.0 - target_flagged_rate, 0.0, 1.0))
        return round(float(np.quantile(probs, q)), 4)

    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        m = binary_classification_metrics(probs, labels, threshold=float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return round(best_t, 4)
