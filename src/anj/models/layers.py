"""Shared Transformer building blocks for ANJ-1 (RMSNorm, RoPE, SwiGLU, attention masks)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed rotary positional embedding tables."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(positions.max().item()) + 1
        if max_pos > self.cos_cached.shape[0]:
            self._build_cache(max_pos)
        cos = self.cos_cached[positions].to(dtype)
        sin = self.sin_cached[positions].to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q, k of shape (B, H, T, D) using cos/sin of shape (T, D)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network without biases."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class MultiHeadAttention(nn.Module):
    """Multi-head attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k_all = torch.cat([k_prev, k], dim=2)
            v_all = torch.cat([v_prev, v], dim=2)
        else:
            k_all, v_all = k, v

        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            # Ensure mask is boolean or same dtype as q for SDPA.
            if attn_mask.dtype != torch.bool and attn_mask.dtype != q.dtype:
                attn_mask = attn_mask.to(q.dtype)
            out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k_all, v_all, dropout_p=drop_p, is_causal=is_causal
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.o_proj(out)
        new_kv = (k_all, v_all) if return_kv else None
        return out, new_kv


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block (RMSNorm + MHA + RMSNorm + SwiGLU)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, new_kv = self.attn(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            kv_cache=kv_cache,
            return_kv=return_kv,
        )
        x = x + self.drop(h)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, new_kv


def build_block_diffusion_mask(
    seq_len: int,
    block_size: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build boolean attention mask for concatenated [clean x_0 | noisy x_t] of shape (2L, 2L).

    In PyTorch SDPA boolean masks, ``True`` means "allowed to attend".
    Let ``b(i) = i // block_size`` be the block index (0 <= i < L):
    - Clean -> Clean (top-left): block-causal (``b(q) >= b(k)``)
    - Clean -> Noisy (top-right): forbidden (``False``) — prevents leakage
    - Noisy -> Clean (bottom-left): strictly earlier clean blocks (``b(q) > b(k)``)
    - Noisy -> Noisy (bottom-right): bidirectional within same block (``b(q) == b(k)``)
    """
    idx = torch.arange(seq_len, device=device)
    blk = idx // block_size
    blk_q = blk.unsqueeze(1)
    blk_k = blk.unsqueeze(0)

    c_to_c = blk_q >= blk_k
    c_to_n = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    n_to_c = blk_q > blk_k
    n_to_n = blk_q == blk_k

    top = torch.cat([c_to_c, c_to_n], dim=1)
    bot = torch.cat([n_to_c, n_to_n], dim=1)
    return torch.cat([top, bot], dim=0)


def init_transformer_weights(module: nn.Module, n_layers: int) -> None:
    """GPT-style scaled normal initialization."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    # Optional residual projection scaling happens outside if desired.
    _ = n_layers
    _ = math.sqrt
