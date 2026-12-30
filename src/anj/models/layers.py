"""Shared Transformer building blocks for ANJ-1 (RMSNorm, RoPE, SwiGLU, ComplexLinear, Tucker3D)."""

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


class LieRotaryEmbedding(nn.Module):
    """Block-diagonal SO(b) Lie-group rotational positional encoding (LieRE).

    Parameterizes skew-symmetric Lie algebra generators ``A in so(b)`` per head
    and builds orthogonal group elements ``R(p) = exp(p * A)`` in FP32 via binary
    matrix doubling so ``R(p)^T R(q) = R(q - p)`` holds exactly with KV caching.
    """

    def __init__(self, n_heads: int, head_dim: int, block_dim: int = 4, init_scale: float = 0.05) -> None:
        super().__init__()
        if head_dim % block_dim != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by block_dim ({block_dim})")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.block_dim = block_dim
        self.n_blocks = head_dim // block_dim
        # Skew-symmetric generator raw parameters; projected via 0.5 * (raw - raw^T).
        self.raw_gen = nn.Parameter(
            torch.randn(n_heads, self.n_blocks, block_dim, block_dim) * init_scale
        )

    def build_tables(self, max_pos: int, device: torch.device) -> torch.Tensor:
        """Return rotation matrices of shape ``(max_pos + 1, H, n_blocks, b, b)`` in FP32."""
        needed = max(1, max_pos + 1)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            raw = self.raw_gen.float()
            skew = 0.5 * (raw - raw.transpose(-1, -2))
            step_rot = torch.matrix_exp(skew)  # (H, n_blocks, b, b)

            eye = torch.eye(self.block_dim, device=device, dtype=torch.float32).view(
                1, 1, self.block_dim, self.block_dim
            ).expand_as(step_rot)
            table = eye.unsqueeze(0)  # (1, H, n_blocks, b, b)
            cur = step_rot
            while table.size(0) < needed:
                composed = torch.matmul(cur.unsqueeze(0), table)
                table = torch.cat([table, composed], dim=0)
                cur = torch.matmul(cur, cur)
            return table[:needed]

    def rotate_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_heads, seq_len, _ = q.shape
        r_mat = table[positions].to(q.dtype)  # (T, H, n_blocks, b, b)
        q_b = q.view(bsz, n_heads, seq_len, self.n_blocks, self.block_dim)
        k_b = k.view(bsz, n_heads, seq_len, self.n_blocks, self.block_dim)
        q_rot = torch.einsum("bhtng,thnkg->bhtnk", q_b, r_mat).reshape(bsz, n_heads, seq_len, self.head_dim)
        k_rot = torch.einsum("bhtng,thnkg->bhtnk", k_b, r_mat).reshape(bsz, n_heads, seq_len, self.head_dim)
        return q_rot, k_rot


class ComplexLinear(nn.Module):
    """Complex-valued linear projection using paired real/imaginary bf16 matrices.

    Computes ``(W_r + i W_i)(x_r + i x_i) = (W_r x_r - W_i x_i) + i(W_r x_i + W_i x_r)``
    where input/output tensors store ``[real, imag]`` concatenated on the last dim.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        if in_features % 2 != 0 or out_features % 2 != 0:
            raise ValueError(
                f"ComplexLinear requires even dims, got in={in_features}, out={out_features}"
            )
        self.in_half = in_features // 2
        self.out_half = out_features // 2
        self.w_r = nn.Linear(self.in_half, self.out_half, bias=False)
        self.w_i = nn.Linear(self.in_half, self.out_half, bias=False)
        # Prevent generic Linear init from overriding complex variance scaling.
        self.w_r._skip_default_init = True  # type: ignore[attr-defined]
        self.w_i._skip_default_init = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_r, x_i = x.chunk(2, dim=-1)
        out_r = self.w_r(x_r) - self.w_i(x_i)
        out_i = self.w_r(x_i) + self.w_i(x_r)
        return torch.cat([out_r, out_i], dim=-1)


class ComplexSwiGLU(nn.Module):
    """Phase-aware complex SwiGLU using modReLU magnitude gating on paired real/imag channels."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, eps: float = 1e-6) -> None:
        super().__init__()
        if d_ff % 2 != 0:
            raise ValueError(f"ComplexSwiGLU requires even d_ff, got {d_ff}")
        self.eps = eps
        self.w_gate = ComplexLinear(d_model, d_ff)
        self.w_up = ComplexLinear(d_model, d_ff)
        self.w_down = ComplexLinear(d_ff, d_model)
        # Learnable per-frequency phase threshold bias for modReLU.
        self.mod_bias = nn.Parameter(torch.zeros(d_ff // 2))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _mod_relu(self, z: torch.Tensor) -> torch.Tensor:
        z_r, z_i = z.chunk(2, dim=-1)
        mag = torch.sqrt((z_r * z_r) + (z_i * z_i) + self.eps)
        scale = F.silu(mag + self.mod_bias) / mag
        return torch.cat([z_r * scale, z_i * scale], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self._mod_relu(self.w_gate(x))
        u_r, u_i = self.w_up(x).chunk(2, dim=-1)
        g_r, g_i = g.chunk(2, dim=-1)
        # Complex Hadamard product preserves constructive/destructive phase interference.
        h_r = (g_r * u_r) - (g_i * u_i)
        h_i = (g_r * u_i) + (g_i * u_r)
        return self.w_down(self.drop(torch.cat([h_r, h_i], dim=-1)))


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


class Tucker3DFFN(nn.Module):
    """SwiGLU FFN augmented with a Tucker-decomposed 3D bilinear interaction branch.

    The 3D core tensor ``G`` of shape ``(r, r, r)`` couples two low-rank projections
    ``a = A x`` and ``b = B x`` multiplicatively before projecting back to ``d_model``,
    avoiding O(d^3) parameter explosion while preserving higher-order interaction.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        tucker_rank: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.swiglu = SwiGLU(d_model, d_ff, dropout=dropout)
        self.r = tucker_rank
        self.proj_a = nn.Linear(d_model, tucker_rank, bias=False)
        self.proj_b = nn.Linear(d_model, tucker_rank, bias=False)
        self.core = nn.Parameter(torch.empty(tucker_rank, tucker_rank, tucker_rank))
        self.proj_out = nn.Linear(tucker_rank, d_model, bias=False)
        self.branch_norm = RMSNorm(tucker_rank)
        self.branch_scale = nn.Parameter(torch.full((1,), 0.1))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.normal_(self.core, mean=0.0, std=1.0 / (tucker_rank**0.75))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.swiglu(x)
        bsz, seq_len, _ = x.shape
        n = bsz * seq_len

        a = F.silu(self.proj_a(x)).reshape(n, self.r)
        b = self.proj_b(x).reshape(n, self.r)

        # Contract along mode 0 then mode 1 using BLAS matmul + bmm (no 4D blow-up).
        g_mat = self.core.view(self.r, self.r * self.r)
        inter = (a @ g_mat).view(n, self.r, self.r)
        c = torch.bmm(inter, b.unsqueeze(-1)).squeeze(-1)
        c = self.branch_norm(c).view(bsz, seq_len, self.r)

        return base + self.branch_scale * self.drop(self.proj_out(c))


class MultiHeadAttention(nn.Module):
    """Multi-head attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        if cfg.use_complex_phase or cfg.use_complex_attn:
            self.q_proj: nn.Module = ComplexLinear(cfg.d_model, cfg.d_model)
            self.k_proj: nn.Module = ComplexLinear(cfg.d_model, cfg.d_model)
            self.v_proj: nn.Module = ComplexLinear(cfg.d_model, cfg.d_model)
            self.o_proj: nn.Module = ComplexLinear(cfg.d_model, cfg.d_model)
        else:
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.use_lorentz_heads = bool(cfg.use_lorentz_heads)
        self.n_lorentz_heads = min(max(0, int(cfg.n_lorentz_heads)), self.n_heads) if self.use_lorentz_heads else 0
        if self.n_lorentz_heads > 0:
            # softplus(-1.25) ~ 0.25 initial negative curvature per hyperbolic head.
            self.lorentz_raw_c = nn.Parameter(torch.full((self.n_lorentz_heads,), -1.25))

    def _apply_lorentz_sdpa_embed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lift hyperbolic heads onto Lorentz hyperboloid for exact fused SDPA scoring.

        Lorentz inner product ``<q, k>_L = u_q . u_k - t_q t_k`` with ``t = sqrt(1/c + ||u||^2)``
        equals a standard dot product of ``[u_q, -t_q]`` and ``[u_k, t_k]``.
        Padded to ``head_dim + 8`` for Tensor Core alignment.
        """
        bsz, n_heads, q_len, dim = q.shape
        k_len = k.shape[2]
        n_euc = n_heads - self.n_lorentz_heads
        pad_tail = 7  # 1 timelike coord + 7 zero pad -> head_dim + 8 (multiple of 8)
        aug_dim = dim + 8
        scale_fix = math.sqrt(aug_dim / dim)

        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            c = F.softplus(self.lorentz_raw_c.float()).clamp(min=0.05, max=2.0).view(1, -1, 1, 1)
            q_hyp = q[:, n_euc:].float()
            k_hyp = k[:, n_euc:].float()
            t_q = torch.sqrt((1.0 / c) + (q_hyp * q_hyp).sum(dim=-1, keepdim=True))
            t_k = torch.sqrt((1.0 / c) + (k_hyp * k_hyp).sum(dim=-1, keepdim=True))
            zeros_hq = torch.zeros((bsz, self.n_lorentz_heads, q_len, pad_tail), device=q.device, dtype=torch.float32)
            zeros_hk = torch.zeros((bsz, self.n_lorentz_heads, k_len, pad_tail), device=k.device, dtype=torch.float32)
            q_hyp_aug = torch.cat([q_hyp, -t_q, zeros_hq], dim=-1) * scale_fix
            k_hyp_aug = torch.cat([k_hyp, t_k, zeros_hk], dim=-1)

        if n_euc > 0:
            zeros_eq = torch.zeros((bsz, n_euc, q_len, 8), device=q.device, dtype=q.dtype)
            zeros_ek = torch.zeros((bsz, n_euc, k_len, 8), device=k.device, dtype=k.dtype)
            q_euc_aug = torch.cat([q[:, :n_euc] * scale_fix, zeros_eq], dim=-1)
            k_euc_aug = torch.cat([k[:, :n_euc], zeros_ek], dim=-1)
            q_out = torch.cat([q_euc_aug, q_hyp_aug.to(q.dtype)], dim=1)
            k_out = torch.cat([k_euc_aug, k_hyp_aug.to(k.dtype)], dim=1)
        else:
            q_out = q_hyp_aug.to(q.dtype)
            k_out = k_hyp_aug.to(k.dtype)

        zeros_v = torch.zeros((bsz, n_heads, k_len, 8), device=v.device, dtype=v.dtype)
        v_out = torch.cat([v, zeros_v], dim=-1)
        return q_out, k_out, v_out

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        liere: LieRotaryEmbedding | None = None,
        liere_table: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if liere is not None and liere_table is not None and positions is not None:
            q, k = liere.rotate_qk(q, k, positions, liere_table)
        else:
            q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k_all = torch.cat([k_prev, k], dim=2)
            v_all = torch.cat([v_prev, v], dim=2)
        else:
            k_all, v_all = k, v

        if self.n_lorentz_heads > 0:
            q_sdpa, k_sdpa, v_sdpa = self._apply_lorentz_sdpa_embed(q, k_all, v_all)
        else:
            q_sdpa, k_sdpa, v_sdpa = q, k_all, v_all

        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool and attn_mask.dtype != q_sdpa.dtype:
                attn_mask = attn_mask.to(q_sdpa.dtype)
            out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )
        else:
            out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, dropout_p=drop_p, is_causal=is_causal
            )

        if self.n_lorentz_heads > 0:
            out = out[..., : self.head_dim]

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.o_proj(out)
        new_kv = (k_all, v_all) if return_kv else None
        return out, new_kv


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with pluggable complex-phase or Tucker-3D layers."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        if cfg.use_complex_phase:
            self.ffn: nn.Module = ComplexSwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        elif cfg.use_tucker_3d:
            self.ffn = Tucker3DFFN(
                cfg.d_model,
                cfg.d_ff,
                tucker_rank=cfg.tucker_rank,
                dropout=cfg.dropout,
            )
        else:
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
        liere: LieRotaryEmbedding | None = None,
        liere_table: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, new_kv = self.attn(
            self.norm1(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            kv_cache=kv_cache,
            return_kv=return_kv,
            liere=liere,
            liere_table=liere_table,
            positions=positions,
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
    """Scaled normal initialization preserving variance across real and complex layers."""
    if isinstance(module, ComplexLinear):
        std = 0.02 / math.sqrt(2.0)
        nn.init.normal_(module.w_r.weight, mean=0.0, std=std)
        nn.init.normal_(module.w_i.weight, mean=0.0, std=std)
    elif isinstance(module, nn.Linear) and not getattr(module, "_skip_default_init", False):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    _ = n_layers
