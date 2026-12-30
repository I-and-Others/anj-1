"""Block Diffusion Transformer (BD3LM-style MDLM) with causal blocks and bidirectional active block."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import (
    LieRotaryEmbedding,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    build_block_diffusion_mask,
    init_transformer_weights,
)


class BlockMDLMModel(nn.Module):
    """Block Diffusion Language Model (~50M params, matched to ClassicARModel).

    Training forward uses concatenated [clean x_0 | noisy x_t] with exact
    block-diffusion attention:
    - clean blocks attend block-causally to clean blocks (matches KV cache at inference)
    - noisy blocks attend to strictly earlier clean blocks + bidirectionally within own block
    - clean blocks NEVER attend to noisy blocks
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.liere = (
            LieRotaryEmbedding(
                n_heads=cfg.n_heads,
                head_dim=cfg.d_model // cfg.n_heads,
                block_dim=cfg.liere_block_dim,
            )
            if cfg.use_liere
            else None
        )
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(lambda m: init_transformer_weights(m, cfg.n_layers))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)

    def _get_train_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        key = (seq_len, device)
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = build_block_diffusion_mask(seq_len, self.cfg.block_size, device=device)
            self._mask_cache[key] = mask
        return mask

    def sample_block_noise(
        self,
        x0: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample per-block mask ratio t ~ U(min_mask_ratio, max_mask_ratio) and mask tokens.

        Returns ``(x_noisy, mask_bool, t_per_token)``.
        Guarantees at least one masked token per sequence when training.
        """
        bsz, seq_len = x0.shape
        device = x0.device
        blk_size = self.cfg.block_size
        n_blocks = (seq_len + blk_size - 1) // blk_size

        t_blocks = torch.empty((bsz, n_blocks), device=device, dtype=torch.float32).uniform_(
            self.cfg.min_mask_ratio, self.cfg.max_mask_ratio, generator=generator
        )
        block_ids = torch.arange(seq_len, device=device) // blk_size
        t_per_token = t_blocks[:, block_ids]  # (B, L)

        rand = torch.rand((bsz, seq_len), device=device, generator=generator)
        mask_bool = rand < t_per_token

        # Guarantee at least 1 masked token per sequence so loss is never NaN.
        empty_rows = ~mask_bool.any(dim=1)
        if empty_rows.any():
            fix_pos = torch.randint(
                0, seq_len, (int(empty_rows.sum().item()),), device=device, generator=generator
            )
            mask_bool[empty_rows, fix_pos] = True

        x_noisy = x0.clone()
        x_noisy[mask_bool] = self.cfg.mask_token_id
        return x_noisy, mask_bool, t_per_token

    def forward(
        self,
        input_ids: torch.Tensor,
        compute_loss: bool = True,
        mask_bool: torch.Tensor | None = None,
        t_per_token: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Forward pass for block-diffusion training and validation."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if mask_bool is None or t_per_token is None:
            x_noisy, mask_bool, t_per_token = self.sample_block_noise(input_ids, generator=generator)
        else:
            x_noisy = input_ids.clone()
            x_noisy[mask_bool] = self.cfg.mask_token_id

        combined = torch.cat([input_ids, x_noisy], dim=1)  # (B, 2L)
        x = self.tok_emb(combined)

        pos_half = torch.arange(seq_len, device=device)
        positions = torch.cat([pos_half, pos_half], dim=0)
        cos, sin = self.rope.get(positions, dtype=x.dtype)
        liere_table = self.liere.build_tables(seq_len - 1, device) if self.liere is not None else None
        attn_mask = self._get_train_mask(seq_len, device)

        for block in self.blocks:
            x, _ = block(
                x,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                is_causal=False,
                liere=self.liere,
                liere_table=liere_table,
                positions=positions,
            )

        noisy_hidden = self.norm_f(x[:, seq_len:, :])
        logits = self.lm_head(noisy_hidden)

        loss = None
        ce_unweighted = None
        if compute_loss:
            per_tok_ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                input_ids.reshape(-1),
                reduction="none",
            ).view(bsz, seq_len)

            masked_f = mask_bool.float()
            n_masked = masked_f.sum().clamp(min=1.0)
            ce_unweighted = (per_tok_ce * masked_f).sum() / n_masked

            if self.cfg.loss_weighting == "inv_t":
                weights = (1.0 / t_per_token.clamp(min=self.cfg.min_mask_ratio)) * masked_f
                loss = (per_tok_ce * weights).sum() / weights.sum().clamp(min=1.0)
            else:
                loss = ce_unweighted

        return {
            "logits": logits,
            "loss": loss,
            "ce_unweighted": ce_unweighted,
            "mask_bool": mask_bool,
        }

    @torch.no_grad()
    def forward_block_with_hidden(
        self,
        block_tokens: torch.Tensor,
        start_pos: int,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        update_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None] | None]:
        """Single-block forward pass returning ``(logits, norm_hidden, kv_caches)``.

        Exposes the final normalized hidden state for lightweight inference-time
        heads (such as the learned WFC backtrack verifier) without changing
        ``forward_block`` semantics.
        """
        _, blk_len = block_tokens.shape
        device = block_tokens.device
        x = self.tok_emb(block_tokens)
        positions = torch.arange(start_pos, start_pos + blk_len, device=device)
        cos, sin = self.rope.get(positions, dtype=x.dtype)
        liere_table = self.liere.build_tables(start_pos + blk_len - 1, device) if self.liere is not None else None

        new_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_kv = block(
                x,
                cos=cos,
                sin=sin,
                attn_mask=None,
                is_causal=False,
                kv_cache=layer_cache,
                return_kv=update_cache,
                liere=self.liere,
                liere_table=liere_table,
                positions=positions,
            )
            if update_cache:
                new_caches.append(new_kv)

        hidden = self.norm_f(x)
        logits = self.lm_head(hidden)
        return logits, hidden, (new_caches if update_cache else kv_caches)

    @torch.no_grad()
    def forward_block(
        self,
        block_tokens: torch.Tensor,
        start_pos: int,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        update_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None] | None]:
        """Single-block bidirectional forward pass against optional clean prefix KV cache.

        Used by Phase 3 WFC / backtracking inference:
        - When ``update_cache=False``, scores the noisy active block without polluting KV cache.
        - When ``update_cache=True``, commits a fully collapsed clean block into KV cache.
        """
        logits, _, caches = self.forward_block_with_hidden(
            block_tokens,
            start_pos=start_pos,
            kv_caches=kv_caches,
            update_cache=update_cache,
        )
        return logits, caches
