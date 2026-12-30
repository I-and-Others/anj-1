"""Unified configuration dataclass for ANJ-1 model variants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    arch: str = "classic_ar"  # "classic_ar" | "block_mdlm"
    name: str = "anj-1-classic-ar-50m"
    vocab_size: int = 16384
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 13
    d_ff: int = 1408
    max_seq_len: int = 512
    block_size: int = 32
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    mask_token_id: int = 3
    pad_token_id: int = 0
    # Block diffusion noise schedule
    min_mask_ratio: float = 0.05
    max_mask_ratio: float = 1.0
    loss_weighting: str = "uniform"  # "uniform" | "inv_t"
    # Feature flags for experimental layers
    use_complex_phase: bool = False
    use_complex_attn: bool = False
    use_tucker_3d: bool = False
    tucker_rank: int = 128
    # ANJ-1.2 geometric ablations
    use_liere: bool = False
    liere_block_dim: int = 4
    use_lorentz_heads: bool = False
    n_lorentz_heads: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw.get("model", raw)
        return cls.from_dict(section)
