"""Unit tests for Phase 2 & 4 models: 4-way 50M parity, masks, KV cache, stability, and overfit."""

from __future__ import annotations

import pytest
import torch

from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig
from anj.models.layers import build_block_diffusion_mask
from anj.training.trainer import recommend_batch_config


def test_param_count_parity_50m_all_four() -> None:
    configs = [
        ("classic_ar", "configs/model_classic_ar.yaml"),
        ("block_mdlm", "configs/model_block_mdlm.yaml"),
        ("complex_phase", "configs/model_quantum_phase.yaml"),
        ("tucker_3d", "configs/model_tucker_3d.yaml"),
    ]
    counts: dict[str, int] = {}
    for label, path in configs:
        cfg = ModelConfig.from_yaml(path)
        model = ClassicARModel(cfg) if cfg.arch == "classic_ar" else BlockMDLMModel(cfg)
        n = model.count_parameters()
        counts[label] = n
        assert 48_000_000 <= n <= 52_000_000, f"{label} params out of 50M +-2M: {n:,}"

    assert counts["classic_ar"] == counts["block_mdlm"]


def test_block_diffusion_mask_invariants() -> None:
    seq_len = 16
    block_size = 4
    mask = build_block_diffusion_mask(seq_len, block_size)
    assert mask.shape == (2 * seq_len, 2 * seq_len)
    assert mask.dtype == torch.bool

    c2c = mask[:seq_len, :seq_len]
    c2n = mask[:seq_len, seq_len:]
    n2c = mask[seq_len:, :seq_len]
    n2n = mask[seq_len:, seq_len:]

    assert not c2n.any()
    assert not c2c[0:4, 4:8].any()
    assert c2c[4:8, 0:4].all()
    assert c2c[4:8, 4:8].all()
    assert not n2c[0:4, 0:4].any()
    assert not n2c[4:8, 4:8].any()
    assert n2c[4:8, 0:4].all()
    assert n2n[4:8, 4:8].all()
    assert not n2n[0:4, 4:8].any()
    assert not n2n[4:8, 0:4].any()


def test_classic_ar_forward_backward_and_no_leakage() -> None:
    cfg = ModelConfig(arch="classic_ar", vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    model = ClassicARModel(cfg)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    out = model(x, labels=y)
    assert out["logits"].shape == (2, 16, 256)
    assert out["loss"] is not None
    out["loss"].backward()

    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 256
    with torch.no_grad():
        l1 = model(x)["logits"][:, :10, :]
        l2 = model(x2)["logits"][:, :10, :]
    assert torch.allclose(l1, l2, atol=1e-5)


@pytest.mark.parametrize("variant", ["standard", "complex_phase", "tucker_3d"])
def test_block_mdlm_no_clean_leakage_and_kv_parity(variant: str) -> None:
    cfg = ModelConfig(
        arch="block_mdlm",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=32,
        block_size=4,
        mask_token_id=3,
        use_complex_phase=(variant == "complex_phase"),
        use_tucker_3d=(variant == "tucker_3d"),
        tucker_rank=16,
    )
    model = BlockMDLMModel(cfg)
    model.eval()

    x = torch.randint(4, 256, (2, 8))
    mask_bool = torch.zeros((2, 8), dtype=torch.bool)
    mask_bool[:, 4:] = True
    t = torch.full((2, 8), 0.5)

    with torch.no_grad():
        out_train = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["logits"]

        x_mut = x.clone()
        x_mut[:, 5] = (x_mut[:, 5] + 7) % 250 + 4
        out_mut = model(x_mut, compute_loss=False, mask_bool=mask_bool, t_per_token=t)["logits"]
        assert torch.allclose(out_train[:, 4:, :], out_mut[:, 4:, :], atol=1e-5)

        _, kv = model.forward_block(x[:, :4], start_pos=0, kv_caches=None, update_cache=True)
        noisy_blk = torch.full((2, 4), cfg.mask_token_id, dtype=torch.long)
        logits_inf, _ = model.forward_block(noisy_blk, start_pos=4, kv_caches=kv, update_cache=False)
        assert torch.allclose(out_train[:, 4:, :], logits_inf, atol=1e-5)


def test_50_step_overfit_classic_ar() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(arch="classic_ar", vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    model = ClassicARModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(4, 256, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    first_loss = None
    last_loss = None
    for step in range(50):
        opt.zero_grad()
        loss = model(x, labels=y)["loss"]
        if step == 0:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        opt.step()

    assert last_loss < first_loss * 0.25, f"AR failed to overfit: {first_loss:.3f} -> {last_loss:.3f}"


@pytest.mark.parametrize("variant", ["standard", "complex_phase", "tucker_3d"])
def test_50_step_overfit_block_mdlm_variants(variant: str) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        arch="block_mdlm",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=32,
        block_size=8,
        mask_token_id=3,
        loss_weighting="inv_t",
        use_complex_phase=(variant == "complex_phase"),
        use_tucker_3d=(variant == "tucker_3d"),
        tucker_rank=16,
    )
    model = BlockMDLMModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(4, 256, (4, 16))
    mask_bool = torch.ones((4, 16), dtype=torch.bool)
    mask_bool[:, :4] = False
    t = torch.full((4, 16), 0.75)

    first_loss = None
    last_loss = None
    for step in range(50):
        opt.zero_grad()
        loss = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["loss"]
        assert torch.isfinite(loss), f"{variant} produced non-finite loss"
        if step == 0:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {variant}:{name}"
        opt.step()

    assert last_loss < first_loss * 0.25, f"{variant} failed to overfit: {first_loss:.3f} -> {last_loss:.3f}"


@pytest.mark.parametrize("vram_gb", [80.0, 40.0, 24.0, 16.0])
def test_recommend_batch_config_preserves_effective_batch(vram_gb: float) -> None:
    cfg = ModelConfig.from_yaml("configs/model_quantum_phase.yaml")
    bs, ga = recommend_batch_config(cfg, vram_gb=vram_gb, seq_len=512, effective_batch_seqs=64)
    assert bs * ga == 64
    if vram_gb >= 70.0:
        assert bs == 32
    elif vram_gb >= 35.0:
        assert bs == 16
    else:
        assert bs <= 16
