"""Unit tests for Phase 2 models: param parity, attention masks, KV cache, and overfit."""

from __future__ import annotations

import torch

from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig
from anj.models.layers import build_block_diffusion_mask


def test_param_count_parity_50m() -> None:
    ar_cfg = ModelConfig.from_yaml("configs/model_classic_ar.yaml")
    md_cfg = ModelConfig.from_yaml("configs/model_block_mdlm.yaml")

    ar = ClassicARModel(ar_cfg)
    md = BlockMDLMModel(md_cfg)

    ar_params = ar.count_parameters()
    md_params = md.count_parameters()

    assert 48_000_000 <= ar_params <= 52_000_000, f"AR params out of range: {ar_params}"
    assert 48_000_000 <= md_params <= 52_000_000, f"MDLM params out of range: {md_params}"
    assert ar_params == md_params, f"Param mismatch: AR={ar_params} vs MDLM={md_params}"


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

    # Clean NEVER attends to noisy.
    assert not c2n.any()
    # Clean attends block-causally (block 0 cannot see block 1).
    assert not c2c[0:4, 4:8].any()
    assert c2c[4:8, 0:4].all()
    assert c2c[4:8, 4:8].all()
    # Noisy attends to strictly earlier clean blocks (NOT own clean block!).
    assert not n2c[0:4, 0:4].any()
    assert not n2c[4:8, 4:8].any()
    assert n2c[4:8, 0:4].all()
    # Noisy attends bidirectionally inside its own block, never other noisy blocks.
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

    # Modifying future token must not affect earlier logits.
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 256
    with torch.no_grad():
        l1 = model(x)["logits"][:, :10, :]
        l2 = model(x2)["logits"][:, :10, :]
    assert torch.allclose(l1, l2, atol=1e-5)


def test_block_mdlm_no_clean_leakage_and_kv_parity() -> None:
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
    )
    model = BlockMDLMModel(cfg)
    model.eval()

    x = torch.randint(4, 256, (2, 8))
    mask_bool = torch.zeros((2, 8), dtype=torch.bool)
    mask_bool[:, 4:] = True  # mask entire block 1
    t = torch.full((2, 8), 0.5)

    with torch.no_grad():
        out_train = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["logits"]

        # Verify changing a clean token in block 1 does NOT leak into block 1 noisy logits.
        x_mut = x.clone()
        x_mut[:, 5] = (x_mut[:, 5] + 7) % 250 + 4
        out_mut = model(x_mut, compute_loss=False, mask_bool=mask_bool, t_per_token=t)["logits"]
        assert torch.allclose(out_train[:, 4:, :], out_mut[:, 4:, :], atol=1e-5)

        # Verify single-block KV cache inference matches training noisy logits on block 1!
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


def test_50_step_overfit_block_mdlm() -> None:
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
    )
    model = BlockMDLMModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(4, 256, (4, 16))
    mask_bool = torch.ones((4, 16), dtype=torch.bool)
    mask_bool[:, :4] = False  # keep prefix clean so model can reconstruct deterministically
    t = torch.full((4, 16), 0.75)

    first_loss = None
    last_loss = None
    for step in range(50):
        opt.zero_grad()
        loss = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["loss"]
        if step == 0:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        opt.step()

    assert last_loss < first_loss * 0.25, f"MDLM failed to overfit: {first_loss:.3f} -> {last_loss:.3f}"
