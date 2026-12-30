"""Unit tests for ANJ-1.2 geometric ablations: LieRE, Multi-Geometry Lorentz heads, Muon, notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from anj.models import BlockMDLMModel, ModelConfig
from anj.models.layers import LieRotaryEmbedding
from anj.training.muon import Muon, zeropower_via_newtonschulz5
from anj.training.trainer import model_variant_name


def test_anj1_2_param_parity_50m() -> None:
    specs = [
        ("configs/model_liere_mdlm.yaml", "liere_mdlm", "adamw"),
        ("configs/model_multigeom_mdlm.yaml", "multigeom_mdlm", "adamw"),
        ("configs/model_muon_mdlm.yaml", "muon_mdlm", "muon"),
    ]
    for path, expected_variant, opt_name in specs:
        cfg = ModelConfig.from_yaml(path)
        m = BlockMDLMModel(cfg)
        n = m.count_parameters()
        assert 48_000_000 <= n <= 52_000_000, f"{expected_variant} params out of 50M+-2M: {n:,}"
        assert model_variant_name(cfg, optimizer_name=opt_name) == expected_variant


def test_liere_orthogonality_and_relative_invariance() -> None:
    torch.manual_seed(0)
    liere = LieRotaryEmbedding(n_heads=4, head_dim=16, block_dim=4, init_scale=0.1)
    table = liere.build_tables(max_pos=15, device=torch.device("cpu"))
    assert table.shape == (16, 4, 4, 4, 4)

    # Check exact SO(4) orthogonality R^T R = I.
    eye = torch.eye(4).view(1, 1, 1, 4, 4).expand_as(table)
    gram = torch.matmul(table.transpose(-1, -2), table)
    assert torch.allclose(gram, eye, atol=1e-4)

    # Check relative invariance: R(p)^T R(q) == R(q - p).
    rel_lhs = torch.matmul(table[3].transpose(-1, -2), table[10])
    assert torch.allclose(rel_lhs, table[7], atol=1e-4)


@pytest.mark.parametrize("variant", ["liere", "multigeom"])
def test_anj1_2_no_leakage_and_kv_parity(variant: str) -> None:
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
        use_liere=(variant == "liere"),
        liere_block_dim=4,
        use_complex_attn=(variant == "multigeom"),
        use_lorentz_heads=(variant == "multigeom"),
        n_lorentz_heads=2 if variant == "multigeom" else 0,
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
        noisy = torch.full((2, 4), cfg.mask_token_id, dtype=torch.long)
        logits_inf, _ = model.forward_block(noisy, start_pos=4, kv_caches=kv, update_cache=False)
        assert torch.allclose(out_train[:, 4:, :], logits_inf, atol=1e-4)


@pytest.mark.parametrize("variant", ["liere", "multigeom", "muon"])
def test_anj1_2_50_step_overfit(variant: str) -> None:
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
        use_liere=(variant == "liere"),
        use_complex_attn=(variant == "multigeom"),
        use_lorentz_heads=(variant == "multigeom"),
        n_lorentz_heads=2 if variant == "multigeom" else 0,
    )
    model = BlockMDLMModel(cfg)
    if variant == "muon":
        m_params = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.")]
        a_params = [p for n, p in model.named_parameters() if not (p.ndim == 2 and n.startswith("blocks."))]
        opts = [torch.optim.AdamW(a_params, lr=3e-3), Muon(m_params, lr=3e-3)]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=3e-3)]

    x = torch.randint(4, 256, (4, 16))
    mask_bool = torch.ones((4, 16), dtype=torch.bool)
    mask_bool[:, :4] = False
    t = torch.full((4, 16), 0.75)

    first_loss = last_loss = None
    for step in range(50):
        for o in opts:
            o.zero_grad()
        loss = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["loss"]
        assert torch.isfinite(loss)
        if step == 0:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        for o in opts:
            o.step()

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss * 0.30, f"{variant} did not overfit: {first_loss:.3f} -> {last_loss:.3f}"


def test_muon_newton_schulz_approx_orthogonal() -> None:
    torch.manual_seed(1)
    g = torch.randn(32, 64)
    q = zeropower_via_newtonschulz5(g, steps=5)
    assert q.shape == g.shape
    gram = q @ q.t()
    # Singular values of 5-step quintic NS lie roughly in [0.7, 1.2].
    svs = torch.linalg.svdvals(q)
    assert svs.min() > 0.5 and svs.max() < 1.35
    assert torch.isfinite(gram).all()


def test_anj1_2_kaggle_notebook_valid() -> None:
    nb = json.loads(Path("notebooks/05_kaggle_anj1_2.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for i, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"anj1_2_cell_{i}.py")
