"""Unit tests for ANJ-1.1 additions: attn_complex, DDP batching, WFC verifier, probes, notebook."""

from __future__ import annotations

import ast
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from anj.inference import (
    EXTRA_FEATURE_DIM,
    WFCConfig,
    WFCSolver,
    WFCVerifierHead,
    binary_classification_metrics,
    calibrate_verifier_threshold,
    extract_verifier_features,
)
from anj.models import BlockMDLMModel, ModelConfig
from anj.models.layers import ComplexLinear, SwiGLU
from anj.training.trainer import model_variant_name, recommend_batch_config


def _load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_attn_complex_param_parity_and_hybrid_layers() -> None:
    cfg = ModelConfig.from_yaml("configs/model_attn_complex.yaml")
    model = BlockMDLMModel(cfg)
    n = model.count_parameters()
    assert 48_000_000 <= n <= 52_000_000, f"attn_complex params out of 50M+-2M: {n:,}"
    assert model_variant_name(cfg) == "attn_complex"

    for blk in model.blocks:
        assert isinstance(blk.attn.q_proj, ComplexLinear)
        assert isinstance(blk.attn.k_proj, ComplexLinear)
        assert isinstance(blk.attn.v_proj, ComplexLinear)
        assert isinstance(blk.attn.o_proj, ComplexLinear)
        assert getattr(blk.attn.q_proj.w_r, "_skip_default_init", False)
        assert getattr(blk.attn.q_proj.w_i, "_skip_default_init", False)
        assert isinstance(blk.ffn, SwiGLU)

    # Confirm default flags leave v1.0.0 block_mdlm untouched.
    base_cfg = ModelConfig.from_yaml("configs/model_block_mdlm.yaml")
    assert not base_cfg.use_complex_attn
    assert model_variant_name(base_cfg) == "block_mdlm"
    assert model_variant_name(ModelConfig.from_yaml("configs/model_quantum_phase.yaml")) == "complex_phase"
    assert model_variant_name(ModelConfig.from_yaml("configs/model_tucker_3d.yaml")) == "tucker_3d"


def test_attn_complex_no_leakage_kv_and_hidden_parity() -> None:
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
        use_complex_attn=True,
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
        x_mut[:, 5] = (x_mut[:, 5] + 9) % 250 + 4
        out_mut = model(x_mut, compute_loss=False, mask_bool=mask_bool, t_per_token=t)["logits"]
        assert torch.allclose(out_train[:, 4:, :], out_mut[:, 4:, :], atol=1e-5)

        _, kv = model.forward_block(x[:, :4], start_pos=0, kv_caches=None, update_cache=True)
        noisy_blk = torch.full((2, 4), cfg.mask_token_id, dtype=torch.long)
        logits_inf, _ = model.forward_block(noisy_blk, start_pos=4, kv_caches=kv, update_cache=False)
        logits_h, hidden, _ = model.forward_block_with_hidden(noisy_blk, start_pos=4, kv_caches=kv, update_cache=False)
        assert torch.allclose(out_train[:, 4:, :], logits_inf, atol=1e-5)
        assert torch.allclose(logits_inf, logits_h, atol=1e-6)
        assert hidden.shape == (2, 4, cfg.d_model)


def test_attn_complex_50_step_overfit() -> None:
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
        use_complex_attn=True,
    )
    model = BlockMDLMModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(4, 256, (4, 16))
    mask_bool = torch.ones((4, 16), dtype=torch.bool)
    mask_bool[:, :4] = False
    t = torch.full((4, 16), 0.75)

    first_loss = last_loss = None
    for step in range(50):
        opt.zero_grad()
        loss = model(x, compute_loss=True, mask_bool=mask_bool, t_per_token=t)["loss"]
        assert torch.isfinite(loss)
        if step == 0:
            first_loss = float(loss.item())
        last_loss = float(loss.item())
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss * 0.25


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("cfg_path", ["configs/model_block_mdlm.yaml", "configs/model_attn_complex.yaml"])
def test_recommend_batch_ddp_preserves_global_effective_batch(world_size: int, cfg_path: str) -> None:
    cfg = ModelConfig.from_yaml(cfg_path)
    bs, ga = recommend_batch_config(cfg, vram_gb=14.6, seq_len=512, effective_batch_seqs=64, world_size=world_size)
    assert bs <= 8
    assert bs * ga * world_size == 64


@dataclass
class _MockCfg:
    mask_token_id: int = 3
    block_size: int = 4
    vocab_size: int = 16


class _VerifierMockModel:
    def __init__(self) -> None:
        self.cfg = _MockCfg()
        self.calls = 0

    def parameters(self):
        return iter([])

    def forward_block_with_hidden(self, block_tokens, start_pos, kv_caches=None, update_cache=False):
        bsz, seq_len = block_tokens.shape
        logits = torch.full((bsz, seq_len, self.cfg.vocab_size), -5.0)
        for pos in range(seq_len):
            logits[:, pos, 5 + pos] = 3.0
        # Hidden state flags position 0 strongly once position 1 is collapsed.
        hidden = torch.zeros((bsz, seq_len, 8))
        if int(block_tokens[0, 1].item()) != self.cfg.mask_token_id and self.calls < 1:
            hidden[:, 0, 0] = 20.0
            self.calls += 1
        new_caches = kv_caches
        if update_cache:
            new_caches = [(start_pos, seq_len)] if kv_caches is None else kv_caches + [(start_pos, seq_len)]
        return logits, hidden, new_caches

    def forward_block(self, block_tokens, start_pos, kv_caches=None, update_cache=False):
        logits, _, caches = self.forward_block_with_hidden(block_tokens, start_pos, kv_caches, update_cache)
        return logits, caches


def test_wfc_verifier_head_roundtrip_and_solver(tmp_path: Path) -> None:
    hidden = torch.randn(2, 4, 8)
    logits = torch.randn(2, 4, 16)
    toks = torch.randint(4, 16, (2, 4))
    feats_2d = extract_verifier_features(hidden, logits, toks, is_masked=torch.zeros((2, 4), dtype=torch.bool))
    feats_1d = extract_verifier_features(hidden[:1], logits[:1], toks[:1], is_masked=torch.zeros(4, dtype=torch.bool))
    assert feats_2d.shape == (2, 4, 8 + EXTRA_FEATURE_DIM)
    assert feats_1d.shape == (1, 4, 8 + EXTRA_FEATURE_DIM)

    head = WFCVerifierHead(d_model=8, hidden_dim=16, dropout=0.0)
    # Force deterministic trigger when hidden[..., 0] is large.
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.net[0].weight[0, 0] = 1.0
        head.net[4].weight[0, 0] = 10.0

    ckpt = head.save(tmp_path / "verifier.pt", metadata={"calibrated_threshold": 0.5})
    loaded, meta = WFCVerifierHead.load(ckpt)
    assert meta["calibrated_threshold"] == 0.5

    mock = _VerifierMockModel()
    solver = WFCSolver(mock, verifier=loaded)
    res = solver.generate(
        prompt_ids=[4, 6],
        num_blocks=1,
        cfg=WFCConfig(strategy="wfc_verifier", temperature=0.0, verifier_threshold=0.5, max_backtracks_per_block=4),
        bos_token_id=1,
        device=torch.device("cpu"),
    )
    assert res.total_backtracks >= 1
    assert mock.cfg.mask_token_id not in res.generated_tokens
    assert any(s.backtracked_positions for s in res.steps)

    # Metrics and threshold calibration sanity.
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    m = binary_classification_metrics(probs, labels, threshold=0.5)
    assert m["auroc"] == 1.0
    assert m["f1"] == 1.0
    tau = calibrate_verifier_threshold(probs, labels)
    assert 0.2 <= tau <= 0.8


def test_hakembench_probe_metrics_and_prompt_modes() -> None:
    mod = _load_module("scripts/run_hakembench_probes.py", "run_hakembench_probes")
    prompt_v1 = mod._build_question_prompt("Durum", "Soru?", ["A", "B"], "choice", "match_v1")
    prompt_opts = mod._build_question_prompt("Durum", "Soru?", ["B", "A"], "choice", "with_options")
    assert "Seçenekler:" not in prompt_v1
    assert "Seçenekler: B | A" in prompt_opts

    rng = np.random.default_rng(0)
    logits = rng.normal(0.0, 2.5, size=(60, 2))
    labels = (logits[:, 1] > logits[:, 0]).astype(np.int64)
    oof_p, mean_t = mod.cross_validated_temp_probs(logits, labels, halves=["public", "private"] * 30)
    assert oof_p.shape == (60, 2)
    assert np.allclose(oof_p.sum(axis=1), 1.0)
    assert mean_t > 0.0

    rec_a = {
        "item_id": "i~0", "base_id": "i", "qid": "q", "half": "public", "track": "t",
        "qtype": "choice", "k": 2, "keys": ["A", "B"], "logits": np.array([1.0, 0.0]),
        "probs": np.array([0.73, 0.27]), "pred_idx": 0, "pred_key": "A",
        "gold_idx": 0, "gold_prob": 0.73, "correct": 1, "gold_dependent": False,
    }
    rec_b = {
        **rec_a, "item_id": "i~1", "logits": np.array([0.0, 1.0]),
        "probs": np.array([0.27, 0.73]), "pred_idx": 1, "pred_key": "B",
        "gold_prob": 0.27, "correct": 0,
    }
    perm_sum = mod.summarize_probe([rec_a, rec_b], probe_name="permutations")
    assert perm_sum["consistency"]["flip_rate"] == 100.0


def test_kaggle_notebook_valid_json_and_python_syntax() -> None:
    nb_path = Path("notebooks/04_kaggle_anj1_1.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{i}.py")
