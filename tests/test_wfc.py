"""Unit tests for Phase 3 WFC solver, backtracking invariants, KV progression, and visualizer."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from anj.inference import WFCConfig, WFCSolver, render_step_rich, render_trace_html
from anj.models import BlockMDLMModel, ModelConfig


@dataclass
class _MockCfg:
    mask_token_id: int = 3
    block_size: int = 4
    vocab_size: int = 16


class _ContradictionMockModel:
    """Deterministic mock model that forces a confidence drop on token 0 after token 1 collapses."""

    def __init__(self) -> None:
        self.cfg = _MockCfg()
        self.cache_commits = 0

    def parameters(self):
        return iter([])

    def forward_block(
        self,
        block_tokens: torch.Tensor,
        start_pos: int,
        kv_caches: list | None = None,
        update_cache: bool = False,
    ) -> tuple[torch.Tensor, list | None]:
        bsz, seq_len = block_tokens.shape
        logits = torch.full((bsz, seq_len, self.cfg.vocab_size), -5.0)
        # Default moderate predictions so masked positions have distinct entropies.
        for pos in range(seq_len):
            logits[:, pos, 5 + pos] = 2.0
            logits[:, pos, 6 + (pos % 4)] = 1.0

        # Step 1: position 0 is very confident about token 5 (lowest entropy).
        if int(block_tokens[0, 0].item()) == self.cfg.mask_token_id:
            logits[:, 0, :] = -10.0
            logits[:, 0, 5] = 10.0
        # Once position 0 is collapsed to 5, position 1 becomes confident about token 9.
        elif int(block_tokens[0, 1].item()) == self.cfg.mask_token_id:
            logits[:, 1, :] = -10.0
            logits[:, 1, 9] = 10.0
            logits[:, 0, 5] = 10.0
        # Once position 1 is ALSO collapsed to 9, contradict token 5 at position 0!
        else:
            logits[:, 0, :] = -10.0
            logits[:, 0, 12] = 10.0  # drops P(token=5) near 0.0 -> triggers backtrack!

        new_caches = kv_caches
        if update_cache:
            self.cache_commits += 1
            new_caches = [(start_pos, seq_len)] if kv_caches is None else kv_caches + [(start_pos, seq_len)]
        return logits, new_caches


@pytest.mark.parametrize("strategy", ["random", "wfc_entropy", "wfc_backtrack"])
def test_wfc_termination_and_kv_progression(strategy: str) -> None:
    cfg = ModelConfig(
        arch="block_mdlm",
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=32,
        block_size=4,
        mask_token_id=3,
    )
    model = BlockMDLMModel(cfg)
    model.eval()
    solver = WFCSolver(model)
    res = solver.generate(
        prompt_ids=[4, 5, 6],
        num_blocks=2,
        cfg=WFCConfig(strategy=strategy, temperature=0.8, top_k=10, backtrack_threshold=0.05, seed=7),
        bos_token_id=1,
    )
    assert res.blocks_generated == 2
    assert len(res.generated_tokens) == 8
    assert cfg.mask_token_id not in res.generated_tokens
    assert res.total_steps >= 8


def test_wfc_backtrack_triggers_and_is_bounded() -> None:
    mock = _ContradictionMockModel()
    solver = WFCSolver(mock)
    cfg = WFCConfig(
        strategy="wfc_backtrack",
        temperature=0.0,
        backtrack_threshold=0.5,
        max_backtracks_per_block=2,
        seed=0,
    )
    res = solver.generate(prompt_ids=[4, 7], num_blocks=1, cfg=cfg, bos_token_id=1, device=torch.device("cpu"))
    assert res.total_backtracks > 0
    assert res.total_backtracks <= cfg.max_backtracks_per_block
    assert mock.cfg.mask_token_id not in res.generated_tokens
    assert mock.cache_commits == 2  # prompt commit + 1 generated block commit
    assert any(step.backtracked_positions for step in res.steps)


def test_visualizer_rich_and_html() -> None:
    mock = _ContradictionMockModel()
    solver = WFCSolver(mock)
    cfg = WFCConfig(
        strategy="wfc_backtrack",
        temperature=0.0,
        backtrack_threshold=0.5,
        max_backtracks_per_block=2,
        seed=0,
    )
    res = solver.generate(prompt_ids=[4, 7], num_blocks=1, cfg=cfg, bos_token_id=1, device=torch.device("cpu"))
    decode_fn = lambda ids: "".join(f"t{i}" for i in ids)

    panel = render_step_rich(res.steps[0], mock.cfg.mask_token_id, decode_fn, strategy=res.strategy)
    assert panel.title is not None and "wfc_backtrack" in str(panel.title)

    html_str = render_trace_html(res, mock.cfg.mask_token_id, decode_fn, max_steps=6)
    assert "wfc_backtrack" in html_str
    assert "#d4a017" in html_str  # yellow backtrack highlight present
