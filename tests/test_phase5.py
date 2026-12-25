"""Unit tests for Phase 5 SFT masking invariants and HakemBench/TR-Eval adapters."""

from __future__ import annotations

import numpy as np
import torch

from anj.eval import HakemBenchAdapter, TREvalAdapter, brier_score, expected_calibration_error
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig
from anj.training.sft import DecisionHeadModel, compute_sft_loss, format_chat_tokens


def test_format_chat_tokens_masks_only_assistant() -> None:
    seq, asst_mask = format_chat_tokens(user_ids=[10, 11], assistant_ids=[20, 21, 22], max_len=16)
    assert len(seq) == 16
    assert len(asst_mask) == 16
    # Prefix: [bos, user, 10, 11, assistant] -> 5 False
    assert asst_mask[:5] == [False] * 5
    # Target: [20, 21, 22, eos] -> 4 True
    assert asst_mask[5:9] == [True] * 4
    # Padding -> False
    assert asst_mask[9:] == [False] * 7


def test_sft_loss_classic_ar_and_block_mdlm() -> None:
    seq, mask = format_chat_tokens(user_ids=[10, 11, 12], assistant_ids=[20, 21, 22, 23], max_len=16)
    inp = torch.tensor([seq, seq], dtype=torch.long)
    asst_mask = torch.tensor([mask, mask], dtype=torch.bool)

    ar = ClassicARModel(ModelConfig(arch="classic_ar", vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32))
    md = BlockMDLMModel(ModelConfig(arch="block_mdlm", vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32, block_size=8))

    l_ar = compute_sft_loss(ar, inp, asst_mask)
    l_md = compute_sft_loss(md, inp, asst_mask)
    assert torch.isfinite(l_ar) and l_ar.item() > 0
    assert torch.isfinite(l_md) and l_md.item() > 0
    l_ar.backward()
    l_md.backward()


def test_hakembench_adapter_and_calibration_metrics() -> None:
    backbone = BlockMDLMModel(ModelConfig(arch="block_mdlm", vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32, block_size=4))
    head = DecisionHeadModel(backbone, d_model=32, num_classes=3)
    adapter = HakemBenchAdapter(encode_fn=lambda s: [4, 5, 6], decision_model=head, temperature=1.0, device="cpu")
    pred = adapter.predict_item("item-1", "Test iddia", ["dogru", "yanlis", "belirsiz"])
    assert abs(sum(pred.probs.values()) - 1.0) < 1e-4
    assert pred.pred_label in pred.probs

    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    assert brier_score(probs, labels) < 0.06
    assert expected_calibration_error(probs, labels) < 0.2


def test_treval_adapter_ar_and_mdlm() -> None:
    enc = lambda s: [4 + (ord(c) % 20) for c in s[:8]]
    dec = lambda ids: "x" * len(ids)

    ar = ClassicARModel(ModelConfig(arch="classic_ar", vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32))
    md = BlockMDLMModel(ModelConfig(arch="block_mdlm", vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32, block_size=4))

    for model in (ar, md):
        adapter = TREvalAdapter(model, enc, dec, device="cpu")
        lp, greedy = adapter.loglikelihood("abc", "def")
        assert lp <= 0.0
        assert isinstance(greedy, bool)
        gen = adapter.generate_until("abc", max_new_tokens=6)
        assert len(gen) == 6
