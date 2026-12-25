"""Fair evaluation adapter for ufakai/HakemBench (calibrated class probability outputs).

Strictly read-only evaluation adapter: never modifies benchmark items or splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score (lower is better)."""
    n, k = probs.shape
    one_hot = np.eye(k, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE, lower is better)."""
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / max(n, 1)) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


@dataclass
class HakemBenchPrediction:
    item_id: str
    probs: dict[str, float]
    pred_label: str


class HakemBenchAdapter:
    """Score HakemBench items with calibrated probability distributions over option labels.

    Supports both:
    - a ``DecisionHeadModel`` (`ANJ-1-Karar`), or
    - a zero-shot label-scoring function ``score_fn(prompt, options) -> logits``.
    """

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        score_fn: Callable[[str, list[str]], list[float]] | None = None,
        decision_model: torch.nn.Module | None = None,
        temperature: float = 1.0,
        max_len: int = 512,
        pad_id: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        if score_fn is None and decision_model is None:
            raise ValueError("Provide either score_fn or decision_model")
        self.encode_fn = encode_fn
        self.score_fn = score_fn
        self.decision_model = decision_model
        self.temperature = max(temperature, 1e-4)
        self.max_len = max_len
        self.pad_id = pad_id
        self.device = torch.device(device)

    @torch.no_grad()
    def predict_item(self, item_id: str, prompt: str, options: list[str]) -> HakemBenchPrediction:
        if self.score_fn is not None:
            logits = torch.tensor(self.score_fn(prompt, options), dtype=torch.float32)
        else:
            ids = self.encode_fn(prompt)[: self.max_len]
            if not ids:
                ids = [self.pad_id]
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            mask = torch.ones_like(inp)
            logits = self.decision_model(inp, attention_mask=mask)[0, : len(options)].float().cpu()  # type: ignore[misc]

        probs_t = F.softmax(logits / self.temperature, dim=-1)
        probs = {opt: round(float(p.item()), 6) for opt, p in zip(options, probs_t)}
        pred = max(probs.items(), key=lambda kv: kv[1])[0]
        return HakemBenchPrediction(item_id=item_id, probs=probs, pred_label=pred)
