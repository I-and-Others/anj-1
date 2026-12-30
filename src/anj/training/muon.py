"""Muon optimizer (Newton-Schulz orthogonalized momentum on 2D hidden matrices).

Approximates spectral / manifold steepest descent for hidden linear layers while
pairing with AdamW for embeddings, lm_head, and 1D normalization/bias parameters.
Runs Newton-Schulz iterations in FP32 for numerical stability on FP16 GPUs.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonal polar factor of 2D matrix ``grad`` in FP32."""
    assert grad.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x


class Muon(Optimizer):
    """Momentum + Newton-Schulz orthogonalization with AdamW-matched RMS scaling."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 6e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            wd = float(group["weight_decay"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                upd = g.add(buf, alpha=momentum) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                # Match AdamW update RMS (~0.2 * sqrt(max(rows, cols))) so LR stays comparable.
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)

        return loss
