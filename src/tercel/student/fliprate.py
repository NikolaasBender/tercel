"""Flip-rate tracker: the share of ternary codes that change value between optimizer steps."""

from __future__ import annotations

import torch
from torch import nn

from .bitlinear import BitLinear, ternary_codes_and_scale
from .surgery import bitlinears


class FlipRateTracker:
    """Keeps the int8 codes of every BitLinear (1 byte per ternary weight, ~358 MB for Qwen2.5-0.5B, on the
    weights' device) and, on `update()`, reports how many changed since the previous call.

    Call `update()` right after `optimizer.step()`. Calling it every k steps gives the flip rate over k steps.
    Returns {"flip_rate": total share, "flips": count, "per_module": {name: share}} (per-module only if asked).
    """

    def __init__(self, model: nn.Module, per_module: bool = False) -> None:
        self.modules = [(n, m) for n, m in bitlinears(model) if isinstance(m, BitLinear)]
        if not self.modules:
            raise ValueError("model has no BitLinear layers")
        self.per_module = per_module
        self.prev = {n: self._codes(m) for n, m in self.modules}
        self.total = sum(c.numel() for c in self.prev.values())

    @staticmethod
    def _codes(m: BitLinear) -> torch.Tensor:
        return ternary_codes_and_scale(m.weight)[0].to(torch.int8)

    @torch.no_grad()
    def update(self) -> dict:
        flips = torch.zeros((), dtype=torch.int64, device=self.modules[0][1].weight.device)
        per = {}
        for n, m in self.modules:
            cur = self._codes(m)
            f = (cur != self.prev[n]).count_nonzero()
            flips += f
            if self.per_module:
                per[n] = f.item() / cur.numel()
            self.prev[n] = cur
        nf = int(flips.item())
        out = {"flip_rate": nf / self.total, "flips": nf}
        if self.per_module:
            out["per_module"] = per
        return out
