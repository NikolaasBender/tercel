"""BitLinear: ternary weights (per-tensor absmean) and int8 activations (per-token absmax).

Formulas (contract C1, `docs/student.md`):

    scale  = max(mean(|W|), 1e-5)                    # fp32, per tensor
    codes  = clamp(round(W / scale), -1, 1)          # computed from the fp32 latent, never via bf16
    W_q    = scale * codes

    g      = max(max_j |x_j|, 1e-5)                  # per token (last dim), fp32
    x_q    = clamp(round(x * 127 / g), -128, 127) * g / 127

    y      = x_q @ W_q^T + b

Both quantizers use a straight-through estimator: forward returns the quantized value, backward passes
the gradient through unchanged. They are custom autograd functions rather than the `x + (q - x).detach()`
idiom, so the forward value is exactly `q` (bitwise) and nothing extra is kept for backward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

WEIGHT_EPS = 1e-5
ACT_EPS = 1e-5


# --------------------------------------------------------------------------- quantizers


@torch.no_grad()
def ternary_codes_and_scale(w: torch.Tensor, eps: float = WEIGHT_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (codes, scale) for a weight tensor. codes is float32 in {-1,0,+1}; scale is a 0-dim fp32 tensor.

    The input is upcast to fp32 (exact for any narrower float); it is never downcast.
    """
    w = w.float()
    scale = w.abs().mean().clamp(min=eps)
    codes = (w / scale).round().clamp(-1.0, 1.0)
    return codes, scale


class _TernarySTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        codes, scale = ternary_codes_and_scale(w)
        return codes * scale

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad


def act_quant_int8(x: torch.Tensor, eps: float = ACT_EPS) -> torch.Tensor:
    """Per-token absmax int8 fake quantization, computed in fp32, returned in x.dtype."""
    xf = x.float()
    g = xf.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    q = (xf * (127.0 / g)).round().clamp(-128.0, 127.0)
    return (q * (g / 127.0)).to(x.dtype)


class _ActQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return act_quant_int8(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad


def ternary_ste(w: torch.Tensor) -> torch.Tensor:
    return _TernarySTE.apply(w)


def act_quant_ste(x: torch.Tensor) -> torch.Tensor:
    return _ActQuantSTE.apply(x)


# --------------------------------------------------------------------------- 2-bit packing


def pack_ternary(codes: torch.Tensor) -> torch.Tensor:
    """Pack codes in {-1,0,+1} into uint8, four 2-bit fields per byte (value+1, little end first).

    The flattened length must be a multiple of 4. Layout: byte k holds elements 4k..4k+3 at bit offsets 0,2,4,6.
    """
    flat = codes.reshape(-1).to(torch.int16)
    if flat.numel() % 4:
        raise ValueError(f"numel {flat.numel()} is not a multiple of 4")
    if bool(((flat < -1) | (flat > 1)).any()):
        raise ValueError("codes must be in {-1, 0, +1}")
    u = (flat + 1).to(torch.uint8).view(-1, 4)
    return u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)


def unpack_ternary(packed: torch.Tensor, shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    """Inverse of `pack_ternary`; returns int8 codes of the given shape."""
    p = packed.to(torch.uint8).view(-1, 1)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=p.device)
    u = (p >> shifts) & 3
    return (u.to(torch.int8) - 1).reshape(shape)


# --------------------------------------------------------------------------- modules


class _PreNormMixin:
    """Optional SubLN applied to the input before activation quantization.

    The norm module is registered on the *parent* (`self_attn.sub_norm`, `mlp.sub_norm`) so state-dict names
    match contract C1; the linear only keeps an unregistered reference to it.
    """

    pre_norm: nn.Module | None

    def set_pre_norm(self, norm: nn.Module | None) -> None:
        object.__setattr__(self, "pre_norm", norm)

    def _maybe_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.pre_norm is None else self.pre_norm(x)


def _linear(xq: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if not torch.is_autocast_enabled(xq.device.type):
        w = w.to(xq.dtype)
        bias = None if bias is None else bias.to(xq.dtype)
    return F.linear(xq, w, bias)


class BitLinear(nn.Module, _PreNormMixin):
    """Trainable ternary linear layer with fp32 latent weights."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=torch.float32)) if bias else None
        self.set_pre_norm(None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "BitLinear":
        m = cls(linear.in_features, linear.out_features, bias=linear.bias is not None, device=linear.weight.device)
        with torch.no_grad():
            m.weight.copy_(linear.weight.float())
            if linear.bias is not None:
                m.bias = nn.Parameter(linear.bias.detach().clone())  # keeps the caller's bias dtype
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._maybe_norm(x)
        return _linear(act_quant_ste(x), ternary_ste(self.weight), self.bias)

    @torch.no_grad()
    def codes_and_scale(self) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scale = ternary_codes_and_scale(self.weight)
        return codes.to(torch.int8), scale

    def extra_repr(self) -> str:
        sub = ", pre_norm=SubLN" if self.pre_norm is not None else ""
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}{sub}"


class FrozenBitLinear(nn.Module, _PreNormMixin):
    """Inference-only ternary linear built from stored codes and scale (contract C1 tensor names).

    Forward is bitwise identical to `BitLinear` whose latent produced these codes: both compute
    `codes.float() * scale` in fp32 and the same activation quantizer.
    """

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.out_features, self.in_features = codes.shape
        self.register_buffer("weight_codes", codes.to(torch.int8))
        self.register_buffer("weight_scale", scale.to(torch.float32).reshape(()))
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.set_pre_norm(None)

    def dequantized_weight(self) -> torch.Tensor:
        return self.weight_codes.float() * self.weight_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._maybe_norm(x)
        return _linear(act_quant_int8(x), self.dequantized_weight(), self.bias)

    def extra_repr(self) -> str:
        sub = ", pre_norm=SubLN" if self.pre_norm is not None else ""
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}{sub} (frozen ternary)"
