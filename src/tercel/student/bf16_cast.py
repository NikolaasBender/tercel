"""Directed bf16-cast study (evidence for paper claim C12).

Starting from latent weights W0, apply `steps` directed updates of size `lr` (W_k = W0 + k*lr*d, with a fixed
random sign d per weight, the shape of an Adam update under a consistent gradient sign), then compare:

    direct  = codes(W_k)                 # tercel export: fp32 latent -> codes
    cast    = codes(bf16(W_k))           # onebitllms-style export: cast latent to bf16, then ternarize

Reported per run:
    flipped        share of codes that changed from codes(W0) under the direct export (what training did)
    differ         share of codes where direct != cast (what a bf16-cast export gets wrong)
    reverted       share of the flipped codes that the cast export maps back to codes(W0)

Run on the real model: `uv run python -m tercel.student.bf16_cast --model Qwen/Qwen2.5-Coder-0.5B`.
"""

from __future__ import annotations

import json

import torch

from .bitlinear import ternary_codes_and_scale


def _count(mask: torch.Tensor) -> int:
    """Count True entries two independent ways. torch 2.14.1 CPU `bool.sum()` returned a corrupted count
    (high bits set) about once in 200 calls on a 4864x896 mask on the workstation (worklog 2026-12-20)."""
    a = int(mask.count_nonzero())
    b = int(mask.to(torch.int32).sum(dtype=torch.int64))
    if a != b:
        raise RuntimeError(f"inconsistent counts {a} vs {b}")
    return a


@torch.no_grad()
def directed_update_study(weights: list[torch.Tensor], lr: float, steps: int, seed: int = 0) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = flipped = differ = reverted = 0
    for w0 in weights:
        w0 = w0.float()
        d = (torch.randint(0, 2, w0.shape, generator=g, dtype=torch.int8).to(w0.device) * 2 - 1).float()
        w = w0 + (steps * lr) * d
        c0 = ternary_codes_and_scale(w0)[0]
        direct = ternary_codes_and_scale(w)[0]
        cast = ternary_codes_and_scale(w.to(torch.bfloat16))[0]
        f = direct != c0
        n += w0.numel()
        flipped += _count(f)
        differ += _count(direct != cast)
        reverted += _count(f & (cast == c0))
    return {
        "lr": lr,
        "steps": steps,
        "n_codes": n,
        "flipped": flipped / n,
        "differ": differ / n,
        "reverted_of_flipped": (reverted / flipped) if flipped else None,
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    from transformers import Qwen2ForCausalLM

    from .surgery import ATTN_PROJ, MLP_PROJ

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    ap.add_argument("--lrs", default="1e-6,1e-5,1e-4")
    ap.add_argument("--steps", default="1,10,100,1000")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    m = Qwen2ForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    ws = []
    for layer in m.model.layers:
        ws += [getattr(layer.self_attn, k).weight.detach().to(a.device) for k in ATTN_PROJ]
        ws += [getattr(layer.mlp, k).weight.detach().to(a.device) for k in MLP_PROJ]
    for lr in (float(x) for x in a.lrs.split(",")):
        for s in (int(x) for x in a.steps.split(",")):
            print(json.dumps(directed_update_study(ws, lr, s, a.seed)), flush=True)


if __name__ == "__main__":
    main()
