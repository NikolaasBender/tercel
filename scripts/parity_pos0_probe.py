"""E04 position-0 probe: how sensitive is the C1 forward to rounding where no attention mixing happens?

Runs the first token of the first parity prompt through a ternary-v1 export in fp32 and fp64 (activation quantizer
on, fp64 weights and quantizer as in parity_noise_floor.py), records the int8 codes at every quantization point and
reports where fp32 and fp64 first round a code differently, how many codes differ per point, and KL(fp64 ‖ fp32).
Given llama-logits-dump output for the same single token, it also reports the KL of llama.cpp against both.

    echo 151663 | llama-logits-dump --logits-out pos0.bin -m <gguf> -c 4096 -b 4096 -ub 1024 -t 4 -ctk f32 -ctv f32 -fa off
    uv run python scripts/parity_pos0_probe.py --export checkpoints/e03-student-ternary-v1 --llama pos0.bin
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import tercel.student.bitlinear as bl
from tercel.student import load_ternary_v1

ROOT = Path(__file__).resolve().parents[1]


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    lp, lq = torch.log_softmax(p_logits, -1), torch.log_softmax(q_logits, -1)
    return float((lp.exp() * (lp - lq)).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="checkpoints/e03-student-ternary-v1")
    ap.add_argument("--prompts", default="configs/parity_prompts.jsonl")
    ap.add_argument("--llama", type=Path, default=None, help="llama-logits-dump output for the single first token")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    prompt = json.loads((ROOT / args.prompts).read_text().splitlines()[0])
    ids = torch.tensor([prompt["token_ids"][:1]])

    codes: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"fp32": [], "fp64": []}

    def recording_quantizer(tag: str):
        def fn(x: torch.Tensor, eps: float = bl.ACT_EPS) -> torch.Tensor:  # C1 quantizer in x's dtype
            g = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
            v = x * (127.0 / g)
            q = v.round().clamp(-128.0, 127.0)
            codes[tag].append((q.double().flatten(), (v - v.floor() - 0.5).abs().double().flatten()))
            return q * (g / 127.0)
        return fn

    export = ROOT / args.export
    m32 = load_ternary_v1(export, device="cpu", dtype=torch.float32)
    m64 = load_ternary_v1(export, device="cpu", dtype=torch.float64)
    for mod in m64.modules():
        if isinstance(mod, bl.FrozenBitLinear):
            mod.dequantized_weight = (lambda m=mod: m.weight_codes.double() * m.weight_scale.double())
    orig = bl.act_quant_int8
    with torch.no_grad():
        bl.act_quant_int8 = recording_quantizer("fp32")
        l32 = m32(ids).logits[0, 0].double()
        bl.act_quant_int8 = recording_quantizer("fp64")
        l64 = m64(ids).logits[0, 0].double()
    bl.act_quant_int8 = orig

    n_diff = [int((a[0] != b[0]).sum()) for a, b in zip(codes["fp32"], codes["fp64"])]
    first = next((i for i, n in enumerate(n_diff) if n), None)
    print("token", prompt["token_ids"][0], "quantization points:", len(n_diff), "first with differing codes:", first)
    print("codes differing per point:", n_diff)
    print("min distance to a .5 tie per point (fp64), first 12:", [round(float(c[1].min()), 7) for c in codes["fp64"]][:12])
    print("KL(fp64 || fp32):", kl(l64, l32))
    if args.llama:
        raw = args.llama.read_bytes()
        n_tokens, n_vocab = np.frombuffer(raw[:8], dtype=np.int32)
        ll = torch.from_numpy(np.frombuffer(raw[8:], dtype=np.float32).reshape(n_tokens, n_vocab)[0].copy()).double()
        print("KL(fp32 || llama):", kl(l32, ll), " KL(fp64 || llama):", kl(l64, ll))


if __name__ == "__main__":
    main()
