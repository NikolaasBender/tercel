"""E04 noise floor: how far apart are two *PyTorch* evaluations of the same ternary-v1 model that differ only
in floating-point rounding? Compares the fake-quant reference in float32 against the same model in float64
(per-token activation quantizer on or off), on the first N parity prompts, with the E04 metrics.

If fp32-vs-fp64 already disagrees at the level seen between PyTorch and llama.cpp, the model (not the
runtime) is the problem: tiny rounding differences flip activation-quantizer rounding decisions and the
untrained network amplifies them.

    uv run python scripts/parity_noise_floor.py --limit 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import tercel.student.bitlinear as bl
from tercel.parity import position_metrics, summarize
from tercel.student import load_ternary_v1

ROOT = Path(__file__).resolve().parents[1]


def act_quant_any_dtype(x: torch.Tensor, eps: float = bl.ACT_EPS) -> torch.Tensor:
    """C1 activation quantizer computed in the input's own dtype (fp64 for the high-precision reference)."""
    g = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    return (x * (127.0 / g)).round().clamp(-128.0, 127.0) * (g / 127.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/parity_e04.json")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--export", help="ternary-v1 export dir, relative to the repo root (default: the config's export)")
    ap.add_argument("--tag", default="", help="run-dir tag: runs/parity/noise-floor-<tag>-fp32-vs-fp64-limitN")
    ap.add_argument("--modes", default="per-token,none",
                    help="comma-separated activation-quantizer modes to compare: per-token, none (default both)")
    args = ap.parse_args()
    modes = args.modes.split(",")
    if not modes or set(modes) - {"per-token", "none"}:
        raise SystemExit(f"--modes: expected per-token and/or none, got {args.modes!r}")
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(args.threads)
    prompts = [json.loads(l) for l in (ROOT / cfg["prompts"]).read_text().splitlines()][: args.limit]

    export = ROOT / (args.export or cfg["export"])
    m32 = load_ternary_v1(export, device="cpu", dtype=torch.float32)
    m64 = load_ternary_v1(export, device="cpu", dtype=torch.float64)
    for mod in m64.modules():  # FrozenBitLinear builds W in fp32; make the fp64 model fp64 throughout
        if isinstance(mod, bl.FrozenBitLinear):
            mod.dequantized_weight = (lambda m=mod: m.weight_codes.double() * m.weight_scale.double())

    out = {"modes": modes}
    orig = bl.act_quant_int8
    all_modes = (("per-token", orig, act_quant_any_dtype), ("none", lambda x, eps=0: x, lambda x, eps=0: x))
    for mode, fn32, fn64 in (m for m in all_modes if m[0] in modes):
        per = {k: [] for k in ("kl", "agree", "margin", "test_in_ref_top2", "ref_entropy")}
        for p in prompts:
            ids = torch.tensor([p["token_ids"]])
            with torch.no_grad():
                bl.act_quant_int8 = fn64
                ref = m64(ids).logits[0]
                bl.act_quant_int8 = fn32
                test = m32(ids).logits[0].double()
            m = position_metrics(ref, test)
            for k in per:
                per[k].append(m[k].numpy())
        bl.act_quant_int8 = orig
        arr = {k: np.concatenate(v) for k, v in per.items()}
        out[mode] = summarize(arr["kl"], arr["agree"], arr["margin"], arr["test_in_ref_top2"], arr["ref_entropy"])
        print(mode, json.dumps({k: out[mode][k] for k in ("n_positions", "top1_agreement", "mean_kl", "max_kl")}), flush=True)
    out["export"] = str(export)
    out["n_prompts"] = len(prompts)
    run_dir = ROOT / "runs/parity" / f"noise-floor{'-' + args.tag if args.tag else ''}-fp32-vs-fp64-limit{args.limit}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
