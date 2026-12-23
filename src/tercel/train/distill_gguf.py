"""Student GGUF from a `ternary-v1` export, with the fork's converter (D013: TQ2_0 + Q2_0 ternary linears, per-tensor
F32 scales, Q8_0 tied embedding, F32 norms/biases/SubLN), as E04/E16 produced `checkpoints/gguf/e16-*`.

    uv run python -m tercel.train.distill_gguf <export dir> <out.gguf> [-- <extra converter args>]

Checks (D012/D025 practice, as `tercel.train.gguf` does for bf16 teachers):
  - the export's SHA256SUMS still verifies;
  - two conversions must produce byte-identical files;
  - every tensor of the GGUF is compared with the export (`--check`, run with the fork's gguf-py, since the venv's
    gguf package cannot read Q2_0): ternary weights dequantize to exactly the exported codes; scales, norms,
    biases and SubLN weights are bitwise equal; the Q8_0 embedding is byte-identical to gguf-py's Q8_0 quantization
    of the exported fp32 embedding (gguf-py matches ggml-quants.c bit for bit); its max abs error is recorded.
Writes <out>.json (sha256, checks, converter) and <out>.sha256 (`sha256sum -c` format, also what scripts/parity.py's
`ensure_gguf` accepts as an existing verified conversion).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tercel.train.finetune import REPO_ROOT, git_head, sha256_file
from tercel.train.gguf import verify_sums

LLAMA = REPO_ROOT / "scripts" / "llama.sh"
DEFAULT_ARGS = ("--outtype", "tq2_0")  # embedding defaults to Q8_0 for ternary-v1 exports in the fork converter

_LIN = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down"}
_PLAIN = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
          "self_attn.sub_norm.weight": "attn_sub_norm.weight", "mlp.sub_norm.weight": "ffn_sub_norm.weight",
          "self_attn.q_proj.bias": "attn_q.bias", "self_attn.k_proj.bias": "attn_k.bias",
          "self_attn.v_proj.bias": "attn_v.bias"}


def gguf_name(key: str) -> tuple[str, str]:
    """(GGUF tensor name, kind) for a ternary-v1 tensor; kind in codes | scale | f32 | embedding."""
    if key == "model.embed_tokens.weight":
        return "token_embd.weight", "embedding"
    if key == "model.norm.weight":
        return "output_norm.weight", "f32"
    _, _, i, rest = key.split(".", 3)  # model.layers.<i>.<rest>
    for hf, gg in _LIN.items():
        if rest == f"{hf}.weight_codes":
            return f"blk.{i}.{gg}.weight", "codes"
        if rest == f"{hf}.weight_scale":
            return f"blk.{i}.{gg}.scale", "scale"
    return f"blk.{i}.{_PLAIN[rest]}", "f32"


def check_against_export(gguf_path: Path, export: Path) -> dict:
    """Compare every GGUF tensor with the export (needs the fork's gguf-py first on sys.path)."""
    import gguf
    import numpy as np
    from gguf import GGMLQuantizationType as Q
    from gguf import quants
    if "llama.cpp-tercel" not in gguf.__file__:
        raise RuntimeError(f"gguf imported from {gguf.__file__}, not the fork's gguf-py")
    from safetensors.numpy import load_file

    reader = gguf.GGUFReader(gguf_path)
    gg = {t.name: t for t in reader.tensors}
    sd = load_file(str(export / "model.safetensors"))
    bad, kinds, emb_err = [], {}, None
    seen = set()
    for key in sorted(sd):
        name, kind = gguf_name(key)
        kinds[kind] = kinds.get(kind, 0) + 1
        t = gg.get(name)
        if t is None:
            bad.append({"tensor": key, "problem": f"no GGUF tensor {name}"})
            continue
        seen.add(name)
        ref = sd[key]
        if kind == "codes":
            if t.tensor_type not in (Q.TQ2_0, Q.Q2_0):
                bad.append({"tensor": key, "problem": f"type {t.tensor_type.name}"})
                continue
            d = quants.dequantize(t.data, t.tensor_type)
            ok = d.shape == ref.shape and np.array_equal(d, ref.astype(np.float32))
        elif kind in ("scale", "f32"):
            ok = t.tensor_type == Q.F32 and np.array_equal(
                np.asarray(t.data, dtype=np.float32).reshape(-1).view(np.uint32),
                ref.astype(np.float32).reshape(-1).view(np.uint32))
        else:  # Q8_0 embedding: bytes must equal gguf-py's (= ggml-quants.c's) quantization of the fp32 export
            if t.tensor_type != Q.Q8_0:
                bad.append({"tensor": key, "problem": f"embedding type {t.tensor_type.name}, expected Q8_0"})
                continue
            d = quants.dequantize(t.data, t.tensor_type)
            r = ref.astype(np.float32)
            emb_err = float(np.abs(d - r).max())
            ok = d.shape == ref.shape and np.array_equal(np.asarray(t.data), quants.quantize(r, Q.Q8_0))
        if not ok:
            bad.append({"tensor": key, "gguf_tensor": name, "kind": kind, "problem": "values differ"})
    extra = sorted(set(gg) - seen)
    if extra:
        bad.append({"problem": "GGUF tensors not in the export", "tensors": extra[:8]})
    flag = reader.fields.get("qwen2.activation_int8_per_token")
    if flag is None or not bool(flag.parts[-1][0]):
        bad.append({"problem": "qwen2.activation_int8_per_token missing or false"})
    return {"tensors_export": len(sd), "tensors_gguf": len(gg), "kinds": kinds,
            "embedding_q8_0_max_abs_err": emb_err, "mismatches": bad, "ok": not bad}


def convert_checked(export: Path, out: Path, args: list[str] | tuple[str, ...] = DEFAULT_ARGS) -> dict:
    verify_sums(export)
    out.parent.mkdir(parents=True, exist_ok=True)
    tries, shas = [out.with_name(f"{out.stem}.try{i}.gguf") for i in (0, 1)], []
    t0 = time.time()
    for t in tries:
        p = subprocess.run([str(LLAMA), "--tree", "tercel", "convert", str(export), *args, "--outfile", str(t)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"convert failed ({p.returncode}): {p.stderr[-2000:]}")
        shas.append(sha256_file(t))
    if shas[0] != shas[1]:
        raise RuntimeError(f"{out}: two conversions differ ({shas[0]} vs {shas[1]}); kept both tries")
    tries[0].replace(out)
    tries[1].unlink()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(REPO_ROOT / "third_party/llama.cpp-tercel/gguf-py"), os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, "-m", "tercel.train.distill_gguf", "--check", str(export), str(out)],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"{out}: tensor check failed to run: {p.stderr[-2000:]}")
    cmp = json.loads(p.stdout)
    if not cmp["ok"]:
        raise RuntimeError(f"{out}: GGUF differs from {export}: {cmp['mismatches'][:3]}")
    fork = subprocess.run(["git", "-C", str(REPO_ROOT / "third_party/llama.cpp-tercel"), "rev-parse", "--short=9",
                           "HEAD"], capture_output=True, text=True).stdout.strip()
    rel = lambda p: str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)  # noqa: E731
    rec = {"gguf": rel(out), "sha256": shas[0], "bytes": out.stat().st_size, "source": rel(export),
           "source_model_sha256": sha256_file(export / "model.safetensors"),
           "converter": f"third_party/llama.cpp-tercel/convert_hf_to_gguf.py @ {fork}", "args": list(args),
           "double_conversion_identical": True, "check": cmp, "seconds": round(time.time() - t0, 1),
           "tercel_commit": git_head(), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    out.with_name(out.name + ".sha256").write_text(f"{shas[0]}  {out.name}\n")
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", action="store_true", help="only compare an existing GGUF with the export (JSON)")
    ap.add_argument("extra", nargs="*", help="converter args after --, default: --outtype tq2_0")
    a = ap.parse_args(argv)
    if a.check:
        json.dump(check_against_export(a.out.resolve(), a.export.resolve()), sys.stdout)
        return
    rec = convert_checked(a.export.resolve(), a.out.resolve(), a.extra or DEFAULT_ARGS)
    json.dump(rec, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
