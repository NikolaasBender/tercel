"""Compare two GGUF files tensor by tensor (raw bytes) and key by key (metadata), with gguf-py.

    uv run python scripts/parity_gguf_compare.py A.gguf B.gguf [--json out.json]

Used to check that GGUFs built on different machines (laptop vs workstation) carry the same tensor data
even when their file hashes differ (metadata such as general.name can differ). Exit 0 iff every tensor
has the same name, type, shape and bytes in both files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))  # the pinned upstream gguf-py

from gguf import GGUFReader  # noqa: E402


def field_value(f):
    if not f.types:
        return None
    try:
        v = f.contents()
    except Exception:  # noqa: BLE001 - unusual field layouts: fall back to the raw parts
        v = [bytes(p).hex() for p in f.parts[f.data[0]:]] if f.data else None
    if isinstance(v, list) and len(v) > 8:  # token lists etc.: compare by digest
        return {"len": len(v), "sha256": hashlib.sha256(json.dumps(v, default=str).encode()).hexdigest()}
    return v


def describe(path: Path) -> tuple[dict, dict]:
    r = GGUFReader(path)
    kv = {name: field_value(f) for name, f in r.fields.items() if not name.startswith("GGUF.")}
    tensors = {t.name: {"type": t.tensor_type.name, "shape": [int(x) for x in t.shape],
                        "sha256": hashlib.sha256(bytes(t.data)).hexdigest()} for t in r.tensors}
    return kv, tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    kv_a, t_a = describe(args.a)
    kv_b, t_b = describe(args.b)
    tensor_diffs = []
    for name in sorted(set(t_a) | set(t_b)):
        if t_a.get(name) != t_b.get(name):
            tensor_diffs.append({"tensor": name, "a": t_a.get(name), "b": t_b.get(name)})
    kv_diffs = {k: {"a": kv_a.get(k), "b": kv_b.get(k)} for k in sorted(set(kv_a) | set(kv_b)) if kv_a.get(k) != kv_b.get(k)}
    out = {"a": str(args.a), "b": str(args.b), "n_tensors_a": len(t_a), "n_tensors_b": len(t_b),
           "tensors_identical": not tensor_diffs, "tensor_diffs": tensor_diffs,
           "n_kv_a": len(kv_a), "n_kv_b": len(kv_b), "kv_diffs": kv_diffs,
           "tensor_types": sorted({v["type"] for v in t_a.values()})}
    text = json.dumps(out, indent=2, default=str)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)
    sys.exit(0 if not tensor_diffs else 1)


if __name__ == "__main__":
    main()
