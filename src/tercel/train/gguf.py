"""bf16 GGUF from a trainer export, with the pinned upstream converter (configs/llama.env, contract C2).

    uv run python -m tercel.train.gguf runs/teacher/e05-lr2e-5/exports/tok50M runs/teacher/e05-lr2e-5/gguf/tok50M-bf16.gguf

Checks (D012/D023/D025 practice, as `tercel.eval.safim_baselines` does for the stock models):
  - the export's SHA256SUMS still verifies;
  - two conversions must produce byte-identical files;
  - every tensor of the GGUF must equal the HF safetensors bit for bit (`compare_with_hf`).
Writes <out>.json (sha256, checks, converter) and <out>.sha256 (`sha256sum -c` format).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from tercel.eval.safim_baselines import compare_with_hf, llama_env
from tercel.train.finetune import REPO_ROOT, git_head, sha256_file

LLAMA = REPO_ROOT / "scripts" / "llama.sh"


def verify_sums(d: Path) -> None:
    for line in (d / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        if sha256_file(d / name.strip()) != h:
            raise SystemExit(f"{d / name}: sha256 mismatch against SHA256SUMS")


def convert_checked(hf_dir: Path, out: Path) -> dict:
    verify_sums(hf_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tries, shas = [out.with_suffix(f".try{i}.gguf") for i in (0, 1)], []
    for t in tries:
        t0 = time.time()
        p = subprocess.run([str(LLAMA), "convert", str(hf_dir), "--outtype", "bf16", "--outfile", str(t)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"convert failed ({p.returncode}): {p.stderr[-2000:]}")
        shas.append(sha256_file(t))
        print(f"convert {t.name}: {shas[-1]} ({time.time() - t0:.0f} s)", flush=True)
    if shas[0] != shas[1]:
        raise SystemExit(f"{out}: two conversions differ ({shas[0]} vs {shas[1]}); kept both tries")
    tries[0].replace(out)
    tries[1].unlink()
    cmp = compare_with_hf(out, hf_dir)
    if not cmp["ok"]:
        raise SystemExit(f"{out}: tensors differ from {hf_dir}: {cmp['mismatches'][:3]}")
    env = llama_env()
    rec = {"gguf": str(out.relative_to(REPO_ROOT)), "sha256": shas[0], "bytes": out.stat().st_size,
           "source": str(hf_dir.relative_to(REPO_ROOT)),
           "source_model_sha256": sha256_file(hf_dir / "model.safetensors"),
           "converter": f"{env['LLAMA_UPSTREAM_DIR']}/convert_hf_to_gguf.py @ {env['LLAMA_UPSTREAM_SHA']}",
           "outtype": "bf16", "double_conversion_identical": True,
           "tensors_checked": cmp["tensors_checked"], "tensors_gguf": cmp["tensors_gguf"], "bitwise_equal_to_hf": True,
           "tercel_commit": git_head(), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    out.with_name(out.name + ".sha256").write_text(f"{shas[0]}  {out.name}\n")
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    rec = convert_checked(a.hf_dir.resolve(), a.out.resolve())
    json.dump(rec, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
