"""E04 regression: the tercel fork must give bit-identical logits to unpatched upstream on a stock model.

Builds `llama-logits-dump` from the fork's source against the *upstream* tree's CPU libraries (the tool only
uses llama.h and common, so the same source compiles against both), then streams every parity prompt through
both binaries on the same GGUF with the same flags and compares the float32 logits bit for bit.

    uv run python scripts/parity_regression.py --gguf checkpoints/gguf/qwen2.5-coder-0.5b-f32.gguf

Writes runs/parity/regression[-limitN]/summary.json.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from tercel.parity import LlamaLogits

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/llama.cpp"
FORK = ROOT / "third_party/llama.cpp-tercel"
UPSTREAM_DUMP = ROOT / "runs/parity/bin/llama-logits-dump-upstream-cpu"


def build_upstream_dump() -> None:
    UPSTREAM_DUMP.parent.mkdir(parents=True, exist_ok=True)
    lib = UPSTREAM / "build-cpu/bin"
    subprocess.run(["g++", "-O2", "-std=c++17", str(FORK / "examples/logits-dump/logits-dump.cpp"),
                    f"-I{UPSTREAM}/include", f"-I{UPSTREAM}/common", f"-I{UPSTREAM}/ggml/include", f"-I{UPSTREAM}/vendor",
                    f"-L{lib}", "-lllama-common", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{lib}",
                    "-o", str(UPSTREAM_DUMP)], check=True)


def git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


def direct_sha256(path: Path) -> str:
    """sha256 of the bytes on disk, read with O_DIRECT (bypasses the page cache, D012)."""
    out = subprocess.run(f"dd if='{path}' iflag=direct bs=4M status=none | sha256sum", shell=True, check=True,
                         capture_output=True, text=True).stdout
    return out.split()[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/parity_e04.json")
    ap.add_argument("--gguf", type=Path, required=True, help="stock Qwen2.5-Coder-0.5B GGUF (any type)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="override the config's llama threads (recorded)")
    ap.add_argument("--fork-dir", type=Path, default=FORK,
                    help="fork checkout whose build-cpu/bin/llama-logits-dump is tested (default: the fork worktree)")
    ap.add_argument("--run-suffix", default="", help="appended to the run directory name (keeps other runs' results)")
    ap.add_argument("--llama-prefix", default="",
                    help="command prepended to both llama.cpp processes, e.g. a memory-capped systemd scope (shell-split)")
    args = ap.parse_args()
    fork_dir = args.fork_dir.resolve()
    cfg = json.loads(args.config.read_text())
    lc = {**cfg["llama"], **({"threads": args.threads} if args.threads else {})}
    prompts = [json.loads(l) for l in (ROOT / cfg["prompts"]).read_text().splitlines()]
    if args.limit:
        prompts = prompts[: args.limit]
    gguf_sha = direct_sha256(args.gguf)
    sha_file = args.gguf.with_name(args.gguf.name + ".sha256")
    if sha_file.exists() and sha_file.read_text().split()[0] != gguf_sha:
        raise RuntimeError(f"{args.gguf}: on-disk sha256 {gguf_sha} != recorded {sha_file.read_text().split()[0]}")
    build_upstream_dump()
    run_dir = ROOT / "runs/parity" / ("regression" + (f"-limit{args.limit}" if args.limit else "") + args.run_suffix)
    run_dir.mkdir(parents=True, exist_ok=True)

    common = dict(ctx=lc["ctx"], batch=lc["batch"], ubatch=lc["ubatch"], threads=lc["threads"],
                  extra_args=["-ctk", lc["cache_type"], "-ctv", lc["cache_type"], "-fa", lc["flash_attn"]])
    n_pos = n_equal_pos = 0
    max_abs = 0.0
    differing: list[str] = []
    t0 = time.time()
    prefix = shlex.split(args.llama_prefix)
    with LlamaLogits(args.gguf, exe=prefix + [str(UPSTREAM_DUMP)], log_path=run_dir / "upstream.log", **common) as up, \
         LlamaLogits(args.gguf, exe=prefix + [str(fork_dir / "build-cpu/bin/llama-logits-dump")], log_path=run_dir / "fork.log",
                     **common) as fork:
        for p in prompts:
            a, b = up(p["token_ids"]), fork(p["token_ids"])
            eq_rows = (a.view(np.uint32) == b.view(np.uint32)).all(axis=1)
            n_pos += len(eq_rows)
            n_equal_pos += int(eq_rows.sum())
            if not eq_rows.all():
                differing.append(p["id"])
                max_abs = max(max_abs, float(np.abs(a - b).max()))
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gguf": str(args.gguf), "n_prompts": len(prompts), "n_positions": n_pos,
        "n_positions_bit_identical": n_equal_pos, "prompts_with_differences": differing, "max_abs_diff": max_abs,
        "pass": n_equal_pos == n_pos,
        "upstream_commit": git(UPSTREAM, "rev-parse", "HEAD"), "fork_dir": str(fork_dir),
        "fork_commit": git(fork_dir, "rev-parse", "HEAD"), "fork_tree": git(fork_dir, "rev-parse", "HEAD^{tree}"),
        "fork_tree_dirty": bool(git(fork_dir, "status", "--porcelain", "--untracked-files=no")),
        "llama": lc, "llama_prefix": args.llama_prefix, "wall_s": round(time.time() - t0, 1),
        "gguf_sha256": gguf_sha, "gguf_sha256_on_disk_after_run": direct_sha256(args.gguf),
        "upstream_dump_sha256": direct_sha256(UPSTREAM_DUMP),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
