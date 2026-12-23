#!/usr/bin/env python3
"""Hash the full-vocabulary logits of llama-logits-dump per prompt, to show two builds agree bit for bit.

    logits_hash.py run --exe <llama-logits-dump> --gguf <model> --out <hashes.json> [--limit N] -- <llama args>
    logits_hash.py compare <a.json> <b.json>

`run` streams every prompt of the parity prompt file (token ids, configs/parity_prompts.jsonl) through one
llama-logits-dump process over a FIFO and records, per prompt, n_tokens and the sha256 of the raw float32 logits of
every position (constant memory: the logits are hashed while they stream). `compare` reports how many prompts have
identical hashes and exits 1 unless all do. Standard library only, so it also runs on the laptop's plain python3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise RuntimeError(f"short read from llama-logits-dump: {len(buf)} of {n} bytes")
    return buf


def run(args: argparse.Namespace) -> None:
    prompts = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    if args.max_tokens:
        prompts = [p for p in prompts if len(p["token_ids"]) <= args.max_tokens]
    if args.limit:
        prompts = prompts[: args.limit]
    out = {"exe": str(Path(args.exe).resolve()), "gguf": str(Path(args.gguf).resolve()), "llama_args": args.llama_args,
           "prompts_file": str(args.prompts), "max_tokens": args.max_tokens, "limit": args.limit, "prompts": []}
    with tempfile.TemporaryDirectory() as tmp:
        fifo = os.path.join(tmp, "logits")
        os.mkfifo(fifo)
        cmd = [*args.prefix.split(), args.exe, "--logits-out", fifo, "-m", args.gguf, *args.llama_args]
        log = open(args.out + ".log", "w")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log, text=True)
        t0 = time.time()
        with open(fifo, "rb") as f:
            for i, p in enumerate(prompts):
                ids = p["token_ids"]
                proc.stdin.write(" ".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                n_tok, n_vocab = struct.unpack("<ii", _read_exact(f, 8))
                if n_tok != len(ids):
                    raise RuntimeError(f"prompt {i}: {n_tok} positions for {len(ids)} tokens")
                h = hashlib.sha256()
                left = 4 * n_tok * n_vocab
                while left:
                    chunk = f.read(min(left, 1 << 24))
                    if not chunk:
                        raise RuntimeError(f"prompt {i}: logits stream ended early")
                    h.update(chunk)
                    left -= len(chunk)
                out["prompts"].append({"id": p.get("id", i), "n_tokens": n_tok, "n_vocab": n_vocab, "sha256": h.hexdigest()})
                if (i + 1) % 10 == 0:
                    print(f"{i + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)
            proc.stdin.close()
        rc = proc.wait()
        log.close()
        if rc != 0:
            raise RuntimeError(f"llama-logits-dump exited {rc} (log {args.out}.log)")
    out["wall_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out['prompts'])} prompts, {sum(p['n_tokens'] for p in out['prompts'])} positions -> {args.out}")


def compare(args: argparse.Namespace) -> None:
    a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    pa, pb = a["prompts"], b["prompts"]
    n = min(len(pa), len(pb))
    same = [x["id"] == y["id"] and x["n_tokens"] == y["n_tokens"] and x["sha256"] == y["sha256"] for x, y in zip(pa, pb)]
    pos = sum(x["n_tokens"] for x, s in zip(pa, same) if s)
    print(f"{sum(same)}/{n} prompts bit-identical ({pos} positions); a: {len(pa)} prompts, b: {len(pb)} prompts")
    for x, s in zip(pa, same):
        if not s:
            print(f"  differs: {x['id']}")
    sys.exit(0 if all(same) and len(pa) == len(pb) else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True, help="llama-logits-dump binary")
    r.add_argument("--gguf", required=True)
    r.add_argument("--out", required=True, help="hashes JSON (the llama log goes to <out>.log)")
    r.add_argument("--prompts", default=str(ROOT / "configs/parity_prompts.jsonl"))
    r.add_argument("--limit", type=int, default=None, help="first N prompts (after --max-tokens)")
    r.add_argument("--max-tokens", type=int, default=None, help="only prompts of at most this many tokens")
    r.add_argument("--prefix", default="", help="command prefix, e.g. a systemd-run scope")
    r.add_argument("llama_args", nargs="*", help="llama.cpp arguments after --")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
