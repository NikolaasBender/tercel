"""Userspace RAM pattern test (non-ECC workstation, see docs/decisions.md D012).

    uv run python scripts/ramtest.py --gb 16 --passes 6

Fills a large uint64 buffer with address-derived patterns, reads them back, and reports every
mismatching word with the XOR (which bits flipped). This can only test memory the OS hands out,
so a clean result does not prove the RAM is good; a dirty one proves it is bad.
"""

import argparse
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, default=16)
ap.add_argument("--passes", type=int, default=6)
args = ap.parse_args()

n = int(args.gb * (1 << 30)) // 8
buf = np.empty(n, dtype=np.uint64)
idx_chunk = 1 << 24
total_bad = 0
patterns = [
    ("addr", lambda i: i * np.uint64(0x9E3779B97F4A7C15)),
    ("~addr", lambda i: ~(i * np.uint64(0x9E3779B97F4A7C15))),
    ("ones", lambda i: np.full(i.shape, 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)),
    ("zeros", lambda i: np.zeros(i.shape, dtype=np.uint64)),
    ("checker", lambda i: np.full(i.shape, 0xAAAAAAAAAAAAAAAA, dtype=np.uint64)),
    ("~checker", lambda i: np.full(i.shape, 0x5555555555555555, dtype=np.uint64)),
]
print(f"buffer {args.gb} GiB, {n} words, {args.passes} passes", flush=True)
for p in range(args.passes):
    name, f = patterns[p % len(patterns)]
    t0 = time.time()
    for s in range(0, n, idx_chunk):
        i = np.arange(s, min(s + idx_chunk, n), dtype=np.uint64)
        buf[s : s + len(i)] = f(i)
    bad = 0
    for s in range(0, n, idx_chunk):
        i = np.arange(s, min(s + idx_chunk, n), dtype=np.uint64)
        got = buf[s : s + len(i)]
        want = f(i)
        mism = np.nonzero(got != want)[0]
        for k in mism[:20]:
            x = int(got[k]) ^ int(want[k])
            bits = [b for b in range(64) if x >> b & 1]
            print(f"  pass {p} {name}: word {s + k} offset 0x{(s + k) * 8:x} xor 0x{x:016x} bits {bits}", flush=True)
        bad += len(mism)
    total_bad += bad
    print(f"pass {p} {name}: {bad} bad words, {time.time() - t0:.1f}s", flush=True)
print(f"TOTAL bad words: {total_bad}", flush=True)
