"""Userspace RAM pattern test (non-ECC workstation, see docs/decisions.md D012, D020).

    uv run python scripts/ramtest.py --gb 16 --passes 6 [--json out.json]
    sudo .venv/bin/python scripts/ramtest.py ...      # as root: also report physical addresses

Fills a large uint64 buffer with address-derived and fixed patterns, reads it back, and reports
every mismatching word with the XOR (the flipped bits). As root, each bad word's physical address
is read from /proc/self/pagemap, so failures can be compared across runs, against memtest86+, or
excluded with the kernel's memmap= option. Only memory the OS hands to this process gets tested:
a clean run does not prove the RAM is good, but a dirty run proves it is bad.
"""

import argparse
import json
import os
import struct
import time

import numpy as np

PAGE = os.sysconf("SC_PAGE_SIZE")
PATTERNS = [
    ("addr", lambda i: i * np.uint64(0x9E3779B97F4A7C15)),
    ("~addr", lambda i: ~(i * np.uint64(0x9E3779B97F4A7C15))),
    ("ones", lambda i: np.full(i.shape, 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)),
    ("zeros", lambda i: np.zeros(i.shape, dtype=np.uint64)),
    ("checker", lambda i: np.full(i.shape, 0xAAAAAAAAAAAAAAAA, dtype=np.uint64)),
    ("~checker", lambda i: np.full(i.shape, 0x5555555555555555, dtype=np.uint64)),
]


def physical_address(pagemap, vaddr: int) -> int | None:
    """Physical address of vaddr, or None without CAP_SYS_ADMIN (the kernel then reports PFN 0)."""
    if pagemap is None:
        return None
    pagemap.seek((vaddr // PAGE) * 8)
    (entry,) = struct.unpack("<Q", pagemap.read(8))
    pfn = entry & ((1 << 55) - 1)
    if not entry >> 63 or pfn == 0:
        return None
    return pfn * PAGE + vaddr % PAGE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=16)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--json", help="write a machine-readable summary here")
    ap.add_argument("--max-report", type=int, default=50, help="bad words printed per pass")
    args = ap.parse_args()

    n = int(args.gb * (1 << 30)) // 8
    buf = np.empty(n, dtype=np.uint64)
    base = buf.ctypes.data
    try:
        pagemap = open("/proc/self/pagemap", "rb")
    except OSError:
        pagemap = None
    chunk = 1 << 24
    bad_words: list[dict] = []
    bit_hist = [0] * 64
    t_start = time.time()
    print(f"pid {os.getpid()}: buffer {args.gb} GiB, {n} words, {args.passes} passes, root={os.geteuid() == 0}", flush=True)
    for p in range(args.passes):
        name, f = PATTERNS[p % len(PATTERNS)]
        t0 = time.time()
        for s in range(0, n, chunk):
            i = np.arange(s, min(s + chunk, n), dtype=np.uint64)
            buf[s : s + len(i)] = f(i)
        bad = 0
        for s in range(0, n, chunk):
            i = np.arange(s, min(s + chunk, n), dtype=np.uint64)
            got = buf[s : s + len(i)]
            want = f(i)
            mism = np.nonzero(got != want)[0]
            for k in mism:
                w = s + int(k)
                x = int(got[k]) ^ int(want[k])
                bits = [b for b in range(64) if x >> b & 1]
                for b in bits:
                    bit_hist[b] += 1
                phys = physical_address(pagemap, base + w * 8)
                rec = {"pass": p, "pattern": name, "word": w, "xor": f"0x{x:016x}", "bits": bits,
                       "phys": None if phys is None else f"0x{phys:x}"}
                bad_words.append(rec)
                if bad < args.max_report:
                    where = f"phys {rec['phys']}" if phys is not None else f"offset 0x{w * 8:x}"
                    print(f"  pass {p} {name}: word {w} {where} xor {rec['xor']} bits {bits}", flush=True)
                bad += 1
        print(f"pass {p} {name}: {bad} bad words, {time.time() - t0:.1f}s", flush=True)

    total = len(bad_words)
    lanes = sorted({b // 8 for r in bad_words for b in r["bits"]})
    phys_pages = sorted({int(r["phys"], 16) // PAGE * PAGE for r in bad_words if r["phys"]})
    print(f"TOTAL bad words: {total}", flush=True)
    if total:
        print(f"bits flipped (bit: count): { {b: c for b, c in enumerate(bit_hist) if c} }", flush=True)
        print(f"byte lanes: {lanes}", flush=True)
        if phys_pages:
            print("bad physical pages: " + " ".join(f"0x{a:x}" for a in phys_pages), flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"pid": os.getpid(), "gb": args.gb, "passes": args.passes, "root": os.geteuid() == 0,
                       "seconds": round(time.time() - t_start, 1), "total_bad": total,
                       "bit_hist": {str(b): c for b, c in enumerate(bit_hist) if c}, "byte_lanes": lanes,
                       "bad_phys_pages": [f"0x{a:x}" for a in phys_pages], "bad_words": bad_words[:1000]}, fh, indent=1)
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
