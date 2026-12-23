#!/usr/bin/env python3
"""E17: Markdown tables from the laptop llama-bench runs of scripts/e17_laptop_bench.sh.

    python3 scripts/e17_summarize.py runs/kernel2/e17

One table per thread count: rows are build/model runs, columns are the tests, cells are "mean ± SD" tok/s over the
5 repeats of each round (round 1 / round 2). A last table gives the student-to-Q4_K_M ratios per round.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

RUNS = ["student-old", "student-row", "student-gemm", "q4km-upstream", "q4km-gemm"]
TESTS = [("pp512", "default"), ("pp1024", "default"), ("tg128", "default"), ("pp1024", "ub1024")]


def test_name(r: dict) -> str:
    return f"pp{r['n_prompt']}" if r["n_gen"] == 0 else f"tg{r['n_gen']}"


def main(d: Path) -> None:
    res: dict = defaultdict(dict)  # (run, shape, round) -> {(test, threads): (mean, sd)}
    for f in sorted(d.glob("*.jsonl")):
        name, shape, rnd = f.stem.rsplit("-", 2)
        for line in f.read_text().splitlines():
            r = json.loads(line)
            res[(name, shape, rnd)][(test_name(r), r["n_threads"])] = (r["avg_ts"], r["stddev_ts"])
    for threads in (4, 8):
        print(f"\n**{threads} threads** (tok/s, mean ± SD of 5; round 1 / round 2)\n")
        head = [f"{t}" + (" (ub 1024)" if s == "ub1024" else "") for t, s in TESTS]
        print("| run | " + " | ".join(head) + " |")
        print("| --- |" + " --- |" * len(TESTS))
        for run in RUNS:
            cells = []
            for t, s in TESTS:
                v = [res.get((run, s, f"r{k}"), {}).get((t, threads)) for k in (1, 2)]
                cells.append(" / ".join(f"{x[0]:.1f} ± {x[1]:.1f}" if x else "–" for x in v))
            print(f"| {run} | " + " | ".join(cells) + " |")
    print("\n**student ÷ Q4_K_M (upstream build), same round**\n")
    print("| student build | threads | " + " | ".join(f"{t}" + (" (ub 1024)" if s == "ub1024" else "") for t, s in TESTS) + " |")
    print("| --- | --- |" + " --- |" * len(TESTS))
    for run in ("student-old", "student-row", "student-gemm"):
        for threads in (4, 8):
            cells = []
            for t, s in TESTS:
                rs = []
                for k in (1, 2):
                    a = res.get((run, s, f"r{k}"), {}).get((t, threads))
                    b = res.get(("q4km-upstream", s, f"r{k}"), {}).get((t, threads))
                    if a and b:
                        rs.append(f"{a[0] / b[0]:.2f}")
                cells.append(" / ".join(rs) or "–")
            print(f"| {run.split('-')[1]} | {threads} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
