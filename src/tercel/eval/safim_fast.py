"""SAFIM fast-eval subset: build it, and check how well it tracks the full benchmark.

    uv run python -m tercel.eval.safim_fast make      # writes configs/fast_eval_safim.json
    uv run python -m tercel.eval.safim_fast track --mode infill --models qwen2.5-coder-0.5b-bf16 ...

Design (fixed before any model was scored on it): stratified by split and language, seed 20261220.
The primary metric averages block, control and api with equal weight, so those splits get
roughly equal sample sizes: block 300, control 300, and all 310 api items (api is cheap: no
execution). block_v2 gets 150. Within a split, items are allocated to languages in proportion to
the split's language mix (largest remainder), then drawn uniformly without replacement.

Running the subset: ``python -m tercel.eval.safim run --ids configs/fast_eval_safim.json ...``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

from tercel.eval.client import REPO_ROOT
from tercel.eval.safim import (PRIMARY_SPLITS, RUNS_DIR, SAFIM_DATASET, SAFIM_DATASET_REVISION, SPLITS, load_split,
                               read_jsonl)

CONFIG = REPO_ROOT / "configs" / "fast_eval_safim.json"
SEED = 20261220
SIZES = {"block": 300, "control": 300, "api": 310, "block_v2": 150}


def allocate(counts: Counter, n: int) -> dict[str, int]:
    total = sum(counts.values())
    quotas = {k: n * v / total for k, v in counts.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (alloc[k] - quotas[k], k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def make() -> None:
    ids, strata = {}, {}
    for split in SPLITS:
        problems = load_split(split)
        by_lang: dict[str, list[str]] = {}
        for p in problems:
            by_lang.setdefault(p["lang"], []).append(p["task_id"])
        n = min(SIZES[split], len(problems))
        alloc = allocate(Counter({k: len(v) for k, v in by_lang.items()}), n)
        rng = random.Random(f"{SEED}-{split}")
        chosen = []
        for lang in sorted(by_lang):
            chosen += rng.sample(sorted(by_lang[lang]), alloc[lang])
        ids[split] = sorted(chosen)
        strata[split] = {lang: {"population": len(by_lang[lang]), "sampled": alloc[lang]} for lang in sorted(by_lang)}
    cfg = {
        "name": "fast_eval_safim",
        "description": "SAFIM fast-eval subset, stratified by split and language (see src/tercel/eval/safim_fast.py)",
        "dataset": SAFIM_DATASET,
        "dataset_revision": SAFIM_DATASET_REVISION,
        "seed": SEED,
        "sizes": {s: len(v) for s, v in ids.items()},
        "total": sum(len(v) for v in ids.values()),
        "strata": strata,
        "ids": ids,
    }
    CONFIG.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"wrote {CONFIG}: {cfg['sizes']} total {cfg['total']}")


def weighted_score(results: dict[str, bool], langs: dict[str, str], ids: list[str], strata: dict) -> tuple[float, float]:
    """Stratified estimate of the full-split pass@1 from the subset, and its standard error.

    Each language stratum is weighted by its population share; the SE uses the finite-population
    correction. With proportional allocation the weighted and plain means are almost equal.
    """
    N = sum(s["population"] for s in strata.values())
    est, var = 0.0, 0.0
    by_lang: dict[str, list[bool]] = {}
    for t in ids:
        by_lang.setdefault(langs[t], []).append(results[t])
    for lang, s in strata.items():
        xs = by_lang.get(lang, [])
        if not xs:
            continue
        w = s["population"] / N
        p = sum(xs) / len(xs)
        est += w * p
        n_h, N_h = len(xs), s["population"]
        if n_h > 1:
            s2 = p * (1 - p) * n_h / (n_h - 1)
            var += w * w * (1 - n_h / N_h) * s2 / n_h
    return 100 * est, 100 * math.sqrt(var)


def track(models: list[str], mode: str, out: Path | None) -> None:
    cfg = json.loads(CONFIG.read_text())
    rows = []
    for model in models:
        row = {"model": model}
        for split in SPLITS:
            res = {r["task_id"]: r for r in read_jsonl(RUNS_DIR / model / mode / split / "results.jsonl")}
            langs = {t: r["lang"] for t, r in res.items()}
            full_n = len(load_split(split))
            if len(res) < full_n:
                row[split] = None
                continue
            passed = {t: bool(r["passed"]) for t, r in res.items()}
            full = 100 * sum(passed.values()) / len(passed)
            fast, se = weighted_score(passed, langs, cfg["ids"][split], cfg["strata"][split])
            row[split] = {"full": full, "fast": fast, "se": se, "diff": fast - full, "z": (fast - full) / se if se else 0.0}
        if all(row.get(s) for s in PRIMARY_SPLITS):
            full = sum(row[s]["full"] for s in PRIMARY_SPLITS) / 3
            fast = sum(row[s]["fast"] for s in PRIMARY_SPLITS) / 3
            se = math.sqrt(sum(row[s]["se"] ** 2 for s in PRIMARY_SPLITS)) / 3
            row["avg"] = {"full": full, "fast": fast, "se": se, "diff": fast - full, "z": (fast - full) / se if se else 0.0}
        rows.append(row)

    cols = list(SPLITS) + ["avg"]
    print(f"mode={mode}; cells: full / fast ± SE (fast − full)")
    print("model".ljust(28) + "".join(c.rjust(30) for c in cols))
    for row in rows:
        cells = []
        for c in cols:
            v = row.get(c)
            cells.append("—".rjust(30) if not v else f"{v['full']:.2f} / {v['fast']:.2f}±{v['se']:.2f} ({v['diff']:+.2f})".rjust(30))
        print(row["model"].ljust(28) + "".join(cells))

    # Paired model differences: does the subset reproduce the full-benchmark gaps between models?
    pairs = []
    done = [r for r in rows if r.get("avg")]
    for i in range(len(done)):
        for j in range(i + 1, len(done)):
            a, b = done[i], done[j]
            pairs.append({
                "a": a["model"], "b": b["model"],
                "full_gap": a["avg"]["full"] - b["avg"]["full"],
                "fast_gap": a["avg"]["fast"] - b["avg"]["fast"],
            })
    for p in pairs:
        print(f"gap {p['a']} − {p['b']}: full {p['full_gap']:+.2f}, fast {p['fast_gap']:+.2f}")
    if out:
        out.write_text(json.dumps({"mode": mode, "rows": rows, "pairs": pairs}, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "track"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--mode", default="infill")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "make":
        make()
    else:
        track(args.models, args.mode, args.out)


if __name__ == "__main__":
    main()
