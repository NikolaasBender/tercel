"""Markdown tables for E01 (baselines) and the E15 quality arms, computed from the run directories.

    uv run python -m tercel.eval.e01_report safim   [--mode infill] [--models ...]
    uv run python -m tercel.eval.e01_report paired  --mode infill --a <model> --b <model>
    uv run python -m tercel.eval.e01_report other   [--models ...]
    uv run python -m tercel.eval.e01_report e15     [--model qwen2.5-coder-0.5b-q4_k_m] [--rings 4 8 16]

Intervals (95%):
* pass@1 and other rates: Wilson score interval per split; the three-split average uses the normal
  approximation with SE = sqrt(sum SE_split^2) / 3.
* paired differences (same items, two models or two ring sizes): mean of per-item differences with its
  paired standard error, ±1.96 SE; the count of discordant items is printed too.
* Real-FIM mean of per-item perplexities: percentile bootstrap over items (2,000 resamples, seed 0),
  because per-item perplexity is heavy-tailed.
Reads only finished outputs: runs/safim/<model>/<mode>/<split>/results.jsonl,
runs/realfim/<model>-baseline/items.jsonl, runs/{ownrepo,abstain}/<model>[-ring<N>]-full/items-<mode>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS = REPO_ROOT / "runs"
MODELS = ["qwen2.5-coder-0.5b-bf16", "qwen2.5-coder-0.5b-q8_0", "qwen2.5-coder-0.5b-q4_k_m", "qwen2.5-coder-1.5b-q4_k_m"]
LABEL = {"qwen2.5-coder-0.5b-bf16": "0.5B bf16", "qwen2.5-coder-0.5b-q8_0": "0.5B Q8_0",
         "qwen2.5-coder-0.5b-q4_k_m": "0.5B Q4_K_M", "qwen2.5-coder-1.5b-q4_k_m": "1.5B Q4_K_M"}
SPLITS = ("block", "control", "api", "block_v2")
PRIMARY = ("block", "control", "api")
Z = 1.96


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.2f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def paired(xs: list[float], ys: list[float]) -> tuple[float, float, int]:
    """Mean of x - y, its paired SE, and the number of items where they differ."""
    d = [x - y for x, y in zip(xs, ys)]
    n = len(d)
    m = sum(d) / n
    se = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n) if n > 1 else 0.0
    return m, se, sum(v != 0 for v in d)


# ------------------------------------------------------------------ SAFIM
def safim_results(model: str, mode: str, split: str) -> dict[str, dict]:
    rows = jsonl(RUNS / "safim" / model / mode / split / "results.jsonl")
    return {r["task_id"]: r for r in rows}


def safim_table(models: list[str], mode: str) -> str:
    from tercel.eval.safim import load_split

    full = {s: len(load_split(s)) for s in SPLITS}
    out = [f"| Model | block | control | api | **avg(b,c,a)** | block_v2 | vscode-post avg |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in models:
        cells, ps, ses, vs = [], {}, {}, []
        for s in SPLITS:
            r = safim_results(m, mode, s)
            n, k = len(r), sum(bool(x["passed"]) for x in r.values())
            if not n:
                cells.append("—")
                continue
            ps[s] = 100 * k / n
            ses[s] = 100 * math.sqrt((k / n) * (1 - k / n) / n)
            star = "" if n == full[s] else f" ({n}/{full[s]})"
            cells.append(pct(k, n) + star)
            if s in PRIMARY and mode == "infill":
                vs.append(100 * sum(bool(x.get("passed_vscode", x["passed"])) for x in r.values()) / n)
        if all(s in ps for s in PRIMARY):
            avg = sum(ps[s] for s in PRIMARY) / 3
            se = math.sqrt(sum(ses[s] ** 2 for s in PRIMARY)) / 3
            cells.insert(3, f"**{avg:.2f} ± {Z * se:.2f}**")
        else:
            cells.insert(3, "—")
        cells.append(f"{sum(vs) / 3:.2f}" if len(vs) == 3 else "—")
        out.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def safim_paired(a: str, b: str, mode: str) -> str:
    out = [f"{LABEL.get(a, a)} − {LABEL.get(b, b)}, mode {mode} (paired over common items):", "",
           "| Split | n | Δ pass@1 (pts) | 95% CI | discordant |", "| --- | --- | --- | --- | --- |"]
    diffs, ses = {}, {}
    for s in SPLITS:
        ra, rb = safim_results(a, mode, s), safim_results(b, mode, s)
        common = sorted(ra.keys() & rb.keys())
        if not common:
            continue
        m, se, disc = paired([float(bool(ra[t]["passed"])) for t in common], [float(bool(rb[t]["passed"])) for t in common])
        diffs[s], ses[s] = 100 * m, 100 * se
        out.append(f"| {s} | {len(common)} | {100 * m:+.2f} | [{100 * (m - Z * se):+.2f}, {100 * (m + Z * se):+.2f}] | {disc} |")
    if all(s in diffs for s in PRIMARY):
        m = sum(diffs[s] for s in PRIMARY) / 3
        se = math.sqrt(sum(ses[s] ** 2 for s in PRIMARY)) / 3
        out.append(f"| **avg(b,c,a)** | | **{m:+.2f}** | [{m - Z * se:+.2f}, {m + Z * se:+.2f}] | |")
    return "\n".join(out)


# ------------------------------------------------------------------ other metrics
def bootstrap_mean(xs: list[float], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(xs)
    ms = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def realfim_cells(model: str) -> list[str]:
    rows = jsonl(RUNS / "realfim" / f"{model}-baseline" / "items.jsonl")
    cells = []
    for split in ("add", "edit"):
        ok = [r for r in rows if r["id"].startswith(split + "/") and "ppl_char" in r]
        if not ok:
            cells.append("—")
            continue
        ppl = [r["ppl_char"] for r in ok]
        lo, hi = bootstrap_mean(ppl)
        pooled = math.exp(-sum(r["logprob"] for r in ok) / sum(r["n_chars"] for r in ok))
        skipped = sum(1 for r in rows if r["id"].startswith(split + "/")) - len(ok)
        cells.append(f"{statistics.fmean(ppl):.3f} [{lo:.3f}, {hi:.3f}]; pooled {pooled:.3f}"
                     + (f"; {skipped} skipped" if skipped else ""))
    return cells


def editor_rows(kind: str, model: str, mode: str, ring: int | None = None) -> list[dict]:
    tag = f"{model}-ring{ring}-full" if ring and ring != 8 else f"{model}-full"
    return jsonl(RUNS / kind / tag / f"items-{mode}.jsonl")


def other_table(models: list[str]) -> str:
    out = ["| Model | Real-FIM add: mean ppl [95% CI]; pooled | Real-FIM edit | Own-repo EM strict, editor | "
           "EM strict, argmax | EM normalized, editor | Suppression, editor | Unwanted, editor (own / public) | "
           "Unwanted, argmax |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in models:
        cells = realfim_cells(m)
        oe, oa = editor_rows("ownrepo", m, "editor"), editor_rows("ownrepo", m, "argmax")
        ae, aa = editor_rows("abstain", m, "editor"), editor_rows("abstain", m, "argmax")
        cells.append(pct(sum(r["em_strict"] for r in oe), len(oe)) if oe else "—")
        cells.append(pct(sum(r["em_strict"] for r in oa), len(oa)) if oa else "—")
        cells.append(pct(sum(r["em_norm"] for r in oe), len(oe)) if oe else "—")
        cells.append(pct(sum(not r["shown_nonempty"] for r in oe), len(oe)) if oe else "—")
        if ae:
            own = [r for r in ae if r["id"].startswith("abs-own/")]
            pub = [r for r in ae if r["id"].startswith("abs-pub/")]
            cells.append(f"{pct(sum(r['shown_nonempty'] for r in ae), len(ae))} "
                         f"({100 * sum(r['shown_nonempty'] for r in own) / len(own):.1f} / "
                         f"{100 * sum(r['shown_nonempty'] for r in pub) / len(pub):.1f})")
        else:
            cells.append("—")
        cells.append(pct(sum(r["shown_nonempty"] for r in aa), len(aa)) if aa else "—")
        out.append(f"| {LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def e15_table(model: str, rings: list[int]) -> str:
    out = [f"{LABEL.get(model, model)}, `editor` mode (`argmax` in brackets where given):", "",
           "| Ring | Own-repo EM strict | EM normalized | Suppression | Unwanted, abstain own | Unwanted, abstain all | "
           "median prompt tokens (own-repo) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    base: dict[str, dict] = {}
    for ring in rings:
        oe, oa = editor_rows("ownrepo", model, "editor", ring), editor_rows("ownrepo", model, "argmax", ring)
        ae = editor_rows("abstain", model, "editor", ring)
        if not oe:
            out.append(f"| {ring} | — | — | — | — | — | — |")
            continue
        own = [r for r in ae if r["id"].startswith("abs-own/")]
        toks = [r["n_prompt"] for r in oe if r.get("n_prompt") is not None]
        out.append(f"| {ring} | {pct(sum(r['em_strict'] for r in oe), len(oe))}"
                   + (f" ({100 * sum(r['em_strict'] for r in oa) / len(oa):.2f})" if oa else "")
                   + f" | {pct(sum(r['em_norm'] for r in oe), len(oe))} | {pct(sum(not r['shown_nonempty'] for r in oe), len(oe))}"
                   + (f" | {pct(sum(r['shown_nonempty'] for r in own), len(own))} | {pct(sum(r['shown_nonempty'] for r in ae), len(ae))}" if ae else " | — | —")
                   + f" | {statistics.median(toks) if toks else '—'} |")
        base[ring] = {"own": {r["id"]: r for r in oe}, "abs": {r["id"]: r for r in own}}
    if 8 in base:
        out += ["", "Paired differences against ring 8 (same items; points, 95% CI, discordant items):", "",
                "| Ring | Δ own-repo EM strict | Δ unwanted (abstain own) |", "| --- | --- | --- |"]
        for ring in rings:
            if ring == 8 or ring not in base:
                continue
            cells = []
            for key, field in (("own", "em_strict"), ("abs", "shown_nonempty")):
                a, b = base[ring][key], base[8][key]
                common = sorted(a.keys() & b.keys())
                if not common:
                    cells.append("—")
                    continue
                m, se, disc = paired([float(bool(a[t][field])) for t in common], [float(bool(b[t][field])) for t in common])
                cells.append(f"{100 * m:+.2f} [{100 * (m - Z * se):+.2f}, {100 * (m + Z * se):+.2f}], {disc} discordant")
            out.append(f"| {ring} − 8 | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["safim", "paired", "other", "e15"])
    ap.add_argument("--mode", default="infill")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--model", default="qwen2.5-coder-0.5b-q4_k_m")
    ap.add_argument("--rings", nargs="+", type=int, default=[4, 8, 16])
    args = ap.parse_args()
    if args.what == "safim":
        print(safim_table(args.models, args.mode))
    elif args.what == "paired":
        print(safim_paired(args.a, args.b, args.mode))
    elif args.what == "other":
        print(other_table(args.models))
    else:
        print(e15_table(args.model, args.rings))


if __name__ == "__main__":
    main()
