"""Paired comparisons of a candidate against a reference model on the same eval items (E05/E06, D031).

    uv run python -m tercel.train.compare --a teacher-e05-lr2e-5 --b qwen2.5-coder-0.5b-bf16 \
        [--safim-ids configs/fast_eval_safim.json] [--modes infill standard] [--json out.json]

For each metric the items common to both runs are paired (restricted to `--safim-ids` for SAFIM):

- SAFIM pass@1 per split and the block/control/api average: Δ (points), paired SE, discordant items;
  the average's SE = √(Σ SE²)/3, as in `tercel.eval.e01_report`.
- own-repo EM strict (`editor`, then `argmax` if present) and suppression; abstain unwanted rate (editor):
  runs/{ownrepo,abstain}/<name>-full/items-<mode>.jsonl.
- Real-FIM mean char-level perplexity per split (add, edit): runs/realfim/<name>-<subset>/items.jsonl.
Missing runs are skipped. Intervals are Δ ± 1.96·SE.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tercel.eval.e01_report import jsonl, paired
from tercel.train.finetune import REPO_ROOT

RUNS = REPO_ROOT / "runs"
SPLITS = ("block", "control", "api", "block_v2")
PRIMARY = ("block", "control", "api")
Z = 1.96


def _cell(name: str, n: int, d: float, se: float, disc: int | None = None, a: float | None = None,
          b: float | None = None) -> dict:
    return {"metric": name, "n": n, "a": a, "b": b, "diff": d, "se": se, "lo": d - Z * se, "hi": d + Z * se,
            "discordant": disc}


def safim(a: str, b: str, mode: str, ids: dict | None) -> list[dict]:
    out, diffs, ses = [], {}, {}
    for s in SPLITS:
        ra = {r["task_id"]: r for r in jsonl(RUNS / "safim" / a / mode / s / "results.jsonl")}
        rb = {r["task_id"]: r for r in jsonl(RUNS / "safim" / b / mode / s / "results.jsonl")}
        common = sorted(ra.keys() & rb.keys() & (set(ids[s]) if ids else ra.keys()))
        if ids and len(common) != len(ids[s]):
            continue  # incomplete run
        if not common:
            continue
        xa = [float(bool(ra[t]["passed"])) for t in common]
        xb = [float(bool(rb[t]["passed"])) for t in common]
        m, se, disc = paired(xa, xb)
        diffs[s], ses[s] = 100 * m, 100 * se
        out.append(_cell(f"safim/{mode}/{s}", len(common), 100 * m, 100 * se, disc, 100 * sum(xa) / len(xa),
                         100 * sum(xb) / len(xb)))
    if all(s in diffs for s in PRIMARY):
        pa = sum(c["a"] for c in out if c["metric"].split("/")[-1] in PRIMARY) / 3
        pb = sum(c["b"] for c in out if c["metric"].split("/")[-1] in PRIMARY) / 3
        se = math.sqrt(sum(ses[s] ** 2 for s in PRIMARY)) / 3
        out.append(_cell(f"safim/{mode}/avg(b,c,a)", sum(c["n"] for c in out if c["metric"].split("/")[-1] in PRIMARY),
                         sum(diffs[s] for s in PRIMARY) / 3, se, None, pa, pb))
    return out


def editor_metric(kind: str, a: str, b: str, mode: str, field: str, name: str, invert: bool = False) -> list[dict]:
    ra = {r["id"]: r for r in jsonl(RUNS / kind / f"{a}-full" / f"items-{mode}.jsonl")}
    rb = {r["id"]: r for r in jsonl(RUNS / kind / f"{b}-full" / f"items-{mode}.jsonl")}
    common = sorted(ra.keys() & rb.keys())
    if not common:
        return []
    f = (lambda r: float(not r[field])) if invert else (lambda r: float(bool(r[field])))
    xa, xb = [f(ra[t]) for t in common], [f(rb[t]) for t in common]
    m, se, disc = paired(xa, xb)
    return [_cell(name, len(common), 100 * m, 100 * se, disc, 100 * sum(xa) / len(xa), 100 * sum(xb) / len(xb))]


def realfim(a: str, b: str, subset: str) -> list[dict]:
    ra = {r["id"]: r for r in jsonl(RUNS / "realfim" / f"{a}-{subset}" / "items.jsonl") if "ppl_char" in r}
    rb = {r["id"]: r for r in jsonl(RUNS / "realfim" / f"{b}-{subset}" / "items.jsonl") if "ppl_char" in r}
    out = []
    for split in ("add", "edit"):
        common = sorted(t for t in ra.keys() & rb.keys() if t.startswith(split + "/"))
        if not common:
            continue
        xa, xb = [ra[t]["ppl_char"] for t in common], [rb[t]["ppl_char"] for t in common]
        m, se, disc = paired(xa, xb)
        out.append(_cell(f"realfim/{subset}/{split}/mean_ppl_char", len(common), m, se, disc,
                         sum(xa) / len(xa), sum(xb) / len(xb)))
    return out


def compare(a: str, b: str, modes: list[str], ids: dict | None, realfim_subset: str) -> list[dict]:
    rows = []
    for mode in modes:
        rows += safim(a, b, mode, ids)
    for mode in ("editor", "argmax"):
        rows += editor_metric("ownrepo", a, b, mode, "em_strict", f"ownrepo/{mode}/em_strict")
        rows += editor_metric("ownrepo", a, b, mode, "shown_nonempty", f"ownrepo/{mode}/suppression", invert=True)
        rows += editor_metric("abstain", a, b, mode, "shown_nonempty", f"abstain/{mode}/unwanted")
    rows += realfim(a, b, realfim_subset)
    return rows


def markdown(a: str, b: str, rows: list[dict]) -> str:
    out = [f"`{a}` − `{b}`, paired over common items (Δ in points; Real-FIM in perplexity units):", "",
           "| Metric | n | a | b | Δ | 95% CI | discordant |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        disc = "" if r["discordant"] is None else str(r["discordant"])
        fmt = ".3f" if r["metric"].startswith("realfim") else ".2f"
        out.append(f"| {r['metric']} | {r['n']} | {r['a']:{fmt}} | {r['b']:{fmt}} | {r['diff']:+{fmt}} | "
                   f"[{r['lo']:+{fmt}}, {r['hi']:+{fmt}}] | {disc} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="qwen2.5-coder-0.5b-bf16")
    ap.add_argument("--safim-ids", default=None)
    ap.add_argument("--modes", nargs="+", default=["infill"])
    ap.add_argument("--realfim-subset", default="baseline")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    ids = json.loads(Path(args.safim_ids).read_text())["ids"] if args.safim_ids else None
    rows = compare(args.a, args.b, args.modes, ids, args.realfim_subset)
    print(markdown(args.a, args.b, rows))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"a": args.a, "b": args.b, "safim_ids": args.safim_ids, "rows": rows},
                                        indent=1) + "\n")


if __name__ == "__main__":
    main()
