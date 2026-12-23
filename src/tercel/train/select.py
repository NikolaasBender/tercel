"""Teacher selection among stock, e05-lr5e-6 and E06 final, applying D039 mechanically.

    uv run python -m tercel.train.select --e05 teacher-e05-lr5e-6 --e06 teacher-e06-500M --out runs/teacher/selection
    (--safim-ids configs/fast_eval_safim.json: dry run on the fast subset, never for the decision)

D039:
  1. same evals for all candidates, paired on the same items (full SAFIM both modes, Real-FIM, own-repo-v2, abstain-v2);
  2. primary = SAFIM infill avg(b,c,a); the best candidate wins if it beats the runner-up by >= 2 points or by a
     paired 95% CI excluding 0;
  3. otherwise, among candidates that beat stock (same rule), pick by own-repo EM strict (editor), then Real-FIM add
     mean char-level perplexity (lower); if none beats stock, keep stock (C08 refuted);
  4. a fine-tuned candidate is kept only if it beats stock on the primary metric by the same rule.
Writes <out>/selection.json (winner, trace, all paired rows) and <out>/selection.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tercel.train.compare import compare, markdown

STOCK = "qwen2.5-coder-0.5b-bf16"
FULL_N = {"block": 8781, "control": 8629, "api": 310, "block_v2": 4571}


def row(rows: list[dict], metric: str) -> dict | None:
    return next((r for r in rows if r["metric"] == metric), None)


def select(e05: str, e06: str, ids: dict | None, realfim_subset: str = "baseline") -> dict:
    names = {"stock": STOCK, "e05-lr5e-6": e05, "e06-500M": e06}
    pairs: dict[tuple[str, str], list[dict]] = {}
    keys = list(names)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pairs[(a, b)] = compare(names[a], names[b], ["infill", "standard"], ids, realfim_subset)
    # completeness: every SAFIM split fully paired (or the whole fast subset in a dry run)
    for (a, b), rows in pairs.items():
        for s, n in FULL_N.items():
            r = row(rows, f"safim/infill/{s}")
            want = len(ids[s]) if ids else n
            if r is None or r["n"] != want:
                raise SystemExit(f"{a} vs {b}: safim/infill/{s} has {r and r['n']} paired items, need {want}")

    def diff(a: str, b: str, metric: str) -> dict:
        """a − b for a metric, from whichever ordered pair was computed."""
        if (a, b) in pairs:
            r = row(pairs[(a, b)], metric)
            return {"diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "a": r["a"], "b": r["b"], "n": r["n"]}
        r = row(pairs[(b, a)], metric)
        return {"diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"], "a": r["b"], "b": r["a"], "n": r["n"]}

    def value(c: str, metric: str) -> float | None:
        other = next(k for k in keys if k != c)
        r = row(pairs[(c, other)] if (c, other) in pairs else pairs[(other, c)], metric)
        if r is None:
            return None
        return r["a"] if (c, other) in pairs else r["b"]

    primary = "safim/infill/avg(b,c,a)"

    def beats(a: str, b: str) -> bool:
        d = diff(a, b, primary)
        return d["diff"] >= 2.0 or d["lo"] > 0

    score = {c: value(c, primary) for c in keys}
    order = sorted(keys, key=lambda c: -score[c])
    best, runner = order[0], order[1]
    trace = [f"primary (SAFIM infill avg(b,c,a)): " + ", ".join(f"{c} {score[c]:.2f}" for c in order)]
    d = diff(best, runner, primary)
    trace.append(f"best {best} − runner-up {runner}: {d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]")
    if beats(best, runner):
        trace.append("rule 2: best beats runner-up (>= 2 points or CI excludes 0)")
        if best == "stock":
            winner = "stock"
            trace.append("winner is stock (C08 refuted)")
        elif beats(best, "stock"):
            winner = best
            trace.append(f"rule 4: {best} beats stock")
        else:
            winner = "stock"
            trace.append(f"rule 4: {best} does not beat stock by the rule; keep stock")
    else:
        trace.append("rule 2 not met: go to rule 3")
        pool = [c for c in ("e05-lr5e-6", "e06-500M") if beats(c, "stock")]
        for c in ("e05-lr5e-6", "e06-500M"):
            s = diff(c, "stock", primary)
            trace.append(f"{c} − stock: {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] -> "
                         f"{'beats' if c in pool else 'does not beat'} stock")
        if not pool:
            winner = "stock"
            trace.append("rule 3: no fine-tuned candidate beats stock; keep stock (C08 refuted)")
        else:
            em = {c: value(c, "ownrepo/editor/em_strict") for c in pool}
            ppl = {c: value(c, f"realfim/{realfim_subset}/add/mean_ppl_char") for c in pool}
            pool.sort(key=lambda c: (-em[c], ppl[c] if ppl[c] is not None else float("inf")))
            winner = pool[0]
            trace.append("rule 3: by own-repo EM (editor), then Real-FIM add ppl: " +
                         ", ".join(f"{c} EM {em[c]:.2f} ppl {ppl[c]}" for c in pool) + f" -> {winner}")
    metrics = ["safim/infill/avg(b,c,a)", "safim/infill/block", "safim/infill/control", "safim/infill/api",
               "safim/infill/block_v2", "safim/standard/avg(b,c,a)", "safim/standard/block_v2",
               "ownrepo/editor/em_strict", "ownrepo/argmax/em_strict", "ownrepo/editor/suppression",
               "abstain/editor/unwanted", "abstain/argmax/unwanted",
               f"realfim/{realfim_subset}/add/mean_ppl_char", f"realfim/{realfim_subset}/edit/mean_ppl_char"]
    table = {c: {m: value(c, m) for m in metrics} for c in keys}
    missing = [(c, m) for c in keys for m, v in table[c].items() if v is None]
    if missing and not ids:
        raise SystemExit(f"incomplete evals, refusing to select: {missing}")
    return {"rule": "D039", "candidates": names, "safim_ids": bool(ids), "winner": winner,
            "winner_model": names[winner], "trace": trace, "table": table,
            "pairs": {f"{a} − {b}": rows for (a, b), rows in pairs.items()}}


def to_markdown(sel: dict) -> str:
    keys = list(sel["candidates"])
    out = [f"# Teacher selection (D039){' — DRY RUN on the fast subset' if sel['safim_ids'] else ''}", "",
           f"**Winner: {sel['winner']}** (`{sel['winner_model']}`)", "", "Decision trace:", ""]
    out += [f"- {t}" for t in sel["trace"]]
    out += ["", "| Metric | " + " | ".join(keys) + " |", "| --- |" + " --- |" * len(keys)]
    for m in next(iter(sel["table"].values())):
        fmt = ".3f" if m.startswith("realfim") else ".2f"
        out.append(f"| {m} | " + " | ".join("—" if sel["table"][c][m] is None else f"{sel['table'][c][m]:{fmt}}"
                                             for c in keys) + " |")
    for name, rows in sel["pairs"].items():
        a, b = name.split(" − ")
        out += ["", f"## {name}", "", markdown(sel["candidates"][a], sel["candidates"][b], rows)]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e05", default="teacher-e05-lr5e-6")
    ap.add_argument("--e06", default="teacher-e06-500M")
    ap.add_argument("--safim-ids", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/teacher/selection"))
    a = ap.parse_args(argv)
    ids = json.loads(Path(a.safim_ids).read_text())["ids"] if a.safim_ids else None
    sel = select(a.e05, a.e06, ids)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    (a.out / "selection.md").write_text(to_markdown(sel))
    print(to_markdown(sel).split("\n## ")[0])


if __name__ == "__main__":
    main()
