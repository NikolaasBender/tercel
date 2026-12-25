"""teacher-v2 keep rule (D044): v2 against teacher-v1 (`teacher-e05-lr5e-6`).

    uv run python -m tercel.train.teacher_v2_verdict --out runs/teacher/v2 [--e18-md runs/e18/<pair results>.md]

Kept iff both hold:
  1. **SAFIM not worse (D039 rule):** on the fast subset (`infill`), v1 does not beat v2 by the D039 rule, i.e. NOT
     (Δ(v2 − v1) ≤ −2 points or its paired 95% CI lies entirely below 0).
  2. **End-of-line fixed, silence kept (E18 sessions, 1,200 replayed editing states):** CLOSED-EOL useful improves,
     Δ(v2 − v1) > 0 with a session-bootstrap 95% CI excluding 0, **and** v2's silence on DONE states is ≥ 90%.
Inputs: runs/teacher/v2/compare-fast.json (tercel.train.compare, v2 vs v1), runs/e18/runs/{teacher_v2,teacher,stock}/
sessions/items-editor.jsonl, runs/e18/items/sessions.jsonl. Writes <out>/verdict.{md,json}; prints KEEP or REJECT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tercel.eval.e18 import OUT as E18, boot_ci
from tercel.eval.e01_report import jsonl

GROUPS = ["DONE", "COMMENT", "MID-IDENT", "CLOSED-EOL", "LINE-END", "OTHER", "NOT-DONE", "ALL"]


def sessions(run: str) -> dict[str, dict]:
    return {r["id"]: r for r in jsonl(E18 / "runs" / run / "sessions" / "items-editor.jsonl")}


def paired(a: dict, b: dict, ids: list[str], clusters: dict[str, str]) -> dict:
    da = np.array([a[i] for i in ids], dtype=float)
    db = np.array([b[i] for i in ids], dtype=float)
    d = da - db
    return {"n": len(ids), "a": round(100 * da.mean(), 2), "b": round(100 * db.mean(), 2),
            "delta": round(100 * d.mean(), 2), "ci95": boot_ci(d, clusters=[clusters[i] for i in ids]),
            "discordant": int((d != 0).sum())}


def session_table(a_run: str, b_run: str) -> dict:
    items = {it["id"]: it for it in jsonl(E18 / "items" / "sessions.jsonl")}
    ra, rb = sessions(a_run), sessions(b_run)
    ids = sorted(set(ra) & set(rb))
    if len(ids) != len(items):
        raise SystemExit(f"sessions: {a_run} vs {b_run} pair {len(ids)} of {len(items)} states")
    cl = {i: items[i]["session"] for i in ids}
    out = {}
    for g in GROUPS:
        gid = ids if g == "ALL" else [i for i in ids if (items[i]["group"] != "DONE" if g == "NOT-DONE"
                                                         else items[i]["group"] == g)]
        if not gid:
            continue
        o = {"silence": paired({i: not ra[i]["shown_nonempty"] for i in gid},
                               {i: not rb[i]["shown_nonempty"] for i in gid}, gid, cl)}
        if g != "DONE":
            o["useful"] = paired({i: ra[i]["useful"] for i in gid}, {i: rb[i]["useful"] for i in gid}, gid, cl)
        out[g] = o
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/teacher/v2"))
    ap.add_argument("--v2", default="teacher_v2", help="e18 run name of v2")
    ap.add_argument("--v1", default="teacher", help="e18 run name of v1")
    ap.add_argument("--e18-md", type=Path, default=None, help="optional e18 analyse tables to append")
    a = ap.parse_args(argv)

    cmp = json.loads((a.out / "compare-fast.json").read_text())
    rows = {r["metric"]: r for r in cmp["rows"]}
    saf = rows["safim/infill/avg(b,c,a)"]
    v1_beats_v2 = (-saf["diff"] >= 2.0) or (saf["hi"] < 0)
    s_v1 = session_table(a.v2, a.v1)
    s_st = session_table(a.v2, "stock")
    eol = s_v1["CLOSED-EOL"]["useful"]
    done_sil = s_v1["DONE"]["silence"]["a"]
    eol_ok = eol["delta"] > 0 and eol["ci95"][0] > 0
    done_ok = done_sil >= 90.0
    keep = (not v1_beats_v2) and eol_ok and done_ok
    verdict = {
        "rule": "D044", "keep": keep, "verdict": "KEEP" if keep else "REJECT",
        "safim_fast_infill_avg": {"v2": saf["a"], "v1": saf["b"], "delta": saf["diff"], "ci95": [saf["lo"], saf["hi"]],
                                  "v1_beats_v2_by_D039": v1_beats_v2},
        "closed_eol_useful": {**eol, "improves": eol_ok},
        "done_silence_v2": done_sil, "done_silence_ok": done_ok,
        "sessions_v2_vs_v1": s_v1, "sessions_v2_vs_stock": s_st, "compare_rows": cmp["rows"],
    }
    (a.out / "verdict.json").write_text(json.dumps(verdict, indent=1, default=lambda o: o.item()) + "\n")

    f = lambda p: f"{p['a']:.1f} / {p['b']:.1f} | {p['delta']:+.1f} [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}]"
    md = [f"# teacher-v2 verdict (D044): **{verdict['verdict']}**", "",
          "v2 = teacher-v2 (E05 5e-6 recipe on data/shards/teacher-v2); v1 = teacher-e05-lr5e-6 "
          "(`checkpoints/teacher-0.5b-sft`).", "",
          "| Condition | Value | Pass |", "| --- | --- | --- |",
          f"| SAFIM fast infill avg(b,c,a), v2 − v1 not a D039 loss (Δ ≤ −2 or CI below 0) | {saf['a']:.2f} vs "
          f"{saf['b']:.2f}, Δ {saf['diff']:+.2f} [{saf['lo']:+.2f}, {saf['hi']:+.2f}] | {'yes' if not v1_beats_v2 else 'NO'} |",
          f"| CLOSED-EOL useful improves (Δ > 0, session-bootstrap CI > 0) | {f(eol)} | {'yes' if eol_ok else 'NO'} |",
          f"| DONE silence of v2 ≥ 90% | {done_sil:.1f}% | {'yes' if done_ok else 'NO'} |", "",
          "## Fast SAFIM and own-repo-v2, v2 − v1 (paired)", "",
          "| Metric | n | v2 | v1 | Δ | 95% CI | discordant |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in cmp["rows"]:
        fmt = ".3f" if r["metric"].startswith("realfim") else ".2f"
        md.append(f"| {r['metric']} | {r['n']} | {r['a']:{fmt}} | {r['b']:{fmt}} | {r['diff']:+{fmt}} | "
                  f"[{r['lo']:+{fmt}}, {r['hi']:+{fmt}}] | {r['discordant'] if r['discordant'] is not None else ''} |")
    for title, tab, other in (("v2 vs v1", s_v1, "v1"), ("v2 vs stock", s_st, "stock")):
        md += ["", f"## E18 sessions, {title} (1,200 states; silence and useful %, v2 / {other}, Δ [session-bootstrap CI])",
               "", "| Group | n | silence | Δ silence [CI] | useful | Δ useful [CI] |", "| --- | --- | --- | --- | --- | --- |"]
        for g, o in tab.items():
            s, u = o["silence"], o.get("useful")
            us = (f"{u['a']:.1f} / {u['b']:.1f} | {u['delta']:+.1f} [{u['ci95'][0]:+.1f}, {u['ci95'][1]:+.1f}]"
                  if u else "— | —")
            md.append(f"| {g} | {s['n']} | {s['a']:.1f} / {s['b']:.1f} | {s['delta']:+.1f} "
                      f"[{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}] | {us} |")
    if a.e18_md and a.e18_md.exists():
        md += ["", f"## E18 core set tables (`{a.e18_md}`)", "", a.e18_md.read_text()]
    (a.out / "verdict.md").write_text("\n".join(md) + "\n")
    print(verdict["verdict"])


if __name__ == "__main__":
    main()
