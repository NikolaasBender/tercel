"""Tables for distillation pages (E07 and later) from the distillation trainer's logs, the parity screen and
`tercel.train.compare` JSON files, and E10's pre-registered stop rule.

    uv run python -m tercel.train.distill_report runs/e07/lr1e-4 runs/e07/lr3e-4 runs/e07/lr1e-3 \
        [--parity e07] [--compare runs/e07/evals/compare-*.json] [--curve]
    uv run python -m tercel.train.distill_report runs/e10/b250 runs/e10/b500 runs/e10/main --parity-points e10 \
        --e18 student-e10-300M:teacher_v2 ... --compare runs/e10/evals/compare-*.json
    uv run python -m tercel.train.distill_report --e10-stop runs/teacher/v2/val.jsonl \
        300=runs/e10/b250:runs/e10/evals/compare-student-e10-300M-vs-teacher-v2.json [600=...]

Training: last-50-step means of CE, LD, AD and total loss, median grad norm (before clipping), flip rate (share of
ternary codes changed per `flip_every` steps: first and last measurement, mean of the last five), median tok/s.
Validation: student CE on the val split, all targets and FIM / L2R (D037), step 0 -> end.
Parity screen (--parity <tag prefix>): mean KL of llama.cpp vs the PyTorch fp32 reference over the first 20 prompts,
divided by the same export's fp32-vs-fp64 floor (D035: <= 3x passes; 20 prompts is a screen). --parity-points <prefix>
does the same for E10's 300M / 600M / 1B points (configs/parity_e10.json variants; 20-prompt screens, 50-prompt gate).
--e18 a:b: E18 core set (C unwanted with the cursor-only Hard / Easy split, a5 / a5_enter suppression and EM) from
`tercel.eval.e18 analyse --pairs a:b`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from tercel.eval.e01_report import jsonl
from tercel.train.finetune import REPO_ROOT

# --------------------------------------------------------------------------- E10 stop rule (pre-registered)

STOP_300 = {"max_safim": 2.0, "min_gap": 3.0}  # stop at 300M if fast SAFIM < 2 points and FIM-CE gap > 3.0 nats
STOP_600 = {"max_safim": 10.0, "max_gap_1b": 0.5}  # stop at 600M if SAFIM < 10 and the fitted 1B gap > 0.5 nats


def e10_stop(points: dict[int, tuple[float, float]], teacher_ce_fim: float) -> dict:
    """points: {tokens in M (300, 600): (student FIM val CE, fast SAFIM infill avg(b,c,a) in points)}.
    gap = student FIM val CE − teacher FIM val CE. With 300M only: R1. With 300M and 600M: R2, a power law
    gap(D) = a·D^−α through the two points, extrapolated to 1,000M. See docs/experiments/E10-distill-full.md."""
    gap = {d: ce - teacher_ce_fim for d, (ce, _) in points.items()}
    out: dict = {"teacher_ce_fim": teacher_ce_fim, "points": {d: {"ce_fim": ce, "safim": s, "gap": gap[d]}
                                                              for d, (ce, s) in points.items()}}
    if 600 in points:
        g3, g6 = gap[300], gap[600]
        alpha = math.log(g3 / g6) / math.log(2) if g3 > 0 and g6 > 0 else 0.0
        g1b = g6 * (1000 / 600) ** -alpha if g6 > 0 else g6
        stop = points[600][1] < STOP_600["max_safim"] and g1b > STOP_600["max_gap_1b"]
        out.update(rule="R2 (600M)", alpha=alpha, gap_1b_predicted=g1b, stop=stop, thresholds=STOP_600)
    else:
        stop = points[300][1] < STOP_300["max_safim"] and gap[300] > STOP_300["min_gap"]
        out.update(rule="R1 (300M)", stop=stop, thresholds=STOP_300)
    return out


def safim_avg(compare_json: Path) -> float:
    """The candidate's (a's) fast SAFIM infill avg(b,c,a) from a `tercel.train.compare` JSON."""
    rows = json.loads(compare_json.read_text())["rows"]
    return next(r["a"] for r in rows if r["metric"] == "safim/infill/avg(b,c,a)")


def last_val(val_jsonl: Path) -> dict:
    return max(jsonl(val_jsonl), key=lambda v: v["step"])


def parity_point(prefix: str, point: str, limit: int) -> dict | None:
    p = REPO_ROOT / "runs/parity" / f"{prefix}-{point}-tq2_0-q8emb-cpu-limit{limit}" / "summary.json"
    f = REPO_ROOT / "runs/parity" / f"noise-floor-{prefix}-{point}-fp32-vs-fp64-limit{limit}" / "summary.json"
    if not (p.exists() and f.exists()):
        return None
    pa, fl = json.loads(p.read_text())["all"], json.loads(f.read_text())["per-token"]
    return {"kl": pa["mean_kl"], "floor": fl["mean_kl"], "ratio": pa["mean_kl"] / fl["mean_kl"],
            "top1": pa["top1_agreement"], "floor_top1": fl["top1_agreement"], "positions": pa["n_positions"]}


def e18_rows(a: str, b: str) -> list[str]:
    p = REPO_ROOT / "runs/e18/pairs" / f"results-{a}-vs-{b}.json"
    if not p.exists():
        return [f"| {a} vs {b} | — | — | — | — | — |"]
    res = json.loads(p.read_text())

    def cell(x: dict | None) -> str:
        if not x or not x.get("n"):
            return "—"
        lo, hi = x["ci95"]
        return f"{x['a']:.1f} / {x['b']:.1f}, {x['delta']:+.1f} [{lo:+.1f}, {hi:+.1f}] (n {x['n']})"

    pr, hd = res.get("probes", {}), res.get("hard", {})
    c = pr.get("C", {}).get("all", {})
    row = (f"| {a} vs {b} | {cell(c.get('unwanted_teacher_minus_stock'))} | {cell(hd.get('C', {}).get('hard'))} | "
           f"{cell(hd.get('C', {}).get('easy'))} |")
    for s in ("a5_boundary", "a5_enter"):
        o = pr.get(s, {}).get("all")
        row += (f" {cell(o['suppression_teacher_minus_stock'])}; EM {o['em_strict_teacher']:.1f} / "
                f"{o['em_strict_stock']:.1f} |") if o else " — |"
    return [row]


def parity_row(run: Path, tag: str) -> dict | None:
    cfg = json.loads((run / "config.json").read_text())
    arm = cfg["name"].removeprefix(f"{tag}-")
    p = REPO_ROOT / "runs/parity" / f"{tag}-{arm}-tq2_0-q8emb-cpu-limit20" / "summary.json"
    f = REPO_ROOT / "runs/parity" / f"noise-floor-{tag}-{arm}-fp32-vs-fp64-limit20" / "summary.json"
    if not (p.exists() and f.exists()):
        return None
    pa, fl = json.loads(p.read_text())["all"], json.loads(f.read_text())["per-token"]
    return {"kl": pa["mean_kl"], "floor": fl["mean_kl"], "ratio": pa["mean_kl"] / fl["mean_kl"],
            "top1": pa["top1_agreement"], "floor_top1": fl["top1_agreement"], "positions": pa["n_positions"]}


def run_row(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    train = jsonl(run / "train.jsonl")
    val = jsonl(run / "val.jsonl")
    tail = train[-50:]
    flips = [r["flip_rate"] for r in train if "flip_rate" in r]
    mean = lambda k: statistics.fmean(r[k] for r in tail) if tail else float("nan")  # noqa: E731
    return {
        "run": run.name, "lr": cfg["lr"], "steps": train[-1]["step"] if train else 0,
        "tokens_M": train[-1]["tokens"] / 1e6 if train else 0.0,
        "tok_per_s": statistics.median(r["tok_per_s"] for r in train[1:]) if len(train) > 1 else float("nan"),
        "loss": mean("loss"), "ce": mean("ce"), "ld": mean("ld"), "ad": mean("ad"),
        "grad_norm": statistics.median(r["grad_norm"] for r in tail) if tail else float("nan"),
        "flip_first": flips[0] if flips else None, "flip_last": flips[-1] if flips else None,
        "flip_last5": statistics.fmean(flips[-5:]) if flips else None,
        "val_start": val[0] if val and val[0]["step"] == 0 else None, "val_end": val[-1] if val else None, "val": val,
    }


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.2f} %"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--parity", default=None, help="run-name prefix of the parity screen runs, e.g. e07")
    ap.add_argument("--parity-points", default=None, help="E10 parity variant prefix: e10 or e10tv1")
    ap.add_argument("--e18", nargs="*", default=[], metavar="A:B", help="e18 analyse --pairs outputs to tabulate")
    ap.add_argument("--compare", nargs="*", type=Path, default=[])
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--e10-stop", nargs="+", metavar="ARG",
                    help="TEACHER_VAL_JSONL D=RUN_DIR:COMPARE_JSON...: apply E10's stop rule, print a JSON verdict")
    a = ap.parse_args(argv)
    if a.e10_stop:
        pts = {}
        for spec in a.e10_stop[1:]:
            d, rest = spec.split("=", 1)
            run, cmp = rest.split(":", 1)
            pts[int(d)] = (last_val(Path(run) / "val.jsonl")["val_ce_fim"], safim_avg(Path(cmp)))
        json.dump(e10_stop(pts, last_val(Path(a.e10_stop[0]))["val_ce_fim"]), sys.stdout, indent=1)
        print()
        return
    rows = [run_row(r) for r in a.runs]
    print("| Run | lr | steps | tokens | tok/s (median) | CE | LD | AD | loss | grad norm (median) | "
          "flip rate first / last / mean last 5 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['run']} | {r['lr']:g} | {r['steps']} | {r['tokens_M']:.1f}M | {r['tok_per_s']:.0f} | "
              f"{r['ce']:.4f} | {r['ld']:.4f} | {r['ad']:.5f} | {r['loss']:.4f} | {r['grad_norm']:.2f} | "
              f"{pct(r['flip_first'])} / {pct(r['flip_last'])} / {pct(r['flip_last5'])} |")
    print("\n(CE, LD, AD, loss: means of the last 50 steps.)\n")
    print("| Run | val CE all | val CE FIM | val CE L2R |")
    print("| --- | --- | --- | --- |")
    for r in rows:
        s, e = r["val_start"], r["val_end"]
        cell = lambda k: (f"{s[k]:.4f} → {e[k]:.4f}" if s else f"{e[k]:.4f}") if e else "—"  # noqa: E731
        print(f"| {r['run']} | {cell('val_ce_all')} | {cell('val_ce_fim')} | {cell('val_ce_l2r')} |")
    if a.parity:
        print("\nParity screen, 20 prompts, same-export floor (D035):\n")
        print("| Run | positions | floor KL (fp32 vs fp64) | llama.cpp KL | ratio | top-1 floor / llama.cpp |")
        print("| --- | --- | --- | --- | --- | --- |")
        for run in a.runs:
            p = parity_row(run, a.parity)
            if p:
                print(f"| {run.name} | {p['positions']} | {p['floor']:.5f} | {p['kl']:.5f} | {p['ratio']:.2f}× | "
                      f"{p['floor_top1']:.4f} / {p['top1']:.4f} |")
            else:
                print(f"| {run.name} | — | — | — | — | — |")
    if a.parity_points:
        print("\nParity, same-export floor (D035; 20 prompts = screen, 50 = gate):\n")
        print("| Point | prompts | positions | floor KL (fp32 vs fp64) | llama.cpp KL | ratio | top-1 floor / llama.cpp |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for pt in ("300M", "600M", "1B"):
            for lim in (20, 50):
                p = parity_point(a.parity_points, pt, lim)
                if p:
                    print(f"| {pt} | {lim} | {p['positions']} | {p['floor']:.5f} | {p['kl']:.5f} | {p['ratio']:.2f}× "
                          f"| {p['floor_top1']:.4f} / {p['top1']:.4f} |")
    if a.e18:
        print("\nE18 core set (a / b %, Δ a − b [95% CI]; C: unwanted, cursor-only Hard / Easy; a5, a5_enter: "
              "suppression and EM strict):\n")
        print("| a vs b | C unwanted | C Hard | C Easy | a5 suppression | a5_enter suppression |")
        print("| --- | --- | --- | --- | --- | --- |")
        for pair in a.e18:
            print("\n".join(e18_rows(*pair.split(":"))))
    if a.curve:
        for r in rows:
            print(f"\n{r['run']}: | step | tokens | val CE all | FIM | L2R |\n| --- | --- | --- | --- | --- |")
            for v in r["val"]:
                print(f"| {v['step']} | {v['tokens'] / 1e6:.0f}M | {v['val_ce_all']:.4f} | {v['val_ce_fim']:.4f} | "
                      f"{v['val_ce_l2r']:.4f} |")
    if a.compare:
        print("\nPaired comparisons (Δ = a − b, 95% CI; SAFIM and own-repo in points):\n")
        print("| a | b | Metric | n | a | b | Δ | 95% CI | discordant |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for c in a.compare:
            d = json.loads(c.read_text())
            for m in d["rows"]:
                fmt = ".3f" if m["metric"].startswith("realfim") else ".2f"
                disc = "" if m["discordant"] is None else m["discordant"]
                print(f"| {d['a']} | {d['b']} | {m['metric']} | {m['n']} | {m['a']:{fmt}} | {m['b']:{fmt}} | "
                      f"{m['diff']:+{fmt}} | [{m['lo']:+{fmt}}, {m['hi']:+{fmt}}] | {disc} |")


if __name__ == "__main__":
    main()
