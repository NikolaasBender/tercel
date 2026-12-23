"""Tables for distillation pages (E07 and later) from the distillation trainer's logs, the parity screen and
`tercel.train.compare` JSON files.

    uv run python -m tercel.train.distill_report runs/e07/lr1e-4 runs/e07/lr3e-4 runs/e07/lr1e-3 \
        [--parity e07] [--compare runs/e07/evals/compare-*.json] [--curve]

Training: last-50-step means of CE, LD, AD and total loss, median grad norm (before clipping), flip rate (share of
ternary codes changed per `flip_every` steps: first and last measurement, mean of the last five), median tok/s.
Validation: student CE on the val split, all targets and FIM / L2R (D037), step 0 -> end.
Parity screen (--parity <tag prefix>): mean KL of llama.cpp vs the PyTorch fp32 reference over the first 20 prompts,
divided by the same export's fp32-vs-fp64 floor (D035: <= 3x passes; 20 prompts is a screen).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tercel.eval.e01_report import jsonl
from tercel.train.finetune import REPO_ROOT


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
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--parity", default=None, help="run-name prefix of the parity screen runs, e.g. e07")
    ap.add_argument("--compare", nargs="*", type=Path, default=[])
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args(argv)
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
