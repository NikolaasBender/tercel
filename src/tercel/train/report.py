"""Tables for the E05/E06 pages from the trainer logs and `tercel.train.compare` JSON files.

    uv run python -m tercel.train.report runs/teacher/e05-lr1e-5 runs/teacher/e05-lr2e-5 runs/teacher/e05-lr5e-5 \
        --compare runs/teacher/e05/compare-teacher-e05-lr{1e-5,2e-5,5e-5}.json
    uv run python -m tercel.train.report runs/teacher/e06 --curve      # val CE at every checkpoint
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tercel.eval.e01_report import jsonl


def run_row(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    train = jsonl(run / "train.jsonl")
    val = jsonl(run / "val.jsonl")
    tail = train[-50:]
    return {
        "run": run.name, "lr": cfg["lr"], "steps": train[-1]["step"] if train else 0,
        "tokens_M": train[-1]["tokens"] / 1e6 if train else 0,
        "tok_per_s_median": statistics.median(r["tok_per_s"] for r in train[1:]) if len(train) > 1 else None,
        "train_loss_last50": statistics.fmean(r["loss"] for r in tail) if tail else None,
        "grad_norm_last50": statistics.median(r["grad_norm"] for r in tail) if tail else None,
        "val_start": val[0] if val and val[0]["step"] == 0 else None, "val_end": val[-1] if val else None,
        "val": val,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--compare", nargs="*", type=Path, default=[])
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args(argv)
    rows = [run_row(r) for r in a.runs]
    print("| Run | lr | steps | tokens | tok/s (median) | train CE (last 50 steps) | grad norm (median, last 50) | "
          "val CE all | val CE FIM | val CE L2R |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        s, e = r["val_start"], r["val_end"]
        cell = lambda k: (f"{s[k]:.4f} → {e[k]:.4f}" if s else f"{e[k]:.4f}") if e else "—"
        print(f"| {r['run']} | {r['lr']:g} | {r['steps']} | {r['tokens_M']:.1f}M | {r['tok_per_s_median']:.0f} | "
              f"{r['train_loss_last50']:.4f} | {r['grad_norm_last50']:.2f} | {cell('val_ce_all')} | "
              f"{cell('val_ce_fim')} | {cell('val_ce_l2r')} |")
    if a.curve:
        for r in rows:
            print(f"\n{r['run']}: | step | tokens | val CE all | FIM | L2R |\n| --- | --- | --- | --- | --- |")
            for v in r["val"]:
                print(f"| {v['step']} | {v['tokens'] / 1e6:.0f}M | {v['val_ce_all']:.4f} | {v['val_ce_fim']:.4f} | "
                      f"{v['val_ce_l2r']:.4f} |")
    if a.compare:
        print("\nPaired against stock (Δ, 95% CI; SAFIM and own-repo in points):\n")
        print("| Candidate | Metric | n | candidate | stock | Δ | 95% CI | discordant |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for c in a.compare:
            d = json.loads(c.read_text())
            for m in d["rows"]:
                fmt = ".3f" if m["metric"].startswith("realfim") else ".2f"
                disc = "" if m["discordant"] is None else m["discordant"]
                print(f"| {d['a']} | {m['metric']} | {m['n']} | {m['a']:{fmt}} | {m['b']:{fmt}} | {m['diff']:+{fmt}} | "
                      f"[{m['lo']:+{fmt}}, {m['hi']:+{fmt}}] | {disc} |")


if __name__ == "__main__":
    main()
