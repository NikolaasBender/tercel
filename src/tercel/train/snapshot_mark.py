"""Turn a running distillation's periodic state save into a cooldown-branch mark, without touching the run.

    nohup nice uv run python -m tercel.train.snapshot_mark runs/e20/confirm --step 15260 >> <log> 2>&1 &

The trainer replaces <run>/state at every checkpoint (`finetune.Trainer.save_state`: write state.tmp, rename state to
state.old, rename state.tmp to state, delete state.old). A save is complete when state/trainer.json exists and
neither state.tmp nor state.old does. This waits (polling) until the complete save is at `--step`, then copies it to
<run>/marks/step<N>-<M>M/ with SHA256SUMS (`distill.copy_state_to_mark`, the same code and layout as the trainer's own
marks, which branches load through `init_state`). It fails if the save has already moved past `--step`, and the copy is
rejected if the state changes while it is being copied. Only <run>/marks is written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tercel.train.distill import copy_state_to_mark, mark_name


def complete_save_step(run: Path) -> int | None:
    state = run / "state" / "trainer.json"
    if not state.exists() or (run / "state.tmp").exists() or (run / "state.old").exists():
        return None
    try:
        return int(json.loads(state.read_text())["step"])
    except (json.JSONDecodeError, KeyError, OSError):
        return None  # caught mid-write


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between checks")
    ap.add_argument("--timeout-h", type=float, default=24.0)
    a = ap.parse_args(argv)
    tps = json.loads((a.run / "segments.jsonl").read_text().splitlines()[0])["tokens_per_step"]
    print(f"waiting for {a.run}/state at step {a.step} -> marks/{mark_name(a.step, tps)}", flush=True)
    deadline = time.time() + 3600 * a.timeout_h
    while time.time() < deadline:
        s = complete_save_step(a.run)
        if s is not None and s > a.step:
            sys.exit(f"{a.run}/state is at step {s}, past {a.step}: the save was missed")
        if s == a.step:
            dst = copy_state_to_mark(a.run / "state", a.run / "marks", a.step, tps)
            print(f"done: {dst}", flush=True)
            return
        time.sleep(a.poll)
    sys.exit(f"timed out waiting for step {a.step}")


if __name__ == "__main__":
    main()
