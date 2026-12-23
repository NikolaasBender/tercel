"""Diagnostic (CPU, fp32): is data/shards/val distribution-shifted from the teacher split?

    uv run python -m tercel.train.heldout_ce --rows 20 --models stock runs/teacher/e05-lr5e-6/exports/step01526-50M ...

CE (FIM / L2R targets, same target and attention-reset rules as training) on
  - `teacher-heldout`: the last N rows of the seed-0 teacher permutation (positions >= 122,072, which no E05/E06 run
    ever trains on), and
  - `val`: the first N rows of data/shards/val (sorted shard order, the first rows of the trainer's validation).
If fine-tuning lowers CE on held-out teacher rows but not on val rows (or the gap differs a lot), val is shifted.
"""

from __future__ import annotations

import argparse
import json

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from tercel.train.data import IGNORE, RowOrder, ShardRows, stack_rows
from tercel.train.finetune import REPO_ROOT, Config, resolve_model

E06_ROWS = 15_259 * 8  # rows E06 consumes; later permutation positions are never trained on


@torch.no_grad()
def ce(model, rows: list) -> dict:
    s = {"fim": 0.0, "l2r": 0.0}
    n = {"fim": 0, "l2r": 0}
    for r in rows:
        b = stack_rows([r])
        h = model.model(input_ids=b.input_ids, position_ids=b.position_ids, attention_mask=None,
                        use_cache=False).last_hidden_state
        sel = b.labels != IGNORE
        z = h[sel] @ model.lm_head.weight.T
        c = torch.nn.functional.cross_entropy(z.float(), b.labels[sel], reduction="none")
        l2r = b.l2r[sel]
        s["l2r"] += float(c[l2r].sum()); n["l2r"] += int(l2r.sum())
        s["fim"] += float(c[~l2r].sum()); n["fim"] += int((~l2r).sum())
    return {f"ce_{k}": s[k] / max(1, n[k]) for k in s} | {f"n_{k}": n[k] for k in n}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--models", nargs="+", required=True, help="'stock' or HF export dirs")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/teacher/selection/heldout_ce.json")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    teacher = ShardRows(REPO_ROOT / "data/shards/teacher", verify=True)
    val = ShardRows(REPO_ROOT / "data/shards/val", verify=True)
    perm = RowOrder(len(teacher), seed=0).take(len(teacher))
    held_idx = perm[-a.rows:]
    assert all(perm.index(k) >= E06_ROWS for k in held_idx)
    sets = {"teacher-heldout": [teacher.row(k) for k in held_idx], "val": [val.row(k) for k in range(a.rows)]}
    out = []
    for m in a.models:
        path = resolve_model(Config(name="x", out_dir="x")) if m == "stock" else REPO_ROOT / m
        model = Qwen2ForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
        for name, rows in sets.items():
            r = {"model": m, "set": name, "rows": a.rows, **ce(model, rows)}
            print(json.dumps(r), flush=True)
            out.append(r)
        del model
    (REPO_ROOT / a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
