"""Check that SAFIM's syntax-aware truncation gives the same output on old and new py-tree-sitter.

SAFIM was released for py-tree-sitter 0.20.4 (C runtime 0.20.x); the patched ast_utils loads the
same pinned grammars into current py-tree-sitter. Grammars are identical, but the C runtime's
error recovery changed between versions, and truncate_line_until_block depends on ERROR nodes.
This script makes test cases, runs the truncation under both runtimes, and diffs the outputs.

    uv run python -m tercel.eval.safim_tsparity make --n 400 --out runs/safim/tsparity/cases.json
    # new runtime (this env):
    uv run python -m tercel.eval.safim_tsparity apply runs/safim/tsparity/cases.json runs/safim/tsparity/new.json
    # old runtime (py-tree-sitter 0.20.4; cwd must be third_party/safim for its build/ path):
    cd third_party/safim && uv run --no-project --python 3.11 --with tree-sitter==0.20.4 \\
        --with "setuptools<70" --with jinja2 --with requests \\
        python ../../src/tercel/eval/safim_tsparity.py apply ../../runs/safim/tsparity/cases.json ../../runs/safim/tsparity/old.json
    uv run python -m tercel.eval.safim_tsparity diff runs/safim/tsparity/new.json runs/safim/tsparity/old.json

Test cases, per sampled block/block_v2 item (seeded): the ground truth followed by the next 0-4
lines of the code after the hole (truncation must cut those), the ground truth missing its last
line, and the ground truth with an unbalanced bracket appended. Raw model outputs from runs can
be added with ``make --from-generations <generations.jsonl>``.

The ``apply`` step only needs the standard library plus SAFIM's modules, so it runs in either env.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SAFIM_DIR = Path(__file__).resolve().parents[3] / "third_party" / "safim"


def make(n: int, out: Path, seed: int, from_generations: list[str]) -> None:
    import random

    from tercel.eval.safim import load_split

    rng = random.Random(seed)
    cases = []
    for split in ("block", "block_v2"):
        problems = load_split(split)
        by_id = {p["task_id"]: p for p in problems}
        for p in rng.sample(problems, n):
            gt = p["ground_truth"]
            after = p["eval_prompt"].split("{{completion}}", 1)[1]
            after_lines = after.splitlines(keepends=True)
            variants = {f"gt+{k}": gt + "".join(after_lines[:k]) for k in range(5)}
            gt_lines = gt.splitlines(keepends=True)
            if len(gt_lines) > 1:
                variants["gt-last"] = "".join(gt_lines[:-1])
            variants["gt+bracket"] = gt + "\n(\n"
            for name, text in variants.items():
                cases.append({"case": f"{p['task_id']}:{name}", "lang": p["lang"], "eval_prompt": p["eval_prompt"], "completion": text})
        for path in from_generations:
            for line in open(path, encoding="utf-8"):
                g = json.loads(line)
                if g["task_id"] in by_id:
                    p = by_id[g["task_id"]]
                    cases.append({"case": f"{path}:{g['task_id']}", "lang": p["lang"], "eval_prompt": p["eval_prompt"], "completion": g["raw"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases))
    print(f"{len(cases)} cases -> {out}")


def apply(cases_path: str, out_path: str) -> None:
    sys.path.insert(0, str(SAFIM_DIR))
    import tree_sitter
    from prompt_utils import truncate_line_until_block

    cases = json.loads(Path(cases_path).read_text())
    results = {}
    for c in cases:
        try:
            results[c["case"]] = truncate_line_until_block({"lang": c["lang"], "eval_prompt": c["eval_prompt"]}, c["completion"])
        except Exception as e:  # e.g. the assert on the empty-hole parse
            results[c["case"]] = f"<EXCEPTION {type(e).__name__}: {e}>"
    version = getattr(tree_sitter, "__version__", None)
    if version is None:
        try:
            from importlib.metadata import version as v

            version = v("tree-sitter")
        except Exception:
            version = "unknown"
    Path(out_path).write_text(json.dumps({"py_tree_sitter": version, "python": sys.version, "results": results}))
    print(f"py-tree-sitter {version}: {len(results)} cases -> {out_path}")


def diff(a_path: str, b_path: str) -> None:
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    keys = sorted(set(a["results"]) | set(b["results"]))
    differ = [k for k in keys if a["results"].get(k) != b["results"].get(k)]
    print(f"{a['py_tree_sitter']} vs {b['py_tree_sitter']}: {len(keys)} cases, {len(differ)} differ")
    for k in differ[:20]:
        print("---", k)
        print("A:", repr(a["results"].get(k))[:300])
        print("B:", repr(b["results"].get(k))[:300])


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=400, help="items sampled per split")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--from-generations", nargs="*", default=[])
    a = sub.add_parser("apply")
    a.add_argument("cases")
    a.add_argument("out")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.n, args.out, args.seed, args.from_generations)
    elif args.cmd == "apply":
        apply(args.cases, args.out)
    else:
        diff(args.a, args.b)


if __name__ == "__main__":
    main()
