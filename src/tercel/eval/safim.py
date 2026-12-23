"""SAFIM on llama-server: generation, SAFIM's own post-processing, ExecEval pass@1.

Two prompt modes:

* ``standard``: SAFIM's ``infilling`` (prefix-suffix-middle) prompt with Qwen2.5-Coder's FIM
  sentinels, sent as raw text to ``/completion``. This is the prompt SAFIM itself builds
  (``model_utils.FIM_FORMATS["qwen"]`` in the patched checkout), for comparability.
* ``infill``: the editor-realistic request. The SAFIM prefix/suffix become the text before/after
  the cursor, ``tercel.infill_format.vscode_request`` builds the body exactly like llama.vscode
  (line windows, ``prompt`` = current-line prefix, ``n_indent``), and llama-server's ``/infill``
  formats the FIM prompt natively (repo/file header, prefix/suffix token budgets from ``-b``).
  llama.vscode's leading-space removal (``spaces_to_remove``) is applied to the answer so the
  text can be inserted at the placeholder. llama.vscode's full client-side post-processing
  (``postprocess_suggestion``) is stored and scored separately as ``passed_vscode``.

Both modes decode greedily (D011), then apply SAFIM's official per-split post-processor
(block/block_v2: truncate_line_until_block, control: truncate_control, api: truncate_api_call)
and score with SAFIM's ``evaluate_one`` (ExecEval unit tests; api: syntax match).

SAFIM's code is imported from ``third_party/safim`` (branch ``tercel/llama-server-backend``,
patches in ``patches/safim/``), so post-processing and scoring are SAFIM's, not a copy.

Outputs: ``runs/safim/<model>/<mode>/<split>/``
  generations.jsonl  one line per item (raw text, completion, token counts, timings)
  results.jsonl      one line per item (SAFIM result, passed, passed_vscode)
  meta.json          server command, build, GGUF sha256, dataset revision, settings
  summary[-<subset>].json  pass@1 per language and outcome counts over the scored ids

Runs are resumable: items already in generations.jsonl / results.jsonl are skipped.
See docs/eval-safim.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from tercel.eval.client import REPO_ROOT, LlamaServer
from tercel.infill_format import cursor_context, postprocess_suggestion, request_from_context

SAFIM_DIR = REPO_ROOT / "third_party" / "safim"
sys.path.insert(0, str(SAFIM_DIR))
import exec_utils  # noqa: E402  (SAFIM)
from evaluate import evaluate_one  # noqa: E402  (SAFIM)
from model_utils import FIM_FORMATS  # noqa: E402  (SAFIM)
from prompt_utils import apply_postprocessors, get_infilling_parts  # noqa: E402  (SAFIM)

SAFIM_DATASET = "gonglinyuan/safim"
SAFIM_DATASET_REVISION = "be132cc15372e90b6f03a608e77f2d940e384edb"
SPLITS = ("block", "control", "api", "block_v2")
PRIMARY_SPLITS = ("block", "control", "api")
LANGS = ("cpp", "java", "python", "csharp")
POST_PROCESSORS = {
    "block": ["truncate_line_until_block"],
    "block_v2": ["truncate_line_until_block"],
    "control": ["truncate_control"],
    "api": ["truncate_api_call"],
}
MODES = ("standard", "infill")
N_PREDICT = 128
GREEDY = {"temperature": 0.0, "top_k": 1, "samplers": ["top_k"]}
RUNS_DIR = REPO_ROOT / "runs" / "safim"
GGUF_DIR = REPO_ROOT / "data" / "gguf"

# llama-server flags for quality runs: llama.vscode's completion preset batch sizes (they set
# /infill's prefix/suffix token budgets), `-np <slots>` slots sharing one unified KV pool.
# --slots 1 --servers K runs K one-slot servers under one GPU lock: each server decodes one request at a
# time (batch composition can't change outputs, D015) while the GPU still serves K requests at once.
# `--cache-ram 0` turns off the host-RAM prompt cache (default 8 GiB per server): with it each server's
# anonymous RSS grew to ~3 GB during a full run and 8 servers triggered the OOM killer (2026-12-22).
# 16,384 tokens fit every SAFIM item: the longest `standard` prompt is 15,866 tokens, + 128 generated.
# Neither flag changes outputs (checked: identical raw outputs; see the Evals2 worklog).
SERVER_ARGS = ["-b", "1024", "-ub", "1024", "--kv-unified", "--no-webui", "--cache-ram", "0"]
SERVER_CTX = 16384


# ------------------------------------------------------------------ data
def load_split(split: str) -> list[dict]:
    import datasets

    ds = datasets.load_dataset(SAFIM_DATASET, split, split="test", revision=SAFIM_DATASET_REVISION)
    out = []
    for m in ds:
        m = dict(m)
        m["unit_tests"] = json.loads(m["unit_tests"])
        out.append(m)
    return out


def load_ids(path: str | None) -> dict[str, set[str]] | None:
    """A subset file (configs/fast_eval_safim.json) -> {split: set(task_id)}."""
    if not path:
        return None
    cfg = json.loads(Path(path).read_text())
    return {s: set(ids) for s, ids in cfg["ids"].items()}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, obj: dict) -> None:
        with self._lock:
            self._f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self._f.flush()

    def close(self) -> None:
        self._f.close()


# ------------------------------------------------------------------ requests
def standard_prompt(problem: dict) -> str:
    prefix, suffix = get_infilling_parts(problem)
    return FIM_FORMATS["qwen"][0].format(prefix=prefix, suffix=suffix)


def remove_leading_spaces(text: str, n: int) -> str:
    """llama.vscode's removeLeadingSpaces: drop up to n leading spaces/tabs."""
    i = 0
    while i < len(text) and i < n and text[i] in " \t":
        i += 1
    return text[i:]


def generate_one(client, problem: dict, split: str, mode: str) -> dict:
    rec: dict[str, Any] = {"task_id": problem["task_id"], "lang": problem["lang"]}
    t0 = time.perf_counter()
    if mode == "standard":
        resp = client.completion(standard_prompt(problem), n_predict=N_PREDICT, cache_prompt=False, **GREEDY)
        raw = resp["content"]
        text = raw
    else:
        prefix, suffix = get_infilling_parts(problem)
        ctx = cursor_context(prefix, suffix)
        body = request_from_context(ctx, greedy=True, time_limits=False, id_slot=-1, cache_prompt=False)
        resp = client.infill(**body)
        raw = resp["content"]
        text = remove_leading_spaces(raw, ctx.spaces_to_remove)
        shown = postprocess_suggestion(raw, ctx)
        rec["vscode_discarded"] = shown is None
        rec["completion_vscode"] = apply_postprocessors(shown or "", problem, split, POST_PROCESSORS[split])
        rec["spaces_to_remove"] = ctx.spaces_to_remove
        rec["n_indent"] = ctx.n_indent
        rec["auto_trigger_ok"] = ctx.auto_trigger_ok
    rec["raw"] = raw
    rec["completion"] = apply_postprocessors(text, problem, split, POST_PROCESSORS[split])
    rec["tokens_evaluated"] = resp.get("tokens_evaluated")
    rec["tokens_predicted"] = resp.get("tokens_predicted")
    rec["stop_type"] = resp.get("stop_type")
    rec["truncated"] = resp.get("truncated")
    timings = resp.get("timings") or {}
    rec["prompt_ms"] = timings.get("prompt_ms")
    rec["predicted_ms"] = timings.get("predicted_ms")
    rec["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return rec


# ------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    import subprocess

    sha = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def safim_head() -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(SAFIM_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def resolve_gguf(model: str, gguf: str | None) -> Path:
    if gguf:
        return Path(gguf)
    return GGUF_DIR / f"{model}.gguf"


# ------------------------------------------------------------------ phases
def server_command(backend: str, tree: str = "upstream") -> list[str]:
    """scripts/llama.sh command for llama-server; `tree` "tercel" serves from the fork (ternary students)."""
    return [str(REPO_ROOT / "scripts" / "llama.sh"), *(["--tree", tree] if tree != "upstream" else []),
            "--backend", backend, "llama-server"]


def generate(model: str, gguf: Path, mode: str, splits: Iterable[str], ids: dict | None,
             ngl: int, backend: str, slots: int, servers: int, note: str | None, tree: str = "upstream") -> None:
    import contextlib
    import os

    from tercel.eval.client import acquire_gpu_lock

    todo: dict[str, list[dict]] = {}
    for split in splits:
        out_dir = RUNS_DIR / model / mode / split
        done = {r["task_id"] for r in read_jsonl(out_dir / "generations.jsonl")}
        problems = [p for p in load_split(split) if (ids is None or p["task_id"] in ids.get(split, ())) and p["task_id"] not in done]
        if problems:
            todo[split] = problems
        print(f"[{model}/{mode}/{split}] {len(done)} generated, {len(problems)} to do", flush=True)
    if not todo:
        return

    gguf_sha = sha256_file(gguf)
    server_cmd = server_command(backend, tree)
    # One GPU lock for all servers, held for their lifetime (each server inherits the fd).
    lock_fd = acquire_gpu_lock() if ngl != 0 and backend != "cpu" else None
    try:
        with contextlib.ExitStack() as stack:
            srvs = [stack.enter_context(LlamaServer(
                gguf, server_cmd=server_cmd, ctx_size=SERVER_CTX, ngl=ngl, extra_args=[*SERVER_ARGS, "-np", str(slots)],
                log_path=RUNS_DIR / model / (f"server-{mode}.log" if servers == 1 else f"server-{mode}-{i}.log"),
                gpu_lock=False, lock_fd=lock_fd)) for i in range(servers)]
            _generate_on(srvs, model, gguf, gguf_sha, mode, todo, slots, note, tree)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


def _generate_on(srvs: list, model: str, gguf: Path, gguf_sha: str, mode: str, todo: dict[str, list[dict]],
                 slots: int, note: str | None, tree: str) -> None:
    import queue

    srv = srvs[0]
    props = srv.client.props()
    # a request takes a free slot token, so no server ever has more than `slots` requests in flight
    tokens: queue.Queue = queue.Queue()
    for s in srvs:
        for _ in range(slots):
            tokens.put(s.client)

    def run_one(p: dict, split: str) -> dict:
        client = tokens.get()
        try:
            return generate_one(client, p, split, mode)
        finally:
            tokens.put(client)

    workers = slots * len(srvs)
    for split, problems in todo.items():
        out_dir = RUNS_DIR / model / mode / split
        meta = {
            "model": model, "gguf": str(gguf.relative_to(REPO_ROOT) if gguf.is_relative_to(REPO_ROOT) else gguf),
            "gguf_sha256": gguf_sha, "mode": mode, "split": split, "host": socket.gethostname(),
            "server_cmd": " ".join(srv.command()), "llama_tree": tree, "build_info": props.get("build_info"),
            "n_servers": len(srvs), "slots_per_server": slots,
            "llama_cpp_props": {k: props.get(k) for k in ("n_ctx", "total_slots", "model_path")},
            "dataset": SAFIM_DATASET, "dataset_revision": SAFIM_DATASET_REVISION,
            "safim_commit": safim_head(), "tercel_commit": git_head(),
            "n_predict": N_PREDICT, "sampling": GREEDY, "cache_prompt": False,
            "post_processors": POST_PROCESSORS[split], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "note": note,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "meta.json", "a") as f:  # one line per (resumed) generation session
            f.write(json.dumps(meta) + "\n")
        writer = JsonlWriter(out_dir / "generations.jsonl")
        t0, n = time.time(), 0
        try:
            with ThreadPoolExecutor(workers) as pool:
                for rec in pool.map(lambda p: run_one(p, split), problems):
                    writer.write(rec)
                    n += 1
                    if n % 500 == 0 or n == len(problems):
                        el = time.time() - t0
                        print(f"[{model}/{mode}/{split}] gen {n}/{len(problems)} {n / el:.1f} it/s", flush=True)
        finally:
            writer.close()


def score(model: str, mode: str, splits: Iterable[str], ids: dict | None, port: int, workers: int) -> None:
    exec_utils.build_execeval(argparse.Namespace(port=port))
    exec_utils.get_execeval().get_runtimes()  # fail fast if ExecEval is not up
    for split in splits:
        out_dir = RUNS_DIR / model / mode / split
        gens = {g["task_id"]: g for g in read_jsonl(out_dir / "generations.jsonl")}
        done = {r["task_id"] for r in read_jsonl(out_dir / "results.jsonl")}
        problems = [p for p in load_split(split) if (ids is None or p["task_id"] in ids.get(split, ())) and p["task_id"] in gens and p["task_id"] not in done]
        print(f"[{model}/{mode}/{split}] {len(done)} scored, {len(problems)} to score", flush=True)
        if not problems:
            continue

        def score_one(p: dict) -> dict:
            g = gens[p["task_id"]]
            r = evaluate_one(p, {"task_id": p["task_id"], "completion": g["completion"]})
            out = {"task_id": p["task_id"], "lang": p["lang"], "result": r["result"], "passed": r["passed"]}
            if "completion_vscode" in g:
                if g["completion_vscode"] == g["completion"]:
                    out["passed_vscode"], out["result_vscode"] = r["passed"], r["result"]
                else:
                    rv = evaluate_one(p, {"task_id": p["task_id"], "completion": g["completion_vscode"]})
                    out["passed_vscode"], out["result_vscode"] = rv["passed"], rv["result"]
            return out

        writer = JsonlWriter(out_dir / "results.jsonl")
        t0, n = time.time(), 0
        try:
            with ThreadPoolExecutor(workers) as pool:
                for rec in pool.map(score_one, problems):
                    writer.write(rec)
                    n += 1
                    if n % 1000 == 0 or n == len(problems):
                        print(f"[{model}/{mode}/{split}] score {n}/{len(problems)} {n / (time.time() - t0):.1f} it/s", flush=True)
        finally:
            writer.close()


def outcome(result: Any) -> str | None:
    """show_detailed_results.py's failure category for one failed item."""
    if isinstance(result, str):
        return None if result == "EXACT_MATCH" else result
    kinds = {rr["exec_outcome"] for rr in result if rr["exec_outcome"] != "PASSED"}
    return "MIXED" if len(kinds) > 1 else next(iter(kinds))


def summarize_split(model: str, mode: str, split: str, ids: dict | None) -> dict | None:
    out_dir = RUNS_DIR / model / mode / split
    results = read_jsonl(out_dir / "results.jsonl")
    if ids is not None:
        results = [r for r in results if r["task_id"] in ids.get(split, ())]
        expected = len(ids.get(split, ()))
    else:
        expected = len(load_split(split))
    if not results:
        return None
    by_id = {r["task_id"]: r for r in results}  # last write wins if an item was rescored
    results = list(by_id.values())
    passed, total = Counter(), Counter()
    outcomes = Counter()
    passed_vs = 0
    for r in results:
        for key in (r["lang"], "all"):
            total[key] += 1
            passed[key] += int(r["passed"])
        if not r["passed"]:
            outcomes[outcome(r["result"])] += 1
        passed_vs += int(r.get("passed_vscode", r["passed"]))
    n = total["all"]
    p = passed["all"] / n
    gens = {g["task_id"]: g for g in read_jsonl(out_dir / "generations.jsonl")}
    toks = [gens[t]["tokens_evaluated"] for t in by_id if t in gens and gens[t].get("tokens_evaluated") is not None]
    summary = {
        "model": model, "mode": mode, "split": split, "n": n, "expected": expected, "complete": n == expected,
        "pass@1": 100 * p, "se": 100 * math.sqrt(p * (1 - p) / n),
        "per_lang": {lang: 100 * passed[lang] / total[lang] for lang in LANGS if total[lang]},
        "n_per_lang": {lang: total[lang] for lang in LANGS if total[lang]},
        "outcomes": dict(outcomes),
        "pass@1_vscode_postprocess": 100 * passed_vs / n if mode == "infill" else None,
        "prompt_tokens_mean": sum(toks) / len(toks) if toks else None,
        "prompt_tokens_max": max(toks) if toks else None,
    }
    return summary


def summarize(model: str, mode: str, splits: Iterable[str], ids: dict | None, subset_name: str | None) -> dict:
    rows = {}
    for split in splits:
        s = summarize_split(model, mode, split, ids)
        if s is None:
            continue
        rows[split] = s
        name = f"summary-{subset_name}.json" if subset_name else "summary.json"
        (RUNS_DIR / model / mode / split / name).write_text(json.dumps(s, indent=2) + "\n")
    if all(s in rows for s in PRIMARY_SPLITS):
        rows["avg_block_control_api"] = sum(rows[s]["pass@1"] for s in PRIMARY_SPLITS) / 3
    return rows


def gold_check(splits: Iterable[str], per_lang: int, port: int, workers: int, seed: int = 0) -> dict:
    """Run the ground-truth completion of a seeded sample of items through ExecEval.

    evaluate_one short-circuits ground truth to PASSED, so this calls SAFIM's run_test directly.
    A healthy ExecEval passes (nearly) all of them; failures show runtime or time-limit problems.
    """
    import random

    exec_utils.build_execeval(argparse.Namespace(port=port))
    report = {}
    for split in splits:
        problems = [p for p in load_split(split) if p["unit_tests"]]
        if not problems:
            continue
        rng = random.Random(seed)
        sample = []
        for lang in LANGS:
            pool = [p for p in problems if p["lang"] == lang]
            sample += rng.sample(pool, min(per_lang, len(pool)))

        def one(p):
            result, passed = exec_utils.run_test(p, {"task_id": p["task_id"], "completion": p["ground_truth"]})
            return p["task_id"], p["lang"], passed, None if passed else outcome(result)

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one, sample))
        by_lang = defaultdict(lambda: [0, 0])
        for _, lang, passed, _ in rows:
            by_lang[lang][0] += int(passed)
            by_lang[lang][1] += 1
        report[split] = {
            "passed": sum(r[2] for r in rows), "n": len(rows),
            "per_lang": {k: f"{v[0]}/{v[1]}" for k, v in by_lang.items()},
            "failures": [(t, o) for t, _, ok, o in rows if not ok],
        }
        print(split, json.dumps(report[split]), flush=True)
    return report


def compare(model_a: str, model_b: str, mode: str, splits: Iterable[str]) -> dict:
    """Agreement of two runs on their common items: raw output, post-processed completion, pass/fail.

    Used for the D015 slot measurement (1 vs 8 server slots) and run-to-run repeatability. A pass/fail
    comparison needs both runs scored; pass@1 deltas are on the common scored items."""
    report: dict[str, Any] = {"a": model_a, "b": model_b, "mode": mode, "splits": {}}
    tot = Counter()
    for split in splits:
        ga = {g["task_id"]: g for g in read_jsonl(RUNS_DIR / model_a / mode / split / "generations.jsonl")}
        gb = {g["task_id"]: g for g in read_jsonl(RUNS_DIR / model_b / mode / split / "generations.jsonl")}
        ra = {r["task_id"]: r for r in read_jsonl(RUNS_DIR / model_a / mode / split / "results.jsonl")}
        rb = {r["task_id"]: r for r in read_jsonl(RUNS_DIR / model_b / mode / split / "results.jsonl")}
        common = sorted(ga.keys() & gb.keys())
        if not common:
            continue
        c = Counter(n=len(common), raw_same=sum(ga[t]["raw"] == gb[t]["raw"] for t in common),
                    completion_same=sum(ga[t]["completion"] == gb[t]["completion"] for t in common))
        scored = [t for t in common if t in ra and t in rb]
        c["n_scored"] = len(scored)
        c["pass_same"] = sum(ra[t]["passed"] == rb[t]["passed"] for t in scored)
        c["pass_a"] = sum(bool(ra[t]["passed"]) for t in scored)
        c["pass_b"] = sum(bool(rb[t]["passed"]) for t in scored)
        tot.update(c)
        report["splits"][split] = {**c, "raw_agreement": c["raw_same"] / c["n"],
                                   "differing_raw": [t for t in common if ga[t]["raw"] != gb[t]["raw"]]}
    report["all"] = {**tot, "raw_agreement": tot["raw_same"] / tot["n"] if tot["n"] else None,
                     "completion_agreement": tot["completion_same"] / tot["n"] if tot["n"] else None,
                     "pass_agreement": tot["pass_same"] / tot["n_scored"] if tot["n_scored"] else None}
    return report


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["run", "generate", "score", "summary", "gold-check", "compare"])
    ap.add_argument("--against", default=None, help="compare: the second run name")
    ap.add_argument("--model", help="run name (required except for gold-check); GGUF defaults to data/gguf/<model>.gguf")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--mode", choices=MODES, default="infill")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--ids", default=None, help="subset file, e.g. configs/fast_eval_safim.json")
    ap.add_argument("--backend", choices=["cuda", "cpu"], default="cuda", help="scripts/llama.sh build to serve with")
    ap.add_argument("--tree", choices=["upstream", "tercel"], default="upstream",
                    help="scripts/llama.sh tree to serve with (tercel = the fork, needed for ternary students)")
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers (cuda backend); the GPU lock is taken automatically")
    ap.add_argument("--slots", type=int, default=8, help="llama-server -np per server; requests in flight per server")
    ap.add_argument("--servers", type=int, default=1, help="one-slot servers under one GPU lock (use with --slots 1)")
    ap.add_argument("--score-workers", type=int, default=16, help="concurrent ExecEval requests")
    ap.add_argument("--execeval-port", type=int, default=5000)
    ap.add_argument("--note", default=None, help="free-text provenance note stored in meta.json")
    args = ap.parse_args()

    ids = load_ids(args.ids)
    subset_name = Path(args.ids).stem if args.ids else None
    if args.phase == "gold-check":
        gold_check(args.splits, per_lang=25, port=args.execeval_port, workers=args.score_workers)
        return
    if not args.model:
        ap.error("--model is required")
    if args.phase == "compare":
        rep = compare(args.model, args.against, args.mode, args.splits)
        print(json.dumps({k: v for k, v in rep.items() if k != "splits"} |
                         {"splits": {s: {k: v for k, v in d.items() if k != "differing_raw"} for s, d in rep["splits"].items()}},
                         indent=1))
        return
    if args.phase in ("run", "generate"):
        ngl = 0 if args.backend == "cpu" else args.ngl
        generate(args.model, resolve_gguf(args.model, args.gguf), args.mode, args.splits, ids, ngl, args.backend,
                 args.slots, args.servers, args.note, tree=args.tree)
    if args.phase in ("run", "score"):
        score(args.model, args.mode, args.splits, ids, args.execeval_port, args.score_workers)
    rows = summarize(args.model, args.mode, args.splits, ids, subset_name)
    for split, s in rows.items():
        if isinstance(s, dict):
            print(f"{args.model:28s} {args.mode:8s} {split:9s} n={s['n']:5d}{'' if s['complete'] else '*'} "
                  f"pass@1={s['pass@1']:6.2f} ±{s['se']:.2f}  " + " ".join(f"{k}={v:.1f}" for k, v in s["per_lang"].items()))
        else:
            print(f"{args.model:28s} {args.mode:8s} {split}: {s:.2f}")


if __name__ == "__main__":
    main()
