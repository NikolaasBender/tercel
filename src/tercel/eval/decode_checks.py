"""E21: decode-side checks on the E10 600M student, paired against the teacher and stock Q4_K_M.

Measurements D1-D4 and the on-policy pre-check (P4) of docs/literature/distill-efficiency.md §3.2-3.3.
Everything lands in ``runs/e21/`` (gitignored).

* ``truncate``: post-hoc loop truncation of saved generations, no new decoding. Fast-SAFIM ``infill`` raw outputs
  are cut at the first repeated line (a stripped line of > 3 chars seen earlier in the output) or at the first
  repeated 16-token n-gram, then go through SAFIM's post-processors and ExecEval again (an item whose
  post-processed completion is unchanged keeps its saved result). Own-repo ``content`` is cut the same way and
  re-scored through llama.vscode's post-processing and strict EM.
* ``safim``: fast SAFIM ``infill`` (block, api) on one CPU server under several sampler configs (``CONFIGS``:
  greedy base, DRY, repeat penalty). The configs of one item run back to back on one slot with
  ``cache_prompt``, so each prompt is prefilled once; the base config runs first, from an empty cache.
* ``editor``: seeded subsets (``EDITOR_SAMPLE``) of own-repo-v2 and the E18 abstain set C under argmax and editor
  decoding at top_k 40/10/3 (``MODES``), modes interleaved per item the same way (the first mode prefills).
* ``onpolicy``: the student's looping fast-SAFIM block items are decoded again with ``return_tokens``; the
  teacher (Hugging Face, fp32 CPU) scores the exact server prompt plus the student's tokens in one forward pass.
  Reports where the student's loop-entry token ranks under the teacher.
* ``tables``: every table of the report (``runs/e21/tables.md``, ``runs/e21/tables.json``).

Loop (to the cap): ``tokens_predicted >= 128`` and ``loop_kind`` finds a stripped line of > 3 chars repeated
>= 3x or a >= 6-char span repeated 3x back to back (the distill-efficiency.md §0 detector).

CLI::

    uv run python -m tercel.eval.decode_checks truncate
    uv run python -m tercel.eval.decode_checks safim --name <run> --gguf <gguf> [--tree tercel] [--threads 8]
    uv run python -m tercel.eval.decode_checks editor --name <run> --gguf <gguf> [--tree tercel] [--modes ...]
    uv run python -m tercel.eval.decode_checks onpolicy
    uv run python -m tercel.eval.decode_checks tables
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tercel.eval.client import REPO_ROOT, LlamaServer

OUT = REPO_ROOT / "runs" / "e21"
FAST_IDS = REPO_ROOT / "configs" / "fast_eval_safim.json"
TEACHER_HF = REPO_ROOT / "checkpoints" / "teacher-0.5b-sft"
STUDENT = "student-e10tv1-600M"
STUDENT_GGUF = "runs/e10-tv1/b500/gguf/e10tv1-b500-step36622-600M-tq2_0.gguf"
TEACHER = "teacher-e05-lr5e-6"
STOCK = "qwen2.5-coder-0.5b-q4_k_m"
SAFIM_MODELS = (STUDENT, "student-e10tv1-300M", TEACHER, STOCK, "qwen2.5-coder-0.5b-bf16")
SAFIM_SPLITS = ("block", "control", "api")
# own-repo runs with saved outputs: (label, runs/ownrepo dir, mode)
OWNREPO_SAVED = (
    (STUDENT, "student-e10tv1-600M-full", "editor"),
    (TEACHER, "teacher-e05-lr5e-6-full", "editor"),
    (TEACHER, "teacher-e05-lr5e-6-full", "argmax"),
    (STOCK, "qwen2.5-coder-0.5b-q4_k_m-cpu-full", "editor"),
    (STOCK, "qwen2.5-coder-0.5b-q4_k_m-full", "argmax"),
)
N_PREDICT = 128
NGRAM = 16
TOPK_VETO = 25

DRY = {"dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 64,
       "dry_sequence_breakers": ["\n", ":", "\"", "*"]}  # the fork's defaults (common/common.h), sent explicitly
CONFIGS: dict[str, dict[str, Any]] = {
    "base": {},
    "dry0.4": {"samplers": ["dry", "top_k"], "dry_multiplier": 0.4, **DRY},
    "dry0.8": {"samplers": ["dry", "top_k"], "dry_multiplier": 0.8, **DRY},
    "rep1.1": {"samplers": ["penalties", "top_k"], "repeat_penalty": 1.1, "repeat_last_n": 64},
}
_EDITOR = ["top_k", "top_p", "infill", "temperature"]
MODES: dict[str, dict[str, Any]] = {
    "editor": {"samplers": _EDITOR, "top_k": 40, "top_p": 0.99, "temperature": 0.0},  # = ownrepo_common "editor"
    "editor-k10": {"samplers": _EDITOR, "top_k": 10, "top_p": 0.99, "temperature": 0.0},
    "editor-k3": {"samplers": _EDITOR, "top_k": 3, "top_p": 0.99, "temperature": 0.0},
    "argmax": {"samplers": ["top_k"], "top_k": 1, "temperature": 0.0},  # = ownrepo_common "argmax"
}
EDITOR_SETS = {"ownrepo": "evals/own-repo/ownrepo-v2.jsonl", "C": "runs/e18/items/C.jsonl"}
# CPU budget: a seeded random subset of each set, the same ids for every model
EDITOR_SAMPLE = {"ownrepo": 400, "C": 150}
SEED = 20261226


def editor_items(s: str) -> list[dict]:
    import random

    from tercel.eval.ownrepo_common import read_jsonl as read_sha_jsonl

    items = read_sha_jsonl(REPO_ROOT / EDITOR_SETS[s])
    keep = set(random.Random(f"{SEED}-{s}").sample(sorted(it["id"] for it in items), EDITOR_SAMPLE[s]))
    return [it for it in items if it["id"] in keep]


# ------------------------------------------------------------------ loop detection and truncation
def loop_kind(text: str) -> str | None:
    c = Counter(s for s in (line.strip() for line in text.split("\n")) if len(s) > 3)
    if c and max(c.values()) >= 3:
        return "line"
    if re.search(r"(.{6,}?)\1\1", text, re.S):
        return "span"
    return None


def is_loop(text: str, n_gen: int | None) -> bool:
    return (n_gen or 0) >= N_PREDICT and loop_kind(text) is not None


def cut_line(text: str) -> str:
    """``text`` up to the start of the first line (stripped, > 3 chars) that already occurred in ``text``."""
    seen: set[str] = set()
    pos = 0
    for line in text.split("\n"):
        s = line.strip()
        if len(s) > 3:
            if s in seen:
                return text[:pos]
            seen.add(s)
        pos += len(line) + 1
    return text


def cut_ngram(text: str, tok) -> str:
    """``text`` up to the first token that starts a repeat of an earlier ``NGRAM``-token window."""
    ids = tok.raw(text)
    seen: set[tuple[int, ...]] = set()
    for j in range(len(ids) - NGRAM + 1):
        w = tuple(ids[j:j + NGRAM])
        if w in seen:
            head = tok.decode(ids[:j])
            return head if text.startswith(head) else text
        seen.add(w)
    return text


def tokenizer():
    from transformers import AutoTokenizer

    from tercel.infill_format import InfillTokenizer

    return InfillTokenizer(AutoTokenizer.from_pretrained(str(TEACHER_HF)))


# ------------------------------------------------------------------ io
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut by a kill; redone on resume
            pass
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fast_ids() -> dict[str, list[str]]:
    return json.loads(FAST_IDS.read_text())["ids"]


def cpu_server(gguf: str, tree: str, threads: int, log: Path) -> LlamaServer:
    from tercel.eval.safim import SERVER_ARGS, SERVER_CTX, server_command

    return LlamaServer(gguf, server_cmd=server_command("cpu", tree), ctx_size=SERVER_CTX, ngl=0,
                       extra_args=[*SERVER_ARGS, "-np", "1", "-t", str(threads), "-tb", str(threads)], log_path=log)


def write_meta(out_dir: Path, srv: LlamaServer, gguf: str, tree: str, extra: dict) -> None:
    from tercel.eval.ownrepo_common import file_sha256, git_rev

    props = srv.client.props()
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gguf": gguf, "gguf_sha256": file_sha256(gguf),
            "server_cmd": " ".join(srv.command()), "llama_tree": tree, "build_info": props.get("build_info"),
            "tercel_commit": git_rev(), **extra}
    out_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(out_dir / "meta.jsonl", meta)


# ------------------------------------------------------------------ 1. truncation
def _safim_problems(split: str, keep: set[str]) -> dict[str, dict]:
    from tercel.eval.safim import load_split

    return {p["task_id"]: p for p in load_split(split) if p["task_id"] in keep}


def safim_rescore(problems: dict[str, dict], split: str, raws: dict[str, str], saved: dict[str, dict],
                  cuts: dict[str, Callable[[str], str]], workers: int = 16) -> dict[str, dict[str, dict]]:
    """For each cut: {task_id: {"passed", "changed", "loop", "n_chars"}}; unchanged completions keep ``saved``."""
    from concurrent.futures import ThreadPoolExecutor

    from tercel.eval.safim import POST_PROCESSORS, evaluate_one, remove_leading_spaces
    from tercel.infill_format import cursor_context
    from prompt_utils import apply_postprocessors, get_infilling_parts  # SAFIM, on sys.path via tercel.eval.safim

    out: dict[str, dict[str, dict]] = {}
    for name, cut in cuts.items():
        jobs = []
        res: dict[str, dict] = {}
        for tid, raw in raws.items():
            p = problems[tid]
            ctx = cursor_context(*get_infilling_parts(p))
            c = cut(raw)
            comp = apply_postprocessors(remove_leading_spaces(c, ctx.spaces_to_remove), p, split, POST_PROCESSORS[split])
            orig = apply_postprocessors(remove_leading_spaces(raw, ctx.spaces_to_remove), p, split, POST_PROCESSORS[split])
            res[tid] = {"changed": comp != orig, "cut": c != raw, "n_chars": len(c)}
            if comp == orig:
                res[tid]["passed"] = bool(saved[tid]["passed"])
            else:
                jobs.append((tid, comp))

        def one(job: tuple[str, str]) -> tuple[str, bool]:
            tid, comp = job
            r = evaluate_one(problems[tid], {"task_id": tid, "completion": comp})
            return tid, bool(r["passed"])

        with ThreadPoolExecutor(workers) as pool:
            for tid, ok in pool.map(one, jobs):
                res[tid]["passed"] = ok
        out[name] = res
    return out


def ownrepo_rescore(items: dict[str, dict], rows: list[dict], cuts: dict[str, Callable[[str], str]]) -> dict[str, dict[str, dict]]:
    from tercel.eval.ownrepo_common import target_display
    from tercel.infill_format import VscodeConfig, cursor_context, postprocess_suggestion

    cfg = VscodeConfig()
    out: dict[str, dict[str, dict]] = {name: {} for name in cuts}
    for r in rows:
        it = items[r["id"]]
        ctx = cursor_context(it["before"], it["after"], cfg)
        tgt = target_display(it, ctx)
        for name, cut in cuts.items():
            c = cut(r["content"])
            shown = postprocess_suggestion(c, ctx)
            out[name][r["id"]] = {"em_strict": shown is not None and shown == tgt, "cut": c != r["content"],
                                  "changed": shown != r["shown"],
                                  "shown_nonempty": shown is not None and shown.strip() != ""}
    return out


def cmd_truncate(args: argparse.Namespace) -> None:
    import argparse as _ap

    from tercel.eval.ownrepo_common import read_jsonl as read_sha_jsonl
    from tercel.eval.safim import RUNS_DIR, exec_utils

    exec_utils.build_execeval(_ap.Namespace(port=args.execeval_port))
    exec_utils.get_execeval().get_runtimes()
    tok = tokenizer()
    cuts = {"orig": lambda t: t, "line": cut_line, "ngram16": lambda t: cut_ngram(t, tok)}
    ids = fast_ids()
    out_dir = OUT / "truncate"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SAFIM_SPLITS:
        problems = _safim_problems(split, set(ids[split]))
        for model in SAFIM_MODELS:
            dest = out_dir / f"safim-{model}-{split}.json"
            if dest.exists():
                continue
            d = RUNS_DIR / model / "infill" / split
            gens = {g["task_id"]: g for g in read_jsonl(d / "generations.jsonl") if g["task_id"] in problems}
            saved = {r["task_id"]: r for r in read_jsonl(d / "results.jsonl") if r["task_id"] in problems}
            raws = {t: g["raw"] for t, g in gens.items()}
            res = safim_rescore(problems, split, raws, saved, cuts)
            for t, g in gens.items():
                res["orig"][t]["loop"] = is_loop(g["raw"], g["tokens_predicted"])
                res["orig"][t]["n_gen"] = g["tokens_predicted"]
            bad = [t for t in raws if res["orig"][t]["passed"] != bool(saved[t]["passed"])]
            if bad:
                raise AssertionError(f"{model}/{split}: re-applying the post-processor changed {len(bad)} completions")
            dest.write_text(json.dumps(res) + "\n")
            print(f"[truncate] safim {model} {split}: " + " ".join(
                f"{k}={100 * np.mean([v['passed'] for v in r.values()]):.2f}" for k, r in res.items()), flush=True)

    items = {it["id"]: it for it in read_sha_jsonl(REPO_ROOT / EDITOR_SETS["ownrepo"])}
    runs = [(lab, REPO_ROOT / "runs" / "ownrepo" / d / f"items-{m}.jsonl", m) for lab, d, m in OWNREPO_SAVED]
    for name in sorted(p.name for p in (OUT / "editor").glob("*")) if (OUT / "editor").exists() else []:
        for m in MODES:
            p = OUT / "editor" / name / "ownrepo" / f"items-{m}.jsonl"
            if p.exists():
                runs.append((f"e21:{name}", p, m))
    for lab, path, mode in runs:
        dest = out_dir / f"ownrepo-{lab.replace(':', '_')}-{path.parent.name}-{mode}.json"
        if dest.exists():
            continue
        rows = read_jsonl(path)
        res = ownrepo_rescore(items, rows, cuts)
        for r in rows:
            res["orig"][r["id"]]["loop"] = is_loop(r["content"], r.get("n_gen"))
        mism = [r["id"] for r in rows if res["orig"][r["id"]]["em_strict"] != bool(r["em_strict"])]
        if mism:
            raise AssertionError(f"{path}: re-scoring the saved content changed EM on {len(mism)} items")
        dest.write_text(json.dumps({"label": lab, "source": str(path.relative_to(REPO_ROOT)), "mode": mode, **res}) + "\n")
        print(f"[truncate] ownrepo {lab} {mode}: " + " ".join(
            f"{k}={100 * np.mean([v['em_strict'] for v in r.values()]):.2f}" for k, r in res.items()), flush=True)


# ------------------------------------------------------------------ 2/3. sampler configs on fast SAFIM
def cmd_safim(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tercel.eval.safim import POST_PROCESSORS, evaluate_one, exec_utils, load_split, remove_leading_spaces
    from tercel.infill_format import cursor_context, request_from_context
    from prompt_utils import apply_postprocessors, get_infilling_parts  # SAFIM

    exec_utils.build_execeval(argparse.Namespace(port=args.execeval_port))
    exec_utils.get_execeval().get_runtimes()
    ids = fast_ids()
    configs = args.configs
    out_root = OUT / "safim" / args.name
    with cpu_server(args.gguf, args.tree, args.threads, out_root / "server.log") as srv:
        write_meta(out_root, srv, args.gguf, args.tree, {"configs": {c: CONFIGS[c] for c in configs},
                                                          "n_predict": N_PREDICT, "cache_prompt": True, "id_slot": 0})
        for split in args.splits:
            keep = set(ids[split])
            problems = [p for p in load_split(split) if p["task_id"] in keep]
            done = {c: {g["task_id"] for g in read_jsonl(out_root / c / split / "generations.jsonl")} for c in configs}
            for c in configs:
                (out_root / c / split).mkdir(parents=True, exist_ok=True)
            t0, n = time.time(), 0
            with ThreadPoolExecutor(args.score_workers) as pool:
                futs = []
                for p in problems:
                    if all(p["task_id"] in done[c] for c in configs):
                        continue
                    prefix, suffix = get_infilling_parts(p)
                    ctx = cursor_context(prefix, suffix)
                    for c in configs:  # back to back on slot 0: the first config prefills, the rest hit the cache
                        if p["task_id"] in done[c]:
                            continue
                        body = request_from_context(ctx, greedy=True, time_limits=False, id_slot=0, cache_prompt=True,
                                                    **CONFIGS[c])
                        resp = srv.client.infill(**body)
                        raw = resp["content"]
                        comp = apply_postprocessors(remove_leading_spaces(raw, ctx.spaces_to_remove), p, split,
                                                    POST_PROCESSORS[split])
                        timings = resp.get("timings") or {}
                        rec = {"task_id": p["task_id"], "lang": p["lang"], "config": c, "raw": raw, "completion": comp,
                               "tokens_evaluated": resp.get("tokens_evaluated"), "tokens_cached": resp.get("tokens_cached"),
                               "tokens_predicted": resp.get("tokens_predicted"), "stop_type": resp.get("stop_type"),
                               "prompt_ms": timings.get("prompt_ms"), "predicted_ms": timings.get("predicted_ms")}
                        append_jsonl(out_root / c / split / "generations.jsonl", rec)
                        futs.append(pool.submit(_score_safim, evaluate_one, p, rec, out_root / c / split / "results.jsonl"))
                    n += 1
                    if n % 50 == 0:
                        print(f"[safim {args.name}/{split}] {n} items {n / (time.time() - t0):.2f} it/s", flush=True)
                for f in futs:
                    f.result()
            # score anything generated by an earlier, killed session
            for c in configs:
                d = out_root / c / split
                scored = {r["task_id"] for r in read_jsonl(d / "results.jsonl")}
                todo = [g for g in read_jsonl(d / "generations.jsonl") if g["task_id"] not in scored]
                byid = {p["task_id"]: p for p in problems}
                for g in todo:
                    _score_safim(evaluate_one, byid[g["task_id"]], g, d / "results.jsonl")
            print(f"[safim {args.name}/{split}] done", flush=True)


def _score_safim(evaluate_one, problem: dict, rec: dict, path: Path) -> None:
    r = evaluate_one(problem, {"task_id": rec["task_id"], "completion": rec["completion"]})
    append_jsonl(path, {"task_id": rec["task_id"], "lang": rec["lang"], "passed": bool(r["passed"])})


# ------------------------------------------------------------------ 4. editor modes (own-repo, abstain C)
def cmd_editor(args: argparse.Namespace) -> None:
    from tercel.eval.ownrepo_common import target_display
    from tercel.infill_format import VscodeConfig, cursor_context, postprocess_suggestion, vscode_request

    cfg = VscodeConfig()
    out_root = OUT / "editor" / args.name
    with cpu_server(args.gguf, args.tree, args.threads, out_root / "server.log") as srv:
        write_meta(out_root, srv, args.gguf, args.tree, {"modes": {m: MODES[m] for m in args.modes}, "sets": args.sets,
                                                          "sample": EDITOR_SAMPLE, "seed": SEED, "max_items": args.max_items,
                                                          "cache_prompt": True, "id_slot": 0})
        for s in args.sets:
            items = editor_items(s)[: args.max_items or None]
            d = out_root / s
            d.mkdir(parents=True, exist_ok=True)
            done = {m: {r["id"] for r in read_jsonl(d / f"items-{m}.jsonl")} for m in args.modes}
            t0, n = time.time(), 0
            for it in items:
                if all(it["id"] in done[m] for m in args.modes):
                    continue
                ctx = cursor_context(it["before"], it["after"], cfg)
                tgt = target_display(it, ctx) if it.get("middle") else None
                for m in args.modes:  # back to back on slot 0: the first mode prefills, the rest hit the cache
                    if it["id"] in done[m]:
                        continue
                    body = vscode_request(it["before"], it["after"], it["chunks"], cfg=cfg, time_limits=False,
                                          id_slot=0, n_cmpl=1, cache_prompt=True, **MODES[m])
                    r = srv.client._post("/infill", body)
                    content = r.get("content", "")
                    shown = postprocess_suggestion(content, ctx)
                    rec = {"id": it["id"], "kind": it.get("kind"), "lang": it.get("lang"), "mode": m, "content": content,
                           "shown": shown, "stop_type": r.get("stop_type"), "n_prompt": r.get("tokens_evaluated"),
                           "n_cache": r.get("tokens_cached"), "n_gen": r.get("tokens_predicted"),
                           "raw_nonempty": content.strip() != "", "shown_nonempty": shown is not None and shown.strip() != ""}
                    if it.get("middle"):
                        rec["target"] = tgt
                        rec["em_strict"] = shown is not None and shown == tgt
                    append_jsonl(d / f"items-{m}.jsonl", rec)
                n += 1
                if n % 50 == 0:
                    print(f"[editor {args.name}/{s}] {n} items {n / (time.time() - t0):.3f} it/s", flush=True)
            print(f"[editor {args.name}/{s}] done", flush=True)


# ------------------------------------------------------------------ 5. on-policy pre-check
def loop_segments(text: str) -> list[int] | None:
    """Char offsets where each copy of the loop starts (copy 1 = first occurrence); the loop entry is
    ``offsets[1]``, moved to the first non-blank character of that copy."""
    lines = text.split("\n")
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    stripped = [line.strip() for line in lines]
    c = Counter(s for s in stripped if len(s) > 3)
    if c and max(c.values()) >= 3:
        first = next(s for s in stripped if len(s) > 3 and c[s] >= 3)
        offs = [starts[i] + (len(lines[i]) - len(lines[i].lstrip())) for i, s in enumerate(stripped) if s == first]
        return offs
    m = re.search(r"(.{6,}?)\1\1", text, re.S)
    if not m:
        return None
    unit = m.group(1)
    lead = len(unit) - len(unit.lstrip())
    offs = [m.start() + k * len(unit) + lead for k in range(3)]
    k = 3
    while text.startswith(unit, m.start() + k * len(unit)):
        offs.append(m.start() + k * len(unit) + lead)
        k += 1
    return offs


def token_at(char_ends: list[int], offset: int) -> int:
    """Index of the token covering char ``offset`` (``char_ends[i]`` = text length after token i)."""
    for i, e in enumerate(char_ends):
        if e > offset:
            return i
    return len(char_ends) - 1


def cmd_onpolicy(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    from tercel.eval.safim import RUNS_DIR, load_split
    from tercel.infill_format import ServerConfig, cursor_context, render_infill, request_from_context
    from prompt_utils import get_infilling_parts  # SAFIM

    out_dir = OUT / "onpolicy"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = set(fast_ids()["block"])
    gens = [g for g in read_jsonl(RUNS_DIR / STUDENT / "infill" / "block" / "generations.jsonl")
            if g["task_id"] in keep and is_loop(g["raw"], g["tokens_predicted"])]
    problems = {p["task_id"]: p for p in load_split("block") if p["task_id"] in keep}
    tok = tokenizer()
    server = ServerConfig(n_ctx=16384)

    # 1. the student's tokens, decoded again exactly as the saved run (greedy, no cache)
    stu_path = out_dir / "student-tokens.jsonl"
    have = {r["task_id"] for r in read_jsonl(stu_path)}
    todo = [g for g in gens if g["task_id"] not in have]
    if todo:
        with cpu_server(args.gguf, "tercel", args.threads, out_dir / "server.log") as srv:
            write_meta(out_dir, srv, args.gguf, "tercel", {"purpose": "student tokens for loop items", "n_items": len(gens)})
            for g in todo:
                ctx = cursor_context(*get_infilling_parts(problems[g["task_id"]]))
                body = request_from_context(ctx, greedy=True, time_limits=False, id_slot=-1, cache_prompt=False,
                                            return_tokens=True)
                resp = srv.client.infill(**body)
                prompt_ids = render_infill(body, tok, server)
                append_jsonl(stu_path, {"task_id": g["task_id"], "raw": resp["content"], "saved_raw": g["raw"],
                                        "tokens": resp["tokens"], "n_prompt_server": resp.get("tokens_evaluated"),
                                        "prompt_ids": prompt_ids})
    rows = read_jsonl(stu_path)

    # 2. teacher forward over prompt + student tokens
    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(str(TEACHER_HF), torch_dtype=torch.float32).eval()
    eog = {i for i in (tok.ids.get("eot"), tok.ids.get("fim_pad"), tok.ids.get("eos")) if i is not None}
    eog |= {151643, 151645, 151662}  # <|endoftext|>, <|im_end|>, <|fim_pad|> (Qwen2.5 EOG set)
    res_path = out_dir / "teacher-scores.jsonl"
    done = {r["task_id"] for r in read_jsonl(res_path)}
    for r in rows:
        if r["task_id"] in done:
            continue
        text, toks, prompt = r["raw"], r["tokens"], r["prompt_ids"]
        rec: dict[str, Any] = {"task_id": r["task_id"], "same_raw": text == r["saved_raw"],
                               "prompt_match": len(prompt) == r["n_prompt_server"], "n_gen": len(toks)}
        ends = [len(tok.decode(toks[: i + 1])) for i in range(len(toks))]
        rec["decode_match"] = tok.decode(toks) == text
        segs = loop_segments(text)
        rec["kind"] = loop_kind(text)
        if segs is None or len(segs) < 2:
            append_jsonl(res_path, rec | {"skip": "no segments"})
            continue
        seg_tok = [token_at(ends, o) for o in segs]
        ids = torch.tensor([prompt + toks])
        with torch.no_grad():
            logits = model(ids).logits[0, len(prompt) - 1: len(prompt) - 1 + len(toks)].float()
        logp = torch.log_softmax(logits, -1)
        chosen = torch.tensor(toks)
        lp = logp[torch.arange(len(toks)), chosen]
        rank = (logp > lp[:, None]).sum(-1)  # 0 = teacher's argmax
        top1 = logp.argmax(-1)
        ent = -(logp.exp() * logp).sum(-1)
        rec.update({
            "seg_tok": seg_tok, "entry": seg_tok[1],
            "rank": rank.tolist(), "p": lp.exp().tolist(), "teacher_top1": top1.tolist(),
            "teacher_top1_eog": [int(t) in eog for t in top1.tolist()], "teacher_entropy": ent.tolist(),
            "first_veto": next((i for i, k in enumerate(rank.tolist()) if k >= TOPK_VETO), None),
        })
        append_jsonl(res_path, rec)
    print(f"[onpolicy] {len(read_jsonl(res_path))} items scored", flush=True)


# ------------------------------------------------------------------ tables
def boot_ci(diff: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    from tercel.eval.e18 import boot_ci as _b

    return _b(diff, n=n, seed=seed)


def paired_row(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """a − b (points) over common ids; values are bools or 0/1."""
    ids = sorted(set(a) & set(b))
    da = np.array([float(a[i]) for i in ids])
    db = np.array([float(b[i]) for i in ids])
    d = da - db
    return {"n": len(ids), "a": 100 * da.mean(), "b": 100 * db.mean(), "delta": 100 * d.mean(), "ci": boot_ci(d),
            "se": 100 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0, "disc": int((d != 0).sum())}


def fmt_ci(r: dict[str, Any]) -> str:
    return f"{r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"


def avg_row(rows: list[dict[str, Any]]) -> str:
    m = sum(r["delta"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["se"] ** 2 for r in rows)) / len(rows)
    return f"{m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}]"


def table_truncate(js: dict) -> list[str]:
    out = ["## 1. Post-hoc loop truncation (no generation)", "",
           "Fast SAFIM `infill`, saved greedy outputs. pass@1 (%) as saved, then Δ truncated − saved [95% bootstrap CI]; "
           "`avg` = mean of block, control, api (normal-approximation CI). `loops` = items looping to the 128 cap; "
           "`changed` = items whose post-processed completion the rule changed (only those are re-executed).", "",
           "| Model | Split | n | loops | pass@1 | changed (line) | Δ line | changed (16-gram) | Δ 16-gram |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js["truncate_safim"] = {}
    for model in SAFIM_MODELS:
        per = {"line": [], "ngram16": []}
        for split in SAFIM_SPLITS:
            p = OUT / "truncate" / f"safim-{model}-{split}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text())
            o = {t: v["passed"] for t, v in res["orig"].items()}
            row = [model, split, str(len(o)), str(sum(v["loop"] for v in res["orig"].values())), f"{100 * np.mean(list(o.values())):.2f}"]
            for k in ("line", "ngram16"):
                pr = paired_row({t: v["passed"] for t, v in res[k].items()}, o)
                per[k].append(pr)
                js["truncate_safim"][f"{model}/{split}/{k}"] = pr
                row += [str(sum(v["changed"] for v in res[k].values())), fmt_ci(pr)]
            out.append("| " + " | ".join(row) + " |")
        if len(per["line"]) == 3:
            out.append(f"| {model} | **avg** | | | {np.mean([r['b'] for r in per['line']]):.2f} | | {avg_row(per['line'])} | | {avg_row(per['ngram16'])} |")
    # student gain minus reference gain (difference in differences, same items)
    out += ["", "Student truncation gain minus reference gain on the same items (points, [95% bootstrap CI]):", "",
            "| Reference | Split | Δ line (student − ref) | Δ 16-gram (student − ref) |", "| --- | --- | --- | --- |"]
    for ref in (TEACHER, STOCK):
        for split in SAFIM_SPLITS:
            ps, pr_ = OUT / "truncate" / f"safim-{STUDENT}-{split}.json", OUT / "truncate" / f"safim-{ref}-{split}.json"
            if not (ps.exists() and pr_.exists()):
                continue
            s, r = json.loads(ps.read_text()), json.loads(pr_.read_text())
            cells = []
            for k in ("line", "ngram16"):
                ids = sorted(s[k].keys() & r[k].keys())
                d = np.array([(s[k][t]["passed"] - s["orig"][t]["passed"]) - (r[k][t]["passed"] - r["orig"][t]["passed"]) for t in ids], float)
                ci = boot_ci(d)
                cells.append(f"{100 * d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
            out.append(f"| {ref} | {split} | " + " | ".join(cells) + " |")

    out += ["", "Own-repo-v2, saved outputs (the e21 runs cover the seeded subset), strict EM (%) after llama.vscode "
            "post-processing:", "",
            "| Model | Run | Mode | n | loops | EM | changed (line) | Δ line | changed (16-gram) | Δ 16-gram |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js["truncate_ownrepo"] = {}
    for p in sorted((OUT / "truncate").glob("ownrepo-*.json")):
        res = json.loads(p.read_text())
        o = {t: v["em_strict"] for t, v in res["orig"].items()}
        row = [res["label"], Path(res["source"]).parent.name, res["mode"], str(len(o)), str(sum(v["loop"] for v in res["orig"].values())),
               f"{100 * np.mean(list(o.values())):.2f}"]
        for k in ("line", "ngram16"):
            pr = paired_row({t: v["em_strict"] for t, v in res[k].items()}, o)
            js["truncate_ownrepo"][f"{p.stem}/{k}"] = pr
            row += [str(sum(v["changed"] for v in res[k].values())), fmt_ci(pr)]
        out.append("| " + " | ".join(row) + " |")
    return out


def _safim_run(name: str, config: str, split: str) -> tuple[dict, dict]:
    """One e21 SAFIM run (``name`` = the runs/safim model name). Without an e21 ``base``, the saved fast-SAFIM run
    of the same name stands in (used for the student: same CPU build, re-decoding reproduces it exactly)."""
    from tercel.eval.safim import RUNS_DIR

    d = OUT / "safim" / name / config / split
    if config == "base" and not (d / "results.jsonl").exists():
        keep = set(fast_ids()[split])
        d = RUNS_DIR / name / "infill" / split
        gens = {g["task_id"]: g for g in read_jsonl(d / "generations.jsonl") if g["task_id"] in keep}
        return gens, {r["task_id"]: r["passed"] for r in read_jsonl(d / "results.jsonl") if r["task_id"] in keep}
    gens = {g["task_id"]: g for g in read_jsonl(d / "generations.jsonl")}
    res = {r["task_id"]: r["passed"] for r in read_jsonl(d / "results.jsonl")}
    return gens, res


def table_safim(js: dict) -> list[str]:
    out = ["## 2-3. Sampler configs on fast SAFIM `infill` (CPU, one slot, configs interleaved per item)", "",
           "pass@1 (%), loops to the cap, items at the 128-token cap (any content), mean generated tokens; Δ config − base "
           "on the same items [95% bootstrap CI]. "
           "Student base = the saved fast-SAFIM run (same CPU build); teacher and stock base re-run here on CPU.", "",
           "| Model | Split | Config | n | pass@1 | Δ pass@1 vs base | loops | Δ loops (pts) vs base | at cap | mean tokens |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js["safim"] = {}
    runs = sorted(p.name for p in (OUT / "safim").glob("*")) if (OUT / "safim").exists() else []
    for name in runs:
        for split in ("block", "api"):
            bg, br = _safim_run(name, "base", split)
            if not br:
                continue
            bl = {t: is_loop(g["raw"], g["tokens_predicted"]) for t, g in bg.items()}
            for c in CONFIGS:
                g, r = _safim_run(name, c, split)
                common = sorted(r.keys() & br.keys())
                if not common:
                    continue
                lp = {t: is_loop(g[t]["raw"], g[t]["tokens_predicted"]) for t in common}
                pp = paired_row({t: r[t] for t in common}, br)
                pl = paired_row(lp, bl)
                js["safim"][f"{name}/{split}/{c}"] = {"pass": pp, "loops": pl}
                toks = np.mean([g[t]["tokens_predicted"] for t in common])
                cap = sum(g[t]["tokens_predicted"] >= N_PREDICT for t in common)
                js["safim"][f"{name}/{split}/{c}"] |= {"at_cap": cap, "mean_tokens": float(toks)}
                out.append(f"| {name} | {split} | {c} | {len(common)} | {pp['a']:.2f} | {'—' if c == 'base' else fmt_ci(pp)} | "
                           f"{sum(lp.values())} | {'—' if c == 'base' else fmt_ci(pl)} | {cap} | {toks:.1f} |")
    # check: base under cache_prompt + this thread count vs the saved run
    out += ["", "Base config vs the saved fast-SAFIM run (raw output identical, items):", "",
            "| Run | Split | n | identical raw | saved run backend |", "| --- | --- | --- | --- | --- |"]
    from tercel.eval.safim import RUNS_DIR
    for name in runs:
        for split in ("block", "api"):
            if not (OUT / "safim" / name / "base" / split / "results.jsonl").exists():
                continue
            bg, _ = _safim_run(name, "base", split)
            sv = {g["task_id"]: g for g in read_jsonl(RUNS_DIR / name / "infill" / split / "generations.jsonl") if g["task_id"] in bg}
            if not sv:
                continue
            meta = json.loads((RUNS_DIR / name / "infill" / split / "meta.json").read_text().splitlines()[-1])
            same = sum(bg[t]["raw"] == sv[t]["raw"] for t in sv)
            js["safim"][f"{name}/{split}/identical_vs_saved"] = [same, len(sv)]
            out.append(f"| {name} | {split} | {len(sv)} | {same} | {meta.get('llama_tree') or 'upstream'} / "
                       f"{'cpu' if '--backend cpu' in meta['server_cmd'] else 'cuda'} |")
    return out


def table_editor(js: dict) -> list[str]:
    out = ["## 4. Silence split: own-repo-v2 and abstain C at argmax and editor top_k 40/10/3", "",
           f"own-repo-v2: the first `n` items (file order) of a seeded {EDITOR_SAMPLE['ownrepo']}-item draw from 800 "
           f"(seed {SEED}); suppression = no suggestion shown; raw-empty = server returned blank; EM strict. "
           f"C (E18 abstain set): the first `n` of a seeded {EDITOR_SAMPLE['C']}-item draw from 300; unwanted = a "
           "suggestion shown. Δ vs editor top_k 40 on the same items [95% bootstrap CI].", ""]
    js["editor"] = {}
    names = sorted(p.name for p in (OUT / "editor").glob("*")) if (OUT / "editor").exists() else []
    out += ["| Model | Set | Mode | n | suppression | Δ supp. vs k40 | raw-empty | EM strict | Δ EM vs k40 | unwanted (C) | Δ unwanted vs k40 | loops | mean tokens |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in names:
        for s in EDITOR_SETS:
            base = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / s / "items-editor.jsonl")}
            if not base:
                continue
            for m in MODES:
                rows = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / s / f"items-{m}.jsonl")}
                common = sorted(rows.keys() & base.keys())
                if not common:
                    continue
                sup = paired_row({i: not rows[i]["shown_nonempty"] for i in common}, {i: not base[i]["shown_nonempty"] for i in common})
                raw_empty = 100 * np.mean([not rows[i]["raw_nonempty"] for i in common])
                loops = sum(is_loop(rows[i]["content"], rows[i]["n_gen"]) for i in common)
                toks = np.mean([rows[i]["n_gen"] or 0 for i in common])
                key = f"{name}/{s}/{m}"
                if s == "ownrepo":
                    em = paired_row({i: rows[i]["em_strict"] for i in common}, {i: base[i]["em_strict"] for i in common})
                    js["editor"][key] = {"suppression": sup, "em": em, "raw_empty": raw_empty, "loops": loops}
                    out.append(f"| {name} | {s} | {m} | {len(common)} | {sup['a']:.2f} | {'—' if m == 'editor' else fmt_ci(sup)} | "
                               f"{raw_empty:.2f} | {em['a']:.2f} | {'—' if m == 'editor' else fmt_ci(em)} | | | {loops} | {toks:.1f} |")
                else:
                    unw = paired_row({i: rows[i]["shown_nonempty"] for i in common}, {i: base[i]["shown_nonempty"] for i in common})
                    js["editor"][key] = {"unwanted": unw, "raw_empty": raw_empty}
                    out.append(f"| {name} | {s} | {m} | {len(common)} | | | {raw_empty:.2f} | | | {unw['a']:.2f} | "
                               f"{'—' if m == 'editor' else fmt_ci(unw)} | {loops} | {toks:.1f} |")
    # silence decomposition on own-repo: editor-silent items split by what argmax does there
    out += ["", "Own-repo editor-mode silence (raw-empty) split by argmax on the same item: `model` = argmax is also empty "
            "(EOG first), `sampler` = argmax produces text.", "",
            "| Model | Mode | silent | model (argmax empty) | sampler (argmax text) | argmax raw-empty overall |",
            "| --- | --- | --- | --- | --- | --- |"]
    for name in names:
        am = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / "ownrepo" / "items-argmax.jsonl")}
        if not am:
            continue
        for m in ("editor", "editor-k10", "editor-k3"):
            rows = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / "ownrepo" / f"items-{m}.jsonl")}
            common = sorted(rows.keys() & am.keys())
            silent = [i for i in common if not rows[i]["raw_nonempty"]]
            model_s = sum(not am[i]["raw_nonempty"] for i in silent)
            js["editor"][f"{name}/split/{m}"] = {"n": len(common), "silent": len(silent), "model": model_s,
                                                  "sampler": len(silent) - model_s}
            out.append(f"| {name} | {m} | {len(silent)}/{len(common)} | {model_s} | {len(silent) - model_s} | "
                       f"{sum(not am[i]['raw_nonempty'] for i in common)}/{len(common)} |")
    # what the extra suggestions are worth: items silent at top_k 40 that another mode shows
    from tercel.eval.ownrepo_common import normalize

    def first_line_ok(r: dict) -> bool:
        if not r["shown_nonempty"] or r.get("target") is None:
            return False
        return normalize(r["shown"]).split("\n")[0] == normalize(r["target"]).split("\n")[0]

    out += ["", "Own-repo items with no suggestion at top_k 40 that another mode shows: strict EM and first-line match "
            "(first line of the normalised suggestion = first line of the normalised target).", "",
            "| Model | Mode | newly shown | EM | first line matches |", "| --- | --- | --- | --- | --- |"]
    for name in names:
        k40 = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / "ownrepo" / "items-editor.jsonl")}
        shown = [r for r in k40.values() if r["shown_nonempty"]]
        out.append(f"| {name} | editor (all shown at top_k 40, for reference) | {len(shown)} | "
                   f"{sum(bool(r.get('em_strict')) for r in shown)} | {sum(first_line_ok(r) for r in shown)} |")
        for m in ("editor-k10", "editor-k3", "argmax"):
            rows = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / "ownrepo" / f"items-{m}.jsonl")}
            new = [i for i in sorted(rows.keys() & k40.keys()) if not k40[i]["shown_nonempty"] and rows[i]["shown_nonempty"]]
            em = sum(bool(rows[i].get("em_strict")) for i in new)
            fl = sum(first_line_ok(rows[i]) for i in new)
            js["editor"][f"{name}/newly_shown/{m}"] = {"n": len(new), "em": em, "first_line": fl}
            out.append(f"| {name} | {m} | {len(new)} | {em} | {fl} |")
    # agreement of the first (uncached) mode with the saved runs
    out += ["", "Editor top_k 40 here vs the saved own-repo / E18 C run (identical `content`):", "",
            "| Run | Set | n | identical | saved source |", "| --- | --- | --- | --- | --- |"]
    saved = {"student": ("runs/ownrepo/student-e10tv1-600M-full", "runs/e18/runs/student-e10tv1-600M/C"),
             "teacher": ("runs/ownrepo/teacher-e05-lr5e-6-full", "runs/e18/runs/teacher/C")}
    for name in names:
        src = saved.get(name.split("-")[0])
        if not src:
            continue
        for s, d in zip(EDITOR_SETS, src):
            mine = {r["id"]: r for r in read_jsonl(OUT / "editor" / name / s / "items-editor.jsonl")}
            old = {r["id"]: r for r in read_jsonl(REPO_ROOT / d / "items-editor.jsonl")}
            common = sorted(mine.keys() & old.keys())
            if common:
                same = sum(mine[i]["content"] == old[i]["content"] for i in common)
                js["editor"][f"{name}/{s}/identical_vs_saved"] = [same, len(common)]
                out.append(f"| {name} | {s} | {len(common)} | {same} | {d} |")
    return out


def table_onpolicy(js: dict) -> list[str]:
    scored = [r for r in read_jsonl(OUT / "onpolicy" / "teacher-scores.jsonl") if "rank" in r]
    if not scored:
        return []
    # a span loop whose copies sit inside one token (e.g. "=====") has no distinct entry token
    rows = [r for r in scored if r["seg_tok"][1] > r["seg_tok"][0]]
    n_in_token = len(scored) - len(rows)
    n = len(rows)
    entry_rank = np.array([r["rank"][r["entry"]] for r in rows])
    entry_p = np.array([r["p"][r["entry"]] for r in rows])
    first_rank = np.array([r["rank"][r["seg_tok"][0]] for r in rows])
    pre = [k for r in rows for k in r["rank"][: r["seg_tok"][0]]]
    pre_entry = [k for r in rows for k in r["rank"][r["seg_tok"][0] + 1: r["entry"]]]
    inside = [k for r in rows for k in r["rank"][r["entry"] + 1:]]
    veto = [r["first_veto"] for r in rows]
    veto_before = sum(v is not None and v < r["entry"] for v, r in zip(veto, rows))
    veto_at = sum(v is not None and v == r["entry"] for v, r in zip(veto, rows))
    eog_top1 = sum(r["teacher_top1_eog"][r["entry"]] for r in rows)

    def share(x, extra: str = "", k=TOPK_VETO):
        x = np.asarray(x)
        return f"{(x >= k).sum()}/{len(x)} ({100 * (x >= k).mean():.1f} %){extra} | {100 * (x == 0).mean():.1f} %"

    dev = [next((i for i, k in enumerate(r["rank"]) if k > 0), None) for r in rows]
    dev_before = sum(d is not None and d < r["entry"] for d, r in zip(dev, rows))
    dev_pos = [d for d in dev if d is not None]

    def wilson(k: int, m: int) -> str:
        p, z = k / m, 1.96
        c = (p + z * z / (2 * m)) / (1 + z * z / m)
        h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
        return f"[{100 * (c - h):.1f}, {100 * (c + h):.1f}]"

    k_out = int((entry_rank >= TOPK_VETO).sum())
    k_top1 = int((entry_rank == 0).sum())
    js["onpolicy"] = {"n": n, "n_scored": len(scored), "n_entry_inside_one_token": n_in_token,
                      "entry_outside_top25": k_out, "entry_teacher_top1": k_top1,
                      "entry_rank_median": float(np.median(entry_rank)),
                      "entry_p_median": float(np.median(entry_p)), "veto_before_entry": veto_before, "veto_at_entry": veto_at,
                      "teacher_top1_eog_at_entry": eog_top1, "same_raw": sum(r["same_raw"] for r in scored),
                      "prompt_match": sum(r["prompt_match"] for r in scored),
                      "decode_match": sum(r["decode_match"] for r in scored),
                      "first_argmax_deviation_before_entry": dev_before,
                      "first_argmax_deviation_median_pos": float(np.median(dev_pos)) if dev_pos else None,
                      "entry_median_pos": float(np.median([r["entry"] for r in rows]))}
    out = ["## 5. On-policy pre-check: teacher ranks of the student's loop-entry token", "",
           f"{n} looping student outputs on fast SAFIM block ({len(scored)} scored; {n_in_token} span loops whose copies "
           "sit inside one token are left out). The teacher scores the exact server prompt + the student's tokens; "
           "rank 0 = teacher argmax. Entry = first non-blank token of the loop's second copy. "
           f"At the entry the student's token is the teacher's argmax on {k_top1}/{n} items.", "",
           "| Position | tokens | outside teacher top-25 | = teacher argmax | teacher rank median | teacher p median |",
           "| --- | --- | --- | --- | --- | --- |",
           f"| loop entry (copy 2 start) | {n} | {share(entry_rank, ' ' + wilson(k_out, n))} | {np.median(entry_rank):.0f} | {np.median(entry_p):.3f} |",
           f"| copy 1 start | {n} | {share(first_rank)} | {np.median(first_rank):.0f} | {np.median([r['p'][r['seg_tok'][0]] for r in rows]):.3f} |",
           f"| tokens before copy 1 | {len(pre)} | {share(pre)} | {np.median(pre) if pre else float('nan'):.0f} | |",
           f"| copy 1 after its first token | {len(pre_entry)} | {share(pre_entry)} | {np.median(pre_entry) if pre_entry else float('nan'):.0f} | |",
           f"| after the entry (inside the loop) | {len(inside)} | {share(inside)} | {np.median(inside) if inside else float('nan'):.0f} | |",
           "", f"Top-25 veto would first fire before the entry on {veto_before}/{n} items, at the entry on {veto_at}/{n}, "
           f"never on {sum(v is None for v in veto)}/{n}. Teacher argmax at the entry is an EOG token on {eog_top1}/{n}. "
           f"The student first leaves the teacher's argmax before the entry on {dev_before}/{n} items (median token "
           f"{np.median(dev_pos):.0f}; median entry token {np.median([r['entry'] for r in rows]):.0f}).", "",
           "Teacher p(student token) by loop copy (mean over items that reach the copy):", "",
           "| Copy | items | mean p | mean share outside top-25 |", "| --- | --- | --- | --- |"]
    for c in range(1, 7):
        ps, outs = [], []
        for r in rows:
            st = r["seg_tok"]
            if len(st) <= c - 1:
                continue
            a = st[c - 1]
            b = st[c] if c < len(st) else len(r["p"])
            if b <= a:
                continue
            ps.append(np.mean(r["p"][a:b]))
            outs.append(np.mean(np.array(r["rank"][a:b]) >= TOPK_VETO))
        if ps:
            js["onpolicy"][f"copy{c}"] = {"items": len(ps), "p": float(np.mean(ps)), "outside": float(np.mean(outs))}
            out.append(f"| {c} | {len(ps)} | {np.mean(ps):.3f} | {100 * np.mean(outs):.1f} % |")
    from tercel.eval.safim import RUNS_DIR

    ids = {r["task_id"] for r in scored}
    tg = {g["task_id"]: g for g in read_jsonl(RUNS_DIR / TEACHER / "infill" / "block" / "generations.jsonl") if g["task_id"] in ids}
    tr = {x["task_id"]: x["passed"] for x in read_jsonl(RUNS_DIR / TEACHER / "infill" / "block" / "results.jsonl") if x["task_id"] in ids}
    t_loop = sum(is_loop(g["raw"], g["tokens_predicted"]) for g in tg.values())
    js["onpolicy"]["teacher_own_on_items"] = {"n": len(tg), "loops": t_loop, "passed": sum(map(bool, tr.values()))}
    out += ["", f"The teacher's own greedy output on the same {len(tg)} items (saved run): loops to the cap on {t_loop}, "
            f"passes on {sum(map(bool, tr.values()))}."]
    m = len(scored)
    out += ["", f"Checks: re-decoded raw identical to the saved run {js['onpolicy']['same_raw']}/{m}; rendered prompt length = "
            f"server `tokens_evaluated` {js['onpolicy']['prompt_match']}/{m}; detokenised tokens = raw {js['onpolicy']['decode_match']}/{m}."]
    return out


def cmd_tables(args: argparse.Namespace) -> None:
    js: dict[str, Any] = {}
    lines = [*table_truncate(js), "", *table_safim(js), "", *table_editor(js), "", *table_onpolicy(js), ""]
    (OUT / "tables.md").write_text("\n".join(lines))
    (OUT / "tables.json").write_text(json.dumps(js, indent=1, default=float) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.decode_checks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("truncate")
    t.add_argument("--execeval-port", type=int, default=5000)
    s = sub.add_parser("safim")
    s.add_argument("--name", required=True)
    s.add_argument("--gguf", required=True)
    s.add_argument("--tree", choices=["upstream", "tercel"], default="tercel")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    s.add_argument("--splits", nargs="+", choices=["block", "control", "api"], default=["block", "api"])
    s.add_argument("--score-workers", type=int, default=4)
    s.add_argument("--execeval-port", type=int, default=5000)
    e = sub.add_parser("editor")
    e.add_argument("--name", required=True)
    e.add_argument("--gguf", required=True)
    e.add_argument("--tree", choices=["upstream", "tercel"], default="tercel")
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    e.add_argument("--sets", nargs="+", choices=list(EDITOR_SETS), default=list(EDITOR_SETS))
    e.add_argument("--max-items", type=int, default=0, help="only the first N items of each subset (CPU budget)")
    o = sub.add_parser("onpolicy")
    o.add_argument("--gguf", default=STUDENT_GGUF)
    o.add_argument("--threads", type=int, default=8)
    sub.add_parser("tables")
    args = ap.parse_args()
    {"truncate": cmd_truncate, "safim": cmd_safim, "editor": cmd_editor, "onpolicy": cmd_onpolicy,
     "tables": cmd_tables}[args.cmd](args)


if __name__ == "__main__":
    main()
