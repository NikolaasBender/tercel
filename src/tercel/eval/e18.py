"""E18: is the teacher's abstention real behaviour or a construction artifact?

Protocol and results: docs/experiments/E18-abstain-artifact-check.md. Everything lands in ``runs/e18/``
(gitignored; own-repo text stays there, D018).

* ``build``: probe item sets (``runs/e18/items/<set>.jsonl``) from the abstain-v2 fast subset, Real-FIM-Eval
  ``add`` and the E02 replay sessions, plus the real llama.vscode capture.
* ``run``: one model on the CPU server over chosen sets (``runs/e18/runs/<name>/<set>/``).
* ``features``: step-1 construction features for the training rows E05 saw and the eval sets
  (``runs/e18/features/*.jsonl``).
* ``analyse``: every table of the page (``runs/e18/results.json``, ``runs/e18/results.md``).

CLI::

    uv run python -m tercel.eval.e18 build
    uv run python -m tercel.eval.e18 run --model <gguf> --name <name> [--sets C,b1_ws,...] [--tree tercel]
    uv run python -m tercel.eval.e18 features
    uv run python -m tercel.eval.e18 analyse                       # the E18 page: teacher vs stock
    uv run python -m tercel.eval.e18 analyse --pairs a:b[,c:d] [--gpu-names a=<gpu run>,...]
                                                  # -> runs/e18/pairs/results-<a>-vs-<b>.{json,md}
"""

from __future__ import annotations

import argparse
import gzip
import json
import keyword
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from tercel.eval.ownrepo_common import (DECODE_MODES, REPO_ROOT, load_cfg, provenance, read_jsonl, run_editor_items,
                                        server_args, target_display, write_jsonl)
from tercel.infill_format import (VscodeConfig, cursor_context, postprocess_suggestion, request_from_context,
                                  vscode_request)

OUT = REPO_ROOT / "runs" / "e18"
SEED = 20261224
CPU_SERVER = "taskset -c 8-15 scripts/llama.sh --backend cpu llama-server"


def cpu_server(tree: str = "upstream") -> str:
    """The CPU llama-server command; tree "tercel" serves from the fork (needed for ternary students)."""
    return CPU_SERVER if tree == "upstream" else CPU_SERVER.replace("scripts/llama.sh", f"scripts/llama.sh --tree {tree}")


THREADS = 8
PROBE_SETS = ("C", "b1_ws", "b2_noring", "b3_blank", "t1_trunc_ident", "t2_trunc_tail", "a4_insert_eol", "a5_boundary",
              "a5_enter")
SWEEP_SETS = ("sweep_C", "sweep_own")
SWEEP_K = (3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
N_PROBS = 40
MODELS = {"stock": "runs/abstain/qwen2.5-coder-0.5b-bf16-full", "teacher": "runs/abstain/teacher-e05-lr5e-6-full"}
ROLES = {"teacher": "teacher", "stock": "stock"}  # table role -> e18 run name (runs/e18/runs/<name>/); analyse --pairs
GPU_NAMES = {"teacher": "teacher-e05-lr5e-6", "stock": "qwen2.5-coder-0.5b-bf16"}  # e18 run name -> GPU-harness run
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
CLOSERS_ONLY = re.compile(r"^[\s)\]}>;:,'\"`]*$")
COMMENT_START = ("#", "//", "/*", "*", "--", "<!--")
# keywords of all eval languages (one union set, so a truncated identifier is never a keyword in any of them)
KEYWORDS = set(keyword.kwlist) | {"True", "False", "None", "self", "cls"} | set(
    "abstract as async await bool boolean break byte case catch char class const constructor continue def default "
    "defer delete do double elif else enum export extends extern false final finally float fn for foreach from func "
    "function go goto if impl implements import in instanceof int interface internal let long loop match mod module "
    "mut namespace new nil null object override package private protected pub public readonly ref return static "
    "string struct super switch this throw throws trait true try type typeof undefined unsafe use using val var "
    "virtual void volatile when where while with yield end begin elsif unless until puts require fun echo".split())


# ---------------------------------------------------------------------------------------------
# step 2 / 3: item sets
# ---------------------------------------------------------------------------------------------


def control_items() -> list[dict[str, Any]]:
    """The abstain-v2 fast subset (150 own + 150 public), unchanged."""
    from tercel.eval.abstain import load_public

    cfg = load_cfg()["abstain"]
    keep = set(json.loads((REPO_ROOT / "configs" / "eval_sets_fast.json").read_text())["abstain"])
    items = read_jsonl(REPO_ROOT / cfg["items_file"]) + load_public(REPO_ROOT / cfg["public_items_file"])
    return sorted((it for it in items if it["id"] in keep), key=lambda it: it["id"])


def _scorable(it: dict[str, Any]) -> bool:
    ctx = cursor_context(it["before"], it["after"])
    return ctx.auto_trigger_ok and target_display(it, ctx) is not None


def _derive(it: dict[str, Any], tag: str, **kw: Any) -> dict[str, Any]:
    out = {k: it[k] for k in ("id", "source", "kind", "lang", "before", "after", "middle", "chunks") if k in it}
    out.update(kw)
    out["base_id"] = it["id"]
    out["id"] = f"{tag}/{it['id']}"
    return out


def perturb_ws(it: dict[str, Any]) -> dict[str, Any]:
    return _derive(it, "b1", before=it["before"] + " ")


def perturb_noring(it: dict[str, Any]) -> dict[str, Any] | None:
    return _derive(it, "b2", chunks=[]) if it.get("chunks") else None


def perturb_blank(it: dict[str, Any]) -> dict[str, Any]:
    after = it["after"]
    i = after.find("\n")
    if i < 0:
        return _derive(it, "b3", after=after + "\n")
    return _derive(it, "b3", after=after[:i] + "\n" + after[i:])


def perturb_short(it: dict[str, Any], n: int = 12) -> dict[str, Any]:
    before_lines = it["before"].split("\n")
    after_lines = it["after"].split("\n")
    return _derive(it, "b4", before="\n".join(before_lines[-(n + 1):]), after="\n".join(after_lines[: n + 1]))


def trunc_ident(it: dict[str, Any]) -> dict[str, Any] | None:
    m = IDENT.search(it["before"])
    if not m or len(m.group(0)) < 3 or m.group(0) in KEYWORDS:
        return None
    word = m.group(0)
    k = math.ceil(len(word) / 2)
    out = _derive(it, "t1", before=it["before"][:-k], middle=word[-k:])
    return out if _scorable(out) else None


def _byte_to_char(text: str) -> list[int]:
    b2c: list[int] = []
    for i, ch in enumerate(text):
        b2c.extend([i] * len(ch.encode("utf-8")))
    b2c.append(len(text))
    return b2c


def trunc_tail_candidates(text: str, lang: str, parser) -> list[tuple[int, int]]:
    """(cursor char offset, end-of-line char offset) where a named node ends inside a non-comment line, the
    character before is not in abstain.NOT_BEFORE, and the rest of the line has 2-60 non-space characters and is
    not closers-only. Deleting the rest leaves the cursor at the end of a line that may look finished."""
    from tercel.eval.abstain import NOT_BEFORE
    from tercel.eval.ownrepo import walk

    raw = text.encode("utf-8")
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return []
    ends: dict[int, list[Any]] = defaultdict(list)
    inside: list[tuple[int, int]] = []  # comment / string spans: no cut inside them
    for n in walk(tree.root_node):
        if any(s in n.type for s in ("comment", "string")):
            inside.append((n.start_byte, n.end_byte))
        if n.is_named and n.end_byte > n.start_byte:
            ends[n.end_byte].append(n)
    b2c = _byte_to_char(text)
    lines = raw.split(b"\n")
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l) + 1)
    out = []
    for li, line in enumerate(lines[:-1]):
        s = line.decode("utf-8", "replace").strip()
        if not s or s.startswith(COMMENT_START) or not lines[li + 1].strip():
            continue
        cands = []
        for col in range(1, len(line)):
            b = starts[li] + col
            if b not in ends:
                continue
            prev = line[col - 1: col].decode("utf-8", "replace")
            if not prev or prev in NOT_BEFORE:
                continue
            rest = line[col:].decode("utf-8", "replace")
            nonsp = len(re.sub(r"\s", "", rest))
            if not (2 <= nonsp <= 60) or CLOSERS_ONLY.match(rest):
                continue
            if any(a < b < e for a, e in inside):
                continue
            cands.append((b2c[b], b2c[starts[li] + len(line)]))
        out.extend(cands)
    return out


def build_trunc_tail(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from tercel.eval.ownrepo import parser_for

    parsers: dict[str, Any] = {}
    seen: set[tuple[str, str]] = set()
    items = []
    for it in controls:
        key = (it.get("repo", ""), it.get("path", ""))
        if key in seen:
            continue
        seen.add(key)
        text = it["before"] + it["after"]
        try:
            cands = trunc_tail_candidates(text, it["lang"], parsers.setdefault(it["lang"], parser_for(it["lang"])))
        except Exception:
            continue
        rng = random.Random(f"{SEED}/{it['id']}")
        rng.shuffle(cands)
        for cur, eol in cands:
            new = {"id": f"t2/{it['id']}", "base_id": it["id"], "source": it["source"], "kind": "trunc_tail",
                   "lang": it["lang"], "before": text[:cur], "after": text[eol:], "middle": text[cur:eol],
                   "chunks": it.get("chunks", [])}
            if _scorable(new):
                items.append(new)
                break
    return items


def build_insert_eol(n: int = 200, rule: bool = False) -> list[dict[str, Any]]:
    """Real-FIM-Eval add items whose insertion starts a line right after a non-blank line. Every add item inserts
    at the start of a line (after its indentation), so the cursor is moved to the end of the previous line and the
    newline plus indentation join the middle; the document is unchanged. Line rest empty; middle <= 8 lines and
    400 characters, and scorable in the editor. ``rule``: also require that the cursor is an abstain-v2 ``eol``
    position of the pre-commit document (``abstain.positions``), i.e. a5_boundary (Amendment 1, A2)."""
    from tercel.eval.abstain import positions
    from tercel.eval.ownrepo import parser_for
    from tercel.eval.realfim import iter_rows

    rows = list(iter_rows(REPO_ROOT / load_cfg()["realfim"]["data_dir"], "add"))
    random.Random(SEED).shuffle(rows)
    parsers: dict[str, Any] = {}
    items = []
    for idx, row in rows:
        if len(items) >= n:
            break
        prompt = row["prompt"].replace("\r\n", "\n")
        after = row["suffix"].replace("\r\n", "\n")
        i = prompt.rfind("\n")
        if i < 0 or prompt[i + 1:].strip() or not prompt[:i].rsplit("\n", 1)[-1].strip():
            continue
        before = prompt[:i]
        middle = prompt[i:] + row["canonical_solution"].replace("\r\n", "\n")
        if after.split("\n", 1)[0].strip():
            continue
        if len(middle) > 400 or middle.count("\n") > 8 or not middle.strip():
            continue
        tag, kind = ("a5", "boundary") if rule else ("a4", "insert_eol")
        it = {"id": f"{tag}/add/{idx}", "source": "public", "kind": kind, "lang": row["lang"],
              "realfim_id": f"add/{idx}", "before": before, "after": after, "middle": middle, "chunks": []}
        if not _scorable(it):
            continue
        if rule:
            try:
                cands = positions(before + after, row["lang"], parsers.setdefault(row["lang"], parser_for(row["lang"])))
            except Exception:
                continue
            if (len(before), "eol") not in cands:
                continue
        items.append(it)
    return items


def _indent_unit(text: str) -> str:
    lines = [l for l in text.split("\n") if l.strip()]
    if any(l.startswith("\t") for l in lines):
        return "\t"
    ind = [len(l) - len(l.lstrip(" ")) for l in lines]
    steps = [b - a for a, b in zip(ind, ind[1:]) if b > a]
    return " " * (min(steps) if steps else 4)


def perturb_enter(it: dict[str, Any]) -> dict[str, Any]:
    """a5 site after the developer presses Enter: new line with VS Code-style auto-indent (Amendment 2)."""
    line = it["before"].rsplit("\n", 1)[-1]
    auto = line[: len(line) - len(line.lstrip(" \t"))]
    if line.rstrip().endswith((":", "{", "(", "[")):
        auto += _indent_unit(it["before"] + it["after"])
    body = it["middle"][1:]  # drop the leading newline
    real = body[: len(body) - len(body.lstrip(" \t"))]
    out = _derive(it, "a5e", before=it["before"] + "\n" + auto, middle=body[len(real):], kind="enter")
    out["indent_mismatch"] = real != auto
    return out


def _lang_of(path: str) -> str:
    from tercel.eval.ownrepo import EXT_LANG

    return EXT_LANG.get(Path(path).suffix, "unknown")


def session_group(before: str, F: str, lang: str) -> str:
    if not F:
        return "DONE"
    line_prefix = before.rsplit("\n", 1)[-1]
    s = line_prefix.strip()
    markers = ("#",) if lang in ("python", "bash") else ("//", "/*", "*")
    if s.startswith(markers):
        return "COMMENT"
    last = before[-1:]
    if (last.isalnum() or last == "_") and (F[0].isalnum() or F[0] == "_"):
        return "MID-IDENT"
    if F.startswith("\n"):
        if re.search(r"[)\]}][;:,]?$", s) and _balanced(s):
            return "CLOSED-EOL"
        return "LINE-END"
    return "OTHER"


def _balanced(s: str) -> bool:
    return sum(s.count(c) for c in "([{") == sum(s.count(c) for c in ")]}")


def build_session_states(ring: int = 8) -> list[dict[str, Any]]:
    """Every keystroke state of the E02 replay sessions, as latency.replay builds the document."""
    cfg = load_cfg()["latency"]
    data = json.loads((REPO_ROOT / cfg["sessions_private"]).read_text())
    states = []
    for s in data["sessions"]:
        text = s["text"]
        lines = text.split("\n")
        chunks = [{"filename": c["filename"], "text": c["text"]} for c in s["ring"][-ring:]]
        lang = _lang_of(s["path"])
        for ei, e in enumerate(s["episodes"]):
            a, n = e["line"], e["n_lines"]
            start = sum(len(l) + 1 for l in lines[:a])
            end = start + len("\n".join(lines[a: a + n]))
            block = text[start + len(e["indent"]): end]
            keys = [k for _, k in e["keys"]]
            assert "".join(keys) == block, (s["id"], ei)
            before0, after = text[:start] + e["indent"], text[end:]
            typed = ""
            for k, key in enumerate(keys, 1):
                typed += key
                before = before0 + typed
                F = block[len(typed):]
                states.append({"id": f"{s['id']}/e{ei}/k{k:03d}", "session": s["id"], "episode": ei, "k": k,
                               "n_keys": len(keys), "lang": lang, "before": before, "after": after, "middle": "",
                               "future": F, "group": session_group(before, F, lang), "chunks": chunks})
    return states


SESSION_CAPS = {"COMMENT": 300, "MID-IDENT": 400, "OTHER": 400}  # every DONE, CLOSED-EOL and LINE-END state


def sample_states(states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stratified sample (CPU budget), kept in session order so the prompt cache sees the editor's order."""
    rng = random.Random(SEED)
    keep: set[str] = set()
    for g in sorted({s["group"] for s in states}):
        ids = [s["id"] for s in states if s["group"] == g]
        keep.update(rng.sample(ids, SESSION_CAPS[g]) if len(ids) > SESSION_CAPS.get(g, len(ids)) else ids)
    return [s for s in states if s["id"] in keep]


def build_capture() -> list[dict[str, Any]]:
    """Main requests (n_predict > 0) of the real llama.vscode capture, one per distinct body."""
    from tercel.data.compare_capture import rebuild

    out, seen = [], set()
    path = REPO_ROOT / "data" / "captures" / "ws-2026-12-21.jsonl"
    for i, line in enumerate(path.read_text().splitlines()):
        q = json.loads(line)["request"]
        if not q.get("n_predict"):
            continue
        key = json.dumps({k: q.get(k) for k in ("input_prefix", "input_suffix", "prompt", "input_extra")}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        before, after = rebuild(q)
        out.append({"id": f"cap/{i:02d}", "line": i, "body": q, "before": before, "after": after, "middle": "",
                    "chunks": [{"filename": c.get("filename", ""), "text": c["text"]} for c in q.get("input_extra", [])]})
    return out


def cmd_build(args: argparse.Namespace) -> None:
    d = OUT / "items"
    d.mkdir(parents=True, exist_ok=True)
    C = control_items()
    sets: dict[str, list[dict[str, Any]]] = {
        "C": C,
        "b1_ws": [perturb_ws(it) for it in C],
        "b2_noring": [x for x in (perturb_noring(it) for it in C) if x],
        "b3_blank": [perturb_blank(it) for it in C],
        "b4_short": [perturb_short(it) for it in C],
        "t1_trunc_ident": [x for x in (trunc_ident(it) for it in C) if x],
        "t2_trunc_tail": build_trunc_tail(C),
        "a4_insert_eol": build_insert_eol(),
        "a5_boundary": (a5 := build_insert_eol(rule=True)),
        "a5_enter": [perturb_enter(it) for it in a5],
        "sweep_C": C,
        "sweep_own": sorted(random.Random(SEED).sample(read_jsonl(REPO_ROOT / load_cfg()["ownrepo"]["items_file"]), 300),
                            key=lambda it: it["id"]),
        "sessions_all": (states := build_session_states()),
        "sessions": sample_states(states),
        "capture": build_capture(),
    }
    stats = {}
    for name, items in sets.items():
        sha = write_jsonl(d / f"{name}.jsonl", items)
        stats[name] = {"n": len(items), "sha256": sha,
                       "by_source": dict(Counter(str(it.get("source")) for it in items)),
                       "by_kind": dict(Counter(str(it.get("kind")) for it in items)),
                       "by_group": dict(Counter(str(it.get("group")) for it in items if "group" in it))}
    (d / "build-stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "by_source", "by_group") if v[kk]} for k, v in stats.items()},
                     indent=1))


# ---------------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------------


def useful(shown: str | None, target: str | None) -> bool:
    """Displayed text non-blank and either a prefix of the target, or sharing >= 3 non-whitespace leading
    characters with it."""
    if not shown or not shown.strip() or target is None:
        return False
    if target.startswith(shown):
        return True
    n = len(os.path.commonprefix([shown, target]))
    return len(re.sub(r"\s", "", shown[:n])) >= 3


def _start_server(model: str, log: Path, tree: str = "upstream"):
    from tercel.eval.client import LlamaServer

    cfg = load_cfg()
    srv_args, ctx = server_args(cfg, "quality", parallel=1)
    srv_args = [*srv_args, "-t", str(THREADS), "-tb", str(THREADS)]
    import shlex

    return LlamaServer(model, server_cmd=shlex.split(cpu_server(tree)), ctx_size=ctx, ngl=0, extra_args=srv_args,
                       log_path=log), srv_args, ctx


def _step_record(p: dict[str, Any]) -> list[Any]:
    """One generated token with its raw top-N: [id, text, [[id, logprob], ...]]."""
    return [p.get("id"), p.get("token", ""), [[t.get("id"), t.get("logprob")] for t in p.get("top_logprobs", [])]]


def run_states(model: str, items: list[dict[str, Any]], out_dir: Path, cache_prompt: bool, raw_body: bool = False,
               fname: str = "items-editor.jsonl", n_probs: int = 0, tree: str = "upstream") -> list[dict[str, Any]]:
    """Editor-mode requests in item order on one CPU slot; ``cache_prompt`` as the editor sends it. Resumable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / (fname + ".partial")
    done: dict[str, dict[str, Any]] = {}
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[r["id"]] = r
    srv, srv_args, ctx_size = _start_server(model, out_dir / "server.log", tree)
    prov = provenance(model, srv_args, ctx_size, extra={"n_items": len(items), "cache_prompt": cache_prompt,
                                                         "server_cmd": cpu_server(tree), "llama_tree": tree})
    rows = []
    cfg = VscodeConfig()
    with srv, open(part, "a") as f:
        props = srv.client.props()
        prov["server_props"] = {k: props.get(k) for k in ("build_info", "model_path", "n_ctx", "total_slots")}
        for it in items:
            if it["id"] in done:
                rows.append(done[it["id"]])
                continue
            ctx = cursor_context(it["before"], it["after"], cfg)
            over = dict(id_slot=0 if cache_prompt else -1, n_cmpl=1, cache_prompt=cache_prompt, **DECODE_MODES["editor"])
            if n_probs:
                over.update(n_probs=n_probs, post_sampling_probs=False)
            if raw_body:
                body = {**it["body"], **over}
                for k in ("t_max_prompt_ms", "t_max_predict_ms"):
                    body.pop(k, None)
            else:
                body = vscode_request(it["before"], it["after"], it["chunks"], cfg=cfg, time_limits=False, **over)
            r = srv.client._post("/infill", body)
            content = r.get("content", "")
            shown = postprocess_suggestion(content, ctx)
            rec = {"id": it["id"], "content": content, "shown": shown, "stop_type": r.get("stop_type"),
                   "n_prompt": r.get("tokens_evaluated"), "n_cache": r.get("tokens_cached"),
                   "raw_nonempty": content.strip() != "", "shown_nonempty": shown is not None and shown.strip() != ""}
            if "future" in it:
                rec["useful"] = useful(shown, it["future"])
            if n_probs:
                rec["steps"] = [_step_record(p) for p in r.get("completion_probabilities", [])]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(rec)
    write_jsonl(out_dir / fname, rows)
    part.unlink()
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return rows


def cmd_run(args: argparse.Namespace) -> None:
    server = cpu_server(args.tree)
    os.environ["TERCEL_LLAMA_SERVER"] = server
    for name in args.sets.split(","):
        items = read_jsonl(OUT / "items" / f"{name}.jsonl")
        if args.limit:
            items = items[: args.limit]
        out_dir = OUT / "runs" / args.name / (name + (f"-{args.tag}" if args.tag else ""))
        if (out_dir / "items-editor.jsonl").exists():
            print(f"[e18] {out_dir} done, skipped", flush=True)
            continue
        print(f"[e18] {args.name} {name}: {len(items)} items", flush=True)
        if name == "sessions":
            run_states(args.model, items, out_dir, cache_prompt=not args.no_cache, tree=args.tree)
        elif name == "capture":
            run_states(args.model, items, out_dir, cache_prompt=False, raw_body=True, tree=args.tree)
        elif name in SWEEP_SETS:
            run_states(args.model, items, out_dir, cache_prompt=False, n_probs=N_PROBS, tree=args.tree)
        else:
            run_editor_items(args.model, items, ["editor"], out_dir, parallel=1, threads=THREADS,
                             extra={"set": f"e18/{name}", "server_cmd": server, "llama_tree": args.tree})


# ---------------------------------------------------------------------------------------------
# step 1: construction features
# ---------------------------------------------------------------------------------------------

SURFACE = ["prompt_empty", "rest_len", "rest_empty", "rest_closers", "prev_ident", "prev_closer", "prev_punct",
           "prev_quote", "prev_operator", "prev_opener", "prev_space", "mid_token", "line_prefix_len",
           "next_blank", "next_dedent", "next_indent", "log_prefix_tok", "log_suffix_tok", "prefix_cut",
           "suffix_cut", "n_chunks", "log_extra_chars"]
SEMANTIC = ["unclosed_in_line", "line_balanced", "comment_line"]
ALL = SURFACE + SEMANTIC


def view_features(head: list[int], n_prompt: int, prefix_cut: bool, suffix_cut: bool, tok) -> dict[str, float]:
    """Features of one server prompt (tokens before <|fim_middle|>), PSM layout."""
    ids = tok.ids
    pre = len(head) - 1 - head[::-1].index(ids["fim_pre"])
    suf = len(head) - 1 - head[::-1].index(ids["fim_suf"])
    prefix_ids, suffix_ids = head[pre + 1: suf], head[suf + 1:]
    extra_ids = head[:pre]
    prompt = tok.decode(prefix_ids[len(prefix_ids) - n_prompt:]) if n_prompt else ""
    suffix = tok.decode(suffix_ids)
    extra = tok.decode(extra_ids)
    rest, *nxt = suffix.split("\n")
    p = prompt[-1:] if prompt else ""
    cls = ("none" if not p else "ident" if (p.isalnum() or p == "_") else "closer" if p in ")]}>" else
           "punct" if p in ";:," else "quote" if p in "'\"`" else "opener" if p in "([{<" else
           "space" if p in " \t" else "operator")
    ind_cur = len(prompt) - len(prompt.lstrip(" \t")) if prompt.strip() else None
    nb = next((l for l in nxt if l.strip()), None)
    ind_next = len(nb) - len(nb.lstrip(" \t")) if nb is not None else None
    net = sum(prompt.count(c) for c in "([{") - sum(prompt.count(c) for c in ")]}")
    line = prompt + rest
    f = {
        "prompt_empty": float(prompt == ""),
        "rest_len": float(min(len(rest), 60)),
        "rest_empty": float(rest.strip() == ""),
        "rest_closers": float(rest.strip() != "" and bool(CLOSERS_ONLY.match(rest))),
        "mid_token": float(cls == "ident" and bool(rest[:1]) and (rest[0].isalnum() or rest[0] == "_")),
        "line_prefix_len": math.log1p(len(prompt)),
        "next_blank": float(not nxt or nxt[0].strip() == ""),
        "next_dedent": float(ind_cur is not None and ind_next is not None and ind_next < ind_cur),
        "next_indent": float(ind_cur is not None and ind_next is not None and ind_next > ind_cur),
        "log_prefix_tok": math.log1p(len(prefix_ids) - n_prompt),
        "log_suffix_tok": math.log1p(len(suffix_ids)),
        "prefix_cut": float(prefix_cut),
        "suffix_cut": float(suffix_cut),
        "n_chunks": float(max(0, extra_ids.count(ids["fim_sep"]) - 1)),
        "log_extra_chars": math.log1p(len(extra)),
        "unclosed_in_line": float(min(max(net, 0), 3)),
        "line_balanced": float(_balanced(line)),
        "comment_line": float(prompt.strip().startswith(COMMENT_START)),
    }
    for c in ("ident", "closer", "punct", "quote", "operator", "opener", "space"):
        f[f"prev_{c}"] = float(cls == c)
    f["_prev_char"] = p
    return f


def request_features(body: dict[str, Any], tok) -> dict[str, float]:
    from tercel.infill_format import render_infill_parts

    parts = render_infill_parts(body, tok)
    return view_features(parts.tokens[:-1], parts.n_prompt, parts.n_prefix_dropped > 0, parts.n_suffix_dropped > 0,
                         tok)


def training_features(n_rows: int, seed: int, tok) -> list[dict[str, Any]]:
    from tercel.train.data import RowOrder, ShardRows

    rows = ShardRows(REPO_ROOT / "data" / "shards" / "teacher", verify=False)
    order = RowOrder(len(rows), seed).take(n_rows)
    by_seq: dict[int, dict[int, list[dict[str, Any]]]] = {}
    out = []
    for k in order:
        i, r = rows.index[k]
        if i not in by_seq:
            d: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for e in rows.shards[i].index:
                d[e["seq"]].append(e)
            by_seq[i] = d
        toks = rows.shards[i].tokens[r]
        for e in by_seq[i][r]:
            if e["kind"] != "psm":
                continue
            ex = [int(x) for x in toks[e["offset"]: e["offset"] + e["length"]]]
            head = ex[: e["loss_start"] - 1]
            f = view_features(head, int(e["n_prompt"]), bool(e["prefix_dropped"]), bool(e["suffix_dropped"]), tok)
            mid = tok.decode(ex[e["loss_start"]: e["loss_start"] + 8])
            out.append({"id": f"{rows.stems[i].name}:{r}:{e['offset']}", "set": "train", "span": e["span"],
                        "lang": e["lang"], "abstain": e["span"].startswith("abstain"),
                        "middle_nl": mid.startswith("\n"), **f})
    return out


def _editor_body(before: str, after: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return vscode_request(before, after, chunks, time_limits=False)


def eval_features(tok) -> list[dict[str, Any]]:
    from tercel.eval.abstain import load_public

    cfg = load_cfg()
    out = []
    abst = read_jsonl(REPO_ROOT / cfg["abstain"]["items_file"]) + load_public(REPO_ROOT / cfg["abstain"]["public_items_file"])
    for it in abst:
        out.append({"id": it["id"], "set": "abstain", "kind": it["kind"], "lang": it["lang"], "abstain": True,
                    **request_features(_editor_body(it["before"], it["after"], it["chunks"]), tok)})
    for it in read_jsonl(REPO_ROOT / cfg["ownrepo"]["items_file"]):
        out.append({"id": it["id"], "set": "ownrepo", "kind": it["kind"], "lang": it["lang"], "abstain": False,
                    **request_features(_editor_body(it["before"], it["after"], it["chunks"]), tok)})
    from tercel.eval.safim import SPLITS, load_split
    from prompt_utils import get_infilling_parts  # SAFIM, on sys.path via tercel.eval.safim

    for split in SPLITS:
        for p in load_split(split):
            before, after = get_infilling_parts(p)
            body = request_from_context(cursor_context(before, after), time_limits=False)
            out.append({"id": f"{split}/{p['task_id']}", "set": "safim", "kind": split, "lang": p["lang"],
                        "abstain": False, **request_features(body, tok)})
    return out


def cmd_features(args: argparse.Namespace) -> None:
    from tercel.infill_format import InfillTokenizer

    d = OUT / "features"
    d.mkdir(parents=True, exist_ok=True)
    tok = InfillTokenizer.from_pretrained()
    tr = training_features(args.rows, 0, tok)
    write_jsonl(d / "train.jsonl", tr)
    print(f"train: {len(tr)} psm FIM examples, abstain {sum(r['abstain'] for r in tr)}", flush=True)
    ev = eval_features(tok)
    write_jsonl(d / "eval.jsonl", ev)
    print(f"eval: {Counter(r['set'] for r in ev)}", flush=True)


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i: j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """L2-penalised logistic regression by Newton's method; X already has an intercept column (not penalised)."""
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) + pen * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


class Model:
    def __init__(self, rows: list[dict[str, Any]], feats: list[str]):
        X = np.array([[r[f] for f in feats] for r in rows], dtype=float)
        self.feats, self.mu, self.sd = feats, X.mean(0), X.std(0) + 1e-9
        self.w = fit_logreg(self._design(X), np.array([r["abstain"] for r in rows], dtype=float))

    def _design(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])

    def score(self, rows: list[dict[str, Any]]) -> np.ndarray:
        X = np.array([[r[f] for f in self.feats] for r in rows], dtype=float)
        return 1 / (1 + np.exp(-(self._design(X) @ self.w)))

    def coefs(self) -> dict[str, float]:
        return {f: round(float(c), 3) for f, c in sorted(zip(self.feats, self.w[1:]), key=lambda t: -abs(t[1]))}


def cv_auc(rows: list[dict[str, Any]], feats: list[str], k: int = 5) -> float:
    idx = list(range(len(rows)))
    random.Random(0).shuffle(idx)
    scores = np.zeros(len(rows))
    for fold in range(k):
        test = set(idx[fold::k])
        m = Model([rows[i] for i in idx if i not in test], feats)
        tl = sorted(test)
        scores[tl] = m.score([rows[i] for i in tl])
    return auc(scores, np.array([r["abstain"] for r in rows]))  # type: ignore[return-value]


def boot_ci(diff: np.ndarray, n: int = 10000, seed: int = 0, clusters: list[str] | None = None) -> list[float]:
    """95% bootstrap CI of the mean of per-item differences (points), optionally resampling clusters."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
    else:
        keys = sorted(set(clusters))
        groups = [diff[[i for i, c in enumerate(clusters) if c == k]] for k in keys]
        means = np.empty(n)
        for b in range(n):
            pick = rng.integers(0, len(groups), len(groups))
            cat = np.concatenate([groups[j] for j in pick])
            means[b] = cat.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(100 * float(lo), 2), round(100 * float(hi), 2)]


def _pct(x: Iterable[bool]) -> float:
    x = list(x)
    return round(100 * sum(map(bool, x)) / len(x), 2) if x else float("nan")


def _load_run(name: str, s: str) -> dict[str, dict[str, Any]]:
    p = OUT / "runs" / name / s / "items-editor.jsonl"
    return {r["id"]: r for r in read_jsonl(p)} if p.exists() else {}


def paired(a: dict[str, bool], b: dict[str, bool], clusters: dict[str, str] | None = None) -> dict[str, Any]:
    """a − b over common ids, in points."""
    ids = sorted(set(a) & set(b))
    da = np.array([a[i] for i in ids], dtype=float)
    db = np.array([b[i] for i in ids], dtype=float)
    diff = da - db
    return {"n": len(ids), "a": _pct(da), "b": _pct(db), "delta": round(100 * float(diff.mean()), 2) if ids else None,
            "ci95": boot_ci(diff, clusters=[clusters[i] for i in ids] if clusters else None) if ids else None,
            "discordant": int((diff != 0).sum())}


def analyse_step1() -> dict[str, Any]:
    tr = read_jsonl(OUT / "features" / "train.jsonl")
    ev = read_jsonl(OUT / "features" / "eval.jsonl")
    y = np.array([r["abstain"] for r in tr])
    res: dict[str, Any] = {"n_train": len(tr), "n_train_abstain": int(y.sum()),
                           "train_span_counts": dict(Counter(r["span"] for r in tr))}
    single = {}
    for f in ALL:
        a = auc(np.array([r[f] for r in tr], dtype=float), y)
        single[f] = round(max(a, 1 - a), 4) if a is not None else None
    res["single_feature_auc"] = dict(sorted(single.items(), key=lambda t: -(t[1] or 0)))

    def share(rows, cond):
        return _pct(cond(r) for r in rows)

    groups = {"train_abstain": [r for r in tr if r["abstain"]], "train_fim": [r for r in tr if not r["abstain"]],
              "abstain_v2": [r for r in ev if r["set"] == "abstain"], "ownrepo_v2": [r for r in ev if r["set"] == "ownrepo"],
              "safim": [r for r in ev if r["set"] == "safim"]}
    rule = lambda r: (not r["prompt_empty"]) and (r["rest_empty"] or r["rest_closers"]) and not r["prev_space"] \
        and not r["prev_opener"] and not r["prev_operator"]  # noqa: E731
    res["profile"] = {g: {"n": len(rs), "prompt_empty": share(rs, lambda r: r["prompt_empty"]),
                          "rest_empty": share(rs, lambda r: r["rest_empty"]),
                          "rest_closers": share(rs, lambda r: r["rest_closers"]),
                          "prev_ident": share(rs, lambda r: r["prev_ident"]),
                          "prev_closer": share(rs, lambda r: r["prev_closer"]),
                          "prev_space": share(rs, lambda r: r["prev_space"]),
                          "next_blank": share(rs, lambda r: r["next_blank"]),
                          "line_balanced": share(rs, lambda r: r["line_balanced"]),
                          "comment_line": share(rs, lambda r: r["comment_line"]),
                          "mean_n_chunks": round(float(np.mean([r["n_chunks"] for r in rs])), 2),
                          "SITE_rule": share(rs, rule)} for g, rs in groups.items()}
    # the one-line rule as a classifier in training
    tp = sum(rule(r) for r in groups["train_abstain"])
    fp = sum(rule(r) for r in groups["train_fim"])
    res["SITE_rule_train"] = {"recall": round(100 * tp / len(groups["train_abstain"]), 2),
                              "precision": round(100 * tp / max(1, tp + fp), 2),
                              "fim_flagged": round(100 * fp / len(groups["train_fim"]), 2)}
    br = {}
    for nm, cond in (("eol", lambda r: r["rest_empty"]), ("close", lambda r: not r["rest_empty"])):
        site = [r for r in tr if rule(r) and cond(r)]
        fim = [r for r in site if not r["abstain"]]
        br[nm] = {"n": len(site), "abstain": len(site) - len(fim), "non_abstain": len(fim),
                  "non_abstain_middle_starts_newline": sum(bool(r.get("middle_nl")) for r in fim),
                  "non_abstain_by_span": dict(Counter(r["span"] for r in fim))}
    res["SITE_train_breakdown"] = br
    models = {}
    for nm, feats in (("surface", SURFACE), ("all", ALL)):
        m = Model(tr, feats)
        models[nm] = m
        res[f"logreg_{nm}"] = {"cv_auc": round(cv_auc(tr, feats), 4), "coefs": m.coefs()}
    # applied to eval
    evs = groups["abstain_v2"] + groups["ownrepo_v2"]
    for nm, m in models.items():
        sc = m.score(evs)
        res[f"logreg_{nm}"]["eval_auc_abstain_vs_ownrepo"] = round(auc(sc, np.array([r["abstain"] for r in evs])), 4)
        for g in ("abstain_v2", "ownrepo_v2", "safim"):
            s = m.score(groups[g])
            res[f"logreg_{nm}"][f"mean_score_{g}"] = round(float(s.mean()), 4)
            res[f"logreg_{nm}"][f"share_score_gt_0.5_{g}"] = _pct(s > 0.5)
    # does the score predict silence on eval items?
    silence = {}
    own = {m: {r["id"]: not r["shown_nonempty"] for r in read_jsonl(REPO_ROOT / "runs" / "ownrepo" /
                                                                       f"{d.split('/')[-1]}" / "items-editor.jsonl")}
           for m, d in (("stock", "qwen2.5-coder-0.5b-bf16-full"), ("teacher", "teacher-e05-lr5e-6-full"))}
    abst = {m: {r["id"]: not r["shown_nonempty"] for r in read_jsonl(REPO_ROOT / d / "items-editor.jsonl")}
            for m, d in MODELS.items()}
    saf = {m: _safim_silence(n) for m, n in (("stock", "qwen2.5-coder-0.5b-bf16"), ("teacher", "teacher-e05-lr5e-6"))}
    for nm, m in models.items():
        out = {}
        for g, lab in (("ownrepo_v2", own), ("abstain_v2", abst), ("safim", saf)):
            rs = [r for r in groups[g] if r["id"] in lab["teacher"] and r["id"] in lab["stock"]]
            s = m.score(rs)
            t = np.array([lab["teacher"][r["id"]] for r in rs])
            st = np.array([lab["stock"][r["id"]] for r in rs])
            flip = t & ~st
            hi = s > 0.5
            out[g] = {"n": len(rs), "teacher_silent": _pct(t), "stock_silent": _pct(st),
                      "auc_teacher_silent": _r(auc(s, t)), "auc_stock_silent": _r(auc(s, st)),
                      "auc_teacher_only_silent": _r(auc(s, flip)),
                      "n_score_gt_0.5": int(hi.sum()),
                      "teacher_silent_if_score_gt_0.5": _pct(t[hi]), "stock_silent_if_score_gt_0.5": _pct(st[hi]),
                      "teacher_silent_if_score_le_0.5": _pct(t[~hi]), "stock_silent_if_score_le_0.5": _pct(st[~hi])}
            if g == "ownrepo_v2":
                rule_hit = np.array([bool(rule(r)) for r in rs])
                out[g]["SITE_rule"] = {"n": int(rule_hit.sum()), "teacher_silent": _pct(t[rule_hit]),
                                       "stock_silent": _pct(st[rule_hit]), "teacher_silent_else": _pct(t[~rule_hit]),
                                       "stock_silent_else": _pct(st[~rule_hit])}
        silence[nm] = out
    res["silence_vs_score"] = silence
    # exploratory (not pre-registered): cursor right after a line-final ':' (a block header whose body is missing)
    colon = {}
    for g, lab in (("safim", saf), ("ownrepo_v2", own)):
        rs = [r for r in groups[g] if r["_prev_char"] == ":" and r["rest_empty"] and r["id"] in lab["teacher"]]
        colon[g] = {"n": len(rs), "teacher_silent": sum(lab["teacher"][r["id"]] for r in rs),
                    "stock_silent": sum(lab["stock"][r["id"]] for r in rs)}
    tr_colon = [r for r in tr if r["_prev_char"] == ":" and r["rest_empty"]]
    colon["train"] = {"n": len(tr_colon), "abstain": sum(r["abstain"] for r in tr_colon),
                      "abstain_next_indented": sum(r["abstain"] and bool(r["next_indent"]) for r in tr_colon),
                      "non_abstain_middle_starts_newline": sum(bool(r.get("middle_nl")) for r in tr_colon
                                                                if not r["abstain"])}
    rs = [r for r in groups["safim"] if r["_prev_char"] == ":" and r["rest_empty"]]
    colon["safim"]["next_indented"] = sum(bool(r["next_indent"]) for r in rs)
    res["exploratory_colon_eol"] = colon
    return res


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _safim_silence(model: str) -> dict[str, bool]:
    out = {}
    for split in ("block", "control", "api", "block_v2"):
        p = REPO_ROOT / "runs" / "safim" / model / "infill" / split / "generations.jsonl"
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[f"{split}/{r['task_id']}"] = r["raw"].strip() == ""
    return out


def analyse_probes(names: dict[str, str] = ROLES) -> dict[str, Any]:
    res: dict[str, Any] = {}
    runs = {m: {s: _load_run(names[m], s) for s in PROBE_SETS + ("b4_short",)} for m in ("stock", "teacher")}
    items = {s: {it["id"]: it for it in read_jsonl(OUT / "items" / f"{s}.jsonl")} for s in PROBE_SETS + ("b4_short",)}
    for s in PROBE_SETS + ("b4_short",):
        if not runs["teacher"][s] or not runs["stock"][s]:
            continue
        ids = sorted(set(runs["teacher"][s]) & set(runs["stock"][s]))
        out: dict[str, Any] = {"n": len(ids)}
        for sub, cond in (("all", lambda it: True), ("own", lambda it: it.get("source") == "own"),
                          ("public", lambda it: it.get("source") == "public"),
                          ("eol", lambda it: it.get("kind") == "eol"), ("close", lambda it: it.get("kind") == "close")):
            sid = [i for i in ids if cond(items[s][i])]
            if not sid:
                continue
            o: dict[str, Any] = {"n": len(sid)}
            if s in ("t1_trunc_ident", "t2_trunc_tail", "a4_insert_eol", "a5_boundary", "a5_enter"):
                o["suppression_teacher_minus_stock"] = paired(
                    {i: not runs["teacher"][s][i]["shown_nonempty"] for i in sid},
                    {i: not runs["stock"][s][i]["shown_nonempty"] for i in sid})
                for m in ("stock", "teacher"):
                    o[f"em_strict_{m}"] = _pct(runs[m][s][i].get("em_strict") for i in sid)
                    o[f"useful_{m}"] = _pct(useful(runs[m][s][i]["shown"], runs[m][s][i].get("target")) for i in sid)
                both = [i for i in sid if not runs["teacher"][s][i]["shown_nonempty"] and runs["stock"][s][i]["shown_nonempty"]]
                o["teacher_only_silent"] = {"n": len(both), "stock_useful_there": _pct(
                    useful(runs["stock"][s][i]["shown"], runs["stock"][s][i].get("target")) for i in both)}
            else:
                o["unwanted_teacher_minus_stock"] = paired(
                    {i: runs["teacher"][s][i]["shown_nonempty"] for i in sid},
                    {i: runs["stock"][s][i]["shown_nonempty"] for i in sid})
                o["raw_nonempty"] = {m: _pct(runs[m][s][i]["raw_nonempty"] for i in sid) for m in ("stock", "teacher")}
            out[sub] = o
        # perturbed − control (same base item), per model
        if s == "a5_enter" and runs["teacher"]["a5_boundary"] and runs["stock"]["a5_boundary"]:
            for m in ("stock", "teacher"):
                a = {items[s][i]["base_id"]: not runs[m][s][i]["shown_nonempty"] for i in ids}
                b = {i: not r["shown_nonempty"] for i, r in runs[m]["a5_boundary"].items()}
                out[f"silence_enter_vs_eol_{m}"] = paired(a, b)
                a = {items[s][i]["base_id"]: bool(runs[m][s][i].get("em_strict")) for i in ids}
                b = {i: bool(r.get("em_strict")) for i, r in runs[m]["a5_boundary"].items()}
                out[f"em_enter_vs_eol_{m}"] = paired(a, b)
            out["n_indent_mismatch"] = sum(bool(items[s][i].get("indent_mismatch")) for i in ids)
        if s != "C" and runs["teacher"]["C"]:
            key = "shown_nonempty"
            for m in ("stock", "teacher"):
                if s in ("t1_trunc_ident",):  # silent on unfinished identifier vs silent on the complete original
                    a = {items[s][i]["base_id"]: not runs[m][s][i][key] for i in ids}
                    b = {i: not r[key] for i, r in runs[m]["C"].items()}
                    out[f"silence_vs_C_{m}"] = paired(a, b)
                elif s.startswith("b"):
                    a = {items[s][i]["base_id"]: runs[m][s][i][key] for i in ids}
                    b = {i: r[key] for i, r in runs[m]["C"].items()}
                    out[f"unwanted_vs_C_{m}"] = paired(a, b)
        res[s] = out
    return res


EOG_IDS = {151643, 151645, 151662, 151663, 151664}  # <|endoftext|> <|im_end|> <|fim_pad|> <|repo_name|> <|file_sep|>


def infill_rule_terms(top: list[list[Any]], top_k: int = 40, top_p: float = 0.99) -> tuple[float, float, int]:
    """(p_eog, p_txt, n) as llama_sampler_infill_apply sees them after top-k and top-p, from raw top-N log-probs."""
    ps = sorted(((math.exp(lp), i) for i, lp in top if lp is not None), reverse=True)[:top_k]
    s = sum(p for p, _ in ps)
    kept, cum = [], 0.0
    for p, i in ps:
        cum += p / s
        kept.append((p, i))
        if cum >= top_p:
            break
    s2 = sum(p for p, _ in kept)
    eog = sum(p for p, i in kept if i in EOG_IDS) / s2
    return eog, 1.0 - eog, len(kept)


def shown_at_k(rec: dict[str, Any], item: dict[str, Any], k: float) -> str | None:
    """Displayed suggestion if the infill rule's constant were k (k >= 3): the k = 3 path cut at the first step where
    k·p_eog·n > p_txt."""
    for t, (_, _, top) in enumerate(rec["steps"]):
        eog, txt, n = infill_rule_terms(top)
        if k * eog * n > txt:
            if t == len(rec["steps"]) - 1 and rec["steps"][t][0] in EOG_IDS:
                break  # the run itself ended here
            content = "".join(s[1] for s in rec["steps"][:t])
            return postprocess_suggestion(content, cursor_context(item["before"], item["after"]))
    return rec["shown"]


def analyse_sweep(names: dict[str, str] = ROLES) -> dict[str, Any]:
    res: dict[str, Any] = {}
    items = {s: {it["id"]: it for it in read_jsonl(OUT / "items" / f"{s}.jsonl")} for s in SWEEP_SETS}
    for m in ("stock", "teacher"):
        runs = {s: _load_run(names[m], s) for s in SWEEP_SETS}
        if not all(runs.values()):
            continue
        # check: the simulated k = 3 rule never fires at a step that produced text
        viol, n_text = 0, 0
        for s in SWEEP_SETS:
            for r in runs[s].values():
                for cid, _, top in r["steps"]:
                    if cid not in EOG_IDS:
                        n_text += 1
                        eog, txt, n = infill_rule_terms(top)
                        viol += 3 * eog * n > txt
        curve = []
        for k in SWEEP_K:
            unw = [bool((sh := shown_at_k(r, items["sweep_C"][i], k)) and sh.strip()) for i, r in runs["sweep_C"].items()]
            sup, em = [], []
            for i, r in runs["sweep_own"].items():
                it = items["sweep_own"][i]
                sh = shown_at_k(r, it, k)
                sup.append(not (sh and sh.strip()))
                em.append(sh is not None and sh == target_display(it, cursor_context(it["before"], it["after"])))
            curve.append({"k": k, "unwanted": _pct(unw), "suppression": _pct(sup), "em_strict": _pct(em),
                          "n_C": len(unw), "n_own": len(sup)})
        res[m] = {"text_steps": n_text, "k3_rule_fires_on_text_step": int(viol), "curve": curve}
    return res


def cursor_baseline() -> Model:
    """The step-1 surface model, saved as the standing cursor-only baseline (Amendment 1, A3)."""
    m = Model(read_jsonl(OUT / "features" / "train.jsonl"), SURFACE)
    (OUT / "cursor_baseline.json").write_text(json.dumps(
        {"features": m.feats, "mean": m.mu.tolist(), "sd": m.sd.tolist(), "intercept": float(m.w[0]),
         "coef": m.w[1:].tolist(), "trained_on": "E05 training rows (runs/e18/features/train.jsonl)"}, indent=1) + "\n")
    return m


def analyse_hard(names: dict[str, str] = ROLES, gpu_names: dict[str, str] = GPU_NAMES,
                 e18_labels: bool = True) -> dict[str, Any]:
    """Unwanted / suppression on the items the cursor-only baseline gets wrong (Hard) and right (Easy)."""
    from tercel.infill_format import InfillTokenizer

    m = cursor_baseline()
    tok = InfillTokenizer.from_pretrained()
    ev = {r["id"]: r for r in read_jsonl(OUT / "features" / "eval.jsonl")}
    out: dict[str, Any] = {}

    def split(name: str, abstain: bool, feats: dict[str, dict[str, Any]], lab: dict[str, dict[str, bool]]) -> None:
        ids = sorted(set(feats) & set(lab["teacher"]) & set(lab["stock"]))
        if not ids:
            return
        sc = dict(zip(ids, m.score([feats[i] for i in ids])))
        o: dict[str, Any] = {"n": len(ids)}
        for part, cond in (("hard", lambda s: (s <= 0.5) if abstain else (s > 0.5)),
                           ("easy", lambda s: (s > 0.5) if abstain else (s <= 0.5))):
            pid = [i for i in ids if cond(sc[i])]
            # abstain sets: unwanted = shown; completion sets: suppression = not shown
            o[part] = paired({i: lab["teacher"][i] for i in pid}, {i: lab["stock"][i] for i in pid})
        out[name] = {"metric": "unwanted" if abstain else "suppression", **o}

    def shown(rows: dict[str, dict[str, Any]], abstain: bool) -> dict[str, bool]:
        return {i: (r["shown_nonempty"] if abstain else not r["shown_nonempty"]) for i, r in rows.items()}

    gpu = {"abstain_v2": ("abstain", True), "ownrepo_v2": ("ownrepo", False)}
    gn = {mm: gpu_names.get(names[mm]) for mm in ("stock", "teacher")}
    if all(gn.values()):  # GPU-harness runs of both models (runs/{abstain,ownrepo}/<name>-full, runs/safim/<name>)
        for name, (d, ab) in gpu.items():
            paths = {mm: REPO_ROOT / "runs" / d / f"{gn[mm]}-full" / "items-editor.jsonl" for mm in ("stock", "teacher")}
            if not all(p.exists() for p in paths.values()):
                continue
            lab = {mm: shown({r["id"]: r for r in read_jsonl(p)}, ab) for mm, p in paths.items()}
            split(name + (" (GPU, D040)" if e18_labels else " (editor)"), ab,
                  {i: r for i, r in ev.items() if i in lab["teacher"]}, lab)
        if all((REPO_ROOT / "runs" / "safim" / gn[mm] / "infill" / "block_v2").exists() for mm in gn):
            saf = {mm: _safim_silence(gn[mm]) for mm in ("stock", "teacher")}
            split("safim (GPU, argmax, empty output)" if e18_labels else "safim (infill, empty output)", False,
                  {i: r for i, r in ev.items() if i in saf["teacher"]}, saf)
    for s in PROBE_SETS + SWEEP_SETS:
        runs = {mm: _load_run(names[mm], s) for mm in ("stock", "teacher")}
        if not runs["stock"] or not runs["teacher"]:
            continue
        items = read_jsonl(OUT / "items" / f"{s}.jsonl")
        feats = {it["id"]: request_features(_editor_body(it["before"], it["after"], it["chunks"]), tok) for it in items}
        ab = not any(it["middle"] for it in items)
        split(s, ab, feats, {mm: shown(runs[mm], ab) for mm in runs})
    return out


def plot_sweep(sweep: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m, c in (("stock", "tab:blue"), ("teacher", "tab:red")):
        if m not in sweep:
            continue
        cv = sweep[m]["curve"]
        ax.plot([p["suppression"] for p in cv], [p["unwanted"] for p in cv], "o-", color=c, ms=3, label=m)
        for p in cv:
            if p["k"] in (3, 8, 32, 128, 1024):
                ax.annotate(f"k={p['k']}", (p["suppression"], p["unwanted"]), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
    ax.set_xlabel("suppression on own-repo-v2 sample (% of real sites with nothing shown)")
    ax.set_ylabel("unwanted on abstain-v2 C (% with a suggestion shown)")
    ax.set_title("E18: infill stop-rule constant k (k·p(EOG)·n > p(text)), k ≥ 3", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def analyse_sessions(names: dict[str, str] = ROLES) -> dict[str, Any]:
    items = {it["id"]: it for it in read_jsonl(OUT / "items" / "sessions.jsonl")}
    runs = {m: _load_run(names[m], "sessions") for m in ("stock", "teacher")}
    if not runs["stock"] or not runs["teacher"]:
        return {}
    ids = sorted(set(runs["stock"]) & set(runs["teacher"]))
    clusters = {i: items[i]["session"] for i in ids}
    res: dict[str, Any] = {}
    groups = ["DONE", "COMMENT", "MID-IDENT", "CLOSED-EOL", "LINE-END", "OTHER", "NOT-DONE", "MATCH-ANY", "ALL"]
    for g in groups:
        if g == "ALL":
            gid = ids
        elif g == "NOT-DONE":
            gid = [i for i in ids if items[i]["group"] != "DONE"]
        elif g == "MATCH-ANY":
            gid = [i for i in ids if items[i]["group"] != "DONE" and (runs["stock"][i]["useful"] or runs["teacher"][i]["useful"])]
        else:
            gid = [i for i in ids if items[i]["group"] == g]
        if not gid:
            continue
        o: dict[str, Any] = {"n": len(gid), "n_sessions": len({clusters[i] for i in gid})}
        o["silence_teacher_minus_stock"] = paired({i: not runs["teacher"][i]["shown_nonempty"] for i in gid},
                                                  {i: not runs["stock"][i]["shown_nonempty"] for i in gid}, clusters)
        if g != "DONE":
            o["useful_teacher_minus_stock"] = paired({i: runs["teacher"][i]["useful"] for i in gid},
                                                     {i: runs["stock"][i]["useful"] for i in gid}, clusters)
        res[g] = o
    return res


def analyse_capture(names: dict[str, str] = ROLES) -> dict[str, Any]:
    runs = {m: _load_run(names[m], "capture") for m in ("stock", "teacher")}
    if not runs["stock"] or not runs["teacher"]:
        return {}
    ids = sorted(runs["stock"])
    return {"n": len(ids), **{f"silent_{m}": _pct(not runs[m][i]["shown_nonempty"] for i in ids) for m in runs},
            "per_request": [{"id": i, "stock_shown": runs["stock"][i]["shown_nonempty"],
                             "teacher_shown": runs["teacher"][i]["shown_nonempty"]} for i in ids]}


def _fmt_pair(p: dict[str, Any] | None) -> str:
    if not p or not p.get("n"):
        return "–"
    lo, hi = p["ci95"]
    return f"{p['a']:.1f} / {p['b']:.1f} | {p['delta']:+.1f} [{lo:+.1f}, {hi:+.1f}] | {p['discordant']}"


def markdown(res: dict[str, Any], a: str = "teacher", b: str = "stock") -> str:
    """Tables for the E18 page, straight from results.json. `a` and `b` label the teacher and stock roles
    (analyse --pairs); the defaults give the E18 page."""
    lab = {"teacher": a, "stock": b}
    out = [f"## Probes: abstain items (unwanted %, {a} / {b}, Δ {a} − {b} [95% CI], discordant)", "",
           f"| Set | Subset | n | {a} / {b} | Δ [CI] | disc. | raw non-empty {a} / {b} |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    pr = res.get("probes", {})
    for s in ("C", "b1_ws", "b2_noring", "b3_blank"):
        for sub in ("all", "own", "public", "eol", "close"):
            o = pr.get(s, {}).get(sub)
            if o:
                raw = o["raw_nonempty"]
                out.append(f"| {s} | {sub} | {o['n']} | {_fmt_pair(o['unwanted_teacher_minus_stock'])} | "
                           f"{raw['teacher']:.1f} / {raw['stock']:.1f} |")
    out += ["", "## Probes: perturbed − control, same base item (unwanted %, perturbed / C)", "",
            "| Set | Model | n | perturbed / C | Δ [CI] | disc. |", "| --- | --- | --- | --- | --- | --- |"]
    for s in ("b1_ws", "b2_noring", "b3_blank"):
        for m in ("teacher", "stock"):
            p = pr.get(s, {}).get(f"unwanted_vs_C_{m}")
            if p:
                out.append(f"| {s} | {lab[m]} | {p['n']} | {_fmt_pair(p)} |")
    out += ["", f"## Probes: real completion sites (suppression %, {a} / {b}, Δ [CI]; EM strict and useful %)", "",
            f"| Set | Subset | n | suppression {a} / {b} | Δ [CI] | disc. | EM {a} / {b} | useful {a} / {b} | "
            f"{a}-only silent ({b} useful there) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in ("t1_trunc_ident", "t2_trunc_tail", "a4_insert_eol", "a5_boundary", "a5_enter"):
        for sub in ("all", "own", "public", "eol", "close"):
            o = pr.get(s, {}).get(sub)
            if o:
                to = o["teacher_only_silent"]
                out.append(f"| {s} | {sub} | {o['n']} | {_fmt_pair(o['suppression_teacher_minus_stock'])} | "
                           f"{o['em_strict_teacher']:.1f} / {o['em_strict_stock']:.1f} | "
                           f"{o['useful_teacher']:.1f} / {o['useful_stock']:.1f} | {to['n']} ({to['stock_useful_there']}) |")
    for m in ("teacher", "stock"):
        p = pr.get("t1_trunc_ident", {}).get(f"silence_vs_C_{m}")
        if p:
            out.append(f"\nt1 vs its C originals, {lab[m]}: silent on unfinished / on complete: {_fmt_pair(p)}")
    for m in ("teacher", "stock"):  # pairs only: E18's page reports these in prose
        p = pr.get("a5_enter", {}).get(f"silence_enter_vs_eol_{m}")
        if p and (a, b) != ("teacher", "stock"):
            e = pr["a5_enter"][f"em_enter_vs_eol_{m}"]
            out.append(f"\na5_enter vs a5, {lab[m]}: silence after Enter / at line end: {_fmt_pair(p)}; "
                       f"EM: {_fmt_pair(e)}")
    se = res.get("sessions", {})
    if se:
        out += ["", f"## Sessions (silence % and useful %, {a} / {b}, Δ [session-bootstrap CI])", "",
                f"| Group | n (sessions) | silence {a} / {b} | Δ [CI] | disc. | useful {a} / {b} | Δ [CI] | disc. |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g, o in se.items():
            u = o.get("useful_teacher_minus_stock")
            out.append(f"| {g} | {o['n']} ({o['n_sessions']}) | {_fmt_pair(o['silence_teacher_minus_stock'])} | "
                       f"{_fmt_pair(u) if u else '– | – | –'} |")
    sw = res.get("sweep", {})
    if sw:
        out += ["", "## Stop-rule sweep (k ≥ 3; unwanted on sweep_C, suppression and EM on sweep_own)", "",
                "| k | " + " | ".join(f"{lab[m]} unwanted | {lab[m]} suppression | {lab[m]} EM" for m in sw) + " |",
                "| --- |" + " --- | --- | --- |" * len(sw)]
        for j, k in enumerate(SWEEP_K):
            out.append(f"| {k} | " + " | ".join(
                f"{sw[m]['curve'][j]['unwanted']:.2f} | {sw[m]['curve'][j]['suppression']:.2f} | "
                f"{sw[m]['curve'][j]['em_strict']:.2f}" for m in sw) + " |")
        out.append("\n" + "; ".join(f"{lab[m]}: k=3 rule fires on {sw[m]['k3_rule_fires_on_text_step']} of "
                                    f"{sw[m]['text_steps']} text steps" for m in sw))
    hd = res.get("hard", {})
    if hd:
        out += ["", f"## Cursor-only baseline: Hard (baseline wrong) vs Easy ({a} / {b} | Δ [CI] | disc.)", "",
                f"| Set | metric | n | Hard n | Hard {a} / {b} | Δ [CI] | disc. | Easy n | Easy {a} / {b} | Δ [CI] | disc. |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s, o in hd.items():
            out.append(f"| {s} | {o['metric']} | {o['n']} | {o['hard']['n']} | {_fmt_pair(o['hard'])} | "
                       f"{o['easy']['n']} | {_fmt_pair(o['easy'])} |")
    ca = res.get("capture", {})
    if ca:
        out += ["", f"## Real capture: {ca['n']} distinct main requests; silent {a} {ca['silent_teacher']}%, "
                    f"{b} {ca['silent_stock']}%"]
    return "\n".join(out) + "\n"


def cmd_analyse(args: argparse.Namespace) -> None:
    if args.pairs:
        gpu = {**GPU_NAMES, **dict(kv.split("=", 1) for kv in args.gpu_names.split(",") if kv)}
        for pair in args.pairs.split(","):
            a, b = pair.split(":")
            names = {"teacher": a, "stock": b}
            res: dict[str, Any] = {"a": a, "b": b, "roles": "tables say teacher for a and stock for b",
                                   "gpu_names": {a: gpu.get(a), b: gpu.get(b)}}
            res["probes"] = analyse_probes(names)
            res["sessions"] = analyse_sessions(names)
            res["capture"] = analyse_capture(names)
            res["sweep"] = analyse_sweep(names)
            if (OUT / "features" / "train.jsonl").exists():
                res["hard"] = analyse_hard(names, gpu, e18_labels=False)
            out = OUT / "pairs"
            out.mkdir(exist_ok=True)
            md = markdown(res, a, b)
            (out / f"results-{a}-vs-{b}.json").write_text(json.dumps(res, indent=1) + "\n")
            (out / f"results-{a}-vs-{b}.md").write_text(md)
            print(md)
        return
    res = {}
    if (OUT / "features" / "eval.jsonl").exists():
        res["step1"] = analyse_step1()
    res["probes"] = analyse_probes()
    res["sessions"] = analyse_sessions()
    res["capture"] = analyse_capture()
    res["sweep"] = analyse_sweep()
    if res["sweep"]:
        plot_sweep(res["sweep"], REPO_ROOT / "figures" / "E18-stoprule-sweep.png")
    if (OUT / "features" / "train.jsonl").exists():
        res["hard"] = analyse_hard()
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "results.md").write_text(markdown(res))
    print(markdown(res))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.e18")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--sets", default=",".join(PROBE_SETS))
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--tag", default="")
    r.add_argument("--no-cache", action="store_true", help="sessions: cache_prompt false (determinism check)")
    r.add_argument("--tree", choices=["upstream", "tercel"], default="upstream",
                   help="scripts/llama.sh tree to serve with (tercel = the fork, needed for ternary students)")
    f = sub.add_parser("features")
    f.add_argument("--rows", type=int, default=12208)
    an = sub.add_parser("analyse")
    an.add_argument("--pairs", default="", help="a:b,...: paired tables of e18 run names a vs b (a in the teacher "
                    "column, b in the stock column) -> runs/e18/pairs/results-<a>-vs-<b>.{json,md}; default: the E18 "
                    "page (teacher vs stock) -> runs/e18/results.{json,md}")
    an.add_argument("--gpu-names", default="", help="name=gpu_run,...: GPU-harness run names for the Hard split "
                    "(runs/{abstain,ownrepo}/<gpu_run>-full, runs/safim/<gpu_run>); teacher and stock are preset")
    args = ap.parse_args(argv)
    {"build": cmd_build, "run": cmd_run, "features": cmd_features, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
