"""Own-repo FIM set: held-out FIM items from Nick's own repositories.

Private: items are written to ``evals/own-repo/`` (gitignored). Only this
builder, the config (``configs/eval_sets.toml [ownrepo]``) and a manifest of
file hashes (``evals/manifests/ownrepo-files.json``, for decontamination) are
committed.

Files qualify when they are tracked by git at HEAD, have a source extension,
are outside vendored/generated paths, have no line longer than
``max_line_chars`` and at least ``min_author_share`` of their lines blamed to
Nick (``git blame``).

Items are cursor positions where llama.vscode would auto-trigger (rest of the
cursor line <= 8 UTF-16 units after the middle is removed):

* **AST spans** (``ast:<category>``): one tree-sitter node removed, with the
  categories call, expression, statement, block and function_body, sampled
  evenly across categories;
* **random spans** (``random``): the cursor at a random character of a
  non-blank line (mid-token allowed), the middle running to the end of that
  line or of one of the next two lines, minus up to 8 trailing characters.

Each middle must be displayable by the editor unchanged (llama.vscode's
post-processing and the server's ``n_indent`` stop applied to the ground truth
leave it intact), at most ``middle_max_lines`` lines, ``middle_max_chars``
characters and ``middle_max_tokens`` Qwen2.5-Coder tokens.

Extra context mimics a steady-state llama.vscode ring buffer of ``ring_chunks``
chunks (8 in the tercel preset, D021) of up to 32 lines: all but 2 from other
qualifying files of the same repo (random slices, as ``pickChunk`` takes them)
and up to 2 from the same file outside the prefix/suffix windows (as
``addFimContextChunks`` takes them). ``--ring-chunks N`` builds or runs an E15
variant (``<items>-ring<N>.jsonl``): same seed, so the same ids and cursors;
only the chunks differ.

CLI::

    uv run python -m tercel.eval.ownrepo build [--ring-chunks N]
    uv run python -m tercel.eval.ownrepo run --model data/gguf/X.gguf --name X [--subset full|fast] [--ring-chunks N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from tercel.eval.ownrepo_common import (REPO_ROOT, load_cfg, normalize, rate, read_jsonl, ring_variant,
                                        run_editor_items, target_display, write_jsonl)

EXT_LANG = {".py": "python", ".ts": "typescript", ".tsx": "tsx", ".js": "javascript", ".jsx": "javascript",
            ".mjs": "javascript", ".sh": "bash"}

CALL_TYPES = {"call", "call_expression", "new_expression", "command", "method_invocation",
              "object_creation_expression", "invocation_expression", "macro_invocation"}
BLOCK_TYPES = {"block", "statement_block", "compound_statement", "do_group", "class_body", "declaration_list"}
STATEMENT_TYPES = {"expression_statement", "lexical_declaration", "variable_declaration", "assignment",
                   "augmented_assignment", "local_variable_declaration", "declaration", "variable_assignment",
                   "pipeline", "redirected_statement", "list", "decorated_definition", "function_definition",
                   "function_declaration", "method_definition", "class_definition", "class_declaration"}
EXPRESSION_TYPES = {"attribute", "member_expression", "subscript", "subscript_expression", "argument_list",
                    "arguments", "list", "dictionary", "array", "object", "tuple", "lambda", "arrow_function",
                    "keyword_argument", "pair", "parenthesized_expression", "list_comprehension",
                    "dictionary_comprehension", "generator_expression", "template_string", "jsx_element",
                    "jsx_self_closing_element", "jsx_expression", "await", "await_expression", "not_operator",
                    "unary_expression", "ternary_expression", "conditional_expression", "type_annotation",
                    "expansion", "command_substitution"}
SKIP_TYPES = {"comment", "string", "string_content", "identifier", "property_identifier", "integer", "float",
              "number", "true", "false", "none", "null", "ERROR", "word", "raw_string", "escape_sequence"}
FUNCTION_PARENTS = ("function", "method", "lambda", "arrow")
AST_CATEGORIES = ("call", "expression", "statement", "block", "function_body")


def parser_for(lang: str):
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language

    return Parser(get_language(lang))


def node_category(node) -> str | None:
    t = node.type
    if t in SKIP_TYPES or not node.is_named:
        return None
    parent = node.parent
    if parent is not None and parent.child_by_field_name("body") == node and any(k in parent.type for k in FUNCTION_PARENTS):
        return "function_body"
    if t in CALL_TYPES:
        return "call"
    if t in BLOCK_TYPES:
        return "block"
    if t in STATEMENT_TYPES or t.endswith("_statement"):
        return "statement"
    if t in EXPRESSION_TYPES or t.endswith("_expression") or t.endswith("_operator"):
        return "expression"
    return None


# -- repo scanning --------------------------------------------------------------

def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def author_share(repo: Path, path: str, author_re: re.Pattern) -> float:
    out = git(repo, "blame", "--line-porcelain", "HEAD", "--", path)
    authors = [l[7:] for l in out.splitlines() if l.startswith("author ")]
    mails = [l[12:] for l in out.splitlines() if l.startswith("author-mail ")]
    if not authors:
        return 0.0
    ok = sum(bool(author_re.search(a) or author_re.search(m) or author_re.search(f"{a} {m}"))
             for a, m in zip(authors, mails))
    return ok / len(authors)


@dataclass
class SrcFile:
    repo: str
    path: str
    lang: str
    text: str
    commit: str
    sha256: str
    blob: str
    author_share: float
    lines: list[str] = field(default_factory=list)


def scan_repos(cfg: dict[str, Any], log: list[str]) -> list[SrcFile]:
    root = Path(cfg["projects_dir"]).expanduser()
    author_re = re.compile(cfg["author_re"], re.I)
    name_re = re.compile(cfg["exclude_name_re"])
    excl = set(cfg["exclude_dir_parts"])
    files: list[SrcFile] = []
    for repo in cfg["repos"]:
        rdir = root / repo
        commit = git(rdir, "rev-parse", "HEAD").strip()
        n_seen = Counter()
        for line in git(rdir, "ls-files", "-s").splitlines():
            meta, path = line.split("\t", 1)
            blob = meta.split()[1]
            ext = Path(path).suffix
            if ext not in cfg["extensions"]:
                continue
            n_seen["ext"] += 1
            if excl & set(Path(path).parts[:-1]) or name_re.search(path):
                n_seen["excluded_path"] += 1
                continue
            raw = git(rdir, "cat-file", "-p", blob).encode("utf-8", "surrogateescape")
            if len(raw) > cfg["max_file_bytes"] or not raw.strip():
                n_seen["size"] += 1
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                n_seen["not_utf8"] += 1
                continue
            text = text.replace("\r\n", "\n")
            if max((len(l) for l in text.split("\n")), default=0) > cfg["max_line_chars"]:
                n_seen["long_line"] += 1
                continue
            share = author_share(rdir, path, author_re)
            if share < cfg["min_author_share"]:
                n_seen["author"] += 1
                continue
            n_seen["kept"] += 1
            files.append(SrcFile(repo, path, EXT_LANG[ext], text, commit, hashlib.sha256(raw).hexdigest(), blob,
                                 round(share, 3), text.split("\n")))
        log.append(f"{repo} @ {commit[:10]}: {dict(n_seen)}")
    return files


# -- candidates ---------------------------------------------------------------------

def walk(node) -> Iterator[Any]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def byte_to_char(text: str) -> list[int]:
    """Map byte offsets of the utf-8 encoding to char offsets (tree-sitter works in bytes)."""
    m = []
    for i, ch in enumerate(text):
        m.extend([i] * len(ch.encode("utf-8")))
    m.append(len(text))
    return m


def ast_candidates(f: SrcFile, parser, cfg: dict[str, Any]) -> dict[str, list[tuple[int, int]]]:
    raw = f.text.encode("utf-8")
    tree = parser.parse(raw)
    b2c = byte_to_char(f.text)
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for n in walk(tree.root_node):
        if n.has_error or n.is_missing:
            continue
        cat = node_category(n)
        if cat is None:
            continue
        s, e = b2c[n.start_byte], b2c[n.end_byte]
        mid = f.text[s:e]
        if not mid.strip() or len(mid) > cfg["middle_max_chars"] or mid.count("\n") + 1 > cfg["middle_max_lines"]:
            continue
        out[cat].append((s, e))
    return out


def random_candidates(f: SrcFile, rng: random.Random, k: int, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    starts = [0]
    for l in f.lines:
        starts.append(starts[-1] + len(l) + 1)
    nonblank = [i for i, l in enumerate(f.lines) if l.strip()]
    out = []
    for _ in range(k * 4):
        if not nonblank:
            break
        li = rng.choice(nonblank)
        line = f.lines[li]
        first = len(line) - len(line.lstrip())
        col = rng.randint(first, len(line) - 1)
        end_li = min(len(f.lines) - 1, li + rng.choice([0, 0, 0, 1, 2]))
        end_line = f.lines[end_li]
        back = rng.randint(0, min(8, len(end_line.rstrip())))
        end = starts[end_li] + len(end_line.rstrip()) - back
        s = starts[li] + col
        if end > s:
            out.append((s, end))
    return out


def ring_chunks(f: SrcFile, cursor_line: int, others: list[SrcFile], rng: random.Random, n: int) -> list[dict[str, str]]:
    """A steady-state llama.vscode ring buffer for a cursor in ``f``: ``n - 2`` chunks from other files of
    the repo, then up to 2 from the same file outside the prefix/suffix windows (the most recent)."""
    from tercel.infill_format import chunk_text, pick_chunk_lines

    root = "/home/nick/projects"
    chunks = []
    pool = [o for o in others if o.path != f.path and len(o.lines) >= 3]
    rng.shuffle(pool)
    want_other = n - 2
    i = 0
    while pool and len(chunks) < want_other and i <= 4 * want_other:
        o = pool[i % len(pool)]
        lines = pick_chunk_lines(o.lines, rng)
        if lines:
            chunks.append({"filename": f"{root}/{o.repo}/{o.path}", "text": chunk_text(lines)})
        i += 1
    # same-file chunks as addFimContextChunks takes them: [line-1024, line-256] and the 64 lines below the
    # 64-line suffix window
    far_prefix = f.lines[max(0, cursor_line - 1024): cursor_line - 256 + 1] if cursor_line > 256 else []
    below = f.lines[cursor_line + 64: cursor_line + 128 + 1]
    for part in (far_prefix, below):
        lines = pick_chunk_lines(part, rng)
        if lines:
            chunks.append({"filename": f"{root}/{f.repo}/{f.path}", "text": chunk_text(lines)})
    return chunks[-n:]


def make_item(f: SrcFile, s: int, e: int, kind: str) -> dict[str, Any]:
    before, middle, after = f.text[:s], f.text[s:e], f.text[e:]
    key = f"{f.repo}/{f.path}@{s}:{e}"
    return {"id": "own/" + hashlib.sha1(key.encode()).hexdigest()[:12], "repo": f.repo, "path": f.path, "lang": f.lang,
            "kind": kind, "commit": f.commit, "file_sha256": f.sha256, "offset": s, "before": before, "after": after,
            "middle": middle, "cursor_line": before.count("\n")}


def accept(item: dict[str, Any], tok, cfg: dict[str, Any]) -> str | None:
    """None if the item is usable, else the rejection reason."""
    from tercel.infill_format import VscodeConfig, cursor_context

    ctx = cursor_context(item["before"], item["after"], VscodeConfig())
    if not ctx.auto_trigger_ok:
        return "no_auto_trigger"
    if not item["middle"].strip():
        return "blank_middle"
    tgt = target_display(item, ctx)
    if tgt is None or normalize(tgt) != normalize(item["middle"]) or not tgt.strip():
        return "not_displayable"
    if len(tok.raw(item["middle"])) > cfg["middle_max_tokens"]:
        return "too_many_tokens"
    return None


def cmd_build(args: argparse.Namespace) -> None:
    from tercel.infill_format import InfillTokenizer

    cfg = load_cfg()["ownrepo"]
    ring = args.ring_chunks or cfg["ring_chunks"]
    items_file = ring_variant(cfg["items_file"], ring, cfg["ring_chunks"])
    rng = random.Random(cfg["seed"])
    # llama.cpp-exact token counts (C4); revision pinned to the snapshot the baseline GGUFs are built from
    tok = InfillTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B", revision="8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301")
    log: list[str] = []
    files = scan_repos(cfg, log)
    print("\n".join(log))
    by_repo: dict[str, list[SrcFile]] = defaultdict(list)
    for f in files:
        by_repo[f.repo].append(f)

    manifest = {"note": "Own-repo eval set source files (private code, content not included). "
                        "Decontaminate training data against these: exact sha256 / git blob, and near-duplicates "
                        "of the file contents (`git -C ~/projects/<repo> show <commit>:<path>`).",
                "builder": "tercel.eval.ownrepo build", "scan_log": log,
                "files": [{"repo": f.repo, "commit": f.commit, "path": f.path, "lang": f.lang, "sha256": f.sha256,
                           "git_blob": f.blob, "n_lines": len(f.lines), "author_share": f.author_share} for f in files]}
    mpath = REPO_ROOT / cfg["manifest_file"]
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")

    parsers = {}
    rejected = Counter()
    per_file: dict[str, list[dict[str, Any]]] = {}
    for f in files:
        parser = parsers.setdefault(f.lang, parser_for(f.lang))
        cands = ast_candidates(f, parser, cfg)
        chosen: list[dict[str, Any]] = []
        n_ast = round(cfg["max_items_per_file"] * (1 - cfg["random_span_share"]))
        cats = [c for c in AST_CATEGORIES if cands.get(c)]
        for c in cats:
            rng.shuffle(cands[c])
        seen = set()
        # round-robin over categories so each gets an even share
        k = 0
        while len(chosen) < n_ast and any(cands.get(c) for c in cats):
            c = cats[k % len(cats)]
            k += 1
            if not cands.get(c):
                continue
            s, e = cands[c].pop()
            if (s, e) in seen:
                continue
            seen.add((s, e))
            it = make_item(f, s, e, f"ast:{c}")
            why = accept(it, tok, cfg)
            if why:
                rejected[why] += 1
                continue
            chosen.append(it)
        n_rand = cfg["max_items_per_file"] - n_ast
        for s, e in random_candidates(f, rng, n_rand, cfg):
            if sum(it["kind"] == "random" for it in chosen) >= n_rand:
                break
            if (s, e) in seen:
                continue
            seen.add((s, e))
            it = make_item(f, s, e, "random")
            why = accept(it, tok, cfg)
            if why:
                rejected[why] += 1
                continue
            chosen.append(it)
        per_file[f"{f.repo}/{f.path}"] = chosen

    # Draw n_items: random kind share fixed, files sampled evenly, repos capped at 25% of the set.
    n_total = cfg["n_items"]
    n_random = round(n_total * cfg["random_span_share"])
    pools = {"random": [], "ast": []}
    for its in per_file.values():
        for it in its:
            pools["random" if it["kind"] == "random" else "ast"].append(it)
    cap = n_total // 4
    items: list[dict[str, Any]] = []
    repo_n = Counter()
    for kind, want in (("random", n_random), ("ast", n_total - n_random)):
        pool = pools[kind]
        rng.shuffle(pool)
        got = 0
        for it in pool:
            if got >= want:
                break
            if repo_n[it["repo"]] >= cap * (1 if kind == "ast" else 1):
                continue
            items.append(it)
            repo_n[it["repo"]] += 1
            got += 1
    files_by_key = {f"{f.repo}/{f.path}": f for f in files}
    for it in items:
        f = files_by_key[f"{it['repo']}/{it['path']}"]
        crng = random.Random(f"{cfg['seed']}/{it['id']}")
        it["chunks"] = ring_chunks(f, it["cursor_line"], by_repo[f.repo], crng, ring)
    items.sort(key=lambda it: it["id"])
    write_jsonl(REPO_ROOT / items_file, items)
    stats = {"n_items": len(items), "by_kind": Counter(it["kind"] for it in items),
             "by_repo": Counter(it["repo"] for it in items), "by_lang": Counter(it["lang"] for it in items),
             "rejected_candidates": rejected, "n_files_used": len({(it['repo'], it['path']) for it in items}),
             "n_files_qualifying": len(files), "items_file": items_file, "ring_chunks": ring}
    stats_name = "build-stats.json" if ring == cfg["ring_chunks"] else f"build-stats-ring{ring}.json"
    (REPO_ROOT / cfg["out_dir"] / stats_name).write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs):
        return {"n": len(rs), "em_strict": rate(rs, "em_strict"), "em_norm": rate(rs, "em_norm"),
                "suppression": 1 - rate(rs, "shown_nonempty") if rs else None,
                "raw_empty": 1 - rate(rs, "raw_nonempty") if rs else None}

    out = {"all": agg(rows)}
    for key in ("kind", "lang"):
        for v in sorted({r[key] for r in rows}):
            out[f"{key}={v}"] = agg([r for r in rows if r[key] == v])
    out["ast_all"] = agg([r for r in rows if r["kind"].startswith("ast:")])
    return out


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_cfg()
    ocfg = cfg["ownrepo"]
    items_file = ring_variant(ocfg["items_file"], args.ring_chunks, ocfg["ring_chunks"])
    items = read_jsonl(REPO_ROOT / items_file)
    if args.subset == "fast":
        fast = json.loads((REPO_ROOT / "configs" / "eval_sets_fast.json").read_text())["ownrepo"]
        if fast != "all":
            keep = set(fast)
            items = [it for it in items if it["id"] in keep]
    if args.limit:
        items = items[: args.limit]
    variant = "" if items_file == ocfg["items_file"] else f"-ring{args.ring_chunks}"
    out_dir = REPO_ROOT / "runs" / "ownrepo" / f"{args.name}{variant}-{args.subset}"
    res = run_editor_items(args.model, items, args.modes, out_dir, parallel=args.parallel,
                           extra={"set": Path(items_file).stem, "subset": args.subset}, ctx=args.ctx, threads=args.threads)
    summary = {m: summarize(rows) for m, rows in res.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({m: s["all"] for m, s in summary.items()}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.ownrepo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ring-chunks", type=int, default=0, help="E15 variant ring size (default: config)")
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--subset", default="full", choices=["full", "fast"])
    p.add_argument("--modes", nargs="+", default=["editor", "argmax"])
    p.add_argument("--parallel", type=int, default=0, help="server slots and requests in flight (default: config)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ring-chunks", type=int, default=0, help="run the E15 variant built with this ring size")
    p.add_argument("--ctx", type=int, default=0, help="server context size (default: config)")
    p.add_argument("--threads", type=int, default=0, help="llama-server -t/-tb (CPU build)")
    args = ap.parse_args(argv)
    {"build": cmd_build, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
