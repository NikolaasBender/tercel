"""Abstain set: cursor positions in complete code, where the right suggestion is nothing.

Two sources, one construction:

* **own** (private, ``evals/own-repo/abstain-v2.jsonl``; v2 = 8-chunk ring, D021): qualifying files of
  Nick's repos (same scan as the own-repo FIM set), with llama.vscode-style
  ring-buffer extra context from the same repo.
* **public** (committed, ``evals/abstain-public-v1.json``): post-commit files of
  Real-FIM-Eval's ``add`` split (permissive repos, Jan–Feb 2025 commits), file =
  ``prompt + canonical_solution + suffix``; positions at least 3 lines away from
  the commit's added span. Only ``(Real-FIM-Eval id, offset)`` pairs are
  committed; the text is rebuilt from the dataset. No extra context (the
  dataset has single files).

Positions (both must pass llama.vscode's auto-trigger rule, rest of line <= 8):

* ``eol``: end of a non-blank, non-comment line where a syntax node that starts
  at that line's (or an earlier line's) indentation ends exactly, and another
  non-blank line follows. The cursor sits after the last non-space character.
* ``close``: inside a line, just before a short closing remainder such as ``)``,
  ``):``, ``]);``, where the character before the cursor ends a syntax node and
  is not an opener, comma or operator (so an argument list is not left empty).

Files with any tree-sitter error are skipped. For own files with history, a
position is ``stable`` when the cursor line and the next line sit in one
unchanged block between the file's first committed version and HEAD (nobody
later inserted code there); positions where code *was* later inserted are
dropped, and files with a single version get ``stable: null``.

Metric: **unwanted-suggestion rate**, the share of items where the suggestion
the editor would display (after llama.vscode's post-processing) contains a
non-whitespace character. The complementary **suppression rate** on normal
items is reported by the own-repo FIM set (``tercel.eval.ownrepo``).

``--ring-chunks N`` builds or runs an E15 variant of the own part
(``abstain-v2-ring<N>.jsonl``): same seed, same ids and cursors, only the
chunks differ. The public part has no chunks and is shared.

CLI::

    uv run python -m tercel.eval.abstain build [--ring-chunks N]
    uv run python -m tercel.eval.abstain fast
    uv run python -m tercel.eval.abstain run --model data/gguf/X.gguf --name X [--subset full|fast] [--ring-chunks N]
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tercel.eval.ownrepo import SrcFile, parser_for, ring_chunks, scan_repos, walk
from tercel.eval.ownrepo_common import (REPO_ROOT, load_cfg, rate, read_jsonl, ring_variant, run_editor_items,
                                        write_jsonl)

CLOSE_RE = re.compile(r"^[)\]}>]+[;:,]?\s*$")
NOT_BEFORE = set("([{<,=+-*/%&|^!~?:.\\ \t")
COMMENT_TYPES = ("comment", "line_comment", "block_comment")
EOL_SHARE = 0.6


def positions(text: str, lang: str, parser) -> list[tuple[int, str]]:
    """(char offset, category) candidates in a syntactically clean file; [] if it has parse errors."""
    raw = text.encode("utf-8")
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return []
    ends: dict[int, list[Any]] = defaultdict(list)
    for n in walk(tree.root_node):
        if n.is_named and n.end_byte > n.start_byte:
            ends[n.end_byte].append(n)
    lines = raw.split(b"\n")
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l) + 1)
    b2c: list[int] = []
    for i, ch in enumerate(text):
        b2c.extend([i] * len(ch.encode("utf-8")))
    b2c.append(len(text))
    indent = [len(l) - len(l.lstrip(b" \t")) for l in lines]
    nonblank = [i for i, l in enumerate(lines) if l.strip()]
    next_nonblank = {a: b for a, b in zip(nonblank, nonblank[1:])}
    out: list[tuple[int, str]] = []
    for li in nonblank:
        line = lines[li]
        if li not in next_nonblank:
            continue
        # eol
        b = starts[li] + len(line.rstrip())
        for n in ends.get(b, ()):
            if n.type in COMMENT_TYPES or any(c in n.type for c in COMMENT_TYPES):
                break
            r, col = n.start_point
            if col == indent[r] and r <= li:
                out.append((b2c[b], "eol"))
                break
        # close
        for col in range(max(1, len(line) - 8), len(line)):
            rest = line[col:]
            if not CLOSE_RE.match(rest.decode("utf-8", "replace")):
                continue
            prev = line[col - 1: col].decode("utf-8", "replace")
            if not prev or prev in NOT_BEFORE:
                continue
            b = starts[li] + col
            if any(not (n.type in COMMENT_TYPES) for n in ends.get(b, ())):
                out.append((b2c[b], "close"))
            break  # only the leftmost closing remainder of a line
    return out


def stable_lines(repo: Path, path: str, head_text: str) -> tuple[set[int] | None, set[int], int]:
    """(lines whose successor is unchanged since the first version, lines where code was later inserted
    after them, number of commits touching the file); None if the file never changed."""
    shas = subprocess.run(["git", "-C", str(repo), "log", "--format=%H", "--follow", "--", path],
                          capture_output=True, text=True, check=True).stdout.split()
    if len(shas) < 2:
        return None, set(), len(shas)
    first = subprocess.run(["git", "-C", str(repo), "show", f"{shas[-1]}:{path}"], capture_output=True, text=True)
    if first.returncode != 0:
        return None, set(), len(shas)
    old, new = first.stdout.replace("\r\n", "\n").split("\n"), head_text.split("\n")
    stable, inserted = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            stable.update(range(j1, j2 - 1))
        elif j1 > 0:
            inserted.add(j1 - 1)
    return stable, inserted, len(shas)


def pick(cands: list[tuple[int, str]], k: int, rng: random.Random) -> list[tuple[int, str]]:
    """k positions; each slot is ``eol`` with probability EOL_SHARE, else ``close`` (falling back to the other
    category when one runs out)."""
    eol = [c for c in cands if c[1] == "eol"]
    close = [c for c in cands if c[1] == "close"]
    rng.shuffle(eol)
    rng.shuffle(close)
    out: list[tuple[int, str]] = []
    for _ in range(k):
        first, second = (eol, close) if rng.random() < EOL_SHARE else (close, eol)
        src = first or second
        if not src:
            break
        out.append(src.pop())
    return out


def build_own(cfg: dict[str, Any], rng: random.Random, ring: int) -> list[dict[str, Any]]:
    ocfg = load_cfg()["ownrepo"]
    log: list[str] = []
    files = scan_repos(ocfg, log)
    by_repo: dict[str, list[SrcFile]] = defaultdict(list)
    for f in files:
        by_repo[f.repo].append(f)
    root = Path(ocfg["projects_dir"]).expanduser()
    parsers: dict[str, Any] = {}
    pool: list[dict[str, Any]] = []
    for f in files:
        cands = positions(f.text, f.lang, parsers.setdefault(f.lang, parser_for(f.lang)))
        stable, inserted, n_commits = stable_lines(root / f.repo, f.path, f.text)
        keep = []
        for off, cat in cands:
            li = f.text.count("\n", 0, off)
            if li in inserted:
                continue
            keep.append((off, cat, None if stable is None else li in stable))
        # prefer positions known to be stable
        ranked = [c for c in keep if c[2]] or [c for c in keep if c[2] is None]
        for off, cat in pick([(o, c) for o, c, _ in ranked], cfg["max_items_per_file"], rng):
            st = next(s for o, c, s in ranked if o == off)
            key = f"{f.repo}/{f.path}@{off}"
            pool.append({"id": "abs-own/" + hashlib.sha1(key.encode()).hexdigest()[:12], "source": "own",
                         "repo": f.repo, "path": f.path, "lang": f.lang, "kind": cat, "stable": st,
                         "n_file_commits": n_commits, "commit": f.commit, "file_sha256": f.sha256, "offset": off,
                         "before": f.text[:off], "after": f.text[off:], "middle": "",
                         "cursor_line": f.text.count("\n", 0, off)})
    rng.shuffle(pool)
    cap = cfg["n_own"] // 4
    items, per_repo = [], Counter()
    for it in sorted(pool, key=lambda it: it["stable"] is not True):  # stable first, stable order kept
        if len(items) >= cfg["n_own"]:
            break
        if per_repo[it["repo"]] >= cap:
            continue
        per_repo[it["repo"]] += 1
        items.append(it)
    files_by_key = {f"{f.repo}/{f.path}": f for f in files}
    for it in items:
        f = files_by_key[f"{it['repo']}/{it['path']}"]
        it["chunks"] = ring_chunks(f, it["cursor_line"], by_repo[f.repo], random.Random(f"{cfg['seed']}/{it['id']}"),
                                   ring)
    return items


def realfim_file(row: dict[str, Any]) -> tuple[str, int, int]:
    text = row["prompt"] + row["canonical_solution"] + row["suffix"]
    return text, len(row["prompt"]), len(row["prompt"]) + len(row["canonical_solution"])


def build_public(cfg: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    from tercel.eval.realfim import iter_rows

    rcfg = load_cfg()["realfim"]
    rows = list(iter_rows(REPO_ROOT / rcfg["data_dir"], "add"))
    rng.shuffle(rows)
    parsers: dict[str, Any] = {}
    seen_files: set[tuple[str, str]] = set()
    items: list[dict[str, Any]] = []
    for idx, row in rows:
        if len(items) >= cfg["n_public"]:
            break
        if (row["repo"], row["path"]) in seen_files:
            continue
        text, ms, me = realfim_file(row)
        text = text.replace("\r\n", "\n")
        try:
            cands = positions(text, row["lang"], parsers.setdefault(row["lang"], parser_for(row["lang"])))
        except Exception:
            continue
        l0, l1 = text.count("\n", 0, ms), text.count("\n", 0, me)
        cands = [(o, c) for o, c in cands if not (l0 - 3 <= text.count("\n", 0, o) <= l1 + 3)]
        if not cands:
            continue
        seen_files.add((row["repo"], row["path"]))
        for off, cat in pick(cands, 1, rng):
            items.append({"id": f"abs-pub/add/{idx}@{off}", "source": "public", "realfim_id": f"add/{idx}",
                          "repo": row["repo"], "path": row["path"], "ref": row["ref"], "lang": row["lang"],
                          "kind": cat, "offset": off})
    return items


def load_public(path: Path) -> list[dict[str, Any]]:
    """Rebuild public abstain items (text) from their committed (Real-FIM-Eval id, offset) pairs."""
    from tercel.eval.realfim import iter_rows

    spec = json.loads(path.read_text())["items"]
    want = {int(it["realfim_id"].split("/")[1]) for it in spec}
    rows = {i: r for i, r in iter_rows(REPO_ROOT / load_cfg()["realfim"]["data_dir"], "add") if i in want}
    out = []
    for it in spec:
        text = realfim_file(rows[int(it["realfim_id"].split("/")[1])])[0].replace("\r\n", "\n")
        off = it["offset"]
        out.append({**it, "before": text[:off], "after": text[off:], "middle": "", "chunks": [], "stable": None})
    return out


def cmd_build(args: argparse.Namespace) -> None:
    cfg = load_cfg()["abstain"]
    default_ring = load_cfg()["ownrepo"]["ring_chunks"]
    ring = args.ring_chunks or default_ring
    items_file = ring_variant(cfg["items_file"], ring, default_ring)
    rng = random.Random(cfg["seed"])
    own = build_own(cfg, rng, ring)
    write_jsonl(REPO_ROOT / items_file, own)
    pub = build_public(cfg, rng)
    rcfg = load_cfg()["realfim"]
    pub_path = REPO_ROOT / cfg["public_items_file"]
    if ring != default_ring:  # variants share the canonical build's public part; check it is reproduced
        same = json.loads(pub_path.read_text())["items"] == pub
        print(f"public items identical to {cfg['public_items_file']}: {same}")
        if not same:
            raise SystemExit("public abstain items differ from the canonical build")
    else:
        pub_path.write_text(json.dumps({
            "note": "Public abstain items: cursor positions (character offsets) in Real-FIM-Eval add-split "
                    "post-commit files (prompt + canonical_solution + suffix, CRLF -> LF). Text is rebuilt from the "
                    "dataset by tercel.eval.abstain.load_public. Built by `python -m tercel.eval.abstain build`.",
            "dataset": "gonglinyuan/real_fim_eval", "revision": rcfg["revision"], "items": pub}, indent=1) + "\n")
    print("items file:", items_file, "ring_chunks:", ring)
    for name, items in (("own", own), ("public", pub)):
        print(name, len(items), dict(Counter(it["kind"] for it in items)), dict(Counter(it["lang"] for it in items)),
              "stable:", dict(Counter(str(it.get("stable")) for it in items)))


def cmd_fast(args: argparse.Namespace) -> None:
    """Write configs/eval_sets_fast.json: this harness's part of the fast-eval subset."""
    cfg = load_cfg()
    fcfg = cfg["fast"]
    rng = random.Random(fcfg["seed"])
    own = sorted(it["id"] for it in read_jsonl(REPO_ROOT / cfg["abstain"]["items_file"]))
    pub = sorted(it["id"] for it in json.loads((REPO_ROOT / cfg["abstain"]["public_items_file"]).read_text())["items"])
    rng.shuffle(own)
    rng.shuffle(pub)
    realfim = json.loads((REPO_ROOT / cfg["realfim"]["ids_file"]).read_text())["fast"]["ids"]
    out = {"note": "EvalSets part of the fast-eval subset (SAFIM ids are SafimBaselines'). "
                   "Built by `python -m tercel.eval.abstain fast`.",
           "ownrepo": fcfg["ownrepo"], "abstain": sorted(own[: fcfg["abstain_own"]] + pub[: fcfg["abstain_public"]]),
           "realfim": realfim}
    (REPO_ROOT / "configs" / "eval_sets_fast.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if k != "note"})


def summarize(rows: list[dict[str, Any]], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def agg(rs):
        return {"n": len(rs), "unwanted": rate(rs, "shown_nonempty"), "raw_nonempty": rate(rs, "raw_nonempty")}

    out = {"all": agg(rows)}
    for key in ("source", "kind", "lang", "stable"):
        for v in sorted({str(items[r["id"]].get(key)) for r in rows}):
            out[f"{key}={v}"] = agg([r for r in rows if str(items[r["id"]].get(key)) == v])
    return out


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_cfg()
    acfg = cfg["abstain"]
    items_file = ring_variant(acfg["items_file"], args.ring_chunks, cfg["ownrepo"]["ring_chunks"])
    items = read_jsonl(REPO_ROOT / items_file) + load_public(REPO_ROOT / acfg["public_items_file"])
    if args.subset == "fast":
        keep = set(json.loads((REPO_ROOT / "configs" / "eval_sets_fast.json").read_text())["abstain"])
        items = [it for it in items if it["id"] in keep]
    if args.limit:
        items = items[: args.limit]
    variant = "" if items_file == acfg["items_file"] else f"-ring{args.ring_chunks}"
    out_dir = REPO_ROOT / "runs" / "abstain" / f"{args.name}{variant}-{args.subset}"
    res = run_editor_items(args.model, items, args.modes, out_dir, parallel=args.parallel,
                           extra={"set": Path(items_file).stem, "subset": args.subset}, ctx=args.ctx, threads=args.threads)
    by_id = {it["id"]: it for it in items}
    summary = {m: summarize(rows, by_id) for m, rows in res.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({m: {k: s[k] for k in s if k in ("all", "source=own", "source=public")} for m, s in summary.items()},
                     indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.abstain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ring-chunks", type=int, default=0, help="E15 variant ring size (default: config)")
    sub.add_parser("fast")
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
    {"build": cmd_build, "fast": cmd_fast, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
