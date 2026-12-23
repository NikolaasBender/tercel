"""Shared pieces for the EvalSets harness: config, provenance, server flags, and
scoring of editor-shaped items (own-repo FIM set and abstain set).

An *editor item* is a cursor position in a real file plus llama.vscode-style
extra context:

    {"id", "repo", "path", "lang", "kind",
     "before": <document text before the cursor>,
     "after":  <document text after the cursor>,
     "middle": <ground-truth insertion; "" for abstain items>,
     "chunks": [{"filename", "text"}, ...]}   # ring-buffer extra context

The request is built by ``tercel.infill_format.vscode_request`` (contract C4),
exactly as llama.vscode would send it, and the server's ``content`` goes
through ``postprocess_suggestion``, llama.vscode's own client-side cleanup.
What we score is the suggestion the editor would *display*.

Decoding modes (both deterministic, see docs/eval-sets.md):

* ``editor``: llama.vscode's sampler chain ``top_k(40) -> top_p(0.99) -> infill``,
  with a final ``temperature 0`` so the most likely surviving token is taken.
  The infill sampler is what makes the editor abstain (it collapses to EOG when
  ``3·p_eog·n > p_txt`` or when no text token keeps p >= 0.2 after merging), so
  this is the primary mode for the abstain and suppression metrics.
* ``argmax``: plain greedy over the raw logits (``samplers: ["top_k"], top_k: 1``),
  the D011 default and what SAFIM uses.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import subprocess
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = REPO_ROOT / "configs" / "eval_sets.toml"

DECODE_MODES: dict[str, dict[str, Any]] = {
    "editor": {"samplers": ["top_k", "top_p", "infill", "temperature"], "top_k": 40, "top_p": 0.99, "temperature": 0.0},
    "argmax": {"samplers": ["top_k"], "top_k": 1, "temperature": 0.0},
}


def load_cfg() -> dict[str, Any]:
    with open(CFG_PATH, "rb") as f:
        return tomllib.load(f)


def _sh(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def git_rev(repo: Path = REPO_ROOT) -> str:
    sha = _sh(["git", "rev-parse", "--short", "HEAD"], repo)
    dirty = _sh(["git", "status", "--porcelain", "--untracked-files=no"], repo)
    return sha + (" (dirty)" if dirty else "")


def file_sha256(path: str | os.PathLike, cache: Path = REPO_ROOT / "runs" / ".sha256-cache.json") -> str:
    """sha256 of a (possibly large) file, cached by path, size and mtime."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    db = json.loads(cache.read_text()) if cache.exists() else {}
    if key not in db:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        db[key] = h.hexdigest()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(db, indent=1))
    return db[key]


def machine() -> dict[str, str]:
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = _sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return {"hostname": socket.gethostname(), "cpu": cpu, "gpu": gpu, "kernel": platform.release()}


def provenance(model: str, server_args: list[str], ctx: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "tercel_commit": git_rev(),
        "machine": machine(),
        "model": str(model),
        "model_sha256": file_sha256(model),
        "server_args": ["-c", str(ctx), *server_args],
        "llama_server_cmd": os.environ.get("TERCEL_LLAMA_SERVER", "scripts/llama.sh llama-server"),
        "eval_sets_toml_sha256": hashlib.sha256(CFG_PATH.read_bytes()).hexdigest(),
        **(extra or {}),
    }


def server_args(cfg: dict[str, Any], profile: str, parallel: int | None = None) -> tuple[list[str], int]:
    """llama-server flags (without -m/--port/-c) and the total context size for a profile."""
    s = cfg["server"][profile]
    if profile == "quality":
        np_ = parallel or s["parallel"]
        args = ["-b", str(s["batch"]), "-ub", str(s["ubatch"]), "-np", str(np_), *s["extra"]]
        return args, s["ctx"]
    args = ["-b", str(s["batch"]), "-ub", str(s["ubatch"]), "--cache-reuse", str(s["cache_reuse"]), *s["extra"]]
    return args, s["ctx"]


def ring_variant(path: str, ring: int | None, default: int) -> str:
    """Item-file path for a ring-size variant (E15): ``x.jsonl`` -> ``x-ring<N>.jsonl``; the configured ring
    size (``default``) keeps the canonical path. Variants are built from the same seed, so their items have
    the same ids and cursors as the canonical set and differ only in ``chunks``."""
    if not ring or ring == default:
        return path
    p = Path(path)
    return str(p.with_name(f"{p.stem}-ring{ring}{p.suffix}"))


# -- editor items ---------------------------------------------------------------
def read_jsonl(path: str | os.PathLike, verify: bool = True) -> list[dict[str, Any]]:
    """Read a JSONL file; if it has a ``.sha256`` sidecar (written by ``write_jsonl``), check it first.
    The workstation RAM is non-ECC (bit flips seen 2026-12-20), so built eval sets are verified on reload."""
    raw = Path(path).read_bytes()
    side = Path(str(path) + ".sha256")
    if verify and side.exists():
        want, got = side.read_text().split()[0], hashlib.sha256(raw).hexdigest()
        if want != got:
            raise RuntimeError(f"{path}: sha256 {got} != recorded {want}")
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def write_jsonl(path: str | os.PathLike, rows: list[dict[str, Any]]) -> str:
    """Write JSONL plus a ``<path>.sha256`` sidecar; returns the sha256."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    Path(path).write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    Path(str(path) + ".sha256").write_text(f"{sha}  {Path(path).name}\n")
    return sha


def simulate_indent_stop(text: str, n_indent: int) -> str:
    """llama-server's ``n_indent`` rule applied to a finished text: generation stops
    at the first line after a newline whose leading whitespace is shorter than
    ``n_indent`` (blank lines included), and that line is cut after its whitespace."""
    if n_indent <= 0:
        return text
    pos = text.find("\n")
    while pos != -1:
        start = pos + 1
        i = start
        while i < len(text) and text[i] in " \t":
            i += 1
        if i < len(text) and i - start < n_indent:
            return text[:i]
        pos = text.find("\n", start)
    return text


def normalize(s: str) -> str:
    """Normalized-EM view: trailing whitespace stripped from every line, leading and
    trailing blank lines dropped. Interior and leading-on-line whitespace is kept."""
    lines = [l.rstrip() for l in s.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def ideal_content(item: dict[str, Any], ctx: Any) -> str:
    """What a perfect model would return in ``content``: when the cursor line
    holds only whitespace, llama.vscode sends ``prompt=""`` and strips that many
    leading spaces from the suggestion, so the model must produce the indentation."""
    lead = ctx.line_prefix if ctx.spaces_to_remove else ""
    return lead + item["middle"]


def target_display(item: dict[str, Any], ctx: Any) -> str | None:
    """The suggestion llama.vscode would display for the ideal content (None: the
    editor would discard even the correct answer, so the item is not scorable)."""
    from tercel.infill_format import postprocess_suggestion

    ideal = simulate_indent_stop(ideal_content(item, ctx), ctx.n_indent)
    if ideal != ideal_content(item, ctx):
        return None
    return postprocess_suggestion(ideal, ctx)


def score_editor_item(client: Any, item: dict[str, Any], mode: str) -> dict[str, Any]:
    from tercel.infill_format import VscodeConfig, cursor_context, postprocess_suggestion, vscode_request

    cfg = VscodeConfig()
    ctx = cursor_context(item["before"], item["after"], cfg)
    body = vscode_request(item["before"], item["after"], item["chunks"], cfg=cfg, time_limits=False,
                          id_slot=-1, n_cmpl=1, cache_prompt=False, **DECODE_MODES[mode])
    r = client._post("/infill", body)
    content = r.get("content", "")
    shown = postprocess_suggestion(content, ctx)
    rec: dict[str, Any] = {
        "id": item["id"], "kind": item.get("kind"), "lang": item.get("lang"), "mode": mode,
        "content": content, "shown": shown, "stop_type": r.get("stop_type"),
        "n_prompt": r.get("tokens_evaluated"), "n_gen": r.get("tokens_predicted"),
        "raw_nonempty": content.strip() != "",
        "shown_nonempty": shown is not None and shown.strip() != "",
    }
    if item["middle"]:
        tgt = target_display(item, ctx)
        rec["target"] = tgt
        rec["em_strict"] = shown is not None and shown == tgt
        rec["em_norm"] = shown is not None and tgt is not None and normalize(shown) == normalize(tgt)
    return rec


def run_editor_items(model: str, items: list[dict[str, Any]], modes: list[str], out_dir: Path,
                     parallel: int = 0, extra: dict[str, Any] | None = None, ctx: int = 0,
                     threads: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Score editor-shaped items on one llama-server. ``ctx``/``threads`` override the config's context size and
    add ``-t/-tb`` (CPU runs). Finished items are appended to ``items-<mode>.partial.jsonl`` as they complete, so
    a killed run resumes where it stopped; the ordered ``items-<mode>.jsonl`` is written when a mode finishes."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tercel.eval.client import LlamaServer

    cfg = load_cfg()
    parallel = parallel or cfg["server"]["quality"]["parallel"]
    srv_args, cfg_ctx = server_args(cfg, "quality", parallel=parallel)
    ctx = ctx or cfg_ctx
    if threads:
        srv_args = [*srv_args, "-t", str(threads), "-tb", str(threads)]
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = provenance(model, srv_args, ctx, extra={**(extra or {}), "n_items": len(items), "modes": modes})
    results: dict[str, list[dict[str, Any]]] = {}
    with LlamaServer(model, ctx_size=ctx, ngl=99, extra_args=srv_args, log_path=out_dir / "server.log") as srv:
        props = srv.client.props()
        prov["server_props"] = {k: props.get(k) for k in ("build_info", "model_path", "n_ctx", "total_slots")}
        for mode in modes:
            part = out_dir / f"items-{mode}.partial.jsonl"
            done = {}
            if part.exists():  # a line cut by a kill is dropped and its item redone
                for line in part.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    done[r["id"]] = r
            lock = threading.Lock()
            with open(part, "a", encoding="utf-8") as f:
                def one(it: dict[str, Any]) -> dict[str, Any]:
                    if it["id"] in done:
                        return done[it["id"]]
                    rec = score_editor_item(srv.client, it, mode)
                    with lock:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    return rec
                with ThreadPoolExecutor(parallel) as pool:
                    results[mode] = list(pool.map(one, items))
            write_jsonl(out_dir / f"items-{mode}.jsonl", results[mode])
            part.unlink()
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return results


def rate(rows: list[dict[str, Any]], key: str) -> float | None:
    return sum(bool(r[key]) for r in rows) / len(rows) if rows else None
