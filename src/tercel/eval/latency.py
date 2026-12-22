"""Laptop latency (E02): replay simulated editing sessions against llama-server the way llama.vscode would.

**Time to suggestion** is what the extension experiences for one completion request: from the moment
the ``/infill`` POST is sent to the moment its response arrives (``rtt_ms``). We also log the
per-keystroke view (keystroke to displayed suggestion, including waits behind an in-flight request and
instant client-cache hits) and the server's own timings.

The replay mirrors llama.vscode v0.0.82 (``src/completion.ts``, ``src/extra-context.ts``,
``src/llama-server.ts``), with its default settings:

* every keystroke invokes the inline-completion provider; VS Code cancels the previous invocation;
  ``debounce_ms = 0``;
* auto-trigger is skipped when the rest of the line is longer than 8 characters;
* requests are serialized: an invocation polls every 150 ms while another is in progress and gives up
  if it is cancelled meanwhile;
* a client LRU cache (250 keys) keyed on prefix|suffix|prompt, also matched with the prompt shortened
  character by character (``getCachedCompletion``), serves typed-ahead suggestions without a request;
* after a response, if the line rest is blank and the invocation was not cancelled, a *future* request
  is sent for the state where the user accepts the suggestion (``cacheFutureSuggestion``), and the
  accept-first-line state is cached without a request;
* ring buffer: chunks are queued when the cursor moved more than 32 lines since the last pick, on save
  (around the cursor) and on file open; every 1 s, if no completion started in the last 3 s, one queued
  chunk enters the 16-chunk ring and a warm-up ``/infill`` with ``n_predict: 0`` is sent;
* request bodies come from ``tercel.infill_format.vscode_request`` (contract C4): ``n_cmpl: 3``,
  ``top_k 40, top_p 0.99, samplers [top_k, top_p, infill]``, ``n_predict 128``, ``t_max_predict_ms 500``,
  ``cache_prompt: true``, ``id_slot: 0``.

Sessions (``sessions`` subcommand, workstation): real files from the own-repo qualifying set. Each
session opens one file with a steady-state ring buffer of other files' chunks, then runs episodes: a
block of 2–6 lines is removed, the cursor jumps there, and the user retypes it at a seeded human pace
(Enter + auto-indent is one keystroke). After each episode the user saves. Keystroke timings are part
of the session file, so every model sees the same keystroke schedule; the request sequence still
depends on the model (cache hits, response times), as in the editor.

The ``replay`` subcommand is stdlib-only so it runs on the laptop's system python3. ``laptop-run``
starts llama-server with llama.vscode's preset flags, records load and free memory, replays, stops.

CLI::

    uv run python -m tercel.eval.latency sessions                              # workstation
    python3 -m tercel.eval.latency laptop-run --bin <llama-server> --model <gguf> --name X \\
        --sessions evals/own-repo/latency-sessions-v1.json                      # laptop, under flock
    uv run python -m tercel.eval.latency summarize runs/latency/*/requests.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from tercel.infill_format import (VscodeConfig, chunk_text, completions_from_response, cursor_context,
                                  pick_chunk_lines, postprocess_suggestion, request_from_context, split_lines)

REPO_ROOT = Path(__file__).resolve().parents[3]
CFG = VscodeConfig()
MAX_CACHE_KEYS = 250
POLL_MS = 150  # DELAY_BEFORE_COMPL_REQUEST
RING_UPDATE_MS = 1000
RING_MIN_IDLE_MS = 3000  # RING_UPDATE_MIN_TIME_LAST_COMPL
MAX_LAST_PICK_LINE_DISTANCE = 32
MAX_QUEUED_CHUNKS = 16


# -- session generation (workstation) ----------------------------------------------------------

def typing_schedule(text: str, rng: random.Random) -> list[tuple[int, str]]:
    """(delay_ms before the key, inserted text) for retyping ``text``. Enter plus the next line's
    indentation is one keystroke (auto-indent). Inter-key delays: lognormal, median ~150 ms; after
    Enter 0.6–1.5 s; 3% of keys get an extra 1.5–4 s thinking pause."""
    keys: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\n":
            j = i + 1
            while j < len(text) and text[j] in " \t":
                j += 1
            keys.append(text[i:j])
            i = j
        else:
            keys.append(text[i])
            i += 1
    out = []
    prev = ""
    for k in keys:
        d = rng.lognormvariate(5.0, 0.35)  # e^5 ~ 148 ms
        if prev.startswith("\n"):
            d = rng.uniform(600, 1500)
        if rng.random() < 0.03:
            d += rng.uniform(1500, 4000)
        out.append((int(d), k))
        prev = k
    return out


def cmd_sessions(args: argparse.Namespace) -> None:
    from tercel.eval.ownrepo import ring_chunks, scan_repos
    from tercel.eval.ownrepo_common import load_cfg

    cfg = load_cfg()
    lcfg, ocfg = cfg["latency"], cfg["ownrepo"]
    rng = random.Random(lcfg["seed"])
    log: list[str] = []
    files = [f for f in scan_repos(ocfg, log) if 120 <= len(f.lines) <= 2000]
    by_repo: dict[str, list] = {}
    for f in files:
        by_repo.setdefault(f.repo, []).append(f)
    repos = sorted(by_repo)
    sessions, spec = [], []
    for s in range(lcfg["n_sessions"]):
        repo = repos[s % len(repos)]
        f = rng.choice(by_repo[repo])
        n_ep = lcfg["episodes_per_session"]
        # episode blocks: 2-6 consecutive lines with code, 40-350 chars, spread over the file
        episodes = []
        tries = 0
        while len(episodes) < n_ep and tries < 500:
            tries += 1
            a = rng.randrange(0, len(f.lines) - 6)
            n = rng.randint(2, 6)
            block = f.lines[a: a + n]
            text = "\n".join(block)
            if not (40 <= len(text) <= 350) or not block[0].strip() or not block[-1].strip():
                continue
            if any(abs(a - e["line"]) < 40 for e in episodes):
                continue
            episodes.append({"line": a, "n_lines": n})
        episodes.sort(key=lambda e: rng.random())
        ring = ring_chunks(f, 0, by_repo[repo], random.Random(f"{lcfg['seed']}/{s}"), ocfg["ring_chunks"])[:-2] \
            if len(by_repo[repo]) > 1 else []
        for e in episodes:
            block = "\n".join(f.lines[e["line"]: e["line"] + e["n_lines"]])
            indent = len(block) - len(block.lstrip(" \t"))
            e["indent"] = block[:indent]
            e["keys"] = typing_schedule(block[indent:], random.Random(f"{lcfg['seed']}/{s}/{e['line']}"))
        sessions.append({"id": f"s{s:02d}", "repo": f.repo, "path": f.path, "commit": f.commit, "sha256": f.sha256,
                         "filename": f"/home/nick/projects/{f.repo}/{f.path}", "text": f.text, "ring": ring,
                         "episodes": episodes})
        spec.append({"id": f"s{s:02d}", "repo": f.repo, "commit": f.commit, "file_sha256": f.sha256,
                     "episodes": [{"line": e["line"], "n_lines": e["n_lines"], "n_keys": len(e["keys"]),
                                   "typing_ms": sum(d for d, _ in e["keys"])} for e in episodes]})
    out = REPO_ROOT / lcfg["sessions_private"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"version": "latency-sessions-v1", "sessions": sessions}) + "\n")
    (REPO_ROOT / lcfg["sessions_file"]).write_text(json.dumps({
        "note": "Latency replay sessions (E02). File text, ring chunks and keystrokes are private "
                f"({lcfg['sessions_private']}); this spec pins which files and lines were used. "
                "Built by `python -m tercel.eval.latency sessions`.",
        "sessions_private_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "sessions": spec}, indent=1) + "\n")
    n_keys = sum(len(e["keys"]) for s_ in sessions for e in s_["episodes"])
    t = sum(d for s_ in sessions for e in s_["episodes"] for d, _ in e["keys"]) / 1000
    print(f"{len(sessions)} sessions, {n_keys} keystrokes, {t / 60:.1f} min of typing -> {out}")


# -- replay (laptop, stdlib only) --------------------------------------------------------------

class Server:
    """Keep-alive HTTP/1.1 connections to llama-server, one per thread (axios also reuses sockets)."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self._local = threading.local()

    def post(self, path: str, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any] | list:
        data = json.dumps(body).encode()
        for attempt in (0, 1):
            conn = getattr(self._local, "conn", None)
            if conn is None:
                conn = self._local.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            try:
                conn.request("POST", path, data, {"Content-Type": "application/json"})
                r = conn.getresponse()
                payload = r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {payload[:300]!r}")
                return json.loads(payload)
            except (http.client.HTTPException, ConnectionError, socket.timeout):
                conn.close()
                self._local.conn = None
                if attempt:
                    raise
        raise AssertionError

    def health(self) -> bool:
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=2)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


class Editor:
    """The parts of VS Code + llama.vscode that decide when /infill requests go out."""

    def __init__(self, srv: Server, log, rng: random.Random):
        self.srv, self.log, self.rng = srv, log, rng
        self.lock = threading.Lock()
        self.before = ""
        self.after = ""
        self.filename = ""
        self.dirty = False
        self.latest_k = 0
        self.in_progress = False
        self.lru: OrderedDict[str, list[str]] = OrderedDict()
        self.ring: list[dict[str, Any]] = []
        self.ring_lines: list[list[str]] = []
        self.queued: list[dict[str, Any]] = []
        self.queued_lines: list[list[str]] = []
        self.last_compl_start = 0.0
        self.last_line_pick = -9999
        self.threads: list[threading.Thread] = []
        self.stop = threading.Event()
        self.t0 = time.monotonic()

    def now_ms(self) -> float:
        return (time.monotonic() - self.t0) * 1000

    # LRU (lru-cache.ts)
    def lru_get(self, key: str) -> list[str] | None:
        v = self.lru.get(key)
        if v is not None:
            self.lru.move_to_end(key)
        return v

    def lru_put(self, key: str, v: list[str]) -> None:
        self.lru[key] = v
        self.lru.move_to_end(key)
        while len(self.lru) > MAX_CACHE_KEYS:
            self.lru.popitem(last=False)

    def cached_completion(self, prefix: str, suffix: str, prompt: str) -> list[str] | None:
        hit = self.lru_get(_hash(prefix + "|" + suffix + "|" + prompt))
        if hit is not None:
            return hit
        for i in range(len(prompt), -1, -1):
            new_prompt, cut = prompt[:i], prompt[i:]
            res = self.lru_get(_hash(prefix + "|" + suffix + "|" + new_prompt))
            if res is None:
                continue
            comps = [c[len(prompt) - len(new_prompt):] for c in res if c and cut == c[: len(cut)]]
            if comps:
                return comps
        return None

    # ring buffer (extra-context.ts)
    def pick_chunk(self, lines: list[str], no_mod: bool, do_evict: bool) -> None:
        if no_mod and self.dirty:
            return
        new = pick_chunk_lines(lines, self.rng)
        if not new:
            return
        text = chunk_text(new)
        if do_evict and (any(c["text"] == text for c in self.ring) or any(c["text"] == text for c in self.queued)):
            return
        if do_evict:
            for i in range(len(self.ring) - 1, -1, -1):
                if _jaccard(self.ring_lines[i], new) > 0.9:
                    del self.ring[i], self.ring_lines[i]
            for i in range(len(self.queued) - 1, -1, -1):
                if _jaccard(self.queued_lines[i], new) > 0.9:
                    del self.queued[i], self.queued_lines[i]
        if len(self.queued) >= MAX_QUEUED_CHUNKS:
            del self.queued[0], self.queued_lines[0]  # (the extension forgets the lines list here; harmless)
        self.queued.append({"text": text, "time": int(time.time() * 1000), "filename": self.filename})
        self.queued_lines.append(new)

    def doc_lines(self) -> list[str]:
        return split_lines(self.before + self.after)

    def cursor_line(self) -> int:
        return self.before.count("\n")

    def pick_around_cursor(self) -> None:
        lines, li = self.doc_lines(), self.cursor_line()
        half = CFG.ring_chunk_size // 2
        self.pick_chunk(lines[max(0, li - half): min(li + half, len(lines) - 1) + 1], True, True)

    def add_fim_context_chunks(self, line: int) -> None:
        if abs(line - self.last_line_pick) > MAX_LAST_PICK_LINE_DISTANCE:
            lines = self.doc_lines()
            n = len(lines)
            self.pick_chunk(lines[max(0, line - CFG.ring_scope): max(0, line - CFG.n_prefix) + 1], False, False)
            a, b = min(n - 1, line + CFG.n_suffix), min(n - 1, line + CFG.n_suffix + CFG.ring_chunk_size)
            self.pick_chunk(lines[a: b + 1], False, False)
            self.last_line_pick = line

    def ring_timer(self) -> None:
        while not self.stop.wait(RING_UPDATE_MS / 1000):
            with self.lock:
                if not self.queued or (time.monotonic() - self.last_compl_start) * 1000 < RING_MIN_IDLE_MS:
                    continue
                self.ring.append(self.queued.pop(0))
                self.ring_lines.append(self.queued_lines.pop(0))
                while len(self.ring) > CFG.ring_n_chunks:
                    del self.ring[0], self.ring_lines[0]
                chunks = list(self.ring)
            self.spawn(self.warmup, chunks)

    def warmup(self, chunks: list[dict[str, Any]]) -> None:
        body = {"id_slot": 0, "input_prefix": "", "input_suffix": "", "input_extra": chunks, "prompt": "",
                "n_predict": 0, "samplers": [], "cache_prompt": True, "t_max_prompt_ms": CFG.t_max_prompt_ms,
                "t_max_predict_ms": 1}
        self.send("warmup", body, k=None)

    def spawn(self, fn, *a) -> None:
        t = threading.Thread(target=fn, args=a, daemon=True)
        t.start()
        self.threads.append(t)

    def send(self, kind: str, body: dict[str, Any], k: int | None, t_key: float | None = None) -> Any:
        t_send = self.now_ms()
        try:
            resp = self.srv.post("/infill", body)
            err = None
        except Exception as e:  # noqa: BLE001 - logged, the editor shows an error and moves on
            resp, err = None, repr(e)
        t_recv = self.now_ms()
        first = resp[0] if isinstance(resp, list) and resp else resp if isinstance(resp, dict) else {}
        tm = first.get("timings", {}) if isinstance(first, dict) else {}
        self.log({"kind": kind, "k": k, "t_key": t_key, "t_send": round(t_send, 2), "t_recv": round(t_recv, 2),
                  "rtt_ms": round(t_recv - t_send, 2), "error": err,
                  "n_prompt_chars": len(body.get("input_prefix", "")) + len(body.get("input_suffix", "")) + len(body.get("prompt", "")),
                  "n_extra": len(body.get("input_extra", [])),
                  "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "cache_n": tm.get("cache_n"),
                  "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
                  "stop_type": first.get("stop_type") if isinstance(first, dict) else None,
                  "superseded": (k is not None and k != self.latest_k)})
        return resp

    # completion.ts getCompletionItems
    def provide(self, k: int, t_key: float) -> None:
        with self.lock:
            ctx = cursor_context(self.before, self.after, CFG)
            chunks = list(self.ring)
        if not ctx.auto_trigger_ok:
            self.log({"kind": "skip_line_suffix", "k": k, "t_key": t_key})
            return
        while True:
            with self.lock:
                if k != self.latest_k:
                    self.log({"kind": "cancelled_waiting", "k": k, "t_key": t_key})
                    return
                if not self.in_progress:
                    self.in_progress = True
                    self.last_compl_start = time.monotonic()
                    break
            time.sleep(POLL_MS / 1000)
        try:
            prefix, suffix, prompt = ctx.input_prefix, ctx.input_suffix, ctx.prompt
            with self.lock:
                comps = self.cached_completion(prefix, suffix, prompt)
            cached = comps is not None
            if cached:
                self.log({"kind": "client_cache_hit", "k": k, "t_key": t_key, "t_hit": round(self.now_ms(), 2)})
            else:
                if k != self.latest_k:
                    self.log({"kind": "cancelled_before_request", "k": k, "t_key": t_key})
                    return
                body = request_from_context(ctx, chunks, cfg=CFG)
                resp = self.send("main", body, k, t_key)
                comps = completions_from_response(resp) if resp is not None else None
            if not comps:
                return
            # newCompletions holds updateSuggestion() output; removeLeadingSpaces only applies when the item is
            # returned to VS Code, so the cache keeps the leading whitespace (spaces_to_remove = 0 here)
            ctx_keep = dataclasses.replace(ctx, spaces_to_remove=0)
            shown = []
            first_lines: list[str] = []
            for c in comps:
                p = postprocess_suggestion(c, ctx_keep)
                if p is None:
                    continue
                shown.append(p)
                if not first_lines:
                    sl = c.split("\n")
                    while sl and not sl[-1].strip():
                        sl.pop()
                    first_lines = sl
            if not shown:
                return
            if not cached:
                with self.lock:
                    self.lru_put(_hash(prefix + "|" + suffix + "|" + prompt), shown)
        finally:
            with self.lock:
                self.in_progress = False
        # setTimeout(async () => {...}, 0)
        if k == self.latest_k and not ctx.line_suffix.strip():
            self.cache_future(ctx, chunks, first_lines)
            self.cache_future_accept_line(ctx, first_lines)
        if k == self.latest_k:
            with self.lock:
                self.add_fim_context_chunks(ctx.line)

    def cache_future(self, ctx, chunks, sl: list[str]) -> None:
        prefix, suffix, prompt = ctx.input_prefix, ctx.input_suffix, ctx.prompt
        f_prefix, f_prompt = prefix, prompt + sl[0]
        if len(sl) > 1:
            f_prefix = prefix + prompt + "\n".join(sl[:-1]) + "\n"
            f_prompt = sl[-1]
            pl = f_prefix[:-1].split("\n")
            if len(pl) > CFG.n_prefix:
                f_prefix = "\n".join(pl[len(pl) - CFG.n_prefix:]) + "\n"
        key = _hash(f_prefix + "|" + suffix + "|" + f_prompt)
        with self.lock:
            if self.lru_get(key) is not None:
                return
        body = request_from_context(ctx, chunks, cfg=CFG, input_prefix=f_prefix, prompt=f_prompt,
                                    n_indent=(len(prompt) - len(prompt.lstrip())) or None)
        resp = self.send("future", body, None)
        comps = completions_from_response(resp) if resp is not None else []
        if comps and comps[0].strip():
            fut = []
            for c in comps:
                l2 = c.split("\n")
                while l2 and not l2[-1].strip():
                    l2.pop()
                fut.append("\n".join(l2))
            with self.lock:
                self.lru_put(key, fut)

    def cache_future_accept_line(self, ctx, sl: list[str]) -> None:
        if len(sl) > 1:
            key = _hash(ctx.input_prefix + ctx.prompt + sl[0] + "\n" + "|" + ctx.input_suffix + "|" + "")
            with self.lock:
                if self.lru_get(key) is None:
                    self.lru_put(key, ["\n".join(sl[1:])])

    # keystrokes
    def key(self, text: str) -> None:
        with self.lock:
            self.before += text
            self.dirty = True
            self.latest_k += 1
            k = self.latest_k
        self.spawn(self.provide, k, round(self.now_ms(), 2))

    def jump(self, before: str, after: str) -> None:
        with self.lock:
            self.before, self.after = before, after
            self.latest_k += 1  # cursor move cancels any pending invocation

    def save(self) -> None:
        with self.lock:
            self.dirty = False
        time.sleep(1.0)  # handleDocumentSave debounce
        with self.lock:
            self.pick_around_cursor()


def replay(srv: Server, sessions: list[dict[str, Any]], out: Path, seed: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "w")
    flock = threading.Lock()

    for s in sessions:
        def log(rec: dict[str, Any], sid=s["id"]) -> None:
            with flock:
                f.write(json.dumps({"session": sid, **rec}) + "\n")
                f.flush()

        ed = Editor(srv, log, random.Random(f"{seed}/{s['id']}"))
        ed.filename = s["filename"]
        text = s["text"]
        lines = text.split("\n")
        # newest chunks last (ring_timer appends and evicts from the front); a smaller ring keeps the newest
        ring = s["ring"][-CFG.ring_n_chunks:] if CFG.ring_n_chunks > 0 else []
        ed.ring = [{"text": c["text"], "time": 0, "filename": c["filename"]} for c in ring]
        ed.ring_lines = [c["text"].split("\n")[:-1] for c in ring]
        ed.spawn(ed.ring_timer)
        # opening the file: the extension warms the server with the current ring
        ed.warmup(list(ed.ring))
        for e in s["episodes"]:
            a, n = e["line"], e["n_lines"]
            start = sum(len(l) + 1 for l in lines[:a])
            end = start + len("\n".join(lines[a: a + n]))
            ed.jump(text[:start] + e["indent"], text[end:])
            with ed.lock:
                ed.pick_around_cursor()  # onDidChangeActiveTextEditor-like pick when arriving at a new spot
            time.sleep(2.0)
            for delay, k in e["keys"]:
                time.sleep(delay / 1000)
                ed.key(k)
            time.sleep(1.5)
            ed.save()
            time.sleep(2.0)
        ed.stop.set()
        for t in ed.threads:
            t.join(timeout=60)
    f.close()


def meminfo() -> dict[str, Any]:
    info = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            info[k + "_MB"] = int(v.split()[0]) // 1024
    info["loadavg"] = open("/proc/loadavg").read().split()[:3]
    return info


def cmd_laptop_run(args: argparse.Namespace) -> None:
    global CFG
    if args.n_cmpl != CFG.max_parallel_completions:  # exploratory arm: llama-vscode.max_parallel_completions
        CFG = dataclasses.replace(CFG, max_parallel_completions=args.n_cmpl)
    if args.ring_n_chunks != CFG.ring_n_chunks:  # llama-vscode.ring_n_chunks: tercel preset 8 (D021), E15 ablation
        CFG = dataclasses.replace(CFG, ring_n_chunks=args.ring_n_chunks)
    out_dir = Path(args.out or f"runs/latency/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = json.loads(Path(args.sessions).read_text())["sessions"]
    if args.sessions_limit:
        sessions = sessions[: args.sessions_limit]
    port = args.port
    cmd = [args.bin, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-ub", "1024", "-b", "1024", "--ctx-size", "0", "--cache-reuse", "256", *args.extra]
    # wait for the machine to settle (e.g. after a build that held the lock): 1-min load below the gate
    t_idle = time.monotonic()
    while float(open("/proc/loadavg").read().split()[0]) >= args.idle_load and time.monotonic() - t_idle < 900:
        time.sleep(10)
    meta: dict[str, Any] = {"name": args.name, "model": args.model, "server_cmd": cmd, "host": socket.gethostname(),
                            "idle_wait_s": round(time.monotonic() - t_idle, 1), "idle_load_gate": args.idle_load,
                            "before": meminfo(), "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "vscode_cfg": dataclasses.asdict(CFG)}
    try:
        meta["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        meta["governor"] = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except (OSError, StopIteration):
        pass
    meta["model_sha256"] = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    log = open(out_dir / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    srv = Server("127.0.0.1", port)
    try:
        t0 = time.monotonic()
        while not srv.health():
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}; see {out_dir / 'server.log'}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError("llama-server not healthy after 300 s")
            time.sleep(0.25)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/props")
        props = json.loads(c.getresponse().read())
        meta["server_props"] = {k: props.get(k) for k in ("build_info", "n_ctx", "total_slots", "model_path")}
        meta["after_load"] = meminfo()
        t_run = time.time()
        replay(srv, sessions, out_dir / "requests.jsonl", args.seed)
        meta["replay_wall_s"] = round(time.time() - t_run, 1)
        meta["after"] = meminfo()
    finally:
        os.killpg(proc.pid, 15)
        proc.wait(30)
        log.close()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(summarize(out_dir / "requests.jsonl"), indent=1))


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def session_bootstrap(main: list[dict[str, Any]], q: float, n: int = 2000, seed: int = 0) -> list[float] | None:
    """95% interval of the q-quantile of rtt_ms, resampling whole sessions (requests within a session are
    correlated through the prompt cache)."""
    by_s: dict[str, list[float]] = {}
    for r in main:
        by_s.setdefault(r["session"], []).append(r["rtt_ms"])
    if len(by_s) < 2:
        return None
    rng = random.Random(seed)
    keys = sorted(by_s)
    stats = []
    for _ in range(n):
        xs = [x for k in (rng.choice(keys) for _ in keys) for x in by_s[k]]
        stats.append(_pct(xs, q))
    return [_pct(stats, 0.025), _pct(stats, 0.975)]


def summarize(path: Path) -> dict[str, Any]:
    recs = [json.loads(l) for l in open(path)]
    main = [r for r in recs if r["kind"] == "main" and not r["error"]]
    rtt = [r["rtt_ms"] for r in main]
    shown = [r for r in main if not r["superseded"]]
    k2s = [r["t_recv"] - r["t_key"] for r in shown]
    hits = [r for r in recs if r["kind"] == "client_cache_hit"]
    out = {
        "n_main": len(main), "n_errors": sum(1 for r in recs if r.get("error")),
        "rtt_median_ci95_session_bootstrap": session_bootstrap(main, 0.5),
        "rtt_p90_ci95_session_bootstrap": session_bootstrap(main, 0.9),
        "rtt_median_ms": _pct(rtt, 0.5), "rtt_p90_ms": _pct(rtt, 0.9), "rtt_mean_ms": statistics.fmean(rtt) if rtt else None,
        "n_shown": len(shown), "key_to_shown_median_ms": _pct(k2s, 0.5), "key_to_shown_p90_ms": _pct(k2s, 0.9),
        "n_client_cache_hits": len(hits),
        "n_future": sum(r["kind"] == "future" for r in recs), "n_warmup": sum(r["kind"] == "warmup" for r in recs),
        "n_keys": len({(r["session"], r["k"]) for r in recs if r.get("k") is not None}),
        "n_skip_line_suffix": sum(r["kind"] == "skip_line_suffix" for r in recs),
        "n_cancelled": sum(r["kind"].startswith("cancelled") for r in recs),
        "prompt_n_median": _pct([r["prompt_n"] for r in main if r["prompt_n"] is not None], 0.5),
        "cache_n_median": _pct([r["cache_n"] for r in main if r["cache_n"] is not None], 0.5),
        "prompt_ms_median": _pct([r["prompt_ms"] for r in main if r["prompt_ms"] is not None], 0.5),
        "predicted_n_median": _pct([r["predicted_n"] for r in main if r["predicted_n"] is not None], 0.5),
        "predicted_ms_median": _pct([r["predicted_ms"] for r in main if r["predicted_ms"] is not None], 0.5),
    }
    # requests that had to evaluate many new prompt tokens (cursor jumps, first request after a warm-up miss)
    # versus the cheap ones while typing; the 512-token split is descriptive, not part of the criterion
    cold = [r["rtt_ms"] for r in main if (r["prompt_n"] or 0) >= 512]
    warm = [r["rtt_ms"] for r in main if (r["prompt_n"] or 0) < 512]
    out.update(n_cold=len(cold), rtt_cold_median_ms=_pct(cold, 0.5), n_warm=len(warm), rtt_warm_median_ms=_pct(warm, 0.5))
    return out


def cmd_summarize(args: argparse.Namespace) -> None:
    for p in args.paths:
        print(p, json.dumps(summarize(Path(p)), indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.latency")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sessions")
    p = sub.add_parser("laptop-run")
    p.add_argument("--bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--sessions", required=True)
    p.add_argument("--sessions-limit", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--port", type=int, default=8012)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--n-cmpl", type=int, default=3,
                   help="llama-vscode.max_parallel_completions (default 3 = the extension's default)")
    p.add_argument("--ring-n-chunks", type=int, default=16,
                   help="llama-vscode.ring_n_chunks (default 16 = the extension's default; tercel preset 8, D021)")
    p.add_argument("--idle-load", type=float, default=1.5,
                   help="wait (<= 15 min) until the 1-min loadavg is below this (laptop desktop baseline ~0.7-1.3)")
    p = sub.add_parser("summarize")
    p.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    {"sessions": cmd_sessions, "laptop-run": cmd_laptop_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
