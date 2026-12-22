"""Small llama-server client (contract C3).

Two pieces:

* :class:`LlamaServer` starts and stops a llama-server process for one GGUF on a
  free port and waits for ``/health``.
* :class:`LlamaClient` talks to a running server over HTTP: ``/infill``,
  ``/completion``, ``/tokenize``, ``/detokenize``, ``/props``, ``/health``.

The binary comes from, in order: the ``server_cmd`` argument, the
``TERCEL_LLAMA_SERVER`` environment variable (a shell-style command line), or
``scripts/llama.sh llama-server`` (contract C2) in the repo root.

Greedy decoding is the default for both endpoints (``temperature=0``,
``top_k=1``), because every quality metric is greedy (D011). Pass any
llama-server request field as a keyword to override.

A server started with ``ngl != 0`` on a GPU build holds ``/tmp/tercel-gpu.lock`` for
its whole lifetime (see :class:`LlamaServer`); callers must not take that lock themselves
around it (flock on a second fd from the same process would deadlock).

Example::

    from tercel.eval.client import LlamaServer

    with LlamaServer("data/gguf/qwen2.5-coder-0.5b-q4_k_m.gguf", ngl=99) as srv:
        r = srv.client.infill("def add(a, b):\\n    return ", "\\n", n_predict=16)
        print(r["content"], r["timings"])
"""

from __future__ import annotations

import fcntl
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

REPO_ROOT = Path(__file__).resolve().parents[3]

GREEDY: dict[str, Any] = {"temperature": 0.0, "top_k": 1, "seed": 0}

GPU_LOCK = "/tmp/tercel-gpu.lock"


def acquire_gpu_lock() -> int:
    """Block until ``$TERCEL_GPU_LOCK`` (default ``/tmp/tercel-gpu.lock``) is ours; return the fd holding it.
    Closing the fd (and every inherited copy) releases the lock."""
    path = os.environ.get("TERCEL_GPU_LOCK", GPU_LOCK)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[LlamaServer] waiting for GPU lock {path} ...", file=sys.stderr, flush=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _cpu_backend(server_cmd: Sequence[str]) -> bool:
    """True if the command runs scripts/llama.sh's CPU build (``--backend cpu``)."""
    return any(a == "--backend" and b == "cpu" for a, b in zip(server_cmd, server_cmd[1:]))


def free_port(host: str = "127.0.0.1") -> int:
    """Return a TCP port that is free right now on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def default_server_cmd() -> list[str]:
    env = os.environ.get("TERCEL_LLAMA_SERVER")
    if env:
        return shlex.split(env)
    wrapper = REPO_ROOT / "scripts" / "llama.sh"
    if wrapper.exists():
        return [str(wrapper), "llama-server"]
    raise FileNotFoundError(
        "no llama-server: pass server_cmd, set TERCEL_LLAMA_SERVER, or create scripts/llama.sh (contract C2)"
    )


class LlamaClient:
    """HTTP client for a running llama-server."""

    def __init__(self, base_url: str, timeout: float = 600.0, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "LlamaClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- health -----------------------------------------------------------
    def health(self) -> bool:
        """True once the model is loaded (``/health`` returns 200)."""
        try:
            return self._http.get("/health", timeout=5.0).status_code == 200
        except httpx.HTTPError:
            return False

    def wait_healthy(self, timeout: float = 300.0, proc: subprocess.Popen | None = None) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {proc.returncode} before becoming healthy")
            if self.health():
                return
            time.sleep(0.25)
        raise TimeoutError(f"llama-server at {self.base_url} not healthy after {timeout:.0f}s")

    # -- endpoints --------------------------------------------------------
    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        r = self._http.post(path, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"POST {path} -> HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def infill(
        self,
        input_prefix: str,
        input_suffix: str,
        input_extra: Sequence[dict[str, str]] = (),
        prompt: str = "",
        n_predict: int = 128,
        **opts: Any,
    ) -> dict[str, Any]:
        """POST ``/infill``. Returns the server JSON (``content``, ``timings``,
        ``tokens_evaluated``, ``tokens_predicted``, ``stop_type``, ...).

        ``input_extra`` is a list of ``{"filename", "text"}`` chunks, as llama.vscode sends.
        ``prompt`` is the text after the cursor-line prefix that llama.vscode puts there.
        """
        body: dict[str, Any] = {
            "input_prefix": input_prefix,
            "input_suffix": input_suffix,
            "input_extra": list(input_extra),
            "prompt": prompt,
            "n_predict": n_predict,
            **GREEDY,
        }
        body.update(opts)
        return self._post("/infill", body)

    def completion(self, prompt: str | list[int], n_predict: int = 128, **opts: Any) -> dict[str, Any]:
        """POST ``/completion``. ``prompt`` is text or a list of token ids."""
        body: dict[str, Any] = {"prompt": prompt, "n_predict": n_predict, **GREEDY}
        body.update(opts)
        return self._post("/completion", body)

    def tokenize(self, content: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        return self._post("/tokenize", {"content": content, "add_special": add_special, "parse_special": parse_special})["tokens"]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return self._post("/detokenize", {"tokens": list(tokens)})["content"]

    def props(self) -> dict[str, Any]:
        r = self._http.get("/props")
        r.raise_for_status()
        return r.json()


class LlamaServer:
    """A llama-server subprocess serving one GGUF on a free port.

    ``extra_args`` are passed through verbatim (e.g. ``["-np", "8", "-cb"]``).
    ``ngl`` sets ``--n-gpu-layers`` (``None`` leaves it to the build default).
    stdout/stderr go to ``log_path``; without one they are discarded.

    GPU lock (D011, tightened by the parent on 2026-12-20): a server that may use the GPU holds
    ``/tmp/tercel-gpu.lock`` (``$TERCEL_GPU_LOCK``) with ``flock`` for its whole lifetime. ``start()``
    blocks until the lock is free; the lock fd is inherited by the server process, so the lock is
    released only when both this object and the server are gone. ``gpu_lock=None`` (default) locks
    unless ``ngl == 0`` or the command selects the CPU build (``--backend cpu``). To run several
    servers under one lock, take it once with :func:`acquire_gpu_lock` and pass the fd as ``lock_fd``:
    each server inherits it and none locks again (a second flock from this process would deadlock).
    """

    def __init__(
        self,
        model: str | os.PathLike,
        *,
        server_cmd: Sequence[str] | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        ctx_size: int = 8192,
        ngl: int | None = None,
        extra_args: Sequence[str] = (),
        log_path: str | os.PathLike | None = None,
        env: dict[str, str] | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 600.0,
        gpu_lock: bool | None = None,
        lock_fd: int | None = None,
    ):
        self.model = str(model)
        self.server_cmd = list(server_cmd) if server_cmd is not None else default_server_cmd()
        self.host = host
        self.port = port or free_port(host)
        self.ctx_size = ctx_size
        self.ngl = ngl
        self.extra_args = list(extra_args)
        self.log_path = Path(log_path) if log_path else None
        self.env = env
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.proc: subprocess.Popen | None = None
        self._log = None
        self.client: LlamaClient | None = None
        if gpu_lock is None:
            gpu_lock = ngl != 0 and not _cpu_backend(self.server_cmd) and lock_fd is None
        self.gpu_lock = gpu_lock
        self._lock_fd: int | None = None
        self._inherit_fd = lock_fd

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def command(self) -> list[str]:
        cmd = [*self.server_cmd, "-m", self.model, "--host", self.host, "--port", str(self.port), "-c", str(self.ctx_size)]
        if self.ngl is not None:
            cmd += ["-ngl", str(self.ngl)]
        return cmd + self.extra_args

    def _acquire_gpu_lock(self) -> None:
        self._lock_fd = acquire_gpu_lock()

    def _release_gpu_lock(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)  # the lock goes away once the (killed) server's copy is closed too
            self._lock_fd = None

    def start(self) -> "LlamaServer":
        if self.proc is not None:
            raise RuntimeError("already started")
        if self.gpu_lock:
            self._acquire_gpu_lock()
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "ab")
        out = self._log if self._log else subprocess.DEVNULL
        env = {**os.environ, **self.env} if self.env else None
        # Own process group so stop() also reaches children spawned by wrapper scripts.
        # The server inherits the lock fd, so the GPU lock lives as long as the server does.
        pass_fds = tuple(fd for fd in (self._lock_fd, self._inherit_fd) if fd is not None)
        self.proc = subprocess.Popen(self.command(), stdout=out, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True, pass_fds=pass_fds)
        self.client = LlamaClient(self.url, timeout=self.request_timeout)
        try:
            self.client.wait_healthy(self.startup_timeout, proc=self.proc)
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self, grace: float = 15.0) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                    self.proc.wait(grace)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait()
                except ProcessLookupError:
                    pass
            self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None
        self._release_gpu_lock()

    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
