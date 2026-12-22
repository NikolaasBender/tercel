"""PyTorch fake-quant vs llama.cpp logit parity (E04, Gate 0).

* :class:`LlamaLogits` streams token-id prompts through the fork's ``llama-logits-dump`` (one model load,
  logits come back over a FIFO as float32 ``[n_tokens, n_vocab]``).
* :func:`position_metrics` compares two logit matrices position by position: KL(P_ref || P_llama),
  top-1 agreement and the reference's top-1/top-2 margin (to spot near-ties).
* :func:`summarize` pools the per-position arrays into the numbers the E04 page reports.
"""

from __future__ import annotations

import os
import select
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]

# reference top-1/top-2 logit margins below which a top-1 disagreement is treated as a near-tie
TIE_MARGINS = (1e-3, 1e-2, 1e-1)


class LlamaLogits:
    """A running ``llama-logits-dump`` (contract: one prompt per stdin line, logits on a FIFO)."""

    def __init__(self, gguf: str | Path, *, tree: str = "tercel", backend: str = "cpu", ctx: int = 4096,
                 batch: int = 4096, ubatch: int = 1024, threads: int = 16, log_path: str | Path | None = None,
                 exe: Sequence[str] | None = None, extra_args: Sequence[str] = ()):
        self._tmp = tempfile.TemporaryDirectory(prefix="tercel-logits-")
        self.fifo = Path(self._tmp.name) / "logits"
        os.mkfifo(self.fifo)
        prefix = list(exe) if exe else [str(REPO_ROOT / "scripts/llama.sh"), "--tree", tree, "--backend", backend, "llama-logits-dump"]
        cmd = prefix + [
               "--logits-out", str(self.fifo), "-m", str(gguf), "-c", str(ctx), "-b", str(batch), "-ub", str(ubatch),
               "-t", str(threads), *extra_args]
        if backend == "cuda":
            cmd += ["-ngl", "99"]
        self.cmd = cmd
        # O_RDWR never blocks on open and never sees EOF, so a dead tool is detected by polling it instead
        self._fd = os.open(self.fifo, os.O_RDWR)
        self._log = open(log_path, "w") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self._log, stderr=self._log, text=True)

    def __call__(self, token_ids: Sequence[int]) -> np.ndarray:
        self.send(token_ids)
        return self.recv(len(token_ids))

    def send(self, token_ids: Sequence[int]) -> None:
        """Queue one prompt; the tool starts evaluating it at once (use with :meth:`recv` to overlap work)."""
        assert self.proc.stdin is not None
        self.proc.stdin.write(" ".join(map(str, token_ids)) + "\n")
        self.proc.stdin.flush()

    def recv(self, n_expected: int) -> np.ndarray:
        """Logits of the oldest queued prompt, float32 [n_tokens, n_vocab]."""
        header = self._read(8)
        n_tokens, n_vocab = np.frombuffer(header, dtype=np.int32)
        if n_tokens != n_expected:
            raise RuntimeError(f"llama-logits-dump returned {n_tokens} rows for {n_expected} tokens")
        buf = np.empty((n_tokens, n_vocab), dtype=np.float32)
        self._read_into(memoryview(buf).cast("B"))
        return buf

    def _read(self, n: int) -> bytes:
        b = bytearray(n)
        self._read_into(memoryview(b))
        return bytes(b)

    def _read_into(self, mv: memoryview) -> None:
        got = 0
        while got < len(mv):
            ready, _, _ = select.select([self._fd], [], [], 5.0)
            if not ready:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-logits-dump exited (code {self.proc.returncode}); see its log")
                continue
            got += os.readv(self._fd, [mv[got:]])

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=120)
        os.close(self._fd)
        if self._log is not subprocess.DEVNULL:
            self._log.close()
        self._tmp.cleanup()

    def __enter__(self) -> "LlamaLogits":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@torch.no_grad()
def position_metrics(ref: torch.Tensor, test: torch.Tensor, chunk: int = 256) -> dict[str, torch.Tensor]:
    """Per-position comparison of reference and test logits, both [T, V].

    Returns float64/bool tensors of length T: ``kl`` = KL(softmax(ref) || softmax(test)) in nats,
    ``agree`` = argmax equality, ``margin`` = reference top-1 minus top-2 logit, ``ref_entropy`` in nats,
    ``test_in_ref_top2`` = test argmax is one of the reference's two best tokens.
    """
    return position_metrics_multi(ref, [test], chunk)[0]


@torch.no_grad()
def position_metrics_multi(ref: torch.Tensor, tests: Sequence[torch.Tensor], chunk: int = 256) -> list[dict[str, torch.Tensor]]:
    """:func:`position_metrics` of one reference against several test matrices; the reference's softmax, entropy
    and top-2 are computed once per chunk. Every number equals the one-test call bit for bit (same ops, same order)."""
    for test in tests:
        if ref.shape != test.shape:
            raise ValueError(f"shape mismatch {tuple(ref.shape)} vs {tuple(test.shape)}")
    keys = ("kl", "agree", "margin", "ref_entropy", "test_in_ref_top2")
    outs: list[dict[str, list[torch.Tensor]]] = [{k: [] for k in keys} for _ in tests]
    for s in range(0, ref.shape[0], chunk):
        r = ref[s : s + chunk].double()
        lr = torch.log_softmax(r, dim=-1)
        pr = lr.exp()
        ref_entropy = -(pr * lr).sum(-1)
        top2 = r.topk(2, dim=-1)
        margin = top2.values[:, 0] - top2.values[:, 1]
        for test, out in zip(tests, outs):
            t = test[s : s + chunk].double()
            lt = torch.log_softmax(t, dim=-1)
            out["kl"].append((pr * (lr - lt)).sum(-1).clamp_min(0.0))
            out["ref_entropy"].append(ref_entropy)
            ta = t.argmax(-1)
            out["agree"].append(top2.indices[:, 0] == ta)
            out["margin"].append(margin)
            out["test_in_ref_top2"].append((top2.indices == ta[:, None]).any(-1))
    return [{k: torch.cat(v).cpu() for k, v in out.items()} for out in outs]


def summarize(kl: np.ndarray, agree: np.ndarray, margin: np.ndarray, in_top2: np.ndarray, ref_entropy: np.ndarray,
              thresholds: dict | None = None) -> dict:
    """Pool per-position arrays into the reported numbers (all positions weigh equally)."""
    n = int(kl.size)
    s = {
        "n_positions": n,
        "top1_agreement": float(agree.mean()),
        "mean_kl": float(kl.mean()),
        "median_kl": float(np.median(kl)),
        "p99_kl": float(np.quantile(kl, 0.99)),
        "max_kl": float(kl.max()),
        "test_top1_in_ref_top2": float(in_top2.mean()),
        "mean_ref_entropy_nats": float(ref_entropy.mean()),
        "n_disagree": int((~agree).sum()),
    }
    for m in TIE_MARGINS:
        tie = margin < m
        s[f"share_ref_margin_lt_{m:g}"] = float(tie.mean())
        s[f"n_disagree_with_margin_lt_{m:g}"] = int(((~agree) & tie).sum())
        s[f"top1_agreement_margin_ge_{m:g}"] = float(agree[~tie].mean()) if (~tie).any() else float("nan")
    if thresholds:
        s["pass_top1"] = s["top1_agreement"] >= thresholds["top1_agreement_min"]
        s["pass_kl"] = s["mean_kl"] < thresholds["mean_kl_max"]
        s["pass"] = s["pass_top1"] and s["pass_kl"]
    return s


__all__ = ["LlamaLogits", "TIE_MARGINS", "position_metrics", "position_metrics_multi", "summarize"]
