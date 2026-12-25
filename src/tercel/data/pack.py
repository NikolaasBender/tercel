"""Packing examples into fixed-length sequences and writing/reading token shards.

Shard layout (one directory per split, several writers may share it via distinct `prefix`es):

    <prefix>-<k:05d>.tokens.npy   uint32 [n_seq, seq_len]  token ids (pad = <|endoftext|>)
    <prefix>-<k:05d>.flags.npy    uint8  [n_seq, seq_len]  bit 1 LOSS, 2 REAL, 4 DOC_START
    <prefix>-<k:05d>.index.parquet one row per example: seq, offset, length, loss_start + metadata
    <prefix>-<k:05d>.sha256.json  sha256 of the three files above (written last)

LOSS marks the default training targets (middle + end token for FIM, every token for L2R); the
"all tokens" objective of E09 uses REAL. Examples never cross sequence boundaries; DOC_START lets a
trainer reset attention and positions per example. Packing is best-fit over a window of open
sequences, so padding stays small without reordering beyond that window.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tercel.data.fim import DOC_START, LOSS, REAL, Example


def sha256_file(path: Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bufsize):
            h.update(b)
    return h.hexdigest()


class ShardWriter:
    def __init__(self, outdir: Path, prefix: str, seq_len: int, pad_id: int, seqs_per_shard: int = 12288, open_bins: int = 64):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.seqs_per_shard = seqs_per_shard
        self.open_bins = open_bins
        self._bins: list[tuple[list[int], list[int], list[dict]]] = []  # tokens, flags, rows
        self._closed_tok: list[np.ndarray] = []
        self._closed_flag: list[np.ndarray] = []
        self._closed_rows: list[dict] = []
        self.shard_idx = 0
        self.files: list[dict] = []
        self.n_examples = 0
        self.n_tokens_real = 0
        self.n_tokens_loss = 0
        self.n_seqs = 0

    def add(self, ex: Example, meta: dict) -> None:
        n = len(ex.tokens)
        if n > self.seq_len:
            raise ValueError(f"example of {n} tokens exceeds seq_len {self.seq_len}")
        best = -1
        best_room = self.seq_len + 1
        for i, (toks, _, _) in enumerate(self._bins):
            room = self.seq_len - len(toks)
            if n <= room < best_room:
                best, best_room = i, room
        if best < 0:
            if len(self._bins) >= self.open_bins:
                # close the fullest bin
                j = max(range(len(self._bins)), key=lambda k: len(self._bins[k][0]))
                self._close(j)
            self._bins.append(([], [], []))
            best = len(self._bins) - 1
        toks, flags, rows = self._bins[best]
        off = len(toks)
        toks.extend(ex.tokens)
        f = [REAL | (LOSS if i >= ex.loss_start else 0) for i in range(n)]
        f[0] |= DOC_START
        flags.extend(f)
        rows.append({"offset": off, "length": n, "loss_start": ex.loss_start, **ex.meta, **meta})
        self.n_examples += 1
        self.n_tokens_real += n
        self.n_tokens_loss += n - ex.loss_start
        if len(toks) == self.seq_len:
            self._close(best)

    def _close(self, i: int) -> None:
        toks, flags, rows = self._bins.pop(i)
        t = np.full(self.seq_len, self.pad_id, dtype=np.uint32)
        t[: len(toks)] = toks
        fl = np.zeros(self.seq_len, dtype=np.uint8)
        fl[: len(flags)] = flags
        seq = len(self._closed_tok)
        for r in rows:
            r["seq"] = seq
        self._closed_tok.append(t)
        self._closed_flag.append(fl)
        self._closed_rows.extend(rows)
        if len(self._closed_tok) >= self.seqs_per_shard:
            self._flush()

    def _flush(self) -> None:
        if not self._closed_tok:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        stem = self.outdir / f"{self.prefix}-{self.shard_idx:05d}"
        tok = np.stack(self._closed_tok)
        flg = np.stack(self._closed_flag)
        np.save(f"{stem}.tokens.npy", tok)
        np.save(f"{stem}.flags.npy", flg)
        # L2R and FIM rows carry different metadata; from_pylist would keep only the first row's keys
        keys = list(dict.fromkeys(k for r in self._closed_rows for k in r))
        cols = {k: [r.get(k) for r in self._closed_rows] for k in keys}
        pq.write_table(pa.Table.from_pydict(cols), f"{stem}.index.parquet")
        sums = {suf: sha256_file(Path(f"{stem}.{suf}")) for suf in ("tokens.npy", "flags.npy", "index.parquet")}
        Path(f"{stem}.sha256.json").write_text(json.dumps(sums, indent=1))
        self.files.append(
            {
                "stem": stem.name,
                "n_seqs": int(tok.shape[0]),
                "n_examples": len(self._closed_rows),
                "n_real": int((flg & REAL).astype(bool).sum()),
                "n_loss": int((flg & LOSS).astype(bool).sum()),
                "sha256": sums,
            }
        )
        self.n_seqs += tok.shape[0]
        self.shard_idx += 1
        self._closed_tok, self._closed_flag, self._closed_rows = [], [], []

    def close(self) -> list[dict]:
        while self._bins:
            self._close(0)
        self._flush()
        return self.files


def verify_shard(stem: Path) -> bool:
    sums = json.loads(Path(f"{stem}.sha256.json").read_text())
    return all(sha256_file(Path(f"{stem}.{suf}")) == h for suf, h in sums.items())


class Shard:
    """Read-only view of one shard (memory-mapped)."""

    def __init__(self, stem: Path, verify: bool = False):
        self.stem = Path(stem)
        if verify and not verify_shard(self.stem):
            raise IOError(f"sha256 mismatch in {self.stem}")
        self.tokens = np.load(f"{stem}.tokens.npy", mmap_mode="r")
        self.flags = np.load(f"{stem}.flags.npy", mmap_mode="r")
        import pyarrow.parquet as pq

        self.index = pq.read_table(f"{stem}.index.parquet").to_pylist()

    def example(self, i: int) -> tuple[np.ndarray, np.ndarray, dict]:
        r = self.index[i]
        s, o, n = r["seq"], r["offset"], r["length"]
        return self.tokens[s, o : o + n], self.flags[s, o : o + n], r
