"""Training batches from packed shards (docs/data.md, Shard format).

Each 4,096-token row holds several examples; every example starts with a DOC_START token. A row becomes:

- `input_ids`: the row's tokens;
- `position_ids`: restarting at 0 at every DOC_START, so each example sees the positions llama-server gives it.
  Passed with `attention_mask=None`, transformers' packed-sequence detection (`find_packed_sequence_indices`)
  turns the restarts into a block-diagonal causal mask: no example attends to another;
- `labels`: position t predicts token t+1 where that token is LOSS-flagged and is not the first token of an
  example (the first token of an L2R example has no context of its own once attention is reset). Elsewhere -100.

Row order: a seeded permutation of every (shard, row) of the split, re-drawn per epoch, so a run's data order is a
pure function of (split, seed) and its position is two integers (epoch, pos): resumable exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tercel.data.fim import DOC_START, LOSS, REAL
from tercel.data.pack import Shard

IGNORE = -100


def row_arrays(tokens: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(input_ids int64, position_ids int64, labels int64) for one packed row; see the module docstring."""
    t = np.asarray(tokens).astype(np.int64)
    f = np.asarray(flags)
    n = t.shape[0]
    start = (f & DOC_START) != 0
    if not start[0]:
        raise ValueError("row does not start with DOC_START")
    idx = np.arange(n, dtype=np.int64)
    last_start = np.maximum.accumulate(np.where(start, idx, 0))
    pos = idx - last_start
    labels = np.full(n, IGNORE, dtype=np.int64)
    tgt = ((f[1:] & LOSS) != 0) & ~start[1:]
    labels[:-1] = np.where(tgt, t[1:], IGNORE)
    return t, pos, labels


def real_labels(tokens: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Next-token labels at every position whose next token is REAL (not padding) and not the first token of the
    next example (the per-example attention reset gives it no context): the "all tokens" positions of E09/E20.
    A superset of `row_arrays`' LOSS labels, with the same values where both are set."""
    t = np.asarray(tokens).astype(np.int64)
    f = np.asarray(flags)
    out = np.full(t.shape[0], IGNORE, dtype=np.int64)
    tgt = ((f[1:] & REAL) != 0) & ((f[1:] & DOC_START) == 0)
    out[:-1] = np.where(tgt, t[1:], IGNORE)
    return out


def l2r_label_mask(flags: np.ndarray) -> np.ndarray:
    """Boolean mask over label positions (same indexing as `labels`) that belong to L2R examples, i.e. examples
    whose DOC_START token is itself LOSS-flagged (loss_start = 0). Meaningful only where labels != IGNORE
    (trailing padding counts as part of the row's last example). Used to split validation loss into FIM / L2R."""
    f = np.asarray(flags)
    n = f.shape[0]
    start = (f & DOC_START) != 0
    doc_id = np.cumsum(start) - 1
    doc_is_l2r = ((f[start] & LOSS) != 0)
    is_l2r_tok = doc_is_l2r[doc_id]
    out = np.zeros(n, dtype=bool)
    out[:-1] = is_l2r_tok[1:]
    return out


@dataclass
class Batch:
    input_ids: torch.Tensor  # [B, T] int64
    position_ids: torch.Tensor  # [B, T] int64
    labels: torch.Tensor  # [B, T] int64
    l2r: torch.Tensor  # [B, T] bool, label positions inside L2R examples
    real_labels: torch.Tensor | None = None  # [B, T] int64, labels at every REAL next-token position (`real_labels`)

    def n_targets(self) -> int:
        return int((self.labels != IGNORE).sum())


def stack_rows(rows: list[tuple[np.ndarray, np.ndarray]]) -> Batch:
    parts = [row_arrays(t, f) for t, f in rows]
    return Batch(
        input_ids=torch.from_numpy(np.stack([p[0] for p in parts])),
        position_ids=torch.from_numpy(np.stack([p[1] for p in parts])),
        labels=torch.from_numpy(np.stack([p[2] for p in parts])),
        l2r=torch.from_numpy(np.stack([l2r_label_mask(f) for _, f in rows])),
        real_labels=torch.from_numpy(np.stack([real_labels(t, f) for t, f in rows])),
    )


def split_stems(split_dir: Path) -> list[Path]:
    stems = sorted(split_dir / p.name.removesuffix(".tokens.npy") for p in split_dir.glob("*.tokens.npy"))
    if not stems:
        raise FileNotFoundError(f"no shards in {split_dir}")
    return stems


class ShardRows:
    """Every row of a shard split, sha256-verified on load (`Shard(verify=True)`)."""

    def __init__(self, split_dir: Path, verify: bool = True) -> None:
        self.split_dir = Path(split_dir)
        self.stems = split_stems(self.split_dir)
        self.shards = [Shard(s, verify=verify) for s in self.stems]
        self.index = [(i, r) for i, s in enumerate(self.shards) for r in range(s.tokens.shape[0])]
        self.seq_len = int(self.shards[0].tokens.shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def row(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        i, r = self.index[k]
        return np.asarray(self.shards[i].tokens[r]), np.asarray(self.shards[i].flags[r])


class RowOrder:
    """Seeded epoch permutations over `n` rows; state is (epoch, pos)."""

    def __init__(self, n: int, seed: int, epoch: int = 0, pos: int = 0) -> None:
        self.n, self.seed = n, seed
        self.epoch, self.pos = epoch, pos
        self._perm_epoch = -1
        self._perm: list[int] = []

    def _perm_for(self, epoch: int) -> list[int]:
        if self._perm_epoch != epoch:
            perm = list(range(self.n))
            random.Random(self.seed * 1_000_003 + epoch).shuffle(perm)
            self._perm, self._perm_epoch = perm, epoch
        return self._perm

    def take(self, k: int) -> list[int]:
        out = []
        while len(out) < k:
            if self.pos >= self.n:
                self.epoch, self.pos = self.epoch + 1, 0
            perm = self._perm_for(self.epoch)
            m = min(k - len(out), self.n - self.pos)
            out += perm[self.pos : self.pos + m]
            self.pos += m
        return out

    def state(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos, "seed": self.seed, "n": self.n}
