"""Decontamination against eval sets by code-token n-gram overlap.

Text is split into code tokens (identifiers, numbers, single punctuation characters; whitespace
and line endings ignored), and every run of `N` consecutive tokens is hashed to 64 bits with a
stable polynomial hash (crc32 per token, so the hashes agree across processes and runs).

For each eval document d and a training file f, with G(.) the set of n-gram hashes after removing
boilerplate n-grams (those in more than `max_df` eval documents):

    containment_eval  = |G(f) ∩ G(d)| / |G(d)|   (how much of the eval item is in the file)
    containment_train = |G(f) ∩ G(d)| / |G(f)|   (how much of the file is in the eval item)

A file is contaminated if max over d of either containment is >= `threshold`. Both directions
are needed: a training file can contain an eval program, or be a fragment of an eval file.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
_BASE = np.uint64(1099511628211)  # FNV prime, odd


def code_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def ngram_hashes(text: str, n: int) -> np.ndarray:
    """Unique uint64 hashes of all n-token windows (empty if fewer than n tokens)."""
    toks = code_tokens(text)
    if len(toks) < n:
        return np.empty(0, dtype=np.uint64)
    h = np.fromiter((zlib.crc32(t.encode()) for t in toks), dtype=np.uint64, count=len(toks))
    acc = np.zeros(len(toks) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            acc = acc * _BASE + h[k : k + len(acc)]
    return np.unique(acc)


@dataclass
class EvalDoc:
    source: str  # e.g. "safim/block", "realfim/add", "ownrepo"
    key: str  # task id / repo:path
    text: str


def load_safim(dirpath: Path) -> list[EvalDoc]:
    docs = []
    for f in sorted(dirpath.glob("*.jsonl.gz")):
        split = f.name.replace(".jsonl.gz", "")
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                full = d["eval_prompt"].replace("{{completion}}", d["ground_truth"])
                docs.append(EvalDoc(f"safim/{split}", d["task_id"], full))
    return docs


def load_realfim(dirpath: Path) -> list[EvalDoc]:
    """One document per (repo, path): the post-commit file of its first item. Items of one file
    differ only by the edited span, which barely moves a 13-gram containment score."""
    docs = []
    seen: set[tuple[str, str]] = set()
    for split in ("add", "edit"):
        f = dirpath / split / "test.jsonl.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt") as fh:
            for i, line in enumerate(fh):
                d = json.loads(line)
                k = (d.get("repo"), d.get("path"))
                if k in seen:
                    continue
                seen.add(k)
                post = d["prompt"] + d["canonical_solution"] + d["suffix"]
                docs.append(EvalDoc(f"realfim/{split}", f"{k[0]}:{k[1]}:{i}", post))
    return docs


def load_ownrepo(manifest: Path, projects: Path) -> list[EvalDoc]:
    m = json.loads(manifest.read_text())
    docs = []
    for f in m["files"]:
        r = subprocess.run(["git", "-C", str(projects / f["repo"]), "show", f"{f['commit']}:{f['path']}"], capture_output=True)
        if r.returncode == 0:
            docs.append(EvalDoc("ownrepo", f"{f['repo']}:{f['path']}", r.stdout.decode("utf-8", "replace")))
    return docs


@dataclass
class NgramIndex:
    n: int
    hashes: np.ndarray  # sorted uint64, one entry per (hash, doc) pair
    docs: np.ndarray  # int32 doc index aligned with `hashes`
    doc_sizes: np.ndarray  # |G(d)| after boilerplate removal
    doc_source: list[str]
    doc_key: list[str]
    n_boilerplate: int

    @classmethod
    def build(cls, docs: list[EvalDoc], n: int = 13, max_df: int = 10) -> "NgramIndex":
        # identical texts (SAFIM's block/control splits share programs) count once for df
        uniq: dict[str, int] = {}
        per_doc = []
        for d in docs:
            if d.text not in uniq:
                uniq[d.text] = len(uniq)
            per_doc.append(uniq[d.text])
        texts = list(uniq)
        grams = [ngram_hashes(t, n) for t in texts]
        allh = np.concatenate(grams) if grams else np.empty(0, np.uint64)
        vals, counts = np.unique(allh, return_counts=True)
        boiler = vals[counts > max_df]
        hs, ds, sizes = [], [], np.zeros(len(texts), dtype=np.int64)
        for i, g in enumerate(grams):
            if len(boiler) and len(g):
                pos = np.searchsorted(boiler, g).clip(max=len(boiler) - 1)  # boiler is sorted (np.unique)
                g = g[boiler[pos] != g]
            sizes[i] = len(g)
            hs.append(g)
            ds.append(np.full(len(g), i, dtype=np.int32))
        h = np.concatenate(hs) if hs else np.empty(0, np.uint64)
        dd = np.concatenate(ds) if ds else np.empty(0, np.int32)
        order = np.argsort(h, kind="stable")
        # source/key per unique text: first doc that had it, plus a merged source label
        src = [""] * len(texts)
        key = [""] * len(texts)
        for d, u in zip(docs, per_doc, strict=True):
            if not src[u]:
                src[u], key[u] = d.source, d.key
            elif d.source not in src[u].split("+"):
                src[u] += "+" + d.source
        return cls(n, h[order], dd[order], sizes, src, key, int(len(boiler)))

    def save(self, base: Path) -> None:
        """Writes `<base>.npz` and `<base>.meta.json`."""
        np.savez(f"{base}.npz", hashes=self.hashes, docs=self.docs, doc_sizes=self.doc_sizes, n=self.n, n_boilerplate=self.n_boilerplate)
        Path(f"{base}.meta.json").write_text(json.dumps({"source": self.doc_source, "key": self.doc_key}))

    @classmethod
    def load(cls, base: Path) -> "NgramIndex":
        z = np.load(f"{base}.npz")
        meta = json.loads(Path(f"{base}.meta.json").read_text())
        return cls(int(z["n"]), z["hashes"], z["docs"], z["doc_sizes"], meta["source"], meta["key"], int(z["n_boilerplate"]))

    def query(self, text: str) -> tuple[float, float, int]:
        """(best containment_eval, best containment_train, doc index of the best overall; -1 if none)."""
        g = ngram_hashes(text, self.n)
        if len(g) == 0 or len(self.hashes) == 0:
            return 0.0, 0.0, -1
        lo = np.searchsorted(self.hashes, g, side="left")
        hi = np.searchsorted(self.hashes, g, side="right")
        hit = hi > lo
        if not hit.any():
            return 0.0, 0.0, -1
        lo, hi = lo[hit], hi[hit]
        lengths = hi - lo
        starts = np.cumsum(lengths) - lengths
        idx = np.repeat(lo, lengths) + (np.arange(lengths.sum()) - np.repeat(starts, lengths))
        docs, counts = np.unique(self.docs[idx], return_counts=True)
        ce = counts / np.maximum(self.doc_sizes[docs], 1)
        ct = counts / len(g)
        best = int(np.argmax(np.maximum(ce, ct)))
        return float(ce.max()), float(ct.max()), int(docs[best])
