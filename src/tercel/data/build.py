"""FIM training-data build: scan (filter + select + bucket) -> build (examples + packing) -> report.

    uv run python -m tercel.data.build index  --config configs/data.toml
    uv run python -m tercel.data.build scan   --config configs/data.toml [--workers 24]
    uv run python -m tercel.data.build build  --config configs/data.toml [--workers 24]
    uv run python -m tercel.data.build report --config configs/data.toml

Stages write under `<work>` (config) and `<out>`; every stage records the tercel commit and the
config in its outputs. Repos are the unit of selection, split assignment and bucketing (stable
hashes of the repo name), so the splits are repo-disjoint and every example's extra context
comes from its own repo.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

META_COLS = [
    "hexsha",
    "size",
    "max_stars_repo_path",
    "max_stars_repo_name",
    "max_issues_repo_name",
    "max_forks_repo_name",
    "max_stars_repo_licenses",
    "avg_line_length",
    "max_line_length",
    "alphanum_fraction",
]


def u01(tag: str, s: str) -> float:
    h = hashlib.blake2b(f"{tag}|{s}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2**64


def git_rev() -> str:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty", "--abbrev=7"], capture_output=True, text=True)
    return r.stdout.strip()


def code_sha256() -> str:
    """sha256 over the data-pipeline sources. `src/` is not tracked in git, so the git rev alone
    does not identify the code that made a build; this does, and doesn't change with commits."""
    h = hashlib.sha256()
    files = sorted((REPO_ROOT / "src/tercel/data").glob("*.py")) + [REPO_ROOT / "src/tercel/infill_format.py"]
    for p in files:
        h.update(f"{p.relative_to(REPO_ROOT)}\0".encode() + p.read_bytes() + b"\0")
    return h.hexdigest()


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(path)
    cfg["_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return cfg


def split_of(cfg: dict, repo: str) -> str:
    tot = sum(cfg["splits"].values())
    u = u01("split", repo)
    acc = 0.0
    names = list(cfg["splits"])
    for name in names:
        acc += cfg["splits"][name] / tot
        if u < acc:
            return name
    return names[-1]


# Optional [output] table (v2 data, D044): build only some splits, into differently named dirs, with
# tagged bookkeeping files, next to an existing build in the same `out` dir. Without it, v1 behaviour.
#   [output]  splits = ["teacher", "distill"]   split_dirs = {teacher = "teacher-v2", ...}   tag = "-v2"
def built_splits(cfg: dict) -> list[str]:
    return list(cfg.get("output", {}).get("splits", cfg["splits"]))


def split_dir(cfg: dict, split: str) -> str:
    return cfg.get("output", {}).get("split_dirs", {}).get(split, split)


def out_name(cfg: dict, name: str) -> str:
    stem, dot, ext = name.partition(".")
    return f"{stem}{cfg.get('output', {}).get('tag', '')}{dot}{ext}"


def input_files(cfg: dict) -> list[tuple[str, str]]:
    root = REPO_ROOT / cfg["source"]["root"]
    shards = cfg["source"].get("shards", "all")
    out = []
    for lang in cfg["source"]["languages"]:
        files = sorted(glob.glob(str(root / "data" / lang / "*.parquet")))
        if shards != "all":
            files = [f for f in files if int(Path(f).name.split("-")[1]) in shards]
        out += [(lang, f) for f in files]
    return out


# --------------------------------------------------------------------------------------------
# index
# --------------------------------------------------------------------------------------------


def cmd_index(cfg: dict) -> None:
    from tercel.data.decon import NgramIndex, load_ownrepo, load_realfim, load_safim

    d = cfg["decon"]
    t = time.time()
    docs = load_safim(REPO_ROOT / d["safim_dir"]) + load_realfim(REPO_ROOT / d["realfim_dir"]) + load_ownrepo(REPO_ROOT / d["ownrepo_manifest"], Path(d["projects_dir"]).expanduser())
    counts = Counter(x.source for x in docs)
    idx = NgramIndex.build(docs, n=d["n"], max_df=d["max_df"])
    base = REPO_ROOT / d["index"]
    base.parent.mkdir(parents=True, exist_ok=True)
    idx.save(base)
    info = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "tercel": git_rev(),
        "docs_by_source": counts,
        "unique_texts": len(idx.doc_sizes),
        "pairs": int(len(idx.hashes)),
        "boilerplate_ngrams_dropped": idx.n_boilerplate,
        "empty_after_boilerplate": int((idx.doc_sizes == 0).sum()),
        "n": d["n"],
        "max_df": d["max_df"],
        "seconds": round(time.time() - t, 1),
        "sha256_npz": hashlib.sha256(Path(f"{base}.npz").read_bytes()).hexdigest(),
    }
    Path(f"{base}.info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# --------------------------------------------------------------------------------------------
# scan
# --------------------------------------------------------------------------------------------

_G: dict = {}


def _init_scan(cfg: dict) -> None:
    from tercel.data.decon import NgramIndex

    _G["cfg"] = cfg
    _G["index"] = NgramIndex.load(REPO_ROOT / cfg["decon"]["index"])
    ex = cfg["exclude"]
    _G["owners"] = {o.lower() for o in ex["owners"]}
    tag: dict[str, str] = {f"owner:{o.lower()}": "x_nick_owner" for o in ex["owners"]}
    repos: set[str] = set()
    bases: set[str] = set()
    for b in ex["own_repo_basenames"]:
        bases.add(b.lower())
        tag["base:" + b.lower()] = "x_ownrepo_name"
    import gzip

    for split in ("add", "edit"):
        f = REPO_ROOT / cfg["decon"]["realfim_dir"] / split / "test.jsonl.gz"
        if f.exists():
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    r = json.loads(line).get("repo")
                    if r:
                        repos.add(r.lower())
                        tag[r.lower()] = "x_realfim_repo"
    _G["repos"], _G["bases"], _G["tag"] = repos, bases, tag


def scan_file(job: tuple[str, str]) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tercel.data.filters import (
        QualityConfig,
        cf_problem_id_in_safim_window,
        cp_content_reasons,
        cp_path_reasons,
        quality_reason,
        repo_reason,
    )
    from tercel.data.fim import normalize_newlines

    lang, path = job
    cfg = _G["cfg"]
    work = REPO_ROOT / cfg["work"] / "scan" / lang
    work.mkdir(parents=True, exist_ok=True)
    out_path = work / (Path(path).stem + ".parquet")
    stat_path = work / (Path(path).stem + ".stats.json")
    if stat_path.exists():
        return json.loads(stat_path.read_text())
    q = QualityConfig(**cfg["filters"]["quality"])
    p_sel = cfg["select"][lang]
    nb = cfg["select"]["n_buckets"]
    thr = cfg["decon"]["threshold"]
    report_thr = cfg["decon"]["report_thresholds"]
    idx = _G["index"]
    pop = Counter()  # population counts (all rows): files
    pop_bytes = Counter()
    cand = Counter()  # candidate (selected-repo) counts: first filter that fired
    cand_bytes = Counter()
    cand_any = Counter()  # every filter that fired
    samples: dict[str, list] = defaultdict(list)
    decon_hist = Counter()
    rows_out: dict[int, list[dict]] = defaultdict(list)
    pf = pq.ParquetFile(path)
    row = 0
    for batch in pf.iter_batches(batch_size=2048, columns=META_COLS + ["content"]):
        b = batch.select(META_COLS).to_pydict()
        # content as bytes: verified against The Stack's git blob sha1 before it is decoded
        rawc = batch.column(batch.schema.get_field_index("content")).cast(pa.binary())
        for i in range(batch.num_rows):
            r = row + i
            meta = {k: b[k][i] for k in META_COLS}
            repo = meta["max_stars_repo_name"] or ""
            fpath = meta["max_stars_repo_path"] or ""
            names = [meta["max_stars_repo_name"], meta["max_issues_repo_name"], meta["max_forks_repo_name"]]
            size = meta["size"]
            pop["all"] += 1
            pop_bytes["all"] += size
            reasons_meta = []
            x = repo_reason(names, _G["owners"], _G["repos"], _G["bases"], _G["tag"])
            if x:
                reasons_meta.append(x)
            cpp = cp_path_reasons(repo, fpath)
            reasons_meta += cpp
            if cf_problem_id_in_safim_window(repo, fpath):
                pop["cf_problem_id_in_safim_window"] += 1
                if len(samples["cf_problem_id_in_safim_window"]) < 20:
                    samples["cf_problem_id_in_safim_window"].append({"repo": repo, "path": fpath})
            qm = quality_reason(meta, None, q)
            if qm:
                reasons_meta.append(qm)
            for rr in set(reasons_meta):
                pop[rr] += 1
                pop_bytes[rr] += size
            selected = u01("sel", repo) < p_sel
            if not selected:
                continue
            cand["candidates"] += 1
            cand_bytes["candidates"] += size
            reasons = list(reasons_meta)
            raw = rawc[i].as_py()
            content = None
            if _git_blob_sha1(raw) != meta["hexsha"]:
                reasons.insert(0, "integrity_blob_sha1")
            else:
                try:
                    content = raw.decode("utf-8")
                except UnicodeDecodeError:
                    reasons.insert(0, "integrity_utf8")
            if content is None:
                cand_any[reasons[0]] += 1
                cand[reasons[0]] += 1
                cand_bytes[reasons[0]] += size
                if len(samples[reasons[0]]) < 50:
                    samples[reasons[0]].append({"src": f"{Path(path).name}:{r}", "repo": repo, "path": fpath, "hexsha": meta["hexsha"], "sha1": _git_blob_sha1(raw)})
                continue
            text = None
            if not reasons:
                text = normalize_newlines(content)
                qc = quality_reason(meta, text, q)
                if qc:
                    reasons.append(qc)
            if not reasons or cfg["filters"].get("count_all_content_filters", True):
                if text is None:
                    text = normalize_newlines(content)
                reasons += cp_content_reasons(lang, text)
                ce, ct, d = idx.query(text)
                best = max(ce, ct)
                for t_ in report_thr:
                    if best >= t_:
                        decon_hist[f">={t_}"] += 1
                if best >= thr:
                    src = idx.doc_source[d]
                    tagname = "decon_" + src.split("/")[0].split("+")[0]
                    reasons.append(tagname)
                    if len(samples[tagname]) < 10:
                        samples[tagname].append({"repo": repo, "path": fpath, "eval": src, "key": idx.doc_key[d], "containment_eval": round(ce, 3), "containment_train": round(ct, 3)})
            for rr in set(reasons):
                cand_any[rr] += 1
            if reasons:
                first = reasons[0]
                cand[first] += 1
                cand_bytes[first] += size
                for rr in set(reasons):
                    if rr.startswith("cp_") and len(samples[rr]) < 8:
                        samples[rr].append({"repo": repo, "path": fpath, "head": (text or content)[:400]})
                continue
            cand["kept"] += 1
            cand_bytes["kept"] += size
            bucket = int(u01("bucket", repo) * nb)
            rows_out[bucket].append(
                {
                    "lang": lang,
                    "repo": repo,
                    "path": fpath,
                    "hexsha": meta["hexsha"],
                    "src": f"{Path(path).relative_to(REPO_ROOT / cfg['source']['root'])}:{r}",
                    "split": split_of(cfg, repo),
                    "bucket": bucket,
                    "content": text,
                }
            )
        row += batch.num_rows
    rg = {}
    schema = pa.schema([("lang", pa.string()), ("repo", pa.string()), ("path", pa.string()), ("hexsha", pa.string()), ("src", pa.string()), ("split", pa.string()), ("bucket", pa.int32()), ("content", pa.large_string())])
    tmp = out_path.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, schema) as w:
        for k, bk in enumerate(sorted(rows_out)):
            w.write_table(pa.Table.from_pylist(rows_out[bk], schema=schema))
            rg[bk] = k
    os.replace(tmp, out_path)
    stats = {
        "lang": lang,
        "file": str(Path(path).relative_to(REPO_ROOT)),
        "rows": row,
        "pop": pop,
        "pop_bytes": pop_bytes,
        "cand_first": cand,
        "cand_first_bytes": cand_bytes,
        "cand_any": cand_any,
        "decon_hist": decon_hist,
        "row_groups": {str(k): v for k, v in rg.items()},
        "samples": samples,
        "out_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    stat_path.write_text(json.dumps(stats, sort_keys=True))  # sorted: set-iteration order of filter names varies with PYTHONHASHSEED
    return stats


def cmd_scan(cfg: dict, workers: int) -> None:
    jobs = input_files(cfg)
    print(f"scan: {len(jobs)} parquet files, {workers} workers", flush=True)
    t = time.time()
    ctx = mp.get_context("fork")
    _init_scan(cfg)  # loaded once in the parent, shared copy-on-write by forked workers
    n = 0
    with ctx.Pool(workers) as pool:
        for st in pool.imap_unordered(scan_file, jobs):
            n += 1
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} files, {time.time() - t:.0f}s", flush=True)
    (REPO_ROOT / cfg["work"] / "scan" / "_done.json").write_text(json.dumps({"date": time.strftime("%F %T %Z"), "tercel": git_rev(), "config_sha256": cfg["_sha256"], "files": len(jobs), "seconds": round(time.time() - t)}))


# --------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------


def build_bucket(job: tuple[int]) -> dict:
    import pyarrow.parquet as pq

    from tercel.data.fim import FileRec, FimConfig, make_example
    from tercel.data.pack import ShardWriter
    from tercel.infill_format import InfillTokenizer, ServerConfig, VscodeConfig

    (bucket,) = job
    cfg = _G["cfg"]
    out = REPO_ROOT / cfg["out"]
    done = out / out_name(cfg, "_buckets") / f"b{bucket:03d}.json"
    if done.exists():
        return json.loads(done.read_text())
    tok = _G.get("tok")
    if tok is None:
        from transformers import AutoTokenizer

        tok = _G["tok"] = InfillTokenizer(AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"], revision=cfg["tokenizer"]["revision"]))
    files_by: dict[tuple[str, str], list[FileRec]] = defaultdict(list)  # (split, repo) -> files
    for st_path in sorted(glob.glob(str(REPO_ROOT / cfg["work"] / "scan" / "*" / "*.stats.json"))):
        st = json.loads(Path(st_path).read_text())
        k = st["row_groups"].get(str(bucket))
        if k is None:
            continue
        built = set(built_splits(cfg))
        for r in pq.ParquetFile(st_path.replace(".stats.json", ".parquet")).read_row_group(k).to_pylist():
            if r["split"] in built:
                files_by[(r["split"], r["repo"])].append(FileRec(r["lang"], r["repo"], r["path"], r["content"], r["src"]))
    nb = cfg["select"]["n_buckets"]
    vcfg = VscodeConfig(**cfg.get("vscode", {}))  # editor preset the examples mimic (D021: ring_n_chunks = 8)
    scfg = ServerConfig(**cfg["server"])
    stats: dict = {"bucket": bucket, "splits": {}}
    for split in built_splits(cfg):
        total = cfg["splits"][split]
        fcfg = FimConfig(**{**cfg["fim"]["default"], **cfg["fim"].get(split, {}), "seq_len": cfg["pack"]["seq_len"]})
        quota = {lang: total * share / nb for lang, share in cfg["mix"].items()}
        got = Counter()
        n_ex = Counter()
        kinds = Counter()
        spans = Counter()
        fails = 0
        w = ShardWriter(out / split_dir(cfg, split), f"b{bucket:03d}", cfg["pack"]["seq_len"], tok.ids["eos"], cfg["pack"]["seqs_per_shard"])
        repos = sorted(r for (s, r) in files_by if s == split)
        rng = random.Random(f"{cfg['seed']}|{bucket}|{split}")
        rng.shuffle(repos)
        for repo in repos:
            files = files_by[(split, repo)]
            order = list(range(len(files)))
            rng.shuffle(order)
            for i in order:
                f = files[i]
                if f.lang not in quota or got[f.lang] >= quota[f.lang]:
                    continue
                others = files[:i] + files[i + 1 :]
                ex = make_example(f, others, tok, rng, fcfg, vcfg, scfg)
                if ex is None:
                    fails += 1
                    continue
                w.add(ex, {"lang": f.lang, "repo": f.repo, "path": f.path, "src": f.src})
                got[f.lang] += len(ex.tokens)
                n_ex[f.lang] += 1
                kinds[ex.meta["kind"]] += 1
                spans[ex.meta["span"]] += 1
            if all(got[lang] >= quota[lang] for lang in quota):
                break
        files_meta = w.close()
        stats["splits"][split] = {
            "quota": quota,
            "tokens": got,
            "examples": n_ex,
            "kinds": kinds,
            "spans": spans,
            "failed": fails,
            "seqs": w.n_seqs,
            "real": w.n_tokens_real,
            "loss": w.n_tokens_loss,
            "files": files_meta,
        }
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(stats))
    return stats


def cmd_build(cfg: dict, workers: int, buckets: list[int] | None) -> None:
    nb = cfg["select"]["n_buckets"]
    jobs = [(b,) for b in (buckets if buckets is not None else range(nb))]
    _G["cfg"] = cfg
    t = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for k, st in enumerate(pool.imap_unordered(build_bucket, jobs), 1):
            tot = sum(s["real"] for s in st["splits"].values())
            print(f"  bucket {st['bucket']} done ({k}/{len(jobs)}), {tot / 1e6:.1f}M tokens, {time.time() - t:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------


def index_stats(split_dir: Path, ring_n_chunks: int) -> dict:
    """Distribution of example properties over every index row of a split."""
    import numpy as np
    import pyarrow.parquet as pq

    rows = []
    for p in sorted(glob.glob(str(split_dir / "*.index.parquet"))):
        rows += pq.read_table(p).to_pylist()
    fim = [r for r in rows if r["kind"] != "l2r"]
    out: dict = {"examples": len(rows), "fim": len(fim), "l2r": len(rows) - len(fim)}

    def q(key, rs):
        v = np.array([r[key] for r in rs if r.get(key) is not None], dtype=float)
        if not len(v):
            return None
        return {"mean": round(float(v.mean()), 1), "p10": float(np.percentile(v, 10)), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}

    out["length"] = q("length", rows)
    for k in ("n_extra", "n_chunks", "n_chunks_same_file", "n_prefix", "n_suffix", "n_prompt", "n_middle", "middle_chars"):
        out[k] = q(k, fim)
    if fim:
        n = len(fim)
        out["share"] = {
            "spm": sum(r["kind"] == "spm" for r in fim) / n,
            "abstain": sum(str(r["span"]).startswith("abstain") for r in fim) / n,
            "prompt_empty": sum(bool(r["prompt_empty"]) for r in fim) / n,
            "auto_trigger_ok": sum(bool(r["auto_trigger_ok"]) for r in fim) / n,
            "prefix_cut_by_server_budget": sum(r["prefix_dropped"] > 0 for r in fim) / n,
            "suffix_cut_by_server_budget": sum(r["suffix_dropped"] > 0 for r in fim) / n,
            "no_chunks": sum(r["n_chunks"] == 0 for r in fim) / n,
            "full_ring": sum(r["n_chunks"] == ring_n_chunks for r in fim) / n,
            "chunks_dropped_to_fit": sum((r.get("n_chunks_dropped_to_fit") or 0) > 0 for r in fim) / n,
        }
        out["ring_n_chunks"] = ring_n_chunks
        out["path_flavor"] = dict(Counter(r["path_flavor"] for r in fim))
        out["spans"] = dict(Counter(r["span"] for r in fim))
        if any(r.get("site") is not None or r.get("ws_added") is not None for r in fim):  # v2 (site_meta)
            ab = lambda r: str(r["span"]).startswith("abstain")  # noqa: E731
            out["share"]["nextline"] = sum(str(r["span"]).startswith("nextline") for r in fim) / n
            out["share"]["ws_variant"] = sum((r.get("ws_added") or 0) > 0 for r in fim) / n
            out["site"] = {}
            for kind in ("eol", "close"):
                s = [r for r in fim if r.get("site") == kind]
                real = [r for r in s if not ab(r)]
                out["site"][kind] = {"n": len(s), "abstain": len(s) - len(real), "real": len(real),
                                     "abstain_share": (len(s) - len(real)) / max(1, len(s)),
                                     "real_newline_initial": sum(bool(r.get("middle_nl")) for r in real),
                                     "real_by_span": dict(Counter(r["span"] for r in real))}
            w = [r for r in fim if (r.get("ws_added") or 0) > 0]
            out["site"]["trailing_ws"] = {"n": len(w), "abstain": sum(ab(r) for r in w), "real": sum(not ab(r) for r in w),
                                          "abstain_share": sum(ab(r) for r in w) / max(1, len(w))}
    out["fim_rate"] = len(fim) / max(1, len(rows))
    return out


def cmd_report(cfg: dict) -> None:
    scan = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(REPO_ROOT / cfg["work"] / "scan" / "*" / "*.stats.json")))]
    agg: dict = {"pop": Counter(), "pop_bytes": Counter(), "cand_first": Counter(), "cand_first_bytes": Counter(), "cand_any": Counter(), "decon_hist": Counter()}
    by_lang: dict = defaultdict(lambda: {"pop": Counter(), "cand_first": Counter(), "cand_any": Counter()})
    samples: dict = defaultdict(list)
    for st in scan:
        for k in agg:
            agg[k].update(st[k])
        for k in ("pop", "cand_first", "cand_any"):
            by_lang[st["lang"]][k].update(st[k])
        for k, v in st["samples"].items():
            samples[k] += v
    rng = random.Random(0)
    samp = {k: rng.sample(v, min(len(v), 25)) for k, v in samples.items()}
    builds = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(REPO_ROOT / cfg["out"] / out_name(cfg, "_buckets") / "*.json")))]
    splits: dict = {}
    for s in built_splits(cfg):
        d = {"tokens": Counter(), "examples": Counter(), "kinds": Counter(), "spans": Counter(), "failed": 0, "seqs": 0, "real": 0, "loss": 0, "files": []}
        for b in builds:
            x = b["splits"][s]
            for k in ("tokens", "examples", "kinds", "spans"):
                d[k].update(x[k])
            for k in ("failed", "seqs", "real", "loss"):
                d[k] += x[k]
            d["files"] += x["files"]
        d["target"] = cfg["splits"][s]
        d["mix_achieved"] = {k: v / max(1, sum(d["tokens"].values())) for k, v in d["tokens"].items()}
        d["pad_fraction"] = 1 - d["real"] / max(1, d["seqs"] * cfg["pack"]["seq_len"])
        splits[s] = d
    rep = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "tercel": git_rev(),
        "code_sha256": code_sha256(),
        "config": cfg["_path"],
        "config_sha256": cfg["_sha256"],
        "scan_files": len(scan),
        "filters": agg,
        "filters_by_lang": by_lang,
        "splits": splits,
        "buckets_done": len(builds),
    }
    out = REPO_ROOT / cfg["out"]
    from tercel.infill_format import VscodeConfig

    ring = cfg.get("vscode", {}).get("ring_n_chunks", VscodeConfig().ring_n_chunks)
    rep["example_stats"] = {s: index_stats(out / split_dir(cfg, s), ring) for s in built_splits(cfg) if (out / split_dir(cfg, s)).exists()}
    out.mkdir(parents=True, exist_ok=True)
    (out / out_name(cfg, "report.json")).write_text(json.dumps(rep, indent=1, sort_keys=True))
    (out / out_name(cfg, "filter_samples.json")).write_text(json.dumps(samp, indent=1))
    manifest = {s: [{"stem": f"{split_dir(cfg, s)}/{f['stem']}", **{k: f[k] for k in ("n_seqs", "n_examples", "n_real", "n_loss", "sha256")}} for f in splits[s]["files"]] for s in splits}
    # no timestamp and no git rev (src/ is untracked; a commit elsewhere would change it): two builds of the same
    # code and config give a byte-identical manifest (D012); date and git rev are in report.json
    (out / out_name(cfg, "manifest.json")).write_text(json.dumps({"code_sha256": rep["code_sha256"], "config_sha256": cfg["_sha256"], "seq_len": cfg["pack"]["seq_len"], "splits": manifest}, indent=1))
    print(json.dumps({k: rep[k] for k in ("scan_files", "buckets_done")}, indent=1))
    for s, d in splits.items():
        print(s, f"real={d['real'] / 1e6:.1f}M target={d['target'] / 1e6:.0f}M loss={d['loss'] / 1e6:.1f}M seqs={d['seqs']} pad={d['pad_fraction']:.4f}", dict(d["kinds"]))


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def cmd_validate(cfg: dict, n_per_split: int, n_show: int, rows: str = "all") -> None:
    """Re-read every shard (sha256), then decode sampled examples and check them against the
    original Stack file: the file's git blob sha1 must equal The Stack's `hexsha`, and the decoded
    editor window (FIM) or token window (L2R) must be a substring of the normalized file."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from tercel.data.fim import decode_fim, normalize_newlines
    from tercel.data.pack import Shard
    from tercel.infill_format import InfillTokenizer

    tok = InfillTokenizer(AutoTokenizer.from_pretrained(cfg["tokenizer"]["name"], revision=cfg["tokenizer"]["revision"]))
    out = REPO_ROOT / cfg["out"]
    manifest = json.loads((out / out_name(cfg, "manifest.json")).read_text())
    root = REPO_ROOT / cfg["source"]["root"]
    rng = random.Random(cfg["seed"])
    res: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "tercel": git_rev(), "splits": {}}
    show: list[str] = []
    for split, files in manifest["splits"].items():
        shards = [Shard(out / f["stem"], verify=True) for f in files]
        st = Counter(shards_verified=len(shards))
        pool = [(si, j) for si, sh in enumerate(shards) for j in range(len(sh.index))
                if rows == "all" or str(sh.index[j]["span"]).startswith("nextline") or (sh.index[j].get("ws_added") or 0) > 0]
        for si, j in rng.sample(pool, min(n_per_split, len(pool))):
            toks, flags, row = shards[si].example(j)
            fpath, r = row["src"].rsplit(":", 1)
            pf = pq.ParquetFile(root / fpath)  # one row group per sampled example: memory and open files stay flat at full scale
            k, r = 0, int(r)
            while r >= pf.metadata.row_group(k).num_rows:
                r -= pf.metadata.row_group(k).num_rows
                k += 1
            rg = pf.read_row_group(k, columns=["content", "hexsha"])
            raw = rg.column("content")[r].as_py()
            st["blob_sha1_ok"] += _git_blob_sha1(raw.encode()) == rg.column("hexsha")[r].as_py()
            text = normalize_newlines(raw)
            if row["kind"] == "l2r":
                w = tok.decode([int(x) for x in toks])
                w = w[: -len("<|endoftext|>")] if w.endswith("<|endoftext|>") else w
                ok = w in text
            else:
                d = decode_fim(toks, row["loss_start"], tok)
                w = d.window()
                ws_n = row.get("ws_added") or 0
                if ws_n:  # v2 trailing-whitespace variant: the inserted whitespace is not in the original file
                    st["ws_rows"] += 1
                    st["ws_ok"] += d.prefix[-ws_n:].strip(" \t") == "" and len(d.prefix) >= ws_n
                    w = d.prefix[:-ws_n] + d.middle + d.suffix
                if str(row["span"]).startswith("nextline"):
                    st["nextline_rows"] += 1
                    st["nextline_newline_initial_ok"] += d.middle.startswith("\n")
                ok = w.rstrip("\n") in text or w[1:].rstrip("\n") in text
                st["eos_ok"] += d.ends_with_eos
                st["abstain_empty_ok"] += (d.middle == "") == row["span"].startswith("abstain")
                if len(show) < n_show and rng.random() < 0.2:
                    show.append(
                        f"### {split} / {row['kind']} / {row['span']} / {row['lang']} / {row['repo']}:{row['path']}\n\n"
                        f"chunks={row['n_chunks']} (same file {row['n_chunks_same_file']}), extra={row['n_extra']} tok, prefix={row['n_prefix']}, "
                        f"prompt={row['n_prompt']}, suffix={row['n_suffix']}, middle={row['n_middle']} tok\n\n"
                        f"```text\n[EXTRA, last 300 chars] {d.extra[-300:]}\n[PREFIX, last 400 chars] {d.prefix[-400:]}\n[SUFFIX, first 300 chars] {d.suffix[:300]}\n[MIDDLE] {d.middle}<|endoftext|>\n```\n"
                    )
            st["checked"] += 1
            st["window_in_original"] += ok
            if not ok:
                st.setdefault("failures", [])
                st["failures"].append(row["src"])
        res["splits"][split] = st
    name = "validate" if rows == "all" else f"validate-{rows}rows"
    (out / out_name(cfg, f"{name}.json")).write_text(json.dumps(res, indent=1))
    (out / out_name(cfg, "spotcheck.md" if rows == "all" else f"spotcheck-{rows}rows.md")).write_text("# Spot-decoded examples\n\n" + "\n".join(show))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["index", "scan", "build", "report", "validate", "all"])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/data.toml"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    ap.add_argument("--buckets", type=str, default=None, help="comma-separated bucket ids (build only)")
    ap.add_argument("--n-validate", type=int, default=300, help="examples decoded per split (validate)")
    ap.add_argument("--validate-rows", choices=["all", "v2"], default="all", help="validate: every row, or only v2 next-line / trailing-whitespace rows")
    ap.add_argument("--work", default=None, help="override the config's work dir (e.g. a determinism re-run)")
    ap.add_argument("--out", default=None, help="override the config's out dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.work:
        cfg["work"] = a.work
    if a.out:
        cfg["out"] = a.out
    print(f"[{time.strftime('%F %T %Z')}] tercel {git_rev()} config {a.config} sha256 {cfg['_sha256'][:12]} work {cfg['work']} out {cfg['out']}", flush=True)
    if a.stage in ("index", "all"):
        cmd_index(cfg)
    if a.stage in ("scan", "all"):
        cmd_scan(cfg, a.workers)
    if a.stage in ("build", "all"):
        cmd_build(cfg, a.workers, [int(x) for x in a.buckets.split(",")] if a.buckets else None)
    if a.stage in ("report", "all"):
        cmd_report(cfg)
    if a.stage in ("validate", "all"):
        cmd_validate(cfg, a.n_validate, 12, a.validate_rows)


if __name__ == "__main__":
    sys.exit(main())
