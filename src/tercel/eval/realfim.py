"""Real-FIM-Eval on llama-server (AST-FIM paper, arXiv 2506.00204, Sec. 4).

Dataset: Hugging Face ``gonglinyuan/real_fim_eval`` (splits ``add`` and ``edit``),
read from a local snapshot (``data/real_fim_eval/{add,edit}/test.jsonl.gz``).

Official metric: character-level perplexity of the ground-truth middle,

    ppl_char = exp( -(1 / n_chars(mid)) * sum_{i in mid} log p_i )

where ``p_i`` is the probability of the i-th token of the ground-truth middle
given the FIM prompt. llama-server has no prompt-logprob endpoint, so we
teacher-force the middle: an ``/infill`` request whose grammar is the exact
token-id sequence of the middle (``root ::= <[t0]> <[t1]> ...``), with
``n_probs=1`` and ``post_sampling_probs=false``. The server then reports, for
each forced token, its log-probability under the raw softmax of the model's
logits (before the grammar or any sampler touches them). The prompt is built by
the server's own ``/infill`` formatter, so truncation and FIM tokens are exactly
what deployment sees. See ``docs/eval-sets.md``.

Details the paper leaves open, fixed here:

* the end-of-middle token is not scored (the formula sums over the middle's tokens);
* the middle is tokenized on its own (no special-token parsing), as in FIM training;
* edit split, conflict-merge format from the paper's Fig. 4:
  prefix = ``prompt + "<<<<<<< ORIGINAL\\n" + to_remove + "=======\\n"``,
  suffix = ``">>>>>>> UPDATED\\n" + suffix``;
* the split-level number is the mean of per-item perplexities (``ppl_mean``);
  we also report the median and the pooled value ``exp(-sum logp / sum chars)``;
* context truncation is llama-server's (prefix: last 3/4·n_batch tokens, suffix:
  first n_batch/4 − 2 tokens), with the server flags in ``configs/eval_sets.toml``.

CLI::

    uv run python -m tercel.eval.realfim sample            # writes the fixed id lists
    uv run python -m tercel.eval.realfim run --model data/gguf/X.gguf --name X [--subset baseline|fast|full]
    uv run python -m tercel.eval.realfim hf-check --model Qwen/Qwen2.5-Coder-0.5B --server-run runs/...
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tercel.eval.client import LlamaClient, LlamaServer
from tercel.eval.ownrepo_common import REPO_ROOT, load_cfg, provenance, server_args

SPLITS = ("add", "edit")
DATASET = "gonglinyuan/real_fim_eval"


@dataclass(frozen=True)
class Item:
    id: str  # "<split>/<row index in test.jsonl.gz>"
    split: str
    lang: str
    prefix: str
    suffix: str
    middle: str
    row_sha: str


def _row_sha(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def to_item(split: str, idx: int, row: dict[str, Any]) -> Item:
    if split == "edit":
        prefix = row["prompt"] + "<<<<<<< ORIGINAL\n" + row["to_remove"] + "=======\n"
        suffix = ">>>>>>> UPDATED\n" + row["suffix"]
    else:
        prefix, suffix = row["prompt"], row["suffix"]
    return Item(f"{split}/{idx}", split, row["lang"], prefix, suffix, row["canonical_solution"], _row_sha(row))


def iter_rows(data_dir: Path, split: str) -> Iterable[tuple[int, dict[str, Any]]]:
    """Rows of one split, after checking the file against its published sha256 (configs/eval_sets.toml)."""
    path = data_dir / split / "test.jsonl.gz"
    raw = path.read_bytes()
    want = load_cfg()["realfim"]["sha256"][split]
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise RuntimeError(f"{path}: sha256 {got} != published {want} (corrupt copy? quarantine and re-download)")
    lines = gzip.decompress(raw).decode("utf-8").split("\n")
    for i, line in enumerate(l for l in lines if l.strip()):
        yield i, json.loads(line)


def load_items(data_dir: Path, ids: list[str] | None = None) -> list[Item]:
    want: dict[str, set[int]] | None = None
    if ids is not None:
        want = {s: set() for s in SPLITS}
        for i in ids:
            s, n = i.split("/")
            want[s].add(int(n))
    out = []
    for split in SPLITS:
        if want is not None and not want[split]:
            continue
        for idx, row in iter_rows(data_dir, split):
            if want is None or idx in want[split]:
                out.append(to_item(split, idx, row))
    if ids is not None:
        order = {i: k for k, i in enumerate(ids)}
        out.sort(key=lambda it: order[it.id])
        if len(out) != len(ids):
            raise ValueError(f"asked for {len(ids)} ids, found {len(out)}")
    return out


# -- fixed samples ------------------------------------------------------------

def stratified_sample(data_dir: Path, per_split: int, seed: int) -> list[str]:
    """``per_split`` ids per split, proportional to language counts, non-empty middles only."""
    rng = random.Random(seed)
    ids: list[str] = []
    for split in SPLITS:
        by_lang: dict[str, list[int]] = {}
        for idx, row in iter_rows(data_dir, split):
            if row["canonical_solution"]:
                by_lang.setdefault(row["lang"], []).append(idx)
        total = sum(len(v) for v in by_lang.values())
        langs = sorted(by_lang)
        quota = {l: round(per_split * len(by_lang[l]) / total) for l in langs}
        # fix rounding so the split has exactly per_split items
        diff = per_split - sum(quota.values())
        for l in sorted(langs, key=lambda l: -len(by_lang[l]))[: abs(diff)]:
            quota[l] += 1 if diff > 0 else -1
        for l in langs:
            ids += [f"{split}/{i}" for i in sorted(rng.sample(by_lang[l], quota[l]))]
    return ids


def cmd_sample(args: argparse.Namespace) -> None:
    cfg = load_cfg()["realfim"]
    data_dir = REPO_ROOT / cfg["data_dir"]
    out = {
        "dataset": DATASET,
        "revision": cfg["revision"],
        "note": "Real-FIM-Eval fixed samples; ids are <split>/<0-based row index in <split>/test.jsonl.gz>. "
        "Built by `python -m tercel.eval.realfim sample`.",
    }
    for name, spec in cfg["subsets"].items():
        if "from" in spec:  # a fixed random subset of another subset, per split
            rng = random.Random(spec["seed"])
            ids = []
            for split in SPLITS:
                pool = [i for i in out[spec["from"]]["ids"] if i.startswith(split + "/")]
                ids += sorted(rng.sample(pool, spec["per_split"]), key=lambda i: int(i.split("/")[1]))
            out[name] = {"from": spec["from"], "per_split": spec["per_split"], "seed": spec["seed"], "ids": ids}
        else:
            out[name] = {"per_split": spec["per_split"], "seed": spec["seed"],
                         "ids": stratified_sample(data_dir, spec["per_split"], spec["seed"])}
    path = REPO_ROOT / cfg["ids_file"]
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}: " + ", ".join(f"{k}={len(v['ids'])}" for k, v in out.items() if isinstance(v, dict)))


def subset_ids(subset: str) -> list[str] | None:
    cfg = load_cfg()["realfim"]
    if subset == "full":
        return None
    return json.loads((REPO_ROOT / cfg["ids_file"]).read_text())[subset]["ids"]


# -- scoring -----------------------------------------------------------------

def token_grammar(tokens: list[int]) -> str:
    return "root ::= " + " ".join(f"<[{t}]>" for t in tokens)


def score_item(client: LlamaClient, it: Item, max_middle_tokens: int) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": it.id, "lang": it.lang, "n_chars": len(it.middle)}
    toks = client.tokenize(it.middle, add_special=False, parse_special=False)
    rec["n_tokens"] = len(toks)
    if not toks:
        rec["skip"] = "empty middle"
        return rec
    if len(toks) > max_middle_tokens:
        rec["skip"] = f"middle longer than {max_middle_tokens} tokens"
        return rec
    r = client.infill(
        it.prefix, it.suffix, [], prompt="", n_predict=len(toks),
        grammar=token_grammar(toks), n_probs=1, post_sampling_probs=False,
        samplers=["top_k"], top_k=1, temperature=0.0,
        n_indent=0, t_max_predict_ms=0, cache_prompt=False, return_tokens=True,
    )
    probs = r.get("completion_probabilities") or []
    got = [p["id"] for p in probs]
    if got != toks:
        rec["skip"] = f"forced decode mismatch: {len(got)} ids vs {len(toks)}"
        return rec
    logp = sum(p["logprob"] for p in probs)
    rec.update(
        logprob=logp,
        ppl_char=math.exp(-logp / len(it.middle)),
        ppl_tok=math.exp(-logp / len(toks)),
        n_prompt=r.get("tokens_evaluated"),
        truncated=r.get("truncated"),
    )
    return rec


def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [r for r in rs if "ppl_char" in r]
        if not ok:
            return {"n": 0, "n_skipped": len(rs)}
        ppl = [r["ppl_char"] for r in ok]
        return {
            "n": len(ok),
            "n_skipped": len(rs) - len(ok),
            "ppl_mean": statistics.fmean(ppl),
            "ppl_median": statistics.median(ppl),
            "ppl_pooled": math.exp(-sum(r["logprob"] for r in ok) / sum(r["n_chars"] for r in ok)),
            "bits_per_char": -sum(r["logprob"] for r in ok) / sum(r["n_chars"] for r in ok) / math.log(2),
        }

    out: dict[str, Any] = {s: agg([r for r in recs if r["id"].startswith(s + "/")]) for s in SPLITS}
    done = [out[s] for s in SPLITS if out[s]["n"]]
    if len(done) == 2:
        out["avg2"] = {k: (done[0][k] + done[1][k]) / 2 for k in ("ppl_mean", "ppl_median", "ppl_pooled")}
    langs = sorted({r["lang"] for r in recs})
    out["by_lang_pooled"] = {l: agg([r for r in recs if r["lang"] == l]).get("ppl_pooled") for l in langs}
    return out


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_cfg()
    rcfg = cfg["realfim"]
    items = load_items(REPO_ROOT / rcfg["data_dir"], subset_ids(args.subset))
    if args.limit:
        items = items[: args.limit]
    out_dir = REPO_ROOT / "runs" / "realfim" / f"{args.name}-{args.subset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    parallel = args.parallel or cfg["server"]["quality"]["parallel"]
    srv_args, ctx = server_args(cfg, "quality", parallel=parallel)
    prov = provenance(model=args.model, server_args=srv_args, ctx=ctx, extra={"subset": args.subset, "n_items": len(items)})
    t0 = time.time()
    with LlamaServer(args.model, ctx_size=ctx, ngl=99, extra_args=srv_args, log_path=out_dir / "server.log") as srv:
        prov["server_props"] = {k: srv.client.props().get(k) for k in ("build_info", "model_path", "n_ctx")}
        with ThreadPoolExecutor(parallel) as pool:
            recs = list(pool.map(lambda it: score_item(srv.client, it, rcfg["max_middle_tokens"]), items))
    prov["wall_s"] = round(time.time() - t0, 1)
    with open(out_dir / "items.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summary = {"provenance": prov, "summary": summarize(recs)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["summary"], indent=1))


def cmd_hf_check(args: argparse.Namespace) -> None:
    """Recompute per-item log-probs with HF transformers on the same prompt tokens.

    Validates the grammar-forcing method: for each item, the prompt token ids are
    rebuilt with ``tercel.infill_format.render_infill`` (C4), the middle tokens
    appended, and the middle's log-probs read from one forward pass.
    """
    import torch
    from transformers import AutoModelForCausalLM

    from tercel.infill_format import InfillTokenizer, ServerConfig, render_infill

    cfg = load_cfg()
    rcfg = cfg["realfim"]
    run_items = [json.loads(l) for l in open(Path(args.server_run) / "items.jsonl")]
    run_items = [r for r in run_items if "logprob" in r][: args.n]
    items = {it.id: it for it in load_items(REPO_ROOT / rcfg["data_dir"], [r["id"] for r in run_items])}
    tok = InfillTokenizer.from_pretrained(args.model, revision=args.revision)  # llama.cpp-exact tokenization (C4)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 torch_dtype=torch.float32).cuda().eval()
    q = cfg["server"]["quality"]
    server = ServerConfig(n_batch=q["batch"], n_ctx=q["ctx"])
    rows = []
    for r in run_items:
        it = items[r["id"]]
        mid = tok.raw(it.middle)
        prompt = render_infill({"input_prefix": it.prefix, "input_suffix": it.suffix, "input_extra": [], "prompt": ""},
                               tok, server=server)
        ids = torch.tensor([prompt + mid], device="cuda")
        with torch.no_grad():
            logits = model(ids).logits[0, len(prompt) - 1 : -1].float()
        lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(mid, device="cuda")[:, None]).sum().item()
        rows.append({"id": it.id, "server_logprob": r["logprob"], "hf_logprob": lp, "n_tokens": len(mid),
                     "server_n_tokens": r["n_tokens"], "abs_diff_per_tok": abs(lp - r["logprob"]) / len(mid)})
    out = Path(args.server_run) / "hf_check.jsonl"
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    d = [row["abs_diff_per_tok"] for row in rows]
    print(json.dumps({"n": len(rows), "mean_abs_diff_logprob_per_token": statistics.fmean(d), "max": max(d),
                      "token_count_mismatches": sum(row["n_tokens"] != row["server_n_tokens"] for row in rows)}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tercel.eval.realfim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--subset", default="baseline", choices=["baseline", "fast", "full"])
    p.add_argument("--parallel", type=int, default=0, help="server slots and requests in flight (default: config)")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("hf-check")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    p.add_argument("--revision", default="8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301",
                   help="HF revision; the default is the snapshot the 0.5B GGUFs are converted from")
    p.add_argument("--server-run", required=True)
    p.add_argument("--n", type=int, default=50)
    args = ap.parse_args(argv)
    {"sample": cmd_sample, "run": cmd_run, "hf-check": cmd_hf_check}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
