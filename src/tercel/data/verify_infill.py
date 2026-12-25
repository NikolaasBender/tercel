"""Check `tercel.infill_format.render_infill` against a running llama-server, token for token.

For each request the server's `/infill` response gives `tokens_evaluated` (prompt length) and
`prompt` (the evaluated prompt detokenized with specials). Neither proves token identity, so a
second request replays our predicted ids on the same slot: `POST /completion` with
`prompt=<our ids>`, `id_slot=0`, `cache_prompt=true`. The server reuses the longest common token
prefix of the slot's cached prompt and reports it as `timings.cache_n`; it always re-evaluates at
least the last token, so `cache_n == len(ours) - 1` means every token matched (any mismatch at
position k caps cache_n at k).

    uv run python -m tercel.data.verify_infill --out runs/data/verify_infill
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from tercel.eval.client import LlamaServer
from tercel.infill_format import (
    LLAMA_CPP_SHA,
    InfillTokenizer,
    ServerConfig,
    chunk_text,
    pick_chunk_lines,
    render_infill_parts,
    split_lines,
    vscode_request,
)

REPO = Path(__file__).resolve().parents[3]
GGUF = REPO / "data/models/qwen2.5-coder-0.5b-q8_0.gguf"

# (name, server flags, ServerConfig)
SERVERS = [
    ("fim-preset", ["-b", "1024", "-ub", "1024"], 0, ServerConfig(n_batch=1024, n_ctx=32768)),
    ("small-ctx", ["-b", "512", "-ub", "512", "-n", "64"], 2048, ServerConfig(n_batch=512, n_ctx=2048, n_predict=64)),
    ("spm", ["-b", "1024", "-ub", "1024", "--spm-infill"], 4096, ServerConfig(n_batch=1024, n_ctx=4096, spm_infill=True)),
    ("defaults", [], 8192, ServerConfig(n_batch=2048, n_ctx=8192)),
]

LONG_PY = "".join(f"def f{i}(x):\n    return x * {i} + {i % 7}  # comment {i}\n\n" for i in range(400))


def edge_cases() -> list[tuple[str, str, str, list[dict]]]:
    """(name, before, after, chunks)."""
    long_line = "x = [" + ", ".join(str(i) for i in range(600)) + "]"
    specials = "<|fim_prefix|> <|endoftext|> <|file_sep|> <|repo_name|> <tool_call> </tool_call> <|im_start|>"
    ch = [{"filename": "/home/u/p/a.py", "text": "import os\nprint(os.getcwd())\n"}]
    return [
        ("empty-doc", "", "", []),
        ("line0-cursor", "imp", "ort os\n", []),
        ("simple", "def add(a, b):\n    return ", "\n\nprint(add(1, 2))\n", ch),
        ("ws-only-line", "def f():\n    ", "\n", ch),
        ("tab-indent", "def f():\n\t\t", "pass\n", []),
        ("crlf", "a = 1\r\nb = 2\r\nc = ", "3\r\nd = 4\r\n", []),
        ("crlf-split", "a = 1\r", "\nb = 2\n", []),
        ("lone-cr", "a = 1\rb = ", "2\rc = 3", []),
        ("unicode", "# héllo wörld 🦅 ترسل\nname = '", "日本語'\n", [{"filename": "/tmp/ü.py", "text": "s = '🦅'\n"}]),
        ("non-nfc", "# en quad, decomposed e, angstrom sign\ns = u'\u2000' + 'cafe\u0301' + '\u212b", "' + '\ufb01'\n", [{"filename": "/p/nfc\u0301.py", "text": "x = '\u2001'\n"}]),
        ("specials-in-text", f"# {specials}\nx = ", f" # {specials}\n", [{"filename": f"/p/{specials}.py", "text": f"{specials}\n"}]),
        ("specials-in-prompt", "a = 1\n", "\n", []),  # prompt overridden below
        ("prefix-trunc", LONG_PY, "\nprint(f1(2))\n", []),
        ("suffix-trunc", "def g():\n    return ", LONG_PY, []),
        ("long-prompt", "y = 0\n" + long_line[:1500], long_line[1500:] + "\n" + LONG_PY[:3000], []),
        ("chunk-no-filename", "x = ", "1\n", [{"text": "a = 2\n"}]),
        ("chunk-empty-filename", "x = ", "1\n", [{"filename": "", "text": "a = 2\n"}]),
        ("chunk-empty-text", "x = ", "1\n", [{"filename": "/p/b.py", "text": ""}]),
        ("many-chunks", "x = ", "1\n", [{"filename": f"/p/m{i}.py", "text": LONG_PY[i * 900 : (i + 1) * 900]} for i in range(16)]),
        # tercel preset ring (D021): 8 chunks of 32 lines each, as llama.vscode slices them
        ("ring-8", "def k():\n    return ", "\n", [{"filename": f"/home/nick/p/r{i}.py", "text": chunk_text(split_lines(LONG_PY)[i * 32 : (i + 1) * 32])} for i in range(8)]),
        ("huge-extra", "z = ", "\n", [{"filename": f"/p/h{i}.py", "text": LONG_PY} for i in range(3)]),
        ("trailing-space", "x = 1 ", " \n", []),
        ("no-final-newline", "def h():\n    pass\nh", "()", []),
    ]


def corpus_cases(n: int, rng: random.Random, n_v2: int = 0) -> list[tuple[str, str, str, list[dict]]]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(REPO / "data/raw/the-stack-dedup/data/*/data-00000-of-*.parquet")))
    docs = []
    for f in files:
        t = pq.read_table(f, columns=["content", "max_stars_repo_path"]).slice(0, 400)
        docs += list(zip(t.column("content").to_pylist(), t.column("max_stars_repo_path").to_pylist(), strict=True))
    out = []
    for i in range(n):
        content, path = rng.choice(docs)
        content = content[:60000]
        cut = rng.randrange(len(content) + 1)
        chunks = []
        for _ in range(rng.choice([0, 1, 4, 8, 16])):
            c2, p2 = rng.choice(docs)
            lines = pick_chunk_lines(split_lines(c2[:20000]), rng)
            if lines:
                chunks.append({"filename": "/home/nick/projects/repo/" + p2, "text": chunk_text(lines)})
        out.append((f"corpus-{i}:{path}", content[:cut], content[cut:], chunks))
    # v2 data (D043/D044): cursors as the v2 FIM rows place them (finished line end with the next
    # statements removed, block header with its body removed, abstain), half with trailing whitespace
    from tercel.data.fim import FimConfig, normalize_newlines, sample_abstain_cursor, sample_block_body, sample_nextline_eol

    fcfg = FimConfig()
    samplers = [("nextline_eol", sample_nextline_eol), ("nextline_block", sample_block_body), ("abstain", sample_abstain_cursor)]
    i = 0
    while i < n_v2:
        content, path = rng.choice(docs)
        content = normalize_newlines(content[:60000])
        name, fn = samplers[i % 3]
        span = fn(content, rng, fcfg)
        if span is None:
            continue
        a, b, how = span
        ws = rng.choice(["", "", " ", "  ", "\t"])
        chunks = []
        for _ in range(rng.choice([0, 1, 4, 8])):
            c2, p2 = rng.choice(docs)
            lines = pick_chunk_lines(split_lines(c2[:20000]), rng)
            if lines:
                chunks.append({"filename": "/home/nick/projects/repo/" + p2, "text": chunk_text(lines)})
        out.append((f"v2-{i}:{how}:ws{len(ws)}:{path}", content[:a] + ws, content[b:], chunks))
        i += 1
    return out


def check(srv: LlamaServer, tok: InfillTokenizer, scfg: ServerConfig, body: dict) -> dict:
    parts = render_infill_parts(body, tok, scfg)
    ours = parts.tokens
    r = srv.client._post("/infill", body)
    r = r[0] if isinstance(r, list) else r
    rep = srv.client._post("/completion", {"prompt": ours, "id_slot": 0, "cache_prompt": True, "n_predict": 1, "temperature": 0.0, "top_k": 1})
    cache_n = rep["timings"].get("cache_n")
    res = {
        "n_ours": len(ours),
        "tokens_evaluated": r["tokens_evaluated"],
        "count_ok": r["tokens_evaluated"] == len(ours),
        "text_ok": r.get("prompt") == tok.decode(ours),
        "cache_n": cache_n,
        "lcp_ok": cache_n == len(ours) - 1,
        "n_prefix_dropped": parts.n_prefix_dropped,
        "n_suffix_dropped": parts.n_suffix_dropped,
        "n_extra_dropped": parts.n_extra_dropped,
        "n_prompt": parts.n_prompt,
    }
    res["ok"] = res["count_ok"] and res["text_ok"] and res["lcp_ok"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "runs/data/verify_infill"))
    ap.add_argument("--n-corpus", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    # Prompt rendering needs no GPU: the CPU build keeps this off the shared GPU (lock rule, D011+).
    ap.add_argument("--server-cmd", default=str(REPO / "scripts/llama.sh") + " --backend cpu llama-server")
    ap.add_argument("--ngl", type=int, default=0)
    ap.add_argument("--golden", default=None, help="write verified edge cases (request + server tokens) here")
    ap.add_argument("--n-v2", type=int, default=0, help="extra cursors placed like the v2 FIM rows (next-line, block body, abstain; some with trailing whitespace)")
    ap.add_argument("--servers", default=None, help="comma-separated server configs to run (default: all)")
    ap.add_argument("--skip-edge", action="store_true", help="corpus/v2 cases only")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    tok = InfillTokenizer.from_pretrained()
    cases = ([] if args.skip_edge else edge_cases()) + corpus_cases(args.n_corpus, rng, args.n_v2)
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "tercel_commit": subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip(),
        "llama_cpp_sha": LLAMA_CPP_SHA,
        "server_cmd": args.server_cmd,
        "gguf": str(GGUF),
        "n_cases": len(cases),
    }
    summary = {}
    golden = []
    with open(out / "results.jsonl", "w") as fo:
        for sname, flags, ctx, scfg in [s for s in SERVERS if args.servers is None or s[0] in args.servers.split(",")]:
            with LlamaServer(GGUF, server_cmd=args.server_cmd.split(), ngl=args.ngl, ctx_size=ctx, extra_args=flags, log_path=out / f"server-{sname}.log") as srv:
                props = srv.client.props()
                n_ctx_slot = props.get("default_generation_settings", {}).get("n_ctx")
                if n_ctx_slot != scfg.n_ctx:
                    print(f"[{sname}] WARNING slot n_ctx {n_ctx_slot} != ServerConfig.n_ctx {scfg.n_ctx}")
                n_ok = 0
                n_run = 0
                for name, before, after, chunks in cases:
                    variants = [("greedy", vscode_request(before, after, chunks, greedy=True, n_predict=4))]
                    if name == "simple":
                        variants.append(("vscode-default", vscode_request(before, after, chunks)))
                    if name == "specials-in-prompt":
                        variants = [("greedy", vscode_request(before, after, chunks, greedy=True, n_predict=4, prompt="x = <|fim_suffix|>y<|endoftext|>"))]
                    for vname, body in variants:
                        if len(render_infill_parts(body, tok, scfg).tokens) >= scfg.n_ctx:
                            continue
                        res = check(srv, tok, scfg, body)
                        res.update(server=sname, case=name, variant=vname, slot_n_ctx=n_ctx_slot)
                        fo.write(json.dumps(res) + "\n")
                        fo.flush()
                        n_run += 1
                        n_ok += res["ok"]
                        if not res["ok"]:
                            print("MISMATCH", json.dumps(res))
                        elif not name.startswith(("corpus", "v2-")) and res["n_ours"] <= 3000 and len(json.dumps(body)) <= 40000:
                            golden.append({"server_name": sname, "case": name, "variant": vname, "server": asdict(scfg), "request": body, "tokens": render_infill_parts(body, tok, scfg).tokens})
                summary[sname] = {"flags": flags, "ctx": ctx, "slot_n_ctx": n_ctx_slot, "server_cfg": asdict(scfg), "n": n_run, "ok": n_ok}
                print(sname, summary[sname], flush=True)
    meta["summary"] = summary
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    if args.golden:
        Path(args.golden).write_text(json.dumps({k: meta[k] for k in ("date", "tercel_commit", "llama_cpp_sha", "gguf")} | {"cases": golden}))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
