"""Diff captured llama.vscode `/infill` requests against `vscode_request`, and optionally check
`render_infill` on them against a live llama-server.

    uv run python -m tercel.data.compare_capture data/captures/<file>.jsonl [--server -b 1024 -ub 1024]

For each completion request (n_predict > 0) the editor state is rebuilt from the body:
before = input_prefix + prompt, after = input_suffix minus its final "\\n". Re-cutting that
window with `vscode_request` must give the same body (same keys, same order, same values),
except where the body itself cannot tell (a whitespace-only line prefix sends prompt="").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tercel.infill_format import InfillTokenizer, ServerConfig, VscodeConfig, render_infill_parts, vscode_request


def rebuild(body: dict) -> tuple[str, str]:
    before = body["input_prefix"] + body.get("prompt", "")
    after = body["input_suffix"][:-1] if body["input_suffix"].endswith("\n") else body["input_suffix"]
    if body.get("prompt", "") == "" and body.get("n_indent"):
        # whitespace-only line prefix: llama.vscode dropped it; assume spaces (cannot be recovered)
        before += " " * int(body["n_indent"])
    return before, after


def diff_body(cap: dict, ours: dict) -> list[str]:
    out = []
    if list(cap) != list(ours):
        out.append(f"key order/set differs: captured {list(cap)} vs ours {list(ours)}")
    for k in sorted(set(cap) | set(ours)):
        if cap.get(k) != ours.get(k):
            a, b = json.dumps(cap.get(k))[:200], json.dumps(ours.get(k))[:200]
            out.append(f"{k}: captured {a} vs ours {b}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--n-batch", type=int, default=1024, help="the server's -b for render_infill")
    ap.add_argument("--n-ctx", type=int, default=32768, help="the server's slot context")
    ap.add_argument("--server", nargs=argparse.REMAINDER, default=None, help="start a CPU llama-server with these flags and check tokens")
    a = ap.parse_args()
    recs = [json.loads(line) for line in Path(a.capture).read_text().splitlines() if line.strip()]
    infill = [r for r in recs if r.get("path", "").startswith("/infill") and isinstance(r.get("request"), dict)]
    compl = [r for r in infill if r["request"].get("n_predict", 0) != 0]
    print(f"{len(recs)} requests, {len(infill)} /infill, {len(compl)} completion (others: ring-buffer prep, n_predict=0)")
    n_same = 0
    for i, r in enumerate(compl):
        body = r["request"]
        before, after = rebuild(body)
        cfg = VscodeConfig(n_predict=body.get("n_predict", 128), t_max_prompt_ms=body.get("t_max_prompt_ms", 500), t_max_predict_ms=body.get("t_max_predict_ms", 500), max_parallel_completions=body.get("n_cmpl", 3))
        ours = vscode_request(before, after, body.get("input_extra", []), cfg=cfg, model=body.get("model", ""))
        # keep the captured chunk timestamps (wall-clock values)
        for c_ours, c_cap in zip(ours["input_extra"], body.get("input_extra", []), strict=False):
            if "time" in c_cap:
                c_ours["time"] = c_cap["time"]
        d = diff_body(body, ours)
        n_same += not d
        print(f"[{i}] chunks={len(body.get('input_extra', []))} prompt={body.get('prompt', '')!r:.40} n_indent={body.get('n_indent')} -> {'IDENTICAL' if not d else 'DIFF'}")
        for line in d:
            print("    ", line)
    print(f"identical bodies: {n_same}/{len(compl)}")
    if a.server is not None and compl:
        from tercel.data.verify_infill import GGUF, REPO, check
        from tercel.eval.client import LlamaServer

        tok = InfillTokenizer.from_pretrained()
        scfg = ServerConfig(n_batch=a.n_batch, n_ctx=a.n_ctx)
        with LlamaServer(GGUF, server_cmd=[str(REPO / "scripts/llama.sh"), "--backend", "cpu", "llama-server"], ngl=0, ctx_size=a.n_ctx, extra_args=a.server) as srv:
            ok = 0
            for r in compl:
                body = dict(r["request"], n_predict=2, samplers=["top_k"], top_k=1, n_cmpl=1)
                body.pop("t_max_predict_ms", None)
                res = check(srv, tok, scfg, body)
                ok += res["ok"]
                print("tokens", "OK" if res["ok"] else "MISMATCH", res["n_ours"], res["tokens_evaluated"], res["cache_n"])
            print(f"token-exact: {ok}/{len(compl)}")
    else:
        tok = InfillTokenizer.from_pretrained()
        for r in compl:
            p = render_infill_parts(r["request"], tok, ServerConfig(n_batch=a.n_batch, n_ctx=a.n_ctx))
            print("rendered prompt tokens:", len(p.tokens), "extra", p.extra[1], "prefix dropped", p.n_prefix_dropped, "suffix dropped", p.n_suffix_dropped)


if __name__ == "__main__":
    main()
