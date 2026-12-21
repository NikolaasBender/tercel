"""Build the fixed E04 parity prompt set: configs/parity_prompts.jsonl.

Each prompt is a llama-server `/infill` prompt, rendered with `tercel.infill_format` (contract C4)
from a llama.vscode request, followed by the true middle and <|endoftext|> (teacher-forced, so parity
also covers the positions that generate the middle). Source code: ggml-org/llama.cpp at the pinned
upstream SHA (MIT license), the only local permissive corpus with a pinned revision. Its languages are
Python, C++, C, CUDA, TypeScript, JavaScript, Shell, Swift and Kotlin (no Java, Go, Rust or C#).

Lengths are mixed through the llama.vscode prefix/suffix line windows and the number of ring-buffer
extra-context chunks; prompts are capped at MAX_TOKENS. Everything is drawn from one seeded RNG.

    uv run python scripts/parity_prompts.py            # writes configs/parity_prompts.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

from tercel.infill_format import (
    InfillTokenizer,
    VscodeConfig,
    chunk_text,
    make_chunk,
    pick_chunk_lines,
    render_infill,
    split_lines,
    vscode_request,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261220
N_PROMPTS = 200
MAX_TOKENS = 4096
TOKENIZER = "Qwen/Qwen2.5-Coder-0.5B"
TOKENIZER_REV = "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301"
LANGS = {  # language -> file suffixes in llama.cpp
    "python": (".py",),
    "cpp": (".cpp", ".hpp"),
    "c": (".c", ".h"),
    "cuda": (".cu", ".cuh"),
    "typescript": (".ts",),
    "javascript": (".js",),
    "shell": (".sh",),
    "swift": (".swift",),
    "kotlin": (".kt",),
}
# share of prompts per language (sums to N_PROMPTS)
COUNTS = {"python": 50, "cpp": 40, "c": 20, "cuda": 15, "typescript": 30, "javascript": 15, "shell": 15, "swift": 8, "kotlin": 7}
N_PREFIX_LINES = (4, 16, 64, 256)  # llama.vscode n_prefix choices (256 = default)
N_SUFFIX_LINES = (0, 8, 64)  # llama.vscode n_suffix choices (64 = default)
N_EXTRA_CHUNKS = (0, 0, 1, 4, 16)  # ring-buffer chunks (llama.vscode keeps up to 16)


def source_files(tree: Path) -> dict[str, list[str]]:
    files = subprocess.run(["git", "-C", str(tree), "ls-files"], check=True, capture_output=True, text=True).stdout.split()
    out: dict[str, list[str]] = {}
    for lang, sfx in LANGS.items():
        out[lang] = sorted(f for f in files if f.endswith(sfx) and "/vendor/" not in f and not f.startswith("vendor/"))
    return out


def read_text(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None
    return text if text.count("\n") >= 8 else None


def pick_middle(text: str, rng: random.Random) -> tuple[int, int, str]:
    """A middle span [a, b): one to four whole lines, or (30%) a random character span inside a line run."""
    lines = text.split("\n")
    if rng.random() < 0.3:
        a = rng.randrange(0, len(text) - 1)
        b = min(len(text), a + rng.randint(1, 80))
        return a, b, "chars"
    i = rng.randrange(1, max(2, len(lines) - 1))
    k = rng.randint(1, 4)
    a = sum(len(ln) + 1 for ln in lines[:i])
    b = min(len(text), a + sum(len(ln) + 1 for ln in lines[i : i + k]))
    return a, b, "lines"


def build(tree: Path, sha: str) -> list[dict]:
    rng = random.Random(SEED)
    tok = InfillTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REV)
    files = source_files(tree)
    all_files = [f for fs in files.values() for f in fs]
    prompts: list[dict] = []
    for lang, count in COUNTS.items():
        made = 0
        while made < count:
            rel = rng.choice(files[lang])
            text = read_text(tree / rel)
            if text is None:
                continue
            a, b, kind = pick_middle(text, rng)
            middle = text[a:b]
            if not middle.strip():
                continue
            cfg = VscodeConfig(n_prefix=rng.choice(N_PREFIX_LINES), n_suffix=rng.choice(N_SUFFIX_LINES))
            chunks = []
            for _ in range(rng.choice(N_EXTRA_CHUNKS)):
                other = rng.choice(all_files)
                otext = read_text(tree / other)
                if otext is None:
                    continue
                sel = pick_chunk_lines(split_lines(otext), rng, cfg)
                if sel is not None:
                    chunks.append(make_chunk(chunk_text(sel), other))
            req = vscode_request(text[:a], text[b:], chunks, cfg=cfg, greedy=True, time_limits=False)
            ids = render_infill(req, tok) + tok.raw(middle) + [tok.ids["eos"]]
            if len(ids) > MAX_TOKENS:
                continue
            prompts.append({
                "id": f"p{len(prompts):03d}",
                "lang": lang,
                "source": f"ggml-org/llama.cpp@{sha}:{rel}",
                "middle_kind": kind,
                "middle_chars": [a, b],
                "n_prefix_lines": cfg.n_prefix,
                "n_suffix_lines": cfg.n_suffix,
                "n_extra_chunks": len(chunks),
                "n_tokens": len(ids),
                "n_middle_tokens": len(tok.raw(middle)) + 1,
                "request": req,
                "middle": middle,
                "token_ids": ids,
            })
            made += 1
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", type=Path, default=ROOT / "third_party/llama.cpp")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/parity_prompts.jsonl")
    args = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(args.tree), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    prompts = build(args.tree, sha)
    assert len(prompts) == N_PROMPTS
    with args.out.open("w") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    n = [p["n_tokens"] for p in prompts]
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {len(prompts)} prompts to {args.out}: {sum(n)} tokens, min {min(n)}, median {sorted(n)[len(n) // 2]}, max {max(n)}, sha256 {digest}")


if __name__ == "__main__":
    main()
