"""E22: where does the student's FIM cross-entropy go, and which teacher-forced proxy tracks SAFIM?

Every model is scored teacher-forced (one forward pass per item, CPU fp32) on one fixed item set:

* ``val``: a seeded sample of FIM examples (kind psm/spm, abstain spans included) of ``data/shards/val``. Each
  example runs alone with positions from 0, which is what the trainer's block-diagonal packed validation computes.
  Targets = the LOSS tokens (middle + ``<|endoftext|>``), as ``val_ce_fim``.
* ``safim``: a seeded sample of the fast-SAFIM ``infill`` items (``configs/fast_eval_safim.json``, block/control/api).
  The prompt is the exact llama-server ``/infill`` prompt of the scored runs (``cursor_context`` ->
  ``request_from_context`` -> ``render_infill_parts``, ``-c 16384``); the target is the gold middle as the model has
  to emit it (the cursor line's indentation first when llama.vscode sends ``prompt=""``, as in training) +
  ``<|endoftext|>``.

Per target position: CE, argmax = gold, p(end-of-generation set), and for students KL(teacher || student). The
teacher's top-``TOPK`` log-probs per position are cached (``runs/e22/teacher_topk/``); KL is computed over those
``TOPK`` tokens plus one bucket for the rest of the vocabulary, a lower bound of the exact KL that differs from it by
less than the teacher's tail mass allows (the tail mass is reported).

Token classes (per target token, from a light regex lexer over prefix tail + middle): ``ws`` (whitespace/indent),
``punct`` (punctuation/brackets/operators), ``ident_ctx`` (identifier that occurs in the prompt context: repo
chunks, prefix, suffix), ``ident_novel`` (identifier absent from the context), ``keyword`` (language keywords and
keyword literals such as ``None``/``true``/``null``, C preprocessor directives), ``literal`` (string, char and number
literals), ``comment``, ``end`` (the end token). A BPE token spanning several lexemes takes the most specific class
among its bytes (comment > literal > ident_novel > ident_ctx > keyword > punct > ws): ``(position`` is an identifier.

CLI::

    uv run python -m tercel.eval.ce_breakdown build
    uv run python -m tercel.eval.ce_breakdown score --name teacher-v1 --path checkpoints/teacher-0.5b-sft --hf
    uv run python -m tercel.eval.ce_breakdown score --name e20-si-50M --path runs/e20/subln/exports/step03052-50M
    uv run python -m tercel.eval.ce_breakdown report
    uv run python -m tercel.eval.ce_breakdown screen --path runs/e20/confirm/exports/<step>   # score + screen line

CPU only; run under ``taskset``/``systemd-run`` with ``--threads`` (default 4). Outputs in ``runs/e22/``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from tercel.eval.client import REPO_ROOT

OUT = REPO_ROOT / "runs" / "e22"
ITEMS = OUT / "items.jsonl"
TOPK_DIR = OUT / "teacher_topk"
SCORES = OUT / "scores"
TEACHER = "teacher-v1"
TEACHER_PATH = REPO_ROOT / "checkpoints" / "teacher-0.5b-sft"
FAST_IDS = REPO_ROOT / "configs" / "fast_eval_safim.json"
VAL_SPLIT = REPO_ROOT / "data" / "shards" / "val"
N_VAL = 160
N_SAFIM_PER_SPLIT = 150
SAFIM_SPLITS = ("block", "control", "api")
TOPK = 512
EOG = (151643, 151645, 151662)  # <|endoftext|>, <|im_end|>, <|fim_pad|>: llama-server's Qwen2.5 end-of-generation set
SERVER_N_CTX = 16384  # safim.SERVER_CTX, one slot
CLASSES = ("ws", "punct", "ident_ctx", "ident_novel", "keyword", "literal", "comment", "end")
_CLASS_PRIORITY = ("comment", "literal", "ident_novel", "ident_ctx", "keyword", "punct", "ws")
CONF_BINS = (("p>0.9", 0.9, 1.01), ("0.5-0.9", 0.5, 0.9), ("p<0.5", -1.0, 0.5))

# The models of the E22 brief, and where their measured fast-SAFIM infill per-item results live (runs/safim/<dir>).
MODELS = {
    TEACHER: ("checkpoints/teacher-0.5b-sft", True),
    "e10-300M": ("runs/e10-tv1/b250/exports/step18311-300M", False),
    "e10-600M": ("runs/e10-tv1/b500/exports/step36622-600M", False),
    "e20-si-50M": ("runs/e20/subln/exports/step03052-50M", False),
    "e20-lr-50M": ("runs/e20/ldreal/exports/step03052-50M", False),
    "e20-cb-25M": ("runs/e20/combo/exports/step01526-25M", False),
}
DELTA_REF = "e10-600M"  # breakdown deltas are taken against the best measured student
SAFIM_RUNS = {
    TEACHER: "teacher-e05-lr5e-6-cpu",
    "e10-300M": "student-e10tv1-300M",
    "e10-600M": "student-e10tv1-600M",
    "e20-si-50M": "student-e20-subln-50M",
}


# ------------------------------------------------------------------ lexer

_KW_C = """auto break case char const continue default do double else enum extern float for goto if inline int long
register return short signed sizeof static struct switch typedef union unsigned void volatile while bool true false
nullptr NULL class public private protected virtual template typename namespace using new delete this operator friend
const_cast static_cast dynamic_cast reinterpret_cast try catch throw explicit mutable constexpr noexcept override final
size_t"""
_KW_JAVA = """abstract assert boolean break byte case catch char class const continue default do double else enum extends
final finally float for goto if implements import instanceof int interface long native new package private protected
public return short static strictfp super switch synchronized this throw throws transient try void volatile while true
false null var record yield"""
_KW_CS = """abstract as base bool break byte case catch char checked class const continue decimal default delegate do
double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal
is lock long namespace new null object operator out override params private protected public readonly ref return sbyte
sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort
using virtual void volatile while var async await get set"""
_KW_PY = """and as assert async await break class continue def del elif else except finally for from global if import in
is lambda nonlocal not or pass raise return try while with yield None True False"""
_KW_JS = """break case catch class const continue debugger default delete do else export extends false finally for
function if import in instanceof new null return super switch this throw true try typeof var void while with yield let
static async await of undefined interface type enum implements private public protected readonly abstract as any number
string boolean declare namespace keyof never unknown"""
_KW_GO = """break case chan const continue default defer else fallthrough for func go goto if import interface map package
range return select struct switch type var nil true false"""
_KW_RUST = """as break const continue crate else enum extern false fn for if impl in let loop match mod move mut pub ref
return self Self static struct super trait true type unsafe use where while async await dyn"""
_KW_SH = "if then else elif fi case esac for while until do done in function select time return local export"
KEYWORDS = {
    "python": _KW_PY, "cpp": _KW_C, "c": _KW_C, "java": _KW_JAVA, "csharp": _KW_CS, "c-sharp": _KW_CS,
    "javascript": _KW_JS, "typescript": _KW_JS, "go": _KW_GO, "rust": _KW_RUST, "shell": _KW_SH,
}
KEYWORDS = {k: frozenset(v.split()) for k, v in KEYWORDS.items()}

_IDENT = r"[A-Za-z_$][A-Za-z0-9_$]*"
_NUMBER = r"0[xXbBoO][0-9a-fA-F_]+[uUlL]*|\d[\d_']*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?[fFdDlLuUmMn]*|\.\d+(?:[eE][+-]?\d+)?[fFdD]?"
_DQ = r'"(?:\\.|[^"\\\n])*(?:"|$)'


def _lexer(lang: str) -> re.Pattern:
    if lang in ("python", "shell"):
        comment = r"\#[^\n]*"
        strings = [r'"""[\s\S]*?(?:"""|\Z)', r"'''[\s\S]*?(?:'''|\Z)", _DQ, r"'(?:\\.|[^'\\\n])*(?:'|$)"]
        pre = None
    else:
        comment = r"//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)"
        strings = [_DQ, r"'(?:\\.|[^'\\\n])'"]  # closed one-char literals only (Rust lifetimes stay punctuation)
        if lang in ("javascript", "typescript", "go"):
            strings.insert(0, r"`[\s\S]*?(?:`|\Z)")
        pre = r"\#[ \t]*[A-Za-z_]+" if lang in ("cpp", "c", "csharp", "c-sharp") else None
    parts = [rf"(?P<ws>\s+)", rf"(?P<comment>{comment})", rf"(?P<literal>{'|'.join(strings)})"]
    if pre:
        parts.append(rf"(?P<pre>{pre})")
    parts += [rf"(?P<ident>{_IDENT})", rf"(?P<number>{_NUMBER})", r"(?P<punct>.)"]
    return re.compile("|".join(parts), re.M)


_LEXERS: dict[str, re.Pattern] = {}


def char_classes(text: str, lang: str, start: int, ctx_idents: set[str]) -> list[str]:
    """Class of every character of text[start:], lexing text from 0 (text = prefix tail + middle)."""
    lex = _LEXERS.setdefault(lang, _lexer(lang))
    kws = KEYWORDS.get(lang, frozenset())
    out: list[str] = []
    for m in lex.finditer(text):
        a, b = m.span()
        if b <= start:
            continue
        kind = m.lastgroup
        if kind == "ident":
            w = m.group()
            kind = "keyword" if w in kws else ("ident_ctx" if w in ctx_idents else "ident_novel")
        elif kind == "pre":
            kind = "keyword"
        elif kind == "number":
            kind = "literal"
        out.extend([kind] * (b - max(a, start)))
    if len(out) != len(text) - start:
        raise AssertionError("lexer did not cover the text")
    return out


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE alphabet (Qwen2 uses it unchanged)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_DECODER = {c: b for b, c in _bytes_to_unicode().items()}


def token_bytes(tok, ids: list[int]) -> list[bytes]:
    backend = tok._parsed
    return [bytes(_BYTE_DECODER[c] for c in backend.id_to_token(int(i))) for i in ids]


def token_classes(tok, middle_ids: list[int], prefix: str, lang: str, ctx_idents: set[str],
                  end: bool) -> tuple[list[str], int]:
    """(class per target token, number of target tokens up to the first line's end).

    The middle text is spelled from the tokens' bytes (a middle cut inside a UTF-8 sequence keeps its stray bytes
    as one character each). First line = the target tokens up to and including the one holding the first newline
    that follows a non-whitespace character of the middle; a middle without one is a single line and its first
    line is every token plus the end token."""
    pieces = token_bytes(tok, middle_ids)
    mb = b"".join(pieces)
    middle = mb.decode("utf-8", "surrogateescape")
    cut = prefix.rfind("\n", 0, max(0, len(prefix) - 4000)) + 1  # lex the prefix tail from a line start
    cls_chars = char_classes(prefix[cut:] + middle, lang, len(prefix) - cut, ctx_idents)
    cls_bytes: list[str] = []
    for ch, k in zip(middle, cls_chars):
        cls_bytes.extend([k] * len(ch.encode("utf-8", "surrogateescape")))
    out, pos = [], 0
    for p in pieces:
        present = set(cls_bytes[pos : pos + len(p)])
        out.append(next(k for k in _CLASS_PRIORITY if k in present))
        pos += len(p)
    nonws = re.search(rb"\S", mb)
    nl = mb.find(b"\n", nonws.start()) if nonws else -1
    if nl < 0:
        first_line = len(pieces) + (1 if end else 0)
    else:
        acc, first_line = 0, 0
        for i, p in enumerate(pieces):
            acc += len(p)
            if acc > nl:
                first_line = i + 1
                break
    if end:
        out.append("end")
    return out, first_line


def context_idents(text: str) -> set[str]:
    return set(re.findall(_IDENT, re.sub(r"<\|[a-z_]+\|>", " ", text)))


# ------------------------------------------------------------------ item set

def tokenizer():
    from transformers import AutoTokenizer

    from tercel.infill_format import InfillTokenizer

    return InfillTokenizer(AutoTokenizer.from_pretrained(str(TEACHER_PATH)))


def val_items(tok) -> list[dict]:
    from tercel.data.fim import LOSS, decode_fim
    from tercel.data.pack import Shard
    from tercel.train.data import split_stems

    shards = [Shard(s, verify=True) for s in split_stems(VAL_SPLIT)]
    pool = [(si, ei) for si, sh in enumerate(shards) for ei, r in enumerate(sh.index) if r["kind"] != "l2r"]
    pick = sorted(random.Random("e22/val").sample(pool, N_VAL))
    items = []
    for si, ei in pick:
        toks, flags, r = shards[si].example(ei)
        toks = [int(t) for t in toks]
        ls = r["loss_start"]
        loss = (np.asarray(flags) & LOSS) != 0
        if not loss[ls:].all() or loss[:ls].any():
            raise AssertionError(f"{shards[si].stem}:{ei}: LOSS flags are not the tail from loss_start")
        d = decode_fim(toks, ls, tok)
        targets = toks[ls:]
        end = d.ends_with_eos
        middle_ids = targets[:-1] if end else targets
        ctx = context_idents(d.extra + d.prefix + d.suffix)
        classes, first_line = token_classes(tok, middle_ids, d.prefix, r["lang"], ctx, end)
        items.append({"id": f"val/{shards[si].stem.name}/{ei}", "set": "val", "split": r["span"], "lang": r["lang"],
                      "order": d.order, "prompt": toks[:ls], "targets": targets, "classes": classes,
                      "first_line": first_line, "end": end})
    return items


def safim_items(tok) -> list[dict]:
    from tercel.eval.safim import load_split
    from tercel.infill_format import ServerConfig, cursor_context, render_infill_parts, request_from_context
    from prompt_utils import get_infilling_parts  # SAFIM, on sys.path via tercel.eval.safim

    ids = json.loads(FAST_IDS.read_text())["ids"]
    server = ServerConfig(n_ctx=SERVER_N_CTX)
    items = []
    for split in SAFIM_SPLITS:
        keep = set(random.Random(f"e22/safim/{split}").sample(sorted(ids[split]), N_SAFIM_PER_SPLIT))
        for p in load_split(split):
            if p["task_id"] not in keep:
                continue
            prefix, suffix = get_infilling_parts(p)
            ctx = cursor_context(prefix, suffix)
            body = request_from_context(ctx, greedy=True, time_limits=False, id_slot=-1, cache_prompt=False)
            parts = render_infill_parts(body, tok, server)
            gold = re.sub(r"\r\n?", "\n", p["ground_truth"])
            middle = (ctx.line_prefix if ctx.prompt == "" else "") + gold
            middle_ids = tok.raw(middle)
            ctx_text = tok.decode(parts.tokens)
            if tok.decode(middle_ids) != middle:
                raise AssertionError(f"{p['task_id']}: gold tokens do not decode to the gold middle")
            classes, first_line = token_classes(tok, middle_ids, ctx.input_prefix + ctx.prompt, p["lang"],
                                                context_idents(ctx_text), True)
            items.append({"id": f"safim/{p['task_id']}", "set": "safim", "split": split, "lang": p["lang"],
                          "order": "psm", "prompt": parts.tokens, "targets": middle_ids + [tok.ids["eos"]],
                          "classes": classes, "first_line": first_line, "end": True})
    return items


def cmd_build(args: argparse.Namespace) -> None:
    from tercel.eval.safim import RUNS_DIR, read_jsonl

    tok = tokenizer()
    items = safim_items(tok) + val_items(tok)
    # the rebuilt prompts must have the length llama-server evaluated in the scored teacher run
    evaluated = {}
    for split in SAFIM_SPLITS:
        for g in read_jsonl(RUNS_DIR / SAFIM_RUNS[TEACHER] / "infill" / split / "generations.jsonl"):
            evaluated[f"safim/{g['task_id']}"] = g["tokens_evaluated"]
    bad = [it["id"] for it in items if it["set"] == "safim" and evaluated.get(it["id"]) != len(it["prompt"])]
    if bad:
        raise AssertionError(f"{len(bad)} SAFIM prompts differ in length from the server's: {bad[:5]}")
    OUT.mkdir(parents=True, exist_ok=True)
    with ITEMS.open("w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n_tok = sum(len(it["prompt"]) + len(it["targets"]) for it in items)
    print(f"wrote {ITEMS}: {len(items)} items, {n_tok} tokens, "
          f"{sum(len(it['targets']) for it in items)} target positions", flush=True)


def load_items(sets: tuple[str, ...] = ("safim", "val")) -> list[dict]:
    return [it for it in map(json.loads, ITEMS.read_text().splitlines()) if it["set"] in sets]


# ------------------------------------------------------------------ scoring

def load_model(path: Path, hf: bool):
    import torch

    if hf:
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
    import tercel.student.bitlinear as bl
    from tercel.student import load_ternary_v1

    model = load_ternary_v1(path, device="cpu", dtype=torch.float32)
    for mod in model.modules():  # same fp32 codes*scale product, computed once instead of every forward
        if isinstance(mod, bl.FrozenBitLinear):
            w = mod.dequantized_weight()
            mod.dequantized_weight = lambda w=w: w
    return model


def _topk_path(item_id: str) -> Path:
    return TOPK_DIR / (item_id.replace("/", "__") + ".npz")


def score_model(name: str, path: Path, hf: bool, sets: tuple[str, ...], threads: int) -> Path:
    import torch

    torch.set_num_threads(threads)
    is_teacher = name == TEACHER
    items = load_items(sets)
    out = SCORES / f"{name}.jsonl"
    SCORES.mkdir(parents=True, exist_ok=True)
    TOPK_DIR.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        print(f"[{name}] all {len(items)} items scored", flush=True)
        return out
    if not is_teacher:
        missing = [it["id"] for it in todo if not _topk_path(it["id"]).exists()]
        if missing:
            raise SystemExit(f"teacher top-k missing for {len(missing)} items (score {TEACHER} first)")
    model = load_model(path, hf)
    eog = torch.tensor(EOG)
    t0, n_tok = time.time(), 0
    with out.open("a") as f, torch.no_grad():
        for k, it in enumerate(todo):
            seq = it["prompt"] + it["targets"]
            n_t = len(it["targets"])
            h = model.model(input_ids=torch.tensor([seq])).last_hidden_state[0, len(seq) - n_t - 1 : len(seq) - 1]
            logp = torch.log_softmax(model.lm_head(h).float(), -1)
            gold = torch.tensor(it["targets"])
            ar = torch.arange(n_t)
            ce = -logp[ar, gold]
            top1 = logp.argmax(-1)
            rec: dict[str, Any] = {
                "id": it["id"], "ce": ce.tolist(), "argmax": top1.tolist(),
                "p_eog": logp[:, eog].exp().sum(-1).tolist(), "entropy": (-(logp.exp() * logp).sum(-1)).tolist(),
            }
            if is_teacher:
                v, i = logp.topk(TOPK, -1)
                np.savez_compressed(_topk_path(it["id"]), idx=i.numpy().astype(np.int32), logp=v.numpy())
                rec["tail"] = (1 - v.exp().sum(-1)).clamp(min=0).tolist()
            else:
                z = np.load(_topk_path(it["id"]))
                ti, tl = torch.from_numpy(z["idx"]).long(), torch.from_numpy(z["logp"])
                pt = tl.exp()
                sl = logp.gather(1, ti)
                rt = (1 - pt.sum(-1)).clamp(min=1e-12)
                mask = torch.ones_like(logp, dtype=torch.bool).scatter_(1, ti, False)
                rs = torch.where(mask, logp.exp(), torch.zeros(())).sum(-1).clamp(min=1e-12)
                kl = (pt * (tl - sl)).sum(-1) + rt * (rt.log() - rs.log())
                rec["kl"] = kl.tolist()
            for key in ("ce", "p_eog", "entropy", "kl", "tail"):
                if key in rec:
                    rec[key] = [round(x, 6) for x in rec[key]]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_tok += len(seq)
            if (k + 1) % 20 == 0 or k + 1 == len(todo):
                dt = time.time() - t0
                print(f"[{name}] {k + 1}/{len(todo)} items, {n_tok / dt:.0f} tok/s, {dt / 60:.1f} min", flush=True)
    return out


def cmd_score(args: argparse.Namespace) -> None:
    score_model(args.name, REPO_ROOT / args.path, args.hf, tuple(args.sets), args.threads)


# ------------------------------------------------------------------ analysis

def _load_scores(name: str) -> dict[str, dict]:
    p = SCORES / f"{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def position_table(items: list[dict], teacher: dict[str, dict], model: dict[str, dict]) -> dict[str, np.ndarray]:
    """Flat per-position arrays over the items the model has scored."""
    cols: dict[str, list] = {k: [] for k in ("item", "pos", "cls", "where", "t_p", "ce", "top1", "kl", "p_eog", "ent")}
    for n, it in enumerate(items):
        r, t = model.get(it["id"]), teacher.get(it["id"])
        if r is None or t is None:
            continue
        n_t = len(it["targets"])
        for j in range(n_t):
            cols["item"].append(n)
            cols["pos"].append(j)
            cols["cls"].append(it["classes"][j])
            cols["where"].append("end" if (it["end"] and j == n_t - 1) else ("first" if j == 0 else "rest"))
            cols["t_p"].append(math.exp(-t["ce"][j]))
            cols["ce"].append(r["ce"][j])
            cols["top1"].append(r["argmax"][j] == it["targets"][j])
            cols["kl"].append(r.get("kl", [0.0] * n_t)[j])
            cols["p_eog"].append(r["p_eog"][j])
            cols["ent"].append(r["entropy"][j])
    return {k: np.asarray(v) for k, v in cols.items()}


def item_proxies(it: dict, r: dict) -> dict[str, float]:
    tg = it["targets"]
    ok = [a == g for a, g in zip(r["argmax"], tg)]
    fl = it["first_line"]
    nonempty = len(tg) > 1 or not it["end"]
    content = next(j for j, k in enumerate(it["classes"]) if k != "ws")  # skips leading indentation tokens
    return {
        "ce": float(np.mean(r["ce"])),
        "top1": float(np.mean(ok)),
        "first_line_exact": float(all(ok[:fl])),
        "whole_exact": float(all(ok)),
        "prefix_run": float(next((i for i, o in enumerate(ok) if not o), len(ok)) / len(ok)),
        "first_tok_top1": float(ok[0]),
        "first_content_top1": float(ok[content]),
        "first_tok_p_eog": float(r["p_eog"][0]) if nonempty else float("nan"),
        "first_tok_argmax_eog": float(r["argmax"][0] in EOG) if nonempty else float("nan"),
        "end_ce": float(r["ce"][-1]) if it["end"] else float("nan"),
        "kl": float(np.mean(r["kl"])) if "kl" in r else 0.0,
    }


PROXIES = ("ce", "top1", "first_line_exact", "whole_exact", "prefix_run", "first_tok_top1", "first_content_top1",
           "first_tok_p_eog", "first_tok_argmax_eog", "end_ce", "kl")


def _safim_pass(model: str) -> dict[str, bool]:
    from tercel.eval.safim import RUNS_DIR, read_jsonl

    out = {}
    if model not in SAFIM_RUNS:
        return out
    for split in SAFIM_SPLITS:
        for r in read_jsonl(RUNS_DIR / SAFIM_RUNS[model] / "infill" / split / "results.jsonl"):
            out[f"safim/{r['task_id']}"] = bool(r["passed"])
    return out


def _safim_raw(model: str) -> dict[str, str]:
    from tercel.eval.safim import RUNS_DIR, read_jsonl

    return {f"safim/{g['task_id']}": g["raw"] for split in SAFIM_SPLITS
            for g in read_jsonl(RUNS_DIR / SAFIM_RUNS[model] / "infill" / split / "generations.jsonl")}


def _fast_safim(model: str) -> float | None:
    from tercel.eval.safim import RUNS_DIR

    if model not in SAFIM_RUNS:
        return None
    vals = []
    for split in SAFIM_SPLITS:
        s = json.loads((RUNS_DIR / SAFIM_RUNS[model] / "infill" / split / "summary-fast_eval_safim.json").read_text())
        vals.append(s["pass@1"])
    return sum(vals) / len(vals)


def _train_val_ce(path: str) -> float | None:
    p = REPO_ROOT / path
    log = p.parent.parent / "exports.jsonl"
    if not log.exists():
        return None
    for r in map(json.loads, log.read_text().splitlines()):
        if r["dir"] == path:
            return r["val_ce_fim"]
    return None


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """P(score of a passing item > score of a failing one), ties 1/2."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def _spearman(x: list[float], y: list[float]) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze(models: list[str]) -> dict:
    items = load_items()
    teacher = _load_scores(TEACHER)
    tok = tokenizer()
    res: dict[str, Any] = {"n_items": {s: sum(it["set"] == s for it in items) for s in ("val", "safim")}, "models": {}}
    t_tail = [x for r in teacher.values() for x in r.get("tail", [])]
    res["teacher_tail_mass"] = {"mean": float(np.mean(t_tail)), "max": float(np.max(t_tail))} if t_tail else None
    for m in models:
        sc = _load_scores(m)
        if not sc:
            continue
        mr: dict[str, Any] = {"path": MODELS[m][0] if m in MODELS else m, "fast_safim": _fast_safim(m),
                              "train_val_ce_fim": _train_val_ce(MODELS[m][0]) if m in MODELS else None, "sets": {}}
        for set_name, sel in (("val", lambda it: it["set"] == "val"), ("safim", lambda it: it["set"] == "safim"),
                              *[(f"safim/{s}", (lambda s: lambda it: it["set"] == "safim" and it["split"] == s)(s))
                                for s in SAFIM_SPLITS]):
            its = [it for it in items if sel(it) and it["id"] in sc and it["id"] in teacher]
            if not its:
                continue
            pt = position_table(its, teacher, sc)
            right = pt["top1"].astype(bool)
            d: dict[str, Any] = {"n_items": len(its), "n_pos": int(len(pt["ce"])), "ce": float(pt["ce"].mean()),
                                 "top1": float(pt["top1"].mean()), "kl": float(pt["kl"].mean()),
                                 "entropy": float(pt["ent"].mean()), "ce_right": float(pt["ce"][right].mean()),
                                 "ce_wrong": float(pt["ce"][~right].mean())}
            ip = [item_proxies(it, sc[it["id"]]) for it in its]
            for k in PROXIES:
                if k in ("ce", "top1", "kl"):
                    continue
                v = np.array([p[k] for p in ip])
                d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            d["item_ce_mean"] = float(np.mean([p["ce"] for p in ip]))

            sels = {"conf": {lab: (pt["t_p"] > lo) & (pt["t_p"] <= hi) for lab, lo, hi in CONF_BINS},
                    "cls": {c: pt["cls"] == c for c in CLASSES},
                    "where": {w: pt["where"] == w for w in ("first", "rest", "end")}}
            for key, gs in sels.items():
                d[key] = {}
                for lab, s in gs.items():
                    n = int(s.sum())
                    if n == 0:
                        continue
                    d[key][lab] = {"share": n / len(pt["ce"]), "ce": float(pt["ce"][s].mean()),
                                   "contrib": float(pt["ce"][s].sum() / len(pt["ce"])),
                                   "top1": float(pt["top1"][s].mean()), "kl": float(pt["kl"][s].mean()),
                                   "t_p": float(pt["t_p"][s].mean())}
            if set_name == "val":
                d["by_span"] = {}
                for span in sorted({it["split"] for it in its}):
                    sub = [it for it in its if it["split"] == span]
                    p2 = position_table(sub, teacher, sc)
                    d["by_span"][span] = {"n_items": len(sub), "n_pos": int(len(p2["ce"])), "ce": float(p2["ce"].mean()),
                                          "top1": float(p2["top1"].mean())}
            passed = _safim_pass(m)
            if set_name.startswith("safim") and passed:
                lab = np.array([passed[it["id"]] for it in its])
                d["n_pass"] = int(lab.sum())
                d["auc"] = {}
                for k in PROXIES:
                    v = np.array([p[k] for p in ip])
                    ok = np.isfinite(v)
                    sgn = -1 if k in ("ce", "end_ce", "kl", "first_tok_p_eog", "first_tok_argmax_eog") else 1
                    d["auc"][k] = _auc(sgn * v[ok], lab[ok])
                d["pass_given"] = {k: {"1": float(lab[np.array([p[k] for p in ip]) == 1].mean())
                                       if (np.array([p[k] for p in ip]) == 1).any() else float("nan"),
                                       "0": float(lab[np.array([p[k] for p in ip]) == 0].mean())}
                                   for k in ("first_line_exact", "whole_exact", "first_tok_top1")}
                # Greedy decoding follows the TF argmax chain while it matches the gold, so the saved generation
                # must start with the TF-correct gold prefix, and is empty exactly when the first argmax is EOG
                # (up to PyTorch fake-quant vs llama.cpp numerics). Checked against the saved raw outputs.
                raws = _safim_raw(m)
                cons, empty_gen, empty_tf = [], [], []
                for it in its:
                    r, raw = sc[it["id"]], raws[it["id"]]
                    run = next((i for i, (a, g) in enumerate(zip(r["argmax"], it["targets"])) if a != g),
                               len(it["targets"]))
                    gold_prefix = tok.decode(it["targets"][: min(run, len(it["targets"]) - 1)])
                    cons.append(raw.startswith(gold_prefix))
                    empty_gen.append(raw == "")
                    empty_tf.append(r["argmax"][0] in EOG)
                eg, et = np.array(empty_gen), np.array(empty_tf)
                d["gen_check"] = {"tf_prefix_in_generation": float(np.mean(cons)), "empty_generation": float(eg.mean()),
                                  "tf_first_argmax_eog": float(et.mean()), "empty_agree": float((eg == et).mean())}
            mr["sets"][set_name] = d
        res["models"][m] = mr
    # model-level correlation with measured fast SAFIM
    have = [m for m in res["models"] if res["models"][m]["fast_safim"] is not None and "safim" in res["models"][m]["sets"]]
    corr = {}
    for set_name in ("safim", "val"):
        for k in [*PROXIES, "entropy", "ce_right", "ce_wrong", "conf/p>0.9/top1", "conf/p>0.9/ce", "conf/p<0.5/ce",
                  "where/first/top1", "cls/ident_ctx/top1", "cls/punct/top1", "cls/ws/top1"]:
            def val(m: str) -> float:
                d = res["models"][m]["sets"].get(set_name, {})
                if "/" in k:
                    a, b, c = k.split("/")
                    return d.get(a, {}).get(b, {}).get(c, float("nan"))
                return d.get(k, float("nan"))
            xs = [val(m) for m in have]
            ys = [res["models"][m]["fast_safim"] for m in have]
            if not all(np.isfinite(xs)) or len(xs) < 3:
                continue
            stu = [i for i, m in enumerate(have) if m != TEACHER]
            corr[f"{set_name}:{k}"] = {
                "values": dict(zip(have, xs)),
                "pearson_all": float(np.corrcoef(xs, ys)[0, 1]),
                "spearman_all": _spearman(xs, ys),
                "spearman_students": _spearman([xs[i] for i in stu], [ys[i] for i in stu]) if len(stu) >= 3 else None,
            }
    res["correlation"] = {"models": have, "fast_safim": {m: res["models"][m]["fast_safim"] for m in have}, "proxies": corr}
    return res


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


def tables(res: dict) -> str:
    ms = list(res["models"])
    L: list[str] = []
    for set_name in ("val", "safim"):
        L += [f"### Overview: `{set_name}`", "",
              "| model | items | pos | CE | top1 | KL(T‖S) | entropy | CE where argmax right / wrong | "
              "first-line exact (TF) | whole exact (TF) | first tok top1 | first content tok top1 | first tok p(EOG) | "
              "first tok argmax EOG | end-token CE |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in ms:
            d = res["models"][m]["sets"].get(set_name)
            if not d:
                continue
            L.append(f"| {m} | {d['n_items']} | {d['n_pos']} | {_f(d['ce'])} | {_f(d['top1'])} | {_f(d['kl'])} | "
                     f"{_f(d['entropy'])} | {_f(d['ce_right'], 2)} / {_f(d['ce_wrong'], 2)} | "
                     f"{_f(d['first_line_exact'])} | {_f(d['whole_exact'])} | {_f(d['first_tok_top1'])} | "
                     f"{_f(d['first_content_top1'])} | "
                     f"{_f(d['first_tok_p_eog'])} | {_f(d['first_tok_argmax_eog'])} | {_f(d['end_ce'])} |")
        L.append("")
        for key, title, labs in (("conf", "teacher p(gold) bin", [b[0] for b in CONF_BINS]),
                                 ("cls", "token type", CLASSES), ("where", "position in middle", ("first", "rest", "end"))):
            base = next(iter(res["models"].values()))["sets"].get(set_name, {}).get(key, {})
            L += [f"#### `{set_name}` by {title}: CE / contribution to mean CE / top1 / KL", "",
                  "| model | " + " | ".join(f"{l} ({_f(base.get(l, {}).get('share'), 3)})" for l in labs) + " |",
                  "|---|" + "---|" * len(labs)]
            for m in ms:
                d = res["models"][m]["sets"].get(set_name)
                if not d:
                    continue
                cells = []
                for l in labs:
                    c = d[key].get(l)
                    cells.append("—" if not c else f"{_f(c['ce'], 2)} / {_f(c['contrib'], 2)} / {_f(c['top1'], 2)} / {_f(c['kl'], 2)}")
                L.append(f"| {m} | " + " | ".join(cells) + " |")
            L.append("")
            ref = res["models"].get(DELTA_REF, {}).get("sets", {}).get(set_name)
            if ref:
                L += [f"Δ vs {DELTA_REF} by {title}: Δ contribution to mean CE (sums to Δ mean CE) / Δ top1", "",
                      "| model | Δ mean CE | " + " | ".join(labs) + " |", "|---|---|" + "---|" * len(labs)]
                for m in ms:
                    d = res["models"][m]["sets"].get(set_name)
                    if not d or m == DELTA_REF or d["n_pos"] != ref["n_pos"]:
                        continue
                    cells = [f"{d[key][l]['contrib'] - ref[key][l]['contrib']:+.3f} / "
                             f"{d[key][l]['top1'] - ref[key][l]['top1']:+.3f}" if l in d[key] else "—" for l in labs]
                    L.append(f"| {m} | {d['ce'] - ref['ce']:+.3f} | " + " | ".join(cells) + " |")
                L.append("")
    for split in SAFIM_SPLITS:
        sn = f"safim/{split}"
        L += [f"### `{sn}`", "", "| model | CE | top1 | KL | first-line exact | whole exact | first tok top1 | end CE | "
              "measured pass (subset) |", "|---|---|---|---|---|---|---|---|---|"]
        for m in ms:
            d = res["models"][m]["sets"].get(sn)
            if not d:
                continue
            npass = f"{d['n_pass']}/{d['n_items']}" if "n_pass" in d else "—"
            L.append(f"| {m} | {_f(d['ce'])} | {_f(d['top1'])} | {_f(d['kl'])} | {_f(d['first_line_exact'])} | "
                     f"{_f(d['whole_exact'])} | {_f(d['first_tok_top1'])} | {_f(d['end_ce'])} | {npass} |")
        L.append("")
    spans = sorted({s for m in ms for s in res["models"][m]["sets"].get("val", {}).get("by_span", {})})
    L += ["### `val` by span kind (CE / top1)", "", "| model | " + " | ".join(spans) + " |",
          "|---|" + "---|" * len(spans)]
    for m in ms:
        d = res["models"][m]["sets"].get("val")
        if d:
            L.append(f"| {m} | " + " | ".join(f"{_f(d['by_span'][s]['ce'], 2)} / {_f(d['by_span'][s]['top1'], 2)}"
                                              if s in d["by_span"] else "—" for s in spans) + " |")
    L.append("")
    c = res["correlation"]
    L += ["### Model-level: proxy vs measured fast SAFIM (descriptive, few points)", "",
          "| proxy | " + " | ".join(c["models"]) + " | Pearson (all) | Spearman (all) | Spearman (students) |",
          "|---|" + "---|" * (len(c["models"]) + 3),
          "| **fast SAFIM** | " + " | ".join(_f(c["fast_safim"][m], 2) for m in c["models"]) + " | | | |"]
    for k, v in c["proxies"].items():
        L.append(f"| {k} | " + " | ".join(_f(v["values"][m]) for m in c["models"]) +
                 f" | {_f(v['pearson_all'], 2)} | {_f(v['spearman_all'], 2)} | {_f(v['spearman_students'], 2)} |")
    L.append("")
    L += ["### Item-level: AUC of each TF proxy for the item's measured SAFIM pass (same model, `safim` subset)", "",
          "| model | passes | " + " | ".join(PROXIES) + " |", "|---|---|" + "---|" * len(PROXIES)]
    for m in ms:
        d = res["models"][m]["sets"].get("safim", {})
        if "auc" in d:
            L.append(f"| {m} | {d['n_pass']}/{d['n_items']} | " + " | ".join(_f(d["auc"][k], 2) for k in PROXIES) + " |")
    L += ["", "Pass rate given the TF proxy (1 / 0):", "", "| model | first_line_exact | whole_exact | first_tok_top1 |",
          "|---|---|---|---|"]
    for m in ms:
        d = res["models"][m]["sets"].get("safim", {})
        if "pass_given" in d:
            L.append(f"| {m} | " + " | ".join(f"{_f(d['pass_given'][k]['1'], 2)} / {_f(d['pass_given'][k]['0'], 2)}"
                                              for k in ("first_line_exact", "whole_exact", "first_tok_top1")) + " |")
    L += ["", "TF vs the saved greedy generations (`safim` subset): share whose raw output starts with the TF-correct "
          "gold prefix; empty outputs vs TF first-token argmax in the EOG set", "",
          "| model | TF prefix in generation | empty generation | TF first argmax EOG | agree |", "|---|---|---|---|---|"]
    for m in ms:
        g = res["models"][m]["sets"].get("safim", {}).get("gen_check")
        if g:
            L.append(f"| {m} | {_f(g['tf_prefix_in_generation'])} | {_f(g['empty_generation'])} | "
                     f"{_f(g['tf_first_argmax_eog'])} | {_f(g['empty_agree'])} |")
    L.append("")
    return "\n".join(L)


def cmd_report(args: argparse.Namespace) -> None:
    models = [m for m in MODELS] + sorted(p.stem for p in SCORES.glob("*.jsonl") if p.stem not in MODELS)
    res = analyze(models)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "tables.md").write_text(tables(res))
    print(f"wrote {OUT / 'summary.json'} and {OUT / 'tables.md'}", flush=True)


def screen_metrics(items: list[dict], s: dict[str, dict]) -> dict[str, Any]:
    """Screen metrics on the SAFIM items: pooled TF top1 (the screen), first-token top1, prefix run, mean CE,
    plus the per-item (correct, n) counts the paired bootstrap needs."""
    ok = [np.array(s[it["id"]]["argmax"]) == np.array(it["targets"]) for it in items]
    ce = np.concatenate([s[it["id"]]["ce"] for it in items])
    ip = [item_proxies(it, s[it["id"]]) for it in items]
    return {"top1": float(np.concatenate(ok).mean()), "first_tok_top1": float(np.mean([o[0] for o in ok])),
            "first_content_top1": float(np.mean([p["first_content_top1"] for p in ip])),
            "prefix_run": float(np.mean([p["prefix_run"] for p in ip])), "ce": float(ce.mean()),
            "_counts": np.array([[o.sum(), len(o)] for o in ok], dtype=float)}


def paired_top1_ci(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Pooled-top1 difference a − b over the same items, with a 95% item-bootstrap interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    da = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    db = b[idx, 0].sum(1) / b[idx, 1].sum(1)
    d = da - db
    point = a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()
    return float(point), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cmd_screen(args: argparse.Namespace) -> None:
    """Score one export on the SAFIM items only; print its screen metrics next to every model scored on all of
    them, and its pooled-top1 difference to the E10 references with a paired item-bootstrap 95% interval."""
    path = REPO_ROOT / args.path
    name = args.name or f"screen-{path.parent.parent.name}-{path.name}"
    score_model(name, path, False, ("safim",), args.threads)
    items = load_items(("safim",))
    scored = {p.stem: _load_scores(p.stem) for p in sorted(SCORES.glob("*.jsonl"))}
    rows = {m: screen_metrics(items, s) for m, s in scored.items() if all(it["id"] in s for it in items)}
    print(f"{'model':<16}{'top1':>8}{'first1':>8}{'content1':>9}{'prefix':>8}{'CE':>8}{'SAFIM':>8}")
    for m, r in rows.items():
        fs = _fast_safim(m)
        print(f"{m:<16}{r['top1']:8.4f}{r['first_tok_top1']:8.4f}{r['first_content_top1']:9.4f}{r['prefix_run']:8.4f}"
              f"{r['ce']:8.4f}{'' if fs is None else f'{fs:8.2f}'}")
    rec = {"export": args.path, "name": name, **{k: v for k, v in rows[name].items() if not k.startswith("_")}}
    for ref in ("e10-300M", "e10-600M"):
        if ref in rows:
            d, lo, hi = paired_top1_ci(rows[name]["_counts"], rows[ref]["_counts"])
            rec[f"d_top1_vs_{ref}"] = [d, lo, hi]
            print(f"Δ top1 {name} − {ref}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    with (OUT / "screen.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("score")
    p.add_argument("--name", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--hf", action="store_true", help="plain Hugging Face model (the teacher)")
    p.add_argument("--sets", nargs="+", default=["safim", "val"])
    p.add_argument("--threads", type=int, default=4)
    sub.add_parser("report")
    p = sub.add_parser("screen")
    p.add_argument("--path", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    {"build": cmd_build, "score": cmd_score, "report": cmd_report, "screen": cmd_screen}[a.cmd](a)


if __name__ == "__main__":
    main()
