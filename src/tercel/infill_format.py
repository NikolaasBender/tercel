"""llama.vscode `/infill` requests and llama-server's `/infill` prompt, reproduced exactly (contract C4).

Two halves:

* **Client** (`cursor_context`, `vscode_request`, `pick_chunk_lines`, `postprocess_suggestion`): what
  llama.vscode sends and how it post-processes the answer. Ported from ggml-org/llama.vscode
  `src/completion.ts`, `src/llama-server.ts`, `src/extra-context.ts`, `src/utils.ts` at
  `LLAMA_VSCODE_SHA` (v0.0.82), with the effective `package.json` setting defaults.
* **Server** (`render_infill`, `assemble_infill`): the token ids llama-server evaluates for an
  `/infill` body. Ported from `format_prompt_infill` in `tools/server/server-common.cpp` and
  `post_infill` in `tools/server/server-context.cpp` at `LLAMA_CPP_SHA`.

The server prompt depends on server flags (`-b`, `-c`, `-n`, `--spm-infill`), not only on the
request; `ServerConfig` carries them. Its defaults are the `--fim-qwen-*-default` presets that
llama.vscode's docs use. See docs/infill-format.md.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Sequence

LLAMA_VSCODE_SHA = "83f2c0262e764756e1fc57100914fb364e89ebb4"  # v0.0.82
LLAMA_CPP_SHA = "6a72ead8115d17ffe8d37bd32d49cd1135548f96"

# VS Code's text model breaks lines on CRLF, CR and LF only (unlike str.splitlines).
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
# JavaScript String.prototype.trim/trimStart whitespace (WhiteSpace + LineTerminator).
_JS_WS = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_ONLY_SPACES_TABS = re.compile(r"[ \t]*")
_SUGGESTION_SPLIT = re.compile(r"\r?\n")


def js_len(s: str) -> int:
    """String length in UTF-16 code units, as JavaScript's `.length` counts it."""
    return len(s.encode("utf-16-le")) // 2


def js_trim(s: str) -> str:
    return s.strip(_JS_WS)


def split_lines(text: str) -> list[str]:
    """`document.lineAt(i).text` for every line of `text` (a trailing break yields a last empty line)."""
    return _LINE_BREAK.split(text)


@dataclass(frozen=True)
class VscodeConfig:
    """Effective llama.vscode settings (package.json defaults at LLAMA_VSCODE_SHA)."""

    n_prefix: int = 256
    n_suffix: int = 64
    n_predict: int = 128
    t_max_prompt_ms: int = 500
    t_max_predict_ms: int = 500  # package.json default; the class field's 2500 is overwritten on load
    max_line_suffix: int = 8
    max_parallel_completions: int = 3  # sent as n_cmpl
    ring_n_chunks: int = 16
    ring_chunk_size: int = 64
    ring_scope: int = 1024
    top_k: int = 40
    top_p: float = 0.99
    samplers: tuple[str, ...] = ("top_k", "top_p", "infill")


@dataclass(frozen=True)
class ServerConfig:
    """llama-server flags that shape the `/infill` prompt.

    Defaults: `--fim-qwen-*-default` presets (`-b 1024 -ub 1024 -c 0`), where `-c 0` resolves to the
    model's 32,768-token training context and the default unified KV cache gives each slot all of it.
    `n_predict` is the server-wide `-n` (default -1), not the request's `n_predict`.
    """

    n_batch: int = 1024
    n_ctx: int = 32768  # slot context (`meta->slot_n_ctx`; reported as n_ctx by GET /props)
    n_predict: int = -1
    spm_infill: bool = False
    add_bos: bool = False  # llama_vocab_get_add_bos; false for Qwen2.5-Coder


# --------------------------------------------------------------------------------------------
# Client side (llama.vscode)
# --------------------------------------------------------------------------------------------


@dataclass
class CursorContext:
    """Everything llama.vscode derives from the document and cursor before calling the server."""

    lines: list[str]  # the whole document, VS Code lines
    line: int  # cursor line (0-based)
    character: int  # cursor column in Python characters
    line_prefix: str
    line_suffix: str
    input_prefix: str
    input_suffix: str
    prompt: str
    n_indent: int  # UTF-16 units of leading whitespace on the cursor line
    spaces_to_remove: int
    auto_trigger_ok: bool  # False: an automatic trigger returns before any request (line rest too long)


def cursor_context(text_before_cursor: str, text_after_cursor: str, cfg: VscodeConfig = VscodeConfig()) -> CursorContext:
    """Mirror `Completion.getCompletionItems` up to the server call.

    The cursor sits between the two strings. CR and CRLF become line breaks like VS Code's model;
    a cursor between the CR and LF of one CRLF is moved after it (VS Code cannot place it there).
    """
    before, after = text_before_cursor, text_after_cursor
    if before.endswith("\r") and after.startswith("\n"):
        after = after[1:]
    before_lines = split_lines(before)
    after_lines = split_lines(after)
    lines = before_lines[:-1] + [before_lines[-1] + after_lines[0]] + after_lines[1:]
    line = len(before_lines) - 1
    character = len(before_lines[-1])

    line_text = lines[line]
    line_prefix = line_text[:character]
    line_suffix = line_text[character:]
    start = max(0, line - cfg.n_prefix)
    prefix_lines = lines[start:line]
    end = min(len(lines) - 1, line + cfg.n_suffix)
    suffix_lines = lines[line + 1 : end + 1]
    n_indent = js_len(line_text) - js_len(line_text.lstrip(_JS_WS))

    prompt = line_prefix
    spaces_to_remove = 0
    if _ONLY_SPACES_TABS.fullmatch(prompt):
        prompt = ""
        spaces_to_remove = js_len(line_prefix)

    return CursorContext(
        lines=lines,
        line=line,
        character=character,
        line_prefix=line_prefix,
        line_suffix=line_suffix,
        input_prefix="\n".join(prefix_lines) + "\n",
        input_suffix=line_suffix + "\n" + "\n".join(suffix_lines) + "\n",
        prompt=prompt,
        n_indent=n_indent,
        spaces_to_remove=spaces_to_remove,
        auto_trigger_ok=js_len(line_suffix) <= cfg.max_line_suffix,
    )


def make_chunk(text: str, filename: str, time_ms: int = 0) -> dict:
    """A ring-buffer chunk exactly as llama.vscode builds it (`{text, time, filename}`)."""
    return {"text": text, "time": time_ms, "filename": filename}


def _normalize_chunks(extra_chunks: Sequence[dict] | None) -> list[dict]:
    out = []
    for ch in extra_chunks or []:
        out.append(make_chunk(ch["text"], ch.get("filename", ""), ch.get("time", 0)))
    return out


def vscode_request(
    text_before_cursor: str,
    text_after_cursor: str,
    extra_chunks: Sequence[dict] | None = None,
    *,
    cfg: VscodeConfig = VscodeConfig(),
    greedy: bool = False,
    time_limits: bool = True,
    model: str = "",
    **overrides: Any,
) -> dict:
    """The JSON body llama.vscode POSTs to `/infill` (`createRequestPayload(false, ...)`).

    Key order matches the extension's object literal. `greedy=True` replaces the sampler settings
    with argmax decoding (temperature 0, top_k 1, samplers ["top_k"]) and drops `top_p` and `n_cmpl`.
    `time_limits=False` drops `t_max_prompt_ms`/`t_max_predict_ms`. `overrides` set or replace keys
    last (a value of None deletes the key).
    """
    ctx = cursor_context(text_before_cursor, text_after_cursor, cfg)
    return request_from_context(ctx, extra_chunks, cfg=cfg, greedy=greedy, time_limits=time_limits, model=model, **overrides)


def request_from_context(
    ctx: CursorContext,
    extra_chunks: Sequence[dict] | None = None,
    *,
    cfg: VscodeConfig = VscodeConfig(),
    greedy: bool = False,
    time_limits: bool = True,
    model: str = "",
    **overrides: Any,
) -> dict:
    body: dict[str, Any] = {
        "id_slot": 0,
        "input_prefix": ctx.input_prefix,
        "input_suffix": ctx.input_suffix,
        "input_extra": _normalize_chunks(extra_chunks),
        "prompt": ctx.prompt,
        "n_predict": cfg.n_predict,
        "n_cmpl": cfg.max_parallel_completions,
        "top_k": cfg.top_k,
        "top_p": cfg.top_p,
        "stream": False,
        "samplers": list(cfg.samplers),
        "cache_prompt": True,
    }
    if ctx.n_indent:
        body["n_indent"] = ctx.n_indent
    body["t_max_prompt_ms"] = cfg.t_max_prompt_ms
    body["t_max_predict_ms"] = cfg.t_max_predict_ms
    if model.strip():
        body["model"] = model
    if greedy:
        del body["n_cmpl"], body["top_p"]
        body["top_k"] = 1
        body["temperature"] = 0.0
        body["samplers"] = ["top_k"]
    if not time_limits:
        del body["t_max_prompt_ms"], body["t_max_predict_ms"]
    for k, v in overrides.items():
        if v is None:
            body.pop(k, None)
        else:
            body[k] = v
    return body


def pick_chunk_lines(lines: Sequence[str], rng, cfg: VscodeConfig = VscodeConfig()) -> list[str] | None:
    """`ExtraContext.pickChunk` line selection (no eviction): None if fewer than 3 lines, the whole
    list if shorter than `ring_chunk_size - 1`, else a random `ring_chunk_size / 2`-line slice.
    `rng.random()` stands in for `Math.random()`."""
    if cfg.ring_n_chunks <= 0 or len(lines) < 3:
        return None
    if len(lines) + 1 < cfg.ring_chunk_size:
        return list(lines)
    half = cfg.ring_chunk_size / 2
    start = math.floor(rng.random() * max(0, len(lines) - half + 1))
    end = int(min(start + half, len(lines)))
    return list(lines[start:end])


def chunk_text(lines: Sequence[str]) -> str:
    return "\n".join(lines) + "\n"


def completions_from_response(resp: Any) -> list[str]:
    """`getComplFromContent`: one content string, or the distinct contents of an n_cmpl array."""
    if isinstance(resp, dict) and "content" in resp:
        return [resp.get("content") or ""]
    if isinstance(resp, list) and resp:
        seen: dict[str, None] = {}
        for c in resp:
            seen.setdefault(c.get("content") or "", None)
        return list(seen)
    return []


def _should_discard(sl: list[str], ctx: CursorContext) -> bool:
    lines, line = ctx.lines, ctx.line
    n = len(lines)
    if len(sl) == 0:
        return True
    if len(sl) == 1 and js_trim(sl[0]) == "":
        return True
    if line == n - 1:
        return False
    if (
        len(sl) > 1
        and len(sl) <= n - line
        and (js_trim(sl[0]) == "" or js_trim(sl[0]) == js_trim(ctx.line_suffix))
        and all(v == lines[line + 1 + i] for i, v in enumerate(sl[1:]))
    ):
        return True
    if len(sl) == 1 and sl[0] == ctx.line_suffix:
        return True
    first = line + 1
    while first < n and js_trim(lines[first]) == "":
        first += 1
    if first >= n:
        return False
    if ctx.line_prefix + sl[0] == lines[first]:
        if len(sl) > n - first:
            return False
        if len(sl) == 1:
            return True
        if len(sl) == 2 and first + 1 < n and sl[1] == lines[first + 1][: len(sl[1])]:
            return True
        if len(sl) > 2 and all(first + 1 + i < n and v == lines[first + 1 + i] for i, v in enumerate(sl[1:])):
            return True
    return False


def postprocess_suggestion(content: str, ctx: CursorContext) -> str | None:
    """What llama.vscode would show for one completion string, or None if it discards it.

    removeTrailingNewLines -> shouldDiscardSuggestion -> updateSuggestion -> removeLeadingSpaces.
    (Note: the extension's `document.lineAt` throws past the last line in two corner cases of
    shouldDiscardSuggestion; this port treats those lines as not matching.)
    """
    sl = _SUGGESTION_SPLIT.split(content)
    while sl and js_trim(sl[-1]) == "":
        sl.pop()
    if _should_discard(sl, ctx):
        return None
    if js_trim(ctx.line_suffix) != "":
        if sl[0].endswith(ctx.line_suffix):
            out = sl[0][: len(sl[0]) - len(ctx.line_suffix)] if ctx.line_suffix else sl[0]
        elif len(sl) > 1:
            out = sl[0]
        else:
            out = "\n".join(sl)
    else:
        out = "\n".join(sl)
    i = 0
    while i < len(out) and i < ctx.spaces_to_remove and out[i] in " \t":
        i += 1
    return out[i:]


# --------------------------------------------------------------------------------------------
# Server side (llama-server format_prompt_infill)
# --------------------------------------------------------------------------------------------

QWEN_SPECIAL = {
    "eos": "<|endoftext|>",
    "fim_pre": "<|fim_prefix|>",
    "fim_mid": "<|fim_middle|>",
    "fim_suf": "<|fim_suffix|>",
    "fim_pad": "<|fim_pad|>",
    "fim_rep": "<|repo_name|>",
    "fim_sep": "<|file_sep|>",
}


def _looks_control(content: str) -> bool:
    """`does_token_look_special` from llama.cpp's converter (conversion/base.py at LLAMA_CPP_SHA):
    such added tokens become CONTROL in the GGUF even when the HF tokenizer marks them non-special."""
    return (
        content in ("<pad>", "<mask>", "<2mass>", "[@BOS@]")
        or (content.startswith("<|") and content.endswith("|>"))
        or (content.startswith("<｜") and content.endswith("｜>"))
        or (content.startswith("<unused") and content.endswith(">"))
    )


class InfillTokenizer:
    """Tokenizes like llama.cpp's `common_tokenize(vocab, text, add_special=false, parse_special=...)`
    for Qwen2.5-Coder, on top of a Hugging Face fast tokenizer.

    `raw()` is parse_special=false: CONTROL tokens written as text are split into ordinary tokens,
    while USER_DEFINED added tokens (`<tool_call>`, `</tool_call>`) still match, as in llama.cpp.
    Qwen2.5-Coder's HF tokenizer marks the FIM/repo tokens as non-special added tokens, so plain HF
    tokenization would turn a literal "<|fim_prefix|>" in source code into the FIM token; the GGUF
    marks them CONTROL (converter rule `_looks_control`), so they are re-marked special here.
    The HF tokenizer also NFC-normalizes its input; llama.cpp's BPE tokenizer does not (checked
    against llama-server `/tokenize` at LLAMA_CPP_SHA: U+2000 stays U+2000, "e" + U+0301 stays two
    code points), so the normalizer is removed from both copies.
    `parsed()` is parse_special=true (every added token matches).
    """

    def __init__(self, hf_tokenizer):
        import copy

        from tokenizers import AddedToken

        backend = hf_tokenizer.backend_tokenizer if hasattr(hf_tokenizer, "backend_tokenizer") else hf_tokenizer
        self._parsed = copy.deepcopy(backend)
        self._raw = copy.deepcopy(backend)
        control = [
            AddedToken(a.content, special=True, normalized=a.normalized, lstrip=a.lstrip, rstrip=a.rstrip, single_word=a.single_word)
            for a in backend.get_added_tokens_decoder().values()
            if not a.special and _looks_control(a.content)
        ]
        self._raw.add_special_tokens(control)
        self._raw.encode_special_tokens = True
        self._parsed.encode_special_tokens = False
        self._raw.normalizer = None
        self._parsed.normalizer = None
        self.ids = {k: self._parsed.token_to_id(v) for k, v in QWEN_SPECIAL.items()}
        missing = [k for k, v in self.ids.items() if v is None]
        if missing:
            raise ValueError(f"tokenizer lacks FIM tokens: {missing}")
        if self._raw.get_vocab_size() != backend.get_vocab_size():
            raise AssertionError("re-marking control tokens changed the vocabulary")

    @classmethod
    def from_pretrained(cls, name: str = "Qwen/Qwen2.5-Coder-0.5B", revision: str | None = None):
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(name, revision=revision))

    def raw(self, text: str) -> list[int]:
        return self._raw.encode(text, add_special_tokens=False).ids if text else []

    def raw_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self._raw.encode_batch(list(texts), add_special_tokens=False)]

    def parsed(self, text: str) -> list[int]:
        return self._parsed.encode(text, add_special_tokens=False).ids if text else []

    def decode(self, ids: Sequence[int]) -> str:
        return self._parsed.decode(list(ids), skip_special_tokens=False)

    @cached_property
    def repo_tokens(self) -> list[int]:
        return self.raw("myproject\n")

    @cached_property
    def current_file_tokens(self) -> list[int]:
        return self.raw("filename\n")


def _tokenize_mixed(tok: InfillTokenizer, value: Any) -> list[int]:
    """`tokenize_mixed(vocab, value, add_special=false, parse_special=false)`."""
    if isinstance(value, str):
        return tok.raw(value)
    out: list[int] = []
    for v in value:
        out.extend(tok.raw(v) if isinstance(v, str) else [int(v)])
    return out


@dataclass
class InfillParts:
    """Token-level pieces after server truncation, with their spans in the final prompt."""

    tokens: list[int]
    extra: tuple[int, int]  # [start, end) of the kept extra-context tokens
    prefix: tuple[int, int]  # FIM_PRE + kept prefix + prompt tokens (PSM order unless spm)
    suffix: tuple[int, int]  # FIM_SUF + kept suffix
    n_prefix_dropped: int = 0
    n_suffix_dropped: int = 0
    n_extra_dropped: int = 0
    n_prompt: int = 0


def build_extra_tokens(tok: InfillTokenizer, chunks: Sequence[tuple[list[int], list[int]]]) -> list[int]:
    """[FIM_REP]myproject\\n ([FIM_SEP]<filename>\\n<text>)* [FIM_SEP]filename\\n, from pre-tokenized
    (filename+"\\n", text) pairs."""
    ids = tok.ids
    extra = [ids["fim_rep"], *tok.repo_tokens]
    for fn_toks, text_toks in chunks:
        extra.append(ids["fim_sep"])
        extra.extend(fn_toks)
        extra.extend(text_toks)
    extra.append(ids["fim_sep"])
    extra.extend(tok.current_file_tokens)
    return extra


def assemble_infill(
    tok: InfillTokenizer,
    prefix: list[int],
    suffix: list[int],
    prompt: list[int],
    extra: list[int],
    server: ServerConfig = ServerConfig(),
) -> InfillParts:
    """The truncation and layout half of `format_prompt_infill`, on token ids."""
    ids = tok.ids
    nb4 = server.n_batch // 4  # C++ integer division
    n_prefix_take = min(len(prefix), 3 * nb4)
    n_suffix_take = min(len(suffix), max(0, nb4 - (2 + len(prompt))))
    n_extra_take = min(max(0, server.n_ctx - server.n_batch - 2 * server.n_predict), len(extra))

    kept_prefix = prefix[len(prefix) - n_prefix_take :]
    kept_suffix = suffix[:n_suffix_take]
    pre = [ids["fim_pre"], *kept_prefix, *prompt]
    suf = [ids["fim_suf"], *kept_suffix]
    first, second = (suf, pre) if server.spm_infill else (pre, suf)
    head: list[int] = []
    if server.add_bos:
        raise NotImplementedError("add_bos vocabularies are not used in tercel")
    kept_extra = extra[len(extra) - n_extra_take :]
    tokens = kept_extra + head + first + second + [ids["fim_mid"]]
    e = len(kept_extra)
    a = (e, e + len(first))
    b = (a[1], a[1] + len(second))
    pre_span, suf_span = (b, a) if server.spm_infill else (a, b)
    return InfillParts(
        tokens=tokens,
        extra=(0, e),
        prefix=pre_span,
        suffix=suf_span,
        n_prefix_dropped=len(prefix) - n_prefix_take,
        n_suffix_dropped=len(suffix) - n_suffix_take,
        n_extra_dropped=len(extra) - n_extra_take,
        n_prompt=len(prompt),
    )


def render_infill_parts(request: dict, tok: InfillTokenizer, server: ServerConfig = ServerConfig()) -> InfillParts:
    from typing import cast

    prefix = _tokenize_mixed(tok, request["input_prefix"])
    suffix = _tokenize_mixed(tok, request["input_suffix"])
    prompt = tok.parsed(cast(str, request.get("prompt", "")))
    chunks = []
    for ch in request.get("input_extra", []) or []:
        text = ch.get("text", "")
        fn = ch.get("filename", "tmp")
        chunks.append((tok.raw(fn + "\n"), tok.raw(text)))
    extra = build_extra_tokens(tok, chunks)
    return assemble_infill(tok, prefix, suffix, prompt, extra, server)


def render_infill(request: dict, tokenizer, server: ServerConfig = ServerConfig()) -> list[int]:
    """Token ids llama-server evaluates for this `/infill` body (FIM-capable vocab with repo tokens).

    `tokenizer` is an `InfillTokenizer` or a Hugging Face tokenizer for Qwen2.5-Coder.
    """
    tok = tokenizer if isinstance(tokenizer, InfillTokenizer) else InfillTokenizer(tokenizer)
    return render_infill_parts(request, tok, server).tokens


__all__ = [
    "LLAMA_CPP_SHA",
    "LLAMA_VSCODE_SHA",
    "CursorContext",
    "InfillParts",
    "InfillTokenizer",
    "ServerConfig",
    "VscodeConfig",
    "assemble_infill",
    "build_extra_tokens",
    "chunk_text",
    "completions_from_response",
    "cursor_context",
    "js_len",
    "make_chunk",
    "pick_chunk_lines",
    "postprocess_suggestion",
    "render_infill",
    "render_infill_parts",
    "request_from_context",
    "split_lines",
    "vscode_request",
]
