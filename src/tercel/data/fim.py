"""FIM example construction: AST / random / abstain spans, formatted as llama.vscode + llama-server
`/infill` prompts (contract C4), with a loss mask over the middle and the end token.

Span sampling follows AST-FIM (Gong et al., arXiv 2506.00204, Sec. 3.3); its reference code
(github.com/gonglinyuan/ast_fim) was not available, so this is a re-implementation from the text:

* Single-node masking: one named tree-sitter node, sampled with probability proportional to its
  byte length (keyword/punctuation leaves are unnamed and so excluded).
* Aligned-span masking: a random byte span; the lowest node containing it; the contiguous run of
  that node's children with the largest IoU against the random span.

Deviations, all for the editor setting: middles are capped (`max_middle_bytes` while sampling,
`max_middle_tokens` after tokenizing) because llama.vscode stops generation at n_predict=128; the
random span length is log-uniform so short completions dominate; the root node is never masked.

The example the model sees is exactly what llama-server builds for the editor request a user
would send with the cursor at the start of the middle and the middle not yet typed:
`cursor_context(before, after)` -> `assemble_infill(...)`, then `middle + <|endoftext|>`.
When the cursor line's prefix is only whitespace, llama.vscode sends prompt="" and strips that
many spaces from the answer, so the target then starts with that whitespace.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence

from tercel.infill_format import (
    InfillTokenizer,
    ServerConfig,
    VscodeConfig,
    assemble_infill,
    build_extra_tokens,
    chunk_text,
    cursor_context,
    pick_chunk_lines,
    split_lines,
)

TS_LANG = {
    "python": "python",
    "typescript": "typescript",
    "cpp": "cpp",
    "java": "java",
    "javascript": "javascript",
    "c-sharp": "csharp",
    "c": "c",
    "go": "go",
    "rust": "rust",
    "shell": "bash",
    "tsx": "tsx",  # .tsx files inside The Stack's typescript subset
}

# flags written next to every token
LOSS = 1  # trained on in the default (middle-only for FIM) objective
REAL = 2  # not padding; "all tokens" objective (E09) = every REAL token
DOC_START = 4  # first token of an example (attention/position reset point)


@dataclass(frozen=True)
class FimConfig:
    fim_rate: float = 0.9
    abstain_rate: float = 0.07  # share of FIM examples
    random_span_rate: float = 0.3  # share of non-abstain FIM examples
    single_node_share: float = 0.5  # within AST spans (AST-FIM: equal mix)
    spm_rate: float = 0.05  # share of FIM examples in SPM order
    max_middle_bytes: int = 1024
    max_middle_tokens: int = 256
    seq_len: int = 4096
    # ring-buffer size, N = VscodeConfig.ring_n_chunks: P(0 chunks), P(1..N/2 uniform), P(N/2+1..N uniform)
    p_no_chunks: float = 0.10
    p_few_chunks: float = 0.30
    p_same_file_chunk: float = 0.35  # a chunk comes from the current file's far regions
    abstain_line_end_share: float = 0.7  # rest: before a short closing remainder
    # v2 (D043/D044): non-abstain rows at abstain-shaped cursors, and trailing-whitespace variants.
    # All 0/False reproduces the v1 data bit for bit (no extra RNG draws, no extra metadata).
    nextline_rate: float = 0.0  # share of non-abstain FIM examples whose middle is the next line(s)
    nextline_block_share: float = 0.5  # within those: block header whose body is removed (rest: finished line + next statements)
    # trailing whitespace before the cursor, per label; set so that both labels get about as many
    # whitespace rows (there are more abstain rows than next-line rows)
    ws_abstain_rate: float = 0.0  # abstain rows (line end, before closers)
    ws_nextline_rate: float = 0.0  # next-line rows
    site_meta: bool = False  # record site / middle_nl / ws_added in the shard index


@dataclass
class FileRec:
    lang: str
    repo: str
    path: str
    text: str  # line endings normalized to "\n"
    src: str = ""  # provenance pointer (parquet file:row)


@dataclass
class Example:
    tokens: list[int]
    loss_start: int  # tokens[loss_start:] are middle + end token (FIM); 0 for L2R
    meta: dict = field(default_factory=dict)


_CRLF = re.compile(r"\r\n?")


def normalize_newlines(text: str) -> str:
    return _CRLF.sub("\n", text)


# --------------------------------------------------------------------------------------------
# Span samplers (byte offsets on utf-8, converted to str offsets)
# --------------------------------------------------------------------------------------------


class _Doc:
    def __init__(self, text: str):
        self.text = text
        self.b = text.encode("utf-8")
        self.ascii = len(self.b) == len(text)

    def c(self, byte_off: int) -> int:
        return byte_off if self.ascii else len(self.b[:byte_off].decode("utf-8", "ignore"))


_PARSERS: dict[str, object] = {}


def _parser(lang: str):
    p = _PARSERS.get(lang)
    if p is None:
        import tree_sitter
        import tree_sitter_language_pack as tslp

        p = tree_sitter.Parser(tslp.get_language(TS_LANG[lang]))
        _PARSERS[lang] = p
    return p


def _log_uniform_len(rng, max_len: int) -> int:
    return max(1, min(max_len, int(math.exp(rng.random() * math.log(max_len + 1)))))


def _named_nodes(root, max_bytes: int):
    out = []
    cur = root.walk()
    stack_done = False
    while not stack_done:
        n = cur.node
        size = n.end_byte - n.start_byte
        if n is not None and n.is_named and n.id != root.id and 0 < size <= max_bytes and not n.is_missing and n.type != "ERROR":
            out.append((n.start_byte, n.end_byte, size))
        if size > 0 and cur.goto_first_child():
            continue
        while not cur.goto_next_sibling():
            if not cur.goto_parent():
                stack_done = True
                break
    return out


def sample_ast_span(doc: _Doc, lang: str, rng, cfg: FimConfig, tree=None) -> tuple[int, int, str] | None:
    if lang not in TS_LANG:
        return None
    if tree is None:
        tree = _parser(lang).parse(doc.b)
    root = tree.root_node
    if rng.random() < cfg.single_node_share:
        nodes = _named_nodes(root, cfg.max_middle_bytes)
        nodes = [x for x in nodes if doc.b[x[0] : x[1]].strip()]
        if not nodes:
            return None
        total = sum(x[2] for x in nodes)
        r = rng.random() * total
        acc = 0
        for s, e, size in nodes:
            acc += size
            if acc >= r:
                return doc.c(s), doc.c(e), "ast_single"
        s, e, _ = nodes[-1]
        return doc.c(s), doc.c(e), "ast_single"
    # aligned span
    n = len(doc.b)
    if n == 0:
        return None
    ln = _log_uniform_len(rng, min(cfg.max_middle_bytes, n))
    s = rng.randrange(0, n - ln + 1)
    e = s + ln
    node = root.descendant_for_byte_range(s, e)
    while node is not None and node.child_count == 0 and node.parent is not None and node.end_byte - node.start_byte < 1:
        node = node.parent
    if node is None:
        return None
    kids = [(k.start_byte, k.end_byte) for k in node.children] if node.child_count else [(node.start_byte, node.end_byte)]
    over = [i for i, (a, b) in enumerate(kids) if a < e and b > s]
    if not over:
        # span fell in whitespace between children: nearest child
        dist = [min(abs(a - e), abs(b - s)) for a, b in kids]
        over = [min(range(len(kids)), key=dist.__getitem__)]
    best = None
    for ii, i in enumerate(over):
        for j in over[ii:]:
            a, b = kids[i][0], kids[j][1]
            inter = max(0, min(b, e) - max(a, s))
            union = max(b, e) - min(a, s)
            iou = inter / union if union else 0.0
            if best is None or iou > best[0]:
                best = (iou, a, b)
    _, a, b = best
    if b - a > cfg.max_middle_bytes or b <= a or not doc.b[a:b].strip():
        return None
    return doc.c(a), doc.c(b), "ast_aligned"


def sample_random_span(text: str, rng, cfg: FimConfig) -> tuple[int, int, str] | None:
    n = len(text)
    if n == 0:
        return None
    ln = _log_uniform_len(rng, min(cfg.max_middle_bytes, n))
    a = rng.randrange(0, n - ln + 1)
    return a, a + ln, "random"


_CLOSING = re.compile(r"[\)\]\}\;\:,'\"`>]{1,8}$")


def sample_abstain_cursor(text: str, rng, cfg: FimConfig) -> tuple[int, int, str] | None:
    """A cursor in complete code where llama.vscode would auto-trigger and the right answer is
    nothing: (a) end of a non-blank line that has a non-blank line after it, or (b) mid-line just
    before a short closing remainder such as `)`, `);`, `]:`. The line prefix is never whitespace
    only, so the target is exactly the end token."""
    lines = text.split("\n")
    starts = [0]
    for ln in lines[:-1]:
        starts.append(starts[-1] + len(ln) + 1)
    nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(nonblank) < 2:
        return None
    last_nonblank = nonblank[-1]
    if rng.random() < cfg.abstain_line_end_share:
        cands = [i for i in nonblank if i < last_nonblank]
        i = rng.choice(cands)
        pos = starts[i] + len(lines[i])
        return pos, pos, "abstain_line_end"
    cands = []
    for i in nonblank:
        ln = lines[i].rstrip()
        m = _CLOSING.search(ln)
        if m and m.start() > 0 and ln[: m.start()].strip():
            cands.append((i, m.start()))
    if not cands:
        i = rng.choice([i for i in nonblank if i < last_nonblank])
        pos = starts[i] + len(lines[i])
        return pos, pos, "abstain_line_end"
    i, col = rng.choice(cands)
    pos = starts[i] + col
    return pos, pos, "abstain_closing"


_CLOSERS_ONLY = re.compile(r"^[\s)\]}>;:,'\"`]*$")


def site_kind(prompt: str, rest: str) -> str | None:
    """E18's one-line SITE rule (src/tercel/eval/e18.py): a cursor where llama.vscode auto-triggers
    and the code may look complete. Non-empty prompt (line prefix not whitespace-only), the rest of
    the line empty ("eol") or closers only ("close"), and the character before the cursor is not a
    space, an opener or an operator."""
    if not prompt:
        return None
    p = prompt[-1]
    if not (p.isalnum() or p == "_" or p in ")]}>;:,'\"`"):
        return None
    if rest.strip() == "":
        return "eol"
    return "close" if _CLOSERS_ONLY.match(rest) else None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _lines_starts(text: str) -> tuple[list[str], list[int]]:
    lines = text.split("\n")
    starts = [0]
    for ln in lines[:-1]:
        starts.append(starts[-1] + len(ln) + 1)
    return lines, starts


_HEADER_END = (":", "{")
# cursors that sit at a finished line's end or before closers: both labels (silence and a real
# completion) get trailing-whitespace variants, so whitespace before the cursor carries no label
_WS_KINDS = ("abstain_line_end", "abstain_closing", "nextline_eol", "nextline_block")


def sample_nextline_eol(text: str, rng, cfg: FimConfig) -> tuple[int, int, str] | None:
    """A real completion at an abstain-shaped cursor: the cursor at the end of a finished non-blank
    line (SITE "eol"; no trailing whitespace; not a block header), the middle the following whole
    statement(s), newline-initial with their real indentation, ending at a statement boundary (the
    next non-blank line is indented no deeper than the first middle line). Code follows the middle."""
    lines, starts = _lines_starts(text)
    nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(nonblank) < 3:
        return None
    last_nb = nonblank[-1]
    cands = [
        i for i in nonblank[:-2]
        if lines[i] == lines[i].rstrip() and not lines[i].endswith(_HEADER_END) and lines[i + 1].strip()
        and site_kind(lines[i], "") == "eol"
    ]
    for _ in range(8):
        if not cands:
            return None
        i = rng.choice(cands)
        k = i + 1
        base = _indent(lines[k])
        valid = []
        for j in range(k, min(k + 12, last_nb)):
            if not lines[j].strip():
                continue
            if j > k and _indent(lines[j]) < base:
                break
            if starts[j] + len(lines[j]) - (starts[i] + len(lines[i])) > cfg.max_middle_bytes:
                break
            n = next(t for t in range(j + 1, last_nb + 1) if lines[t].strip())
            if _indent(lines[n]) <= base:
                valid.append(j)
        if valid:
            j = valid[0] if rng.random() < 0.6 else rng.choice(valid)
            return starts[i] + len(lines[i]), starts[j] + len(lines[j]), "nextline_eol"
    return None


def sample_block_body(text: str, rng, cfg: FimConfig) -> tuple[int, int, str] | None:
    """A real completion right after a block header (a line ending in `:` or `{`) whose body was
    removed: cursor at the end of the header, middle the whole body (newline-initial, real
    indentation). The line that closes the block (dedent, `}`) stays in the suffix."""
    lines, starts = _lines_starts(text)
    nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
    cands = [i for i in nonblank[:-1] if lines[i] == lines[i].rstrip() and lines[i].endswith(_HEADER_END) and lines[i].strip() not in _HEADER_END]
    for _ in range(8):
        if not cands:
            return None
        i = rng.choice(cands)
        h = _indent(lines[i])
        last_body = None
        closed = False
        for t in range(i + 1, len(lines)):
            if not lines[t].strip():
                continue
            if _indent(lines[t]) > h:
                last_body = t
                continue
            closed = True
            break
        if last_body is None or not closed:
            continue
        a, b = starts[i] + len(lines[i]), starts[last_body] + len(lines[last_body])
        if b - a <= cfg.max_middle_bytes:
            return a, b, "nextline_block"
    return None


# --------------------------------------------------------------------------------------------
# Extra context (llama.vscode ring buffer)
# --------------------------------------------------------------------------------------------

_USERS = ("user", "dev", "alex", "sam", "me", "nick", "jdoe", "admin")


def workspace_root(rng, repo: str) -> tuple[str, str]:
    """An absolute workspace folder like VS Code's `document.fileName` would start with."""
    base = repo.split("/")[-1] or "project"
    u = rng.choice(_USERS)
    r = rng.random()
    if r < 0.7:
        return "linux", f"/home/{u}/{rng.choice(('projects', 'src', 'code', 'work', 'repos', 'git'))}/{base}/"
    if r < 0.9:
        return "mac", f"/Users/{u}/{rng.choice(('Projects', 'code', 'dev', 'src', 'Documents/GitHub'))}/{base}/"
    return "windows", f"c:\\Users\\{u}\\{rng.choice(('source\\repos', 'Projects', 'code'))}\\{base}\\"


def _join(root: str, path: str, flavor: str) -> str:
    return root + (path.replace("/", "\\") if flavor == "windows" else path)


def sample_chunks(
    rng,
    cur_lines: list[str],
    cur_line: int,
    cur_path: str,
    others: Sequence[FileRec],
    root: tuple[str, str],
    cfg: FimConfig,
    vcfg: VscodeConfig,
) -> tuple[list[dict], int]:
    """Up to ring_n_chunks chunks, oldest first. `cur_lines` is the current document as the user
    sees it (middle not typed yet). Returns (chunks, number taken from the current file)."""
    r = rng.random()
    if r < cfg.p_no_chunks:
        n = 0
    elif r < cfg.p_no_chunks + cfg.p_few_chunks:
        n = rng.randint(1, vcfg.ring_n_chunks // 2)
    else:
        n = rng.randint(vcfg.ring_n_chunks // 2 + 1, vcfg.ring_n_chunks)
    flavor, rootdir = root
    chunks: list[dict] = []
    seen: set[str] = set()
    n_same = 0
    L = cur_line
    last = len(cur_lines) - 1
    # far regions of the current file, as addFimContextChunks picks them (inclusive line ranges)
    same_regions = []
    if L - vcfg.n_prefix >= 0:
        same_regions.append((max(0, L - vcfg.ring_scope), max(0, L - vcfg.n_prefix)))
    if L + vcfg.n_suffix <= last:
        same_regions.append((min(last, L + vcfg.n_suffix), min(last, L + vcfg.n_suffix + vcfg.ring_chunk_size)))
    other_lines: dict[int, list[str]] = {}
    tries = 0
    while len(chunks) < n and tries < 4 * n + 4:
        tries += 1
        use_same = bool(same_regions) and (not others or rng.random() < cfg.p_same_file_chunk)
        if use_same:
            a, b = rng.choice(same_regions)
            lines = pick_chunk_lines(cur_lines[a : b + 1], rng, vcfg)
            fname = _join(rootdir, cur_path, flavor)
        elif others:
            k = rng.randrange(len(others))
            ol = other_lines.get(k)
            if ol is None:
                ol = other_lines[k] = split_lines(others[k].text)
            if rng.random() < 0.5:  # pickChunkAroundCursor on an editor switch / save
                c = rng.randrange(len(ol))
                h = vcfg.ring_chunk_size // 2
                region = ol[max(0, c - h) : min(c + h, len(ol) - 1) + 1]
            else:  # handleDocumentSave of a non-active document: the whole file
                region = ol
            lines = pick_chunk_lines(region, rng, vcfg)
            fname = _join(rootdir, others[k].path, flavor)
        else:
            break
        if not lines:
            continue
        text = chunk_text(lines)
        if text in seen:
            continue
        seen.add(text)
        chunks.append({"filename": fname, "text": text})
        n_same += int(use_same)
    return chunks, n_same


# --------------------------------------------------------------------------------------------
# Example builders
# --------------------------------------------------------------------------------------------


def make_l2r(f: FileRec, tok: InfillTokenizer, rng, cfg: FimConfig) -> Example | None:
    ids = tok.raw(f.text) + [tok.ids["eos"]]
    if len(ids) < 8:
        return None
    off = 0
    if len(ids) > cfg.seq_len:
        off = rng.randrange(0, len(ids) - cfg.seq_len + 1)
        ids = ids[off : off + cfg.seq_len]
    return Example(ids, 0, {"kind": "l2r", "span": "none", "tok_offset": off, "n_middle": 0})


def make_fim(
    f: FileRec,
    others: Sequence[FileRec],
    tok: InfillTokenizer,
    rng,
    cfg: FimConfig,
    vcfg: VscodeConfig = VscodeConfig(),
    server: ServerConfig = ServerConfig(),
    span_kind: str | None = None,
) -> Example | None:
    text = f.text
    doc = _Doc(text)
    if span_kind is None:
        if rng.random() < cfg.abstain_rate:
            span_kind = "abstain"
        elif cfg.nextline_rate and rng.random() < cfg.nextline_rate:
            span_kind = "nextline"
        elif rng.random() < cfg.random_span_rate:
            span_kind = "random"
        else:
            span_kind = "ast"
    span = None
    target_ids: list[int] | None = None
    tree = None
    for _attempt in range(4):
        if span_kind == "abstain":
            span = sample_abstain_cursor(text, rng, cfg)
        elif span_kind == "nextline":
            pair = (sample_block_body, sample_nextline_eol) if rng.random() < cfg.nextline_block_share else (sample_nextline_eol, sample_block_body)
            span = pair[0](text, rng, cfg) or pair[1](text, rng, cfg)
            if span is None:  # no finished line or block in this file: an ordinary AST span instead
                span_kind = "ast"
                continue
        elif span_kind == "ast":
            plang = "tsx" if f.lang == "typescript" and f.path.endswith(".tsx") else f.lang
            if tree is None and plang in TS_LANG:
                tree = _parser(plang).parse(doc.b)
            span = sample_ast_span(doc, plang, rng, cfg, tree) or sample_random_span(text, rng, cfg)
        else:
            span = sample_random_span(text, rng, cfg)
        if span is None:
            return None
        a, b, how = span
        before, after = text[:a], text[b:]
        ws = ""
        ws_rate = cfg.ws_abstain_rate if how.startswith("abstain") else cfg.ws_nextline_rate
        if ws_rate and how in _WS_KINDS and rng.random() < ws_rate:
            r = rng.random()
            ws = " " if r < 0.8 else "  " if r < 0.9 else "\t"
            before += ws  # the user left trailing whitespace; the answer is unchanged
        ctx = cursor_context(before, after, vcfg)
        target = text[a:b]
        if ctx.prompt == "" and ctx.line_prefix:
            target = ctx.line_prefix + target
        target_ids = tok.raw(target)
        if len(target_ids) <= cfg.max_middle_tokens:
            break
        target_ids = None
    if target_ids is None:
        return None
    spm = rng.random() < cfg.spm_rate
    scfg = ServerConfig(n_batch=server.n_batch, n_ctx=server.n_ctx, n_predict=server.n_predict, spm_infill=spm)
    root = workspace_root(rng, f.repo)
    chunks, n_same = sample_chunks(rng, ctx.lines, ctx.line, f.path, others, root, cfg, vcfg)
    prefix = tok.raw(ctx.input_prefix)
    suffix = tok.raw(ctx.input_suffix)
    prompt = tok.parsed(ctx.prompt)
    chunk_toks = [(tok.raw(c["filename"] + "\n"), tok.raw(c["text"])) for c in chunks]
    n_sampled = len(chunks)
    tail = target_ids + [tok.ids["eos"]]
    while True:
        parts = assemble_infill(tok, prefix, suffix, prompt, build_extra_tokens(tok, chunk_toks), scfg)
        if len(parts.tokens) + len(tail) <= cfg.seq_len or not chunk_toks:
            break
        chunk_toks.pop(0)  # drop the oldest chunk: a smaller ring, never a cut chunk
        chunks.pop(0)
    if len(parts.tokens) + len(tail) > cfg.seq_len:
        return None
    # recount same-file chunks after trimming
    cur_name = _join(root[1], f.path, root[0])
    n_same = sum(c["filename"] == cur_name for c in chunks)
    tokens = parts.tokens + tail
    meta = {
        "kind": "spm" if spm else "psm",
        "span": how,
        "cursor_char": a,
        "middle_chars": b - a,
        "n_middle": len(target_ids),
        "n_extra": parts.extra[1],
        "n_chunks": len(chunks),
        "n_chunks_same_file": n_same,
        "n_chunks_dropped_to_fit": n_sampled - len(chunks),
        "n_prefix": parts.prefix[1] - parts.prefix[0] - 1 - parts.n_prompt,
        "n_suffix": parts.suffix[1] - parts.suffix[0] - 1,
        "n_prompt": parts.n_prompt,
        "prefix_dropped": parts.n_prefix_dropped,
        "suffix_dropped": parts.n_suffix_dropped,
        "prompt_empty": ctx.prompt == "",
        "auto_trigger_ok": ctx.auto_trigger_ok,
        "path_flavor": root[0],
    }
    if cfg.site_meta:
        meta["site"] = site_kind(ctx.prompt, after.split("\n", 1)[0])
        meta["middle_nl"] = target.startswith("\n")
        meta["ws_added"] = len(ws)
    return Example(tokens, len(parts.tokens), meta)


def make_example(f: FileRec, others: Sequence[FileRec], tok: InfillTokenizer, rng, cfg: FimConfig, vcfg: VscodeConfig = VscodeConfig(), server: ServerConfig = ServerConfig()) -> Example | None:
    if rng.random() >= cfg.fim_rate:
        return make_l2r(f, tok, rng, cfg)
    return make_fim(f, others, tok, rng, cfg, vcfg, server)


@dataclass
class DecodedFim:
    order: str  # "psm" | "spm"
    extra: str  # decoded extra-context block (repo line, chunks, final file separator)
    prefix: str  # input_prefix as kept by the server, plus the prompt
    suffix: str
    middle: str  # target text without the end token
    ends_with_eos: bool

    def window(self) -> str:
        """The editor document region this example shows, with the middle typed in."""
        return self.prefix + self.middle + self.suffix


def decode_fim(tokens: Sequence[int], loss_start: int, tok: InfillTokenizer) -> DecodedFim:
    """Split a FIM example back into its parts. Control tokens never come from code text (the raw
    tokenizer splits their spelling), so their last occurrences delimit the parts."""
    ids = tok.ids
    t = [int(x) for x in tokens]
    if t[loss_start - 1] != ids["fim_mid"]:
        raise ValueError("token before the loss span is not <|fim_middle|>")
    head = t[: loss_start - 1]
    pre = len(head) - 1 - head[::-1].index(ids["fim_pre"])
    suf = len(head) - 1 - head[::-1].index(ids["fim_suf"])
    first = min(pre, suf)
    if pre < suf:
        order, prefix_ids, suffix_ids = "psm", head[pre + 1 : suf], head[suf + 1 :]
    else:
        order, suffix_ids, prefix_ids = "spm", head[suf + 1 : pre], head[pre + 1 :]
    tail = t[loss_start:]
    eos = bool(tail) and tail[-1] == ids["eos"]
    return DecodedFim(order, tok.decode(head[:first]), tok.decode(prefix_ids), tok.decode(suffix_ids), tok.decode(tail[:-1] if eos else tail), eos)
