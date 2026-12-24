"""FIM transform, masking and packing."""

from __future__ import annotations

import random

import numpy as np
import pytest

from tercel.data.fim import (
    DOC_START,
    LOSS,
    REAL,
    FileRec,
    FimConfig,
    decode_fim,
    make_fim,
    make_l2r,
    sample_abstain_cursor,
    sample_ast_span,
    sample_block_body,
    sample_nextline_eol,
    site_kind,
    _Doc,
)
from tercel.data.pack import Shard, ShardWriter, verify_shard
from tercel.infill_format import ServerConfig, cursor_context, render_infill, request_from_context

PY = '''import os
import sys


class Greeter:
    """Says hello."""

    def __init__(self, name: str) -> None:
        self.name = name

    def greet(self, times: int = 1) -> list[str]:
        out = []
        for i in range(times):
            if i % 2 == 0:
                out.append(f"hello {self.name} #{i}")
            else:
                out.append(f"hi {self.name} ({i})")
        return out


def main(argv):
    g = Greeter(argv[1] if len(argv) > 1 else "world")
    for line in g.greet(3):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

OTHER = FileRec("python", "acme/greeter", "util/helpers.py", "".join(f"def helper_{i}(x):\n    return x * {i}\n\n" for i in range(40)))


@pytest.fixture(scope="module")
def tok():
    from tercel.infill_format import InfillTokenizer

    return InfillTokenizer.from_pretrained()


def _file():
    return FileRec("python", "acme/greeter", "greeter/core.py", PY)


def _expected_target(text, a, b):
    ctx = cursor_context(text[:a], text[b:])
    t = text[a:b]
    return (ctx.line_prefix + t) if (ctx.prompt == "" and ctx.line_prefix) else t


@pytest.mark.parametrize("kind", ["ast", "random", "abstain"])
def test_mask_covers_exactly_middle_and_eos(tok, kind):
    cfg = FimConfig(spm_rate=0.0)
    for seed in range(25):
        rng = random.Random(seed)
        ex = make_fim(_file(), [OTHER], tok, rng, cfg, span_kind=kind)
        assert ex is not None
        a, b = ex.meta["cursor_char"], ex.meta["cursor_char"] + ex.meta["middle_chars"]
        target = _expected_target(PY, a, b)
        assert ex.tokens[ex.loss_start - 1] == tok.ids["fim_mid"]
        assert ex.tokens[-1] == tok.ids["eos"]
        assert tok.decode(ex.tokens[ex.loss_start : -1]) == target  # span boundaries kept
        assert ex.tokens[ex.loss_start : -1] == tok.raw(target)
        if kind == "abstain":
            assert ex.tokens[ex.loss_start :] == [tok.ids["eos"]]
            assert ex.meta["span"].startswith("abstain")


def test_example_equals_server_prompt_plus_target(tok):
    """The non-loss part is exactly what render_infill (verified against llama-server) builds for
    the editor request at the cursor, with the middle not typed yet."""
    rng = random.Random(3)
    ex = make_fim(_file(), [OTHER], tok, rng, FimConfig(spm_rate=0.0, p_no_chunks=1.0), span_kind="ast")
    a, b = ex.meta["cursor_char"], ex.meta["cursor_char"] + ex.meta["middle_chars"]
    body = request_from_context(cursor_context(PY[:a], PY[b:]), [])
    assert ex.tokens[: ex.loss_start] == render_infill(body, tok, ServerConfig())


def test_psm_spm_layout(tok):
    ids = tok.ids
    for spm in (0.0, 1.0):
        ex = make_fim(_file(), [OTHER], tok, random.Random(5), FimConfig(spm_rate=spm), span_kind="ast")
        head = ex.tokens[: ex.loss_start]
        assert head[0] == ids["fim_rep"]
        pre, suf = head.index(ids["fim_pre"]), head.index(ids["fim_suf"])
        assert (pre < suf) == (spm == 0.0)
        assert ex.meta["kind"] == ("spm" if spm else "psm")
        d = decode_fim(ex.tokens, ex.loss_start, tok)
        assert d.order == ex.meta["kind"]
        assert d.extra.startswith("<|repo_name|>myproject\n") and d.extra.endswith("<|file_sep|>filename\n")


def test_reconstruction_reproduces_file(tok):
    """prefix + prompt + middle + suffix of a decoded example is the original document (small
    file: no line or token budget is hit; the editor adds one trailing "\\n")."""
    for seed in range(30):
        ex = make_fim(_file(), [OTHER], tok, random.Random(seed), FimConfig())
        d = decode_fim(ex.tokens, ex.loss_start, tok)
        w = d.window()
        if ex.meta["cursor_char"] == 0 or "\n" not in PY[: ex.meta["cursor_char"]]:
            w = w[1:]  # llama.vscode sends input_prefix "\n" on line 0
        assert w == PY + "\n", seed


def test_chunks_never_leak_the_middle(tok):
    big = FileRec("python", "acme/big", "big.py", "".join(f"value_{i} = compute({i}, 'unique{i}')\n" for i in range(2000)))
    for seed in range(10):
        ex = make_fim(big, [], tok, random.Random(seed), FimConfig(p_no_chunks=0.0, p_few_chunks=0.0), span_kind="random")
        d = decode_fim(ex.tokens, ex.loss_start, tok)
        mid = d.middle.strip()
        if len(mid) > 20:
            assert mid not in d.extra


def test_ast_spans_align_to_nodes():
    import tree_sitter
    import tree_sitter_language_pack as tslp

    doc = _Doc(PY)
    tree = tree_sitter.Parser(tslp.get_language("python")).parse(doc.b)
    starts, ends = set(), set()

    def walk(n):
        starts.add(n.start_byte)
        ends.add(n.end_byte)
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    rng = random.Random(0)
    for _ in range(200):
        s = sample_ast_span(doc, "python", rng, FimConfig(), tree)
        if s is None:
            continue
        a, b, _how = s
        assert a in starts and b in ends


def test_abstain_cursor_is_in_complete_code():
    rng = random.Random(0)
    for _ in range(100):
        a, b, how = sample_abstain_cursor(PY, rng, FimConfig())
        assert a == b
        ctx = cursor_context(PY[:a], PY[a:])
        assert ctx.prompt.strip(), "line prefix must not be whitespace-only"
        assert ctx.auto_trigger_ok


V2 = FimConfig(abstain_rate=0.0, nextline_rate=1.0, nextline_block_share=0.5, ws_abstain_rate=0.5, ws_nextline_rate=0.5, site_meta=True, spm_rate=0.0)


def test_nextline_samplers_shapes():
    """v2 (D043/D044): finished-line cursor + newline-initial next statement(s); header + its body."""
    rng = random.Random(0)
    for _ in range(100):
        a, b, how = sample_nextline_eol(PY, rng, V2)
        assert how == "nextline_eol" and PY[a:b].startswith("\n") and PY[a - 1] != "\n"
        line = PY[: a].split("\n")[-1]
        assert site_kind(line, "") == "eol" and not line.endswith((":", "{"))
        nxt = PY[b:].lstrip("\n").split("\n")[0]
        first = PY[a + 1 : b].split("\n")[0]
        assert len(nxt) - len(nxt.lstrip()) <= len(first) - len(first.lstrip())  # ends at a statement boundary
        a, b, how = sample_block_body(PY, rng, V2)
        header = PY[:a].split("\n")[-1]
        assert how == "nextline_block" and header.endswith(":") and PY[a:b].startswith("\n")
        ind = len(header) - len(header.lstrip())
        assert all(len(ln) - len(ln.lstrip()) > ind for ln in PY[a + 1 : b].split("\n") if ln.strip())


def test_site_kind_matches_e18_rule():
    assert site_kind("x = foo()", "") == "eol"
    assert site_kind("foo(a", ")") == "close"
    assert site_kind("x = ", "") is None and site_kind("foo(", ")") is None and site_kind("x +", "") is None
    assert site_kind("", "") is None and site_kind("return x", "y)") is None


def test_v2_rows_decode_and_ws_variant(tok):
    for seed in range(40):
        ex = make_fim(_file(), [OTHER], tok, random.Random(seed), V2)
        assert ex.meta["span"].startswith("nextline") and ex.meta["middle_nl"]
        d = decode_fim(ex.tokens, ex.loss_start, tok)
        ws = ex.meta["ws_added"]
        assert d.middle.startswith("\n") and d.ends_with_eos
        if ws:
            assert d.prefix[-ws:].strip(" \t") == "" and ex.meta["site"] is None
        w = d.prefix[: len(d.prefix) - ws] + d.middle + d.suffix
        if ex.meta["cursor_char"] == 0 or "\n" not in PY[: ex.meta["cursor_char"]]:
            w = w[1:]
        assert w == PY + "\n", seed


def test_v1_config_has_no_v2_metadata(tok):
    ex = make_fim(_file(), [OTHER], tok, random.Random(1), FimConfig())
    assert not {"site", "middle_nl", "ws_added"} & set(ex.meta)


def test_l2r_decodes_to_file(tok):
    ex = make_l2r(_file(), tok, random.Random(0), FimConfig())
    assert ex.loss_start == 0
    assert tok.decode(ex.tokens[:-1]) == PY and ex.tokens[-1] == tok.ids["eos"]


def test_pack_roundtrip(tok, tmp_path):
    rng = random.Random(0)
    exs = []
    for seed in range(40):
        ex = make_fim(_file(), [OTHER], tok, random.Random(seed), FimConfig()) if seed % 4 else make_l2r(_file(), tok, rng, FimConfig())
        exs.append(ex)
    w = ShardWriter(tmp_path, "t", 4096, tok.ids["eos"], seqs_per_shard=3)
    for i, ex in enumerate(exs):
        w.add(ex, {"i": i})
    files = w.close()
    assert sum(f["n_examples"] for f in files) == len(exs)
    seen = 0
    for f in files:
        stem = tmp_path / f["stem"]
        assert verify_shard(stem)
        sh = Shard(stem, verify=True)
        assert sh.tokens.dtype == np.uint32 and sh.tokens.shape[1] == 4096
        for j in range(len(sh.index)):
            toks, flags, row = sh.example(j)
            ex = exs[row["i"]]
            assert toks.tolist() == ex.tokens
            assert flags[0] & DOC_START
            assert all(fl & REAL for fl in flags)
            loss = (flags & LOSS).astype(bool)
            assert not loss[: ex.loss_start].any() and loss[ex.loss_start :].all()
            assert row["kind"] == ex.meta["kind"] and row["loss_start"] == ex.loss_start
            if ex.meta["kind"] != "l2r":
                assert row["n_chunks"] == ex.meta["n_chunks"] and row["span"] == ex.meta["span"]
                d = decode_fim(toks, row["loss_start"], tok)
                assert d.middle == tok.decode(ex.tokens[ex.loss_start : -1])
            else:
                assert tok.decode(toks[:-1].tolist()) == PY
            seen += 1
        # padding is neither REAL nor LOSS
        pad = ~(sh.flags & REAL).astype(bool)
        assert not (sh.flags[pad] & LOSS).any()
    assert seen == len(exs)
