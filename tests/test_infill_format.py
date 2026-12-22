"""C4: llama.vscode request + llama-server /infill prompt.

The golden file holds requests whose llama-server prompt tokens were confirmed token-for-token
(tokens_evaluated, detokenized prompt, and slot-cache longest-common-prefix replay) by
`python -m tercel.data.verify_infill`. Set TERCEL_TEST_SERVER=1 to also re-check against a live
llama-server from scripts/llama.sh.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

from tercel.infill_format import (
    ServerConfig,
    cursor_context,
    pick_chunk_lines,
    postprocess_suggestion,
    render_infill,
    render_infill_parts,
    vscode_request,
)

GOLDEN = Path(__file__).with_name("test_infill_format_golden.json")


@pytest.fixture(scope="module")
def tok():
    from tercel.infill_format import InfillTokenizer

    return InfillTokenizer.from_pretrained()


# ------------------------------------------------------------------ client: request body


def test_line0_prefix_is_newline():
    c = cursor_context("imp", "ort os\n")
    assert c.input_prefix == "\n"
    assert c.prompt == "imp"
    assert c.input_suffix == "ort os\n\n"  # line rest + "\n" + "\n".join([""]) + "\n"


def test_prefix_suffix_line_budgets():
    lines = [f"l{i}" for i in range(400)]
    text = "\n".join(lines)
    before = "\n".join(lines[:300]) + "\n"
    after = text[len(before) :]
    c = cursor_context(before, after)
    assert c.input_prefix == "\n".join(lines[44:300]) + "\n"  # 256 lines
    assert c.input_suffix == "l300\n" + "\n".join(lines[301:365]) + "\n"  # 64 lines
    assert c.prompt == ""


def test_whitespace_only_line_prefix():
    c = cursor_context("def f():\n    ", "\n")
    assert c.prompt == ""
    assert c.spaces_to_remove == 4
    assert c.n_indent == 4
    assert c.input_prefix == "def f():\n"


def test_crlf_and_lone_cr_are_line_breaks():
    c = cursor_context("a = 1\r\nb = ", "2\r\nc = 3")
    assert c.input_prefix == "a = 1\n"
    assert c.prompt == "b = "
    assert c.input_suffix == "2\nc = 3\n"
    c2 = cursor_context("a\r", "\nb")  # cursor inside a CRLF: moved after it
    assert c2.line == 1 and c2.input_prefix == "a\n"
    c3 = cursor_context("x\ry", "")
    assert c3.line == 1 and c3.prompt == "y"


def test_auto_trigger_utf16():
    assert cursor_context("x = ", "'🦅🦅🦅'").auto_trigger_ok  # 8 UTF-16 units
    assert not cursor_context("x = ", "'🦅🦅🦅🦅'").auto_trigger_ok  # 10


def test_request_body_matches_extension_defaults():
    body = vscode_request("def f():\n    return ", "\n", [{"filename": "/a.py", "text": "x\n"}])
    assert list(body) == [
        "id_slot",
        "input_prefix",
        "input_suffix",
        "input_extra",
        "prompt",
        "n_predict",
        "n_cmpl",
        "top_k",
        "top_p",
        "stream",
        "samplers",
        "cache_prompt",
        "n_indent",
        "t_max_prompt_ms",
        "t_max_predict_ms",
    ]
    assert body["input_extra"] == [{"text": "x\n", "time": 0, "filename": "/a.py"}]
    assert (body["n_predict"], body["n_cmpl"], body["top_k"], body["top_p"]) == (128, 3, 40, 0.99)
    assert body["samplers"] == ["top_k", "top_p", "infill"]
    assert (body["t_max_prompt_ms"], body["t_max_predict_ms"]) == (500, 500)
    assert body["prompt"] == "    return " and body["n_indent"] == 4
    assert "n_indent" not in vscode_request("x", "")


def test_greedy_and_time_limit_switches():
    b = vscode_request("x = ", "\n", greedy=True, time_limits=False, n_predict=16)
    assert b["top_k"] == 1 and b["temperature"] == 0.0 and b["samplers"] == ["top_k"]
    assert "top_p" not in b and "n_cmpl" not in b and "t_max_predict_ms" not in b
    assert b["n_predict"] == 16


def test_pick_chunk_lines():
    class R:
        def random(self):
            return 0.5

    assert pick_chunk_lines(["a", "b"], R()) is None
    assert pick_chunk_lines([str(i) for i in range(62)], R()) == [str(i) for i in range(62)]
    got = pick_chunk_lines([str(i) for i in range(100)], R())
    assert got == [str(i) for i in range(34, 66)]  # floor(0.5 * (100 - 32 + 1)) = 34, 32 lines


# ------------------------------------------------------------------ client: post-processing


def test_postprocess():
    doc_before, doc_after = "def f(a):\n    x = ", "\n    return x\n"
    c = cursor_context(doc_before, doc_after)
    assert postprocess_suggestion("a + 1\n\n", c) == "a + 1"
    assert postprocess_suggestion("\n", c) is None  # empty
    assert postprocess_suggestion("\n    return x", c) is None  # blank first line, then repeats the next line
    assert postprocess_suggestion("a\n    return x", c) == "a\n    return x"  # kept by the extension too
    c2 = cursor_context("print(", ")\n")
    assert postprocess_suggestion("x)", c2) == "x"  # line suffix cut
    c3 = cursor_context("if x:\n    ", "\n")
    assert postprocess_suggestion("    y = 1", c3) == "y = 1"  # spacesToRemove


# ------------------------------------------------------------------ server: prompt tokens


def test_control_token_text_is_not_parsed(tok):
    fim_pre = tok.ids["fim_pre"]
    assert fim_pre not in tok.raw("<|fim_prefix|>")
    assert tok.raw("<tool_call>") == [151657]  # USER_DEFINED: matched even unparsed
    assert tok.parsed("<|fim_prefix|>") == [fim_pre]


def test_no_unicode_normalization(tok):
    # llama-server /tokenize at LLAMA_CPP_SHA (CPU build, 2026-12-22): no NFC, unlike the HF tokenizer
    # (which would map U+2000 to U+2002 and compose "e" + U+0301)
    s = "u'\u2000' cafe\u0301 \u212b \ufb01"
    assert tok.raw(s) == [84, 6, 378, 222, 6, 40930, 53839, 28653, 104, 32495, 70731]
    assert tok.decode(tok.raw(s)) == s


def test_render_layout_psm_spm(tok):
    body = vscode_request("a = 1\nb = ", "2\n", [{"filename": "/p/x.py", "text": "y = 3\n"}])
    ids = tok.ids
    t = render_infill(body, tok)
    assert t[0] == ids["fim_rep"] and t[-1] == ids["fim_mid"]
    assert t.index(ids["fim_pre"]) < t.index(ids["fim_suf"])
    t2 = render_infill(body, tok, ServerConfig(spm_infill=True))
    assert t2.index(ids["fim_suf"]) < t2.index(ids["fim_pre"])
    assert tok.decode(t) == "<|repo_name|>myproject\n<|file_sep|>/p/x.py\ny = 3\n<|file_sep|>filename\n<|fim_prefix|>a = 1\nb = <|fim_suffix|>2\n\n<|fim_middle|>"


def test_truncation_budgets(tok):
    long = "".join(f"v{i} = {i}\n" for i in range(3000))
    p = render_infill_parts(vscode_request(long, long), tok, ServerConfig(n_batch=1024))
    assert p.prefix[1] - p.prefix[0] == 1 + 768  # FIM_PRE + 3*(1024/4)
    assert p.suffix[1] - p.suffix[0] == 1 + 256 - 2 - 0  # FIM_SUF + n_batch/4 - 2 - len(prompt)
    p2 = render_infill_parts(vscode_request("x\n", "y\n", [{"filename": "f", "text": long}]), tok, ServerConfig(n_batch=512, n_ctx=2048, n_predict=64))
    assert p2.extra[1] == 2048 - 512 - 128  # extra keeps its last n_ctx - n_batch - 2*n_predict tokens


def test_golden_server_prompts(tok):
    gold = json.loads(GOLDEN.read_text())
    assert gold["cases"], "empty golden file"
    for case in gold["cases"]:
        got = render_infill(case["request"], tok, ServerConfig(**case["server"]))
        assert got == case["tokens"], f"{case['server_name']}/{case['case']}"


@pytest.mark.skipif(os.environ.get("TERCEL_TEST_SERVER") != "1", reason="set TERCEL_TEST_SERVER=1 to run against llama-server")
def test_live_server(tok):
    from tercel.data.verify_infill import GGUF, check
    from tercel.eval.client import LlamaServer

    repo = Path(__file__).resolve().parents[1]
    scfg = ServerConfig(n_batch=1024, n_ctx=4096)
    rng = random.Random(1)
    with LlamaServer(GGUF, server_cmd=[str(repo / "scripts/llama.sh"), "--backend", "cpu", "llama-server"], ngl=0, ctx_size=4096, extra_args=["-b", "1024", "-ub", "1024"]) as srv:
        for _ in range(5):
            text = "".join(f"def f{i}(x):\n    return x + {rng.randint(0, 99)}\n" for i in range(rng.randint(1, 300)))
            cut = rng.randrange(len(text))
            res = check(srv, tok, scfg, vscode_request(text[:cut], text[cut:], greedy=True, n_predict=2))
            assert res["ok"], res
