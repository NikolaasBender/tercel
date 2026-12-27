"""E22 token classing (tercel.eval.ce_breakdown): lexer classes, BPE token classes, first-line span, AUC."""

from __future__ import annotations

import numpy as np
import pytest

from tercel.eval.ce_breakdown import TEACHER_PATH, _auc, char_classes, token_classes


def test_char_classes_python():
    text = "x = foo(1, 'a')  # hi\n"
    cls = char_classes(text, "python", 0, {"foo"})
    by = {text[i]: cls[i] for i in range(len(text))}
    assert by["x"] == "ident_novel"
    assert by["f"] == "ident_ctx"
    assert by["1"] == "literal"
    assert by["'"] == "literal"
    assert by["("] == "punct"
    assert by["#"] == "comment"


def test_char_classes_start_inside_string_and_keywords():
    # the middle starts inside a string literal opened in the prefix; C keywords and preprocessor directives
    text = 'printf("abc def'
    assert char_classes(text, "cpp", 10, set()) == ["literal"] * (len(text) - 10)
    cls = char_classes("#include <x>\nreturn 0;", "cpp", 0, set())
    assert cls[0] == "keyword" and cls[13] == "keyword" and cls[20] == "literal"


@pytest.mark.skipif(not TEACHER_PATH.exists(), reason="teacher tokenizer not available")
def test_token_classes_first_line():
    from tercel.eval.ce_breakdown import tokenizer

    tok = tokenizer()
    middle = "    y = bar(x)\n    return y\n"
    ids = tok.raw(middle)
    cls, first = token_classes(tok, ids, "def f(x):\n", "python", {"bar", "x", "f"}, True)
    assert len(cls) == len(ids) + 1 and cls[-1] == "end"
    pieces = [tok.decode([i]) for i in ids]
    assert "".join(pieces[:first]) == "    y = bar(x)\n"
    assert cls[pieces.index(" return")] == "keyword"
    # one line, no newline: the first line covers every token and the end token
    _, first = token_classes(tok, tok.raw("a + b"), "", "python", set(), True)
    assert first == len(tok.raw("a + b")) + 1


def test_auc():
    s = np.array([3.0, 2.0, 1.0, 1.0])
    y = np.array([True, False, True, False])
    assert _auc(s, y) == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert np.isnan(_auc(s, np.zeros(4, dtype=bool)))
