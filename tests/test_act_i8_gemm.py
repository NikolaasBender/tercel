"""The fork's int8 prompt-batch GEMM for ternary weights (ggml-cpu/act-i8-gemm.c) against a scalar reference.

A ggml CPU mul_mat with GGML_ACT_QUANT_INT8_PER_ROW and a TQ2_0/Q2_0 weight takes the GEMM when src1 has at least
GGML_ACT_I8_GEMM_MIN_TOK (4) rows and the vec_dot path below that. Both must give

    y[t, i] = fl(fl(fl(isum[t, i]) * s_w) * r[t]),   isum = sum_k w[i, k] q[t, k] in exact integers,

with q, r = g/127 the per-row int8 codes and scale (training's quantizer), s_w the optional tensor scale and w the
ternary weights (blocks with scale 0 count as zero). Checked bit for bit, on hand-made weight blocks:

- against a numpy int64 reference, over shapes that hit every tile size (8/4/1 rows of src1), short last panels
  (M not a multiple of 32), src1 splits across threads, codes 3 (Q2_0 weight +2), blocks with scale 0 and -0;
- GEMM against vec_dot: each row of a batch equals the same row computed alone (1 row: vec_dot path);
- a block scale outside {0, 1} (here 2) sends the whole matmul back to the vec_dot path, which is still exact.

Numpy only (runs on the laptop's plain python3 as `python3 tests/test_act_i8_gemm.py <bin dir>`); the library is
the fork's CPU build (`TERCEL_LLAMA_BIN`, default the fork's `build-cpu/bin`).
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # standalone run
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("TERCEL_LLAMA_BIN", ROOT / "third_party/llama.cpp-tercel/build-cpu/bin"))

GGML_TYPE_F32 = 0
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_Q2_0 = 42
GGML_ACT_QUANT_INT8_PER_ROW = 1
TYPES = {"tq2_0": GGML_TYPE_TQ2_0, "q2_0": GGML_TYPE_Q2_0}
F16_ONE, F16_ZERO, F16_NEG_ZERO, F16_TWO = 0x3C00, 0x0000, 0x8000, 0x4000


class _InitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]


_LIBS = None


def _load():
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    base, cpu = BIN / "libggml-base.so", BIN / "libggml-cpu.so"
    if not (base.exists() and cpu.exists()):
        if pytest:
            pytest.skip(f"no fork CPU build in {BIN}")
        raise SystemExit(f"no fork CPU build in {BIN}")
    base = ctypes.CDLL(str(base), mode=ctypes.RTLD_GLOBAL)
    cpu = ctypes.CDLL(str(cpu), mode=ctypes.RTLD_GLOBAL)
    vp, i64 = ctypes.c_void_p, ctypes.c_int64
    base.ggml_init.argtypes, base.ggml_init.restype = [_InitParams], vp
    base.ggml_free.argtypes = [vp]
    base.ggml_new_tensor_1d.argtypes, base.ggml_new_tensor_1d.restype = [vp, ctypes.c_int, i64], vp
    base.ggml_new_tensor_2d.argtypes, base.ggml_new_tensor_2d.restype = [vp, ctypes.c_int, i64, i64], vp
    base.ggml_get_data.argtypes, base.ggml_get_data.restype = [vp], vp
    base.ggml_nbytes.argtypes, base.ggml_nbytes.restype = [vp], ctypes.c_size_t
    base.ggml_mul_mat.argtypes, base.ggml_mul_mat.restype = [vp, vp, vp], vp
    base.ggml_mul_mat_ext.argtypes, base.ggml_mul_mat_ext.restype = [vp, vp, vp, vp, vp], vp
    base.ggml_mul_mat_set_act_quant.argtypes = [vp, ctypes.c_int]
    base.ggml_new_graph.argtypes, base.ggml_new_graph.restype = [vp], vp
    base.ggml_build_forward_expand.argtypes = [vp, vp]
    cpu.ggml_graph_compute_with_ctx.argtypes, cpu.ggml_graph_compute_with_ctx.restype = [vp, vp, ctypes.c_int], ctypes.c_int
    _LIBS = base, cpu
    return _LIBS


# ---------------------------------------------------------------------------------------------------------- weights


def make_weight(wtype: int, codes: np.ndarray, d16: np.ndarray) -> bytes:
    """Raw blocks: codes [M, K] in {0..3} (weight = code - 1), d16 [M, K/blk] fp16 bit patterns."""
    m, k = codes.shape
    c = codes.astype(np.uint8)
    if wtype == GGML_TYPE_Q2_0:  # {d: f16, qs[16]}: element e at bits 2*(e%4) of qs[e/4]
        c = c.reshape(m, k // 64, 16, 4)
        qs = c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6
        blk = np.concatenate([d16.astype("<u2").reshape(m, k // 64, 1).view(np.uint8), qs], axis=-1)
    else:  # TQ2_0 {qs[64], d: f16}: element 128*h + 32*l + j at bits 2*l of qs[32*h + j]
        c = c.reshape(m, k // 256, 2, 4, 32)
        qs = (c[:, :, :, 0] | c[:, :, :, 1] << 2 | c[:, :, :, 2] << 4 | c[:, :, :, 3] << 6).reshape(m, k // 256, 64)
        blk = np.concatenate([qs, d16.astype("<u2").reshape(m, k // 256, 1).view(np.uint8)], axis=-1)
    return np.ascontiguousarray(blk, dtype=np.uint8).tobytes()


def ref_weight(wtype: int, codes: np.ndarray, d16: np.ndarray) -> np.ndarray:
    """int64 weights w = (code - 1) * d per block (d in {0, 1, 2} here, so exact integers)."""
    blk = 64 if wtype == GGML_TYPE_Q2_0 else 256
    d = np.where((d16 & 0x7FFF) == 0, 0, np.where(d16 == F16_TWO, 2, 1)).astype(np.int64)
    return (codes.astype(np.int64) - 1) * np.repeat(d, blk, axis=1)


# ---------------------------------------------------------------------------------------------------------- reference


def act_codes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training's per-row int8 quantizer in float32 (torch's evaluation order): codes and row scale g/127."""
    x = x.astype(np.float32)
    g = np.maximum(np.abs(x).max(axis=1), np.float32(1e-5)).astype(np.float32)
    s = (np.float32(1.0) / g).astype(np.float32) * np.float32(127.0)
    q = np.clip(np.rint(x * s[:, None]), -128, 127).astype(np.int64)  # rint: halves to even
    return q, (g / np.float32(127.0)).astype(np.float32)


def reference(w: np.ndarray, x: np.ndarray, w_scale: float | None) -> np.ndarray:
    q, r = act_codes(x)
    isum = q @ w.T  # exact
    assert np.abs(isum).max() < 2**24
    y = isum.astype(np.float32)
    if w_scale is not None:
        y = y * np.asarray(w_scale, dtype=np.float32)  # scalar, or one scale per weight row
    return (y * r[:, None]).astype(np.float32)


def rows(n_tok: int, k: int, seed: int) -> np.ndarray:
    """Activations over many magnitudes, with an all-zero row, a row below the clamp and exact .5 ties."""
    rng = np.random.default_rng(seed)
    scales = np.float32(10.0) ** rng.uniform(-3, 3, size=(n_tok, 1)).astype(np.float32)
    x = (rng.standard_normal((n_tok, k)).astype(np.float32) * scales).astype(np.float32)
    if n_tok > 2:
        x[1] = 0
        x[2] = rng.uniform(-9e-6, 9e-6, k)
    if n_tok > 3:  # ties: row max 127 makes s = 1 exactly, so x = j + 0.5 sits on a tie
        x[3] = (rng.integers(-120, 120, k) + 0.5).astype(np.float32)
        x[3, 0] = 127.0
    return x


# ---------------------------------------------------------------------------------------------------------- ggml


def ggml_matmul(wtype: int, wbytes: bytes, m: int, k: int, x: np.ndarray, w_scale: float | None, threads: int) -> np.ndarray:
    base, cpu = _load()
    ctx = base.ggml_init(_InitParams(64 << 20, None, False))
    assert ctx
    try:
        a = base.ggml_new_tensor_2d(ctx, wtype, k, m)
        assert base.ggml_nbytes(a) == len(wbytes)
        ctypes.memmove(base.ggml_get_data(a), wbytes, len(wbytes))
        b = base.ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, x.shape[0])
        xf = np.ascontiguousarray(x, dtype=np.float32)
        ctypes.memmove(base.ggml_get_data(b), xf.ctypes.data, xf.nbytes)
        if w_scale is None:
            y = base.ggml_mul_mat(ctx, a, b)
        else:
            sv = np.atleast_1d(np.asarray(w_scale, dtype=np.float32))
            s = base.ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sv.size)
            ctypes.memmove(base.ggml_get_data(s), sv.ctypes.data, sv.nbytes)
            y = base.ggml_mul_mat_ext(ctx, a, b, s, None)
        base.ggml_mul_mat_set_act_quant(y, GGML_ACT_QUANT_INT8_PER_ROW)
        gf = base.ggml_new_graph(ctx)
        base.ggml_build_forward_expand(gf, y)
        assert cpu.ggml_graph_compute_with_ctx(ctx, gf, threads) == 0
        out = np.empty((x.shape[0], m), dtype=np.float32)
        ctypes.memmove(out.ctypes.data, base.ggml_get_data(y), out.nbytes)
        return out
    finally:
        base.ggml_free(ctx)


def weights(wtype: int, m: int, k: int, seed: int, special_d: int | None = None):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 3, size=(m, k))
    if wtype == GGML_TYPE_Q2_0:
        codes[rng.random((m, k)) < 0.02] = 3  # Q2_0's fourth code: weight +2
    blk = 64 if wtype == GGML_TYPE_Q2_0 else 256
    d16 = np.full((m, k // blk), F16_ONE, dtype=np.uint16)
    d16[rng.random(d16.shape) < 0.05] = F16_ZERO
    d16[rng.random(d16.shape) < 0.02] = F16_NEG_ZERO
    if m > 5:
        codes[5] = 1  # an all-zero weight row
    if special_d is not None:
        d16[min(3, m - 1), 0] = special_d
    return make_weight(wtype, codes, d16), ref_weight(wtype, codes, d16)


def bits(a: np.ndarray) -> np.ndarray:
    return a.view(np.uint32)


# ---------------------------------------------------------------------------------------------------------- tests

CASES = [  # (M, K multiple of 256, n_tok, threads, w_scale)
    (32, 256, 8, 1, None),
    (96, 512, 37, 3, 0.37),
    (100, 768, 61, 4, None),  # short last panel (100 = 3*32 + 4)
    (7, 256, 13, 2, -1.25),  # a single short panel, negative tensor scale
    (128, 1024, 200, 8, 0.0123),  # src1 split into blocks (few panels per thread)
    (896, 512, 64, 4, 0.5),
    (48, 256, 3, 4, 0.75),  # below GGML_ACT_I8_GEMM_MIN_TOK: vec_dot path
    (40, 256, 5, 2, 1.5),  # a 4-row tile and a 1-row tile
    (64, 512, 40, 4, "rows"),  # one scale per weight row: not fused, applied by the scale pass
]


def _check_case(name: str, m: int, k: int, n_tok: int, threads: int, w_scale):
    wtype = TYPES[name]
    if isinstance(w_scale, str):
        w_scale = np.random.default_rng(m).uniform(-2, 2, m).astype(np.float32)
    wbytes, w = weights(wtype, m, k, seed=m * 7 + k + n_tok)
    x = rows(n_tok, k, seed=n_tok + m)
    y = ggml_matmul(wtype, wbytes, m, k, x, w_scale, threads)
    want = reference(w, x, w_scale)
    assert np.array_equal(bits(y), bits(want)), f"{name} M={m} K={k} N={n_tok}: {np.sum(bits(y) != bits(want))} differ"
    # every row equals the same row computed alone (one src1 row: the vec_dot path)
    for t in range(0, n_tok, max(1, n_tok // 5)):
        y1 = ggml_matmul(wtype, wbytes, m, k, x[t : t + 1], w_scale, 1)
        assert np.array_equal(bits(y1[0]), bits(y[t])), f"{name} M={m} N={n_tok} row {t}: GEMM != vec_dot"


def _check_fallback(name: str):
    wtype = TYPES[name]
    m, k, n_tok = 64, 512, 24
    wbytes, w = weights(wtype, m, k, seed=5, special_d=F16_TWO)
    x = rows(n_tok, k, seed=6)
    y = ggml_matmul(wtype, wbytes, m, k, x, 0.5, 4)
    assert np.array_equal(bits(y), bits(reference(w, x, 0.5)))


if pytest:

    @pytest.mark.parametrize("name", list(TYPES))
    @pytest.mark.parametrize("m,k,n_tok,threads,w_scale", CASES)
    def test_gemm_matches_scalar_reference_and_vec_dot(name, m, k, n_tok, threads, w_scale):
        _check_case(name, m, k, n_tok, threads, w_scale)

    @pytest.mark.parametrize("name", list(TYPES))
    def test_block_scale_outside_0_1_falls_back_exactly(name):
        _check_fallback(name)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        BIN = Path(sys.argv[1])
    n = 0
    for name in TYPES:
        for case in CASES:
            _check_case(name, *case)
            n += 1
        _check_fallback(name)
        n += 1
    print(f"{n} checks passed ({BIN})")
