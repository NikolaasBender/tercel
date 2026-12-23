"""The fork's per-row int8 activation quantization (GGML_ACT_QUANT_INT8_PER_ROW) against the training quantizer.

A ggml CPU matmul with `ggml_mul_mat_set_act_quant(..., GGML_ACT_QUANT_INT8_PER_ROW)` must compute exactly what training
computes: x_q = tercel.student.bitlinear.act_quant_int8(x) (per-token absmax int8, torch.round = half to even), then
the ternary product. Two checks per ternary type, on random rows plus exact .5 ties, all-zero rows and rows below the
1e-5 clamp:

- identity weight: the output equals x_q exactly (codes and row scale both exact; only the sign of zero may differ);
- random ternary weight: the output is exactly fl(isum * g/127), isum the integer product of the codes.

Runs the fork's CPU libraries through ctypes (`TERCEL_LLAMA_BIN`, default the fork's `build-cpu/bin`); skipped when
the build is missing or predates the op.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tercel.student.bitlinear import act_quant_int8

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("TERCEL_LLAMA_BIN", ROOT / "third_party/llama.cpp-tercel/build-cpu/bin"))

GGML_TYPE_F32 = 0
TYPES = {"tq1_0": (34, 256), "tq2_0": (35, 256), "q2_0": (42, 64), "ptq1_0": (143, 128)}  # ggml type id, block size
GGML_ACT_QUANT_INT8_PER_ROW = 1


class _InitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]


def _load():
    base, cpu = BIN / "libggml-base.so", BIN / "libggml-cpu.so"
    if not (base.exists() and cpu.exists()):
        pytest.skip(f"no fork CPU build in {BIN}")
    base = ctypes.CDLL(str(base), mode=ctypes.RTLD_GLOBAL)
    cpu = ctypes.CDLL(str(cpu), mode=ctypes.RTLD_GLOBAL)
    if not hasattr(base, "ggml_mul_mat_set_act_quant"):
        pytest.skip(f"{BIN} predates GGML_ACT_QUANT_INT8_PER_ROW")
    vp, i64 = ctypes.c_void_p, ctypes.c_int64
    base.ggml_init.argtypes, base.ggml_init.restype = [_InitParams], vp
    base.ggml_free.argtypes = [vp]
    base.ggml_new_tensor_2d.argtypes, base.ggml_new_tensor_2d.restype = [vp, ctypes.c_int, i64, i64], vp
    base.ggml_get_data.argtypes, base.ggml_get_data.restype = [vp], vp
    base.ggml_nbytes.argtypes, base.ggml_nbytes.restype = [vp], ctypes.c_size_t
    base.ggml_quantize_chunk.argtypes = [ctypes.c_int, vp, vp, i64, i64, i64, vp]
    base.ggml_quantize_chunk.restype = ctypes.c_size_t
    base.ggml_mul_mat.argtypes, base.ggml_mul_mat.restype = [vp, vp, vp], vp
    base.ggml_mul_mat_set_act_quant.argtypes = [vp, ctypes.c_int]
    base.ggml_new_graph.argtypes, base.ggml_new_graph.restype = [vp], vp
    base.ggml_build_forward_expand.argtypes = [vp, vp]
    cpu.ggml_graph_compute_with_ctx.argtypes, cpu.ggml_graph_compute_with_ctx.restype = [vp, vp, ctypes.c_int], ctypes.c_int
    return base, cpu


def ggml_matmul(w: np.ndarray, x: np.ndarray, wtype: int, act_quant: bool, threads: int = 4) -> np.ndarray:
    """y = x @ w.T through a ggml CPU mul_mat with w quantized to `wtype` (ternary w: exact)."""
    base, cpu = _load()
    n_out, n_in = w.shape
    ctx = base.ggml_init(_InitParams(256 << 20, None, False))
    assert ctx
    try:
        a = base.ggml_new_tensor_2d(ctx, wtype, n_in, n_out)
        wf = np.ascontiguousarray(w, dtype=np.float32)
        written = base.ggml_quantize_chunk(wtype, wf.ctypes.data, base.ggml_get_data(a), 0, n_out, n_in, None)
        assert written == base.ggml_nbytes(a)
        b = base.ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, x.shape[0])
        xf = np.ascontiguousarray(x, dtype=np.float32)
        ctypes.memmove(base.ggml_get_data(b), xf.ctypes.data, xf.nbytes)
        y = base.ggml_mul_mat(ctx, a, b)
        if act_quant:
            base.ggml_mul_mat_set_act_quant(y, GGML_ACT_QUANT_INT8_PER_ROW)
        gf = base.ggml_new_graph(ctx)
        base.ggml_build_forward_expand(gf, y)
        assert cpu.ggml_graph_compute_with_ctx(ctx, gf, threads) == 0
        out = np.empty((x.shape[0], n_out), dtype=np.float32)
        ctypes.memmove(out.ctypes.data, base.ggml_get_data(y), out.nbytes)
        return out
    finally:
        base.ggml_free(ctx)


def _torch_scale(g: np.float32) -> np.float32:
    """torch's `127.0 / g` for a float32 tensor g: reciprocal, then multiply."""
    return np.float32(np.float32(1.0) / g) * np.float32(127.0)


def _rows(n: int, seed: int = 0) -> np.ndarray:
    """Random rows over many magnitudes, plus exact .5 ties, an all-zero row and a row below the 1e-5 clamp."""
    rng = np.random.default_rng(seed)
    rows = [rng.standard_normal(n) * s for s in (1e-4, 1e-2, 0.3, 1.0, 7.0, 1e3)]
    heavy = rng.standard_t(2, n)  # outliers: most codes small
    rows.append(heavy)
    rows.append(np.zeros(n))
    rows.append(rng.uniform(-9e-6, 9e-6, n))  # max < 1e-5: g is clamped
    # exact ties: x * s == k + 0.5 in float32 for many k, with the row max fixed so s is known
    for g in (np.float32(3.7), np.float32(127.0), np.float32(0.0625)):
        s = _torch_scale(g)
        row = np.zeros(n, dtype=np.float32)
        row[0] = g
        j = 1
        for k in range(-127, 127):
            t = np.float32(k + 0.5)
            x = np.float32(t / s)
            for cand in (x, np.nextafter(x, np.float32(np.inf)), np.nextafter(x, np.float32(-np.inf))):
                if np.float32(cand * s) == t and abs(cand) <= g and j < n:
                    row[j] = cand
                    j += 1
                    break
        assert j > 100, f"too few exact ties found for g={g}"
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def _ties_hit(x: np.ndarray) -> int:
    g = np.maximum(np.abs(x).max(axis=1, keepdims=True), np.float32(1e-5))
    v = x * (np.float32(1.0) / g * np.float32(127.0))
    return int((v - np.floor(v) == 0.5).sum())


@pytest.mark.parametrize("name", list(TYPES))
def test_identity_weight_returns_training_quantizer_output(name):
    wtype, blk = TYPES[name]
    n = 1024 if blk == 256 else 896
    x = _rows(n)
    assert _ties_hit(x) > 300  # the half-to-even case is really exercised
    y = ggml_matmul(np.eye(n, dtype=np.float32), x, wtype, act_quant=True)
    want = act_quant_int8(torch.from_numpy(x)).numpy()
    assert np.array_equal(y, want)  # exact float equality (torch keeps -0.0 where ggml gives +0.0)
    assert not y[7].any()  # all-zero row
    # without the op, ggml requantizes per block: not the training numbers
    y_off = ggml_matmul(np.eye(n, dtype=np.float32), x, wtype, act_quant=False)
    assert not np.array_equal(y_off, want)


@pytest.mark.parametrize("name", list(TYPES))
def test_ternary_product_is_exact_integer_dot_times_row_scale(name):
    wtype, blk = TYPES[name]
    n = 1024 if blk == 256 else 896
    rng = np.random.default_rng(1)
    w = rng.integers(-1, 2, size=(96, n)).astype(np.float32)
    x = _rows(n, seed=2)
    y = ggml_matmul(w, x, wtype, act_quant=True)
    xt = torch.from_numpy(x)
    g = xt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    q = (xt * (127.0 / g)).round().clamp(-128.0, 127.0).to(torch.int64)
    isum = q @ torch.from_numpy(w).to(torch.int64).T  # exact
    want = isum.to(torch.float32) * (g / 127.0)  # one fp32 rounding, like the kernel
    assert np.array_equal(y, want.numpy())
