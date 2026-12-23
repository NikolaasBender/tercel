# llama.cpp support for BitDistill-style ternary Qwen2 students: design note

Status: spike implemented on branch `tercel/qwen2-subln-ternary` (patches in
[patches/llama.cpp/](../patches/llama.cpp/)), on top of upstream `6a72ead81` (2026-12-20). This note is the
starting point for the upstream design discussion the plan calls for before any PR
([plan, Open-source outputs](plan.md#open-source-outputs)). Nothing has been posted upstream.

## What has to run

A ternary student in the `ternary-v1` export format (contract C1): stock Qwen2 (tied embedding, q/k/v
biases) where every q/k/v/o/gate/up/down linear is a BitLinear and each layer gains two SubLN RMSNorms:

- `W = scale · codes`, codes ∈ {−1, 0, +1} (int8 in the export), one fp32 absmean scale per tensor;
- `attn_sub_norm` (RMSNorm, eps = `rms_norm_eps`) on the attention output before `o_proj`;
- `ffn_sub_norm` on `act(gate(x)) · up(x)` before `down_proj`;
- training quantizes the input of every BitLinear per token: `g = max|x|`, `x_q = clamp(round(x·127/g), −128, 127)·g/127`.

## What upstream already has (at `6a72ead81`)

| Piece | Where | Relevance |
| --- | --- | --- |
| `bitnet` arch with `attn_sub_norm` / `ffn_sub_norm` | `src/models/bitnet.cpp` | The SubLN wiring to copy: norm between attention and `wo`, between the gated FFN product and `ffn_down`. No q/k/v biases, no per-token activation quantizer. |
| TQ1_0 (1.69 bpw), TQ2_0 (2.06 bpw) | PR #8151 | Ternary with one fp16 scale per **256** values. |
| Q2_0 (2.25 bpw, block 64) | PR #24448 | Values {−1, 0, +1, +2}·d; holds ternary exactly. AVX2 and CUDA (MMQ/MMVQ) kernels. |
| PTQ1_0 (1.75 bpw, block 128) | PR #29672 | Base-3 ternary at group 128. Generic C only on x86, no CUDA. |
| Optional per-tensor weight scale `<tensor>.scale` | `ggml_mul_mat_ext`, `llama_model::create_tensor` | Any matmul weight may carry a scalar (or per-row) fp32 scale, applied to the matmul output on CPU and CUDA. Made for NVFP4/FP8, works for any type. |

## Decision 1: architecture, a new arch or optional tensors on `qwen2`

| | A. New arch (e.g. `qwen2-bitnet`) | B. Optional `attn_sub_norm`/`ffn_sub_norm` on `qwen2` (spike) | C. Extend `bitnet` with biases |
| --- | --- | --- | --- |
| Code | New `src/models/*.cpp`, arch enum, name table, gguf-py arch + tensor list, converter class; mostly a copy of `qwen2.cpp` | ~40 lines in `qwen2.cpp` (two `TENSOR_NOT_REQUIRED` tensors and two `if`s in the graph), two tensor-list entries and two name mappings in gguf-py | Biases and a Qwen converter path in `bitnet.cpp`; the arch name then says nothing about the base model |
| Stock Qwen2 models | Untouched | Same graph when the tensors are absent; verified bit-identical logits (E04 regression) | Untouched |
| Old llama.cpp builds reading a student GGUF | Fail: unknown architecture | Fail: `done_getting_tensors: wrong number of tensors` (the loader rejects unused tensors), so no silent garbage | Fail as for B (extra bias tensors) |
| Tooling keyed on the arch name (chat templates, FIM token detection, `--fim-qwen-*` presets, llama.vscode) | Must learn a new name | Works unchanged: it is a `qwen2` model | Treated as BitNet, not Qwen |
| Scope creep | Natural home for other BitNet-specific numerics (activation quantizer) | Each BitNet feature becomes another optional branch in a widely used arch | Mixes two model families |
| Generality | One arch per base model (Qwen2, Qwen3, Llama, ...) if BitDistill spreads | The same two optional tensors can be added to any arch the same way | One arch for all BitNet students, but then it needs every base model's quirks |

**Spike choice: B.** It is the smallest change, keeps `/infill` and every Qwen-specific code path
(FIM tokens, presets, tokenizer pre-processing) working because the model stays `qwen2`, and its regression
risk is checkable bit for bit. Its weakness is upstream taste: maintainers may not want BitNet options
accumulating in `qwen2`. If the activation quantizer below has to stay in the graph, A becomes more
attractive, since that is BitNet-specific behaviour rather than an optional norm. Question 1 for the
discussion: which do maintainers prefer, and would they rather have a generic "SubLN" option shared by
several archs?

## Decision 2: storing the ternary weights

The plan said TQ2_0 (and TQ1_0 as an option). **That does not fit Qwen2.5-Coder-0.5B:** its hidden size is
896 = 3.5 × 256, so TQ1_0/TQ2_0 (block 256 along the input dimension) only fit `ffn_down` (input 4864 =
19 × 256). q/k/v/o/gate/up all have 896 inputs. `llama-quantize` silently falls back to **Q4_0** for such
tensors (`fallback_type_for` in `src/llama-quant.cpp`), and Q4_0's quantizer does not preserve {−s, 0, +s}:
with `d = max/−8` one sign maps to ±8·d = ±s and the other to ∓7·d = ∓0.875·s. A BitNet-style model
quantized the usual way (`convert --outtype f16` then `llama-quantize TQ2_0`) would therefore run with
corrupted weights in 6 of its 7 linears per layer. The same block-size rule rules out a Q6_K embedding
(it falls back to Q8_0).

What the spike converter does instead (`--outtype tq2_0` / `tq1_0` on a `ternary-v1` export):

| `--outtype` | rows that are a multiple of 256 | other rows | bpw (0.5B: q/k/v/o/gate/up, down) |
| --- | --- | --- | --- |
| `tq2_0` | TQ2_0 | Q2_0 (block 64) | 2.25, 2.06 |
| `tq1_0` | TQ1_0 | PTQ1_0 (block 128) | 1.75, 1.69 |

- Codes are packed straight from the int8 codes with block scale d = 1 (exact in fp16); the converter
  asserts the round trip is exact. Nothing goes through bf16 or fp16.
- The fp32 absmean scale is written as `<tensor>.scale` (F32, one value) and applied by `ggml_mul_mat_ext`.
  Folding it into the fp16 block scales instead would round it by up to 2⁻¹¹ relative.
- q/k/v biases, all norms and SubLN weights stay F32; the tied embedding is Q8_0 by default
  (`--token-embd-type {f32,f16,bf16,q8_0}` overrides it; F16/F32 are for parity diagnostics).
- For other outtypes (`f32`, `f16`, ...) the converter hands `scale · codes` (computed in fp32) to the
  normal path: an F32 GGUF of a student is an exact reference that isolates activation quantization.
- Dummy-student GGUF size with `tq2_0` + Q8_0 embedding: 249.6 MB (244 MiB on disk), of which the
  embedding is ~144 MB. The plan's ~200 MB estimate assumed 2 bpw everywhere and a smaller embedding.

Alternatives considered: zero-padding the 896 inputs to 1024 so TQ2_0 fits (14% more weight memory and
compute on six tensors, extra `ggml_pad` ops, GGUF shapes no longer match HF); Q4_0 written with
`d = s/7` (exact, but 4.5 bpw); a new 896-friendly ternary type (block 32 or 64 with base-3 packing).
Question 2 for the discussion: is Q2_0 the accepted home for ternary rows that are not multiples of 256,
and should `llama-quantize` learn to pick Q2_0/PTQ1_0 rather than Q4_0 as the TQ fallback? PTQ1_0 also
needs x86 SIMD kernels before TQ1_0 models of this shape are fast.

## Decision 3: activation quantization

Training quantizes each BitLinear input per token over the whole row (896 or 4864 values) to int8. ggml
quantizes the activations of a quantized matmul per **block** (Q8_K: 256 values for TQ*, Q8_0: 32 values
for Q2_0/PTQ1_0) with fp16 block scales; with an F32/F16 weight it does not quantize them at all. Per-block
quantization is finer than per-token, so ggml computes a *more precise* product than the one the student
was trained on. The plan expected this gap to be small. For the untrained dummy student it is not
(see [E04](experiments/E04-parity.md)).

The spike therefore adds an optional emulation of the training quantizer to the graph, controlled by a new
GGUF key `qwen2.activation_int8_per_token` (bool, written `true` by the converter for `ternary-v1` exports;
override at load time with `--override-kv qwen2.activation_int8_per_token=bool:false`). When set, the input
of each ternary matmul group (q/k/v, o, gate/up, down) goes through

```
g = clamp(pool_1d_max(|x|, k = n, s = n), 1e-5, FLT_MAX)          // [1, n_tokens]
x_q = clamp(round(x · (127 / g)), −128, 127) · (g / 127)
```

built from existing ops (`abs`, `pool_1d`, `clamp`, `scale_bias`, `div`, `mul`, `round`), so it runs on
CPU and CUDA without new kernels. The order of fp32 operations matches the PyTorch reference
(`x · (127/g)`, then `· (g/127)`). Known residual differences: `ggml_round` rounds halves away from zero
while `torch.round` rounds to even (they differ only on exact .5 ties), and ggml still re-quantizes the
already int8-valued activations to Q8_0/Q8_K blocks with fp16 scales inside the ternary matmul.

Question 3 for the discussion: whether upstream wants this emulation at all. It costs ~7 extra elementwise
ops on 4 tensors per layer, and `pool_1d` on the CPU backend is single-threaded. The clean upstream version
would be a dedicated op, or a matmul path that quantizes activations per row (bitnet.cpp's I2_S kernels
quantize activations per tensor). The parity numbers decide whether it is needed for trained students.

The CPU path no longer uses this emulation (next section). One claim above was wrong: torch evaluates
`127.0 / g` as `reciprocal(g) · 127`, not as a division, so `127/g` differs from it in the last bit for about a
quarter of all g; the graph fallback now computes it torch's way.

## Decision 3b: exact per-token int8 activations in the CPU matmul (patches 0005–0006)

E04 on the trained E03 student located the whole Gate 0 gap in activation quantization: the graph is exact
(F32 weights, no activation quantization on either side: top-1 0.999994), but the in-graph per-token quantizer
followed by ggml's per-block requantization gave top-1 0.846. The requantization is the problem: the int8
codes the student was trained on never reach the dot product, because each Q8_K/Q8_0 block gets its own absmax
scale and re-rounds them.

**What the fork does now.** A new op parameter on `GGML_OP_MUL_MAT`, `GGML_ACT_QUANT_INT8_PER_ROW`
(`ggml_mul_mat_set_act_quant`, stored in `op_params[4]`), makes training's quantizer part of the matmul's
definition. On the CPU backend, for a weight whose `vec_dot_type` is Q8_0 or Q8_K (all four ternary types):

1. each src1 row (one token) is quantized as a whole by `quantize_row_i8_per_row`:
   `g = max(max|x|, 1e-5)`, `s = (1/g)·127` (torch's evaluation order), `q = clamp(nearbyint(x·s), −128, 127)`
   (halves to even, as `torch.round`), written into Q8_0/Q8_K blocks with block scale **1** (fp16 1.0 is exact)
   and, for Q8_K, the block sums;
2. the unchanged `vec_dot` kernels then return the exact integer sum `Σ c·q` (block scales are 1 on both
   sides, so every partial sum is an integer below 2²⁴ and exact in fp32);
3. the existing scale pass of `ggml_mul_mat_ext` multiplies by the weight's `.scale` and then by the row's fp32
   `g/127` (kept in the work buffer, one float per row).

So the product is `s_w · (g/127) · Σ c·q` with training's codes, up to fp32 rounding. Rows are quantized whole
per thread (each needs its own absmax); GCC vectorizes the code loop to `vroundps`.

**Where it applies.** The qwen2 graph gives the op, and the raw input, to a ternary linear group (q/k/v, o,
gate/up, down) when every weight in it is TQ1_0/TQ2_0/Q2_0/PTQ1_0 and lives in host memory; then the in-graph
fake quantization is skipped. Anything else (weights on a GPU, F32 GGUFs, other types) keeps the in-graph
fake quantization. Because the parameter changes the result, `ggml_backend_dev_supports_op` refuses it on every
non-CPU device: such a matmul is never offloaded and never computed without the quantization. Inside the CPU
backend it takes only the `vec_dot` path (no tiled, llamafile or extra-buffer kernel), or, for prompt batches of
TQ2_0/Q2_0 on x86, the int8 GEMM of Decision 3c, which returns the same bits. Models without
`qwen2.activation_int8_per_token` build the same graph as before (E04 regression).

**Why this design.** Alternatives considered:

- *d = g/127 in every block* (the obvious version): exact for Q8_K (fp32 `d`), but Q8_0's `d` is fp16, which
  rounds `g/127` by up to 2⁻¹² relative (and underflows to subnormals for small rows); Q2_0 and PTQ1_0 use Q8_0.
  Block scale 1 plus one fp32 multiply per output is exact for both and adds no pass (the `.scale` pass exists).
- *keep the in-graph fake quantization and only change the CPU requantization* (as an ignorable hint: requantizing
  `q·g/127` per row recovers `q` exactly): backend-safe without the guard, but keeps the 7 extra graph ops per
  quantization point and the single-threaded `pool_1d`.
- *a new quantized activation type or op that outputs int8 rows*: the matmul would need a new src1 type on
  every backend; the op parameter reuses every existing ternary `vec_dot` kernel unchanged.
- *bitnet.cpp's I2_S*: per-tensor activation scale (one scale for all tokens), not what this student was
  trained with.

Open for upstream: the name and slot of the parameter (an op parameter that changes semantics, next to the
precision fields that only grant permissions), GPU implementations (not written: CUDA's quantized matmuls quantize
activations into block formats of their own, so the same treatment would be needed there; until then GPU-resident
ternary weights keep the in-graph emulation), and whether the BitNet graph should use it too.
Results: [E04 "kernel fix"](experiments/E04-parity.md#kernel-fix-exact-per-token-int8-activations-on-the-cpu-2026-12-23).

## Decision 3c: an int8 GEMM for ternary prompt batches on x86 (patch 0007)

**Problem.** With the per-row path the student processed prompts 24% slower than 0.5B Q4\_K\_M on the laptop
(D030; it generates 22% faster). A per-op profile of `llama-bench` pp512 on the laptop (4 threads) put 89% of the
graph time in the ternary matmuls: `vec_dot` computes one dot product at a time and re-unpacks the 2-bit weights for
every token, ~100 GMAC/s on 4 cores. Q4\_K\_M's prompt batches instead go through llamafile's sgemm (its Q5\_0
gate/up, since 896-wide rows cannot be K-quants) and upstream's tiled K-quant GEMM (`ggml-cpu/tiled/`); neither takes
a ternary type, and neither may take the per-row op (its result is defined by the per-row codes).

**What the fork does.** `ggml-cpu/act-i8-gemm.c`, called from `ggml_compute_forward_mul_mat` when the per-row op is
set, src0 is TQ2_0 or Q2_0, src1 has ≥ 4 rows (`GGML_ACT_I8_GEMM_MIN_TOK`), src1/dst are 2-D, and the build has AVX2:

1. **Activations.** Each src1 row becomes its int8 codes followed by their int32 sum (vectorized
   `quantize_row_i8_per_row`: the row max is exact in any order, the scale is the same scalar expression, codes
   round half to even and clamp before conversion, so the codes are identical; 0.16–0.21 ns per element on one
   laptop core, against 1.1 for the scalar loop).
2. **Weights.** Each thread unpacks a panel of 32 weight rows into unsigned codes `c = w + 1 ∈ {0..3}`, group-major:
   for every 4 consecutive k, the 32 rows' 4 codes as 32 dwords (128 bytes). A row's dwords for 16 (zmm) or 8
   (ymm) consecutive groups are built in one register (Q2_0: one byte per group, spread by shifts; TQ2_0: the
   dword at `qs + 32h + 4m` shifted by `2l`), then a 16×16 / 8×8 dword transpose in registers writes whole
   group pieces. ~1–4 µs per panel, under 2% of the panel's GEMM at 512 tokens.
3. **Tile.** Two zmm of panel rows × 8 src1 rows = 16 int32 accumulators; per group of 4 k: two panel loads, eight
   `vpbroadcastd` of the src1 rows' 4 codes, sixteen `vpdpbusd` (u8 codes × s8 activations). The accumulator then
   holds `Σ c·q = Σ w·q + Σ q`; subtracting the row's code sum gives `Σ w·q`. No horizontal reductions: one
   accumulator lane is one output row, and the 32 outputs of a src1 row are contiguous floats. AVX2 builds use
   two ymm × 4 rows with `pmaddubsw` + `pmaddwd` (no int16 saturation: |c·q| pair sums ≤ 768), or AVX-VNNI.
   GCC copied the accumulator of `_mm512_dpbusd_epi32` on every call (the destination is also a source) and spilled
   to the stack; the tile uses an in-place inline-asm `vpdpbusd` under GCC/clang. Single core: 285 GMAC/s, i.e.
   64 int8 MAC per cycle, the VNNI peak.
4. **Epilogue.** `float(Σ w·q)`, times the tensor scale (if it is a single value), times the row scale `g/127`: the
   same two fp32 multiplications, in the same order, as the scale pass that follows `vec_dot` (otherwise that pass
   runs as before).
5. **Scheduling.** Chunks are panels × blocks of src1 rows, taken from the shared chunk counter; src1 is split only
   while there are fewer than 4 chunks per thread (k/v projections have only 4 panels), because each chunk
   unpacks its panel.

**Why the results are the same bits.** For the converter's ternary-v1 files every TQ2_0/Q2_0 block scale is 1, or 0
for all-zero blocks, and the per-row activations are int8 with block scale 1. Then each `vec_dot` returns the exact
integer `Σ w·q` (all its partial sums are integers below 2²⁴, exact in fp32, so their order does not matter), and the
GEMM computes the same integer in int32 and applies the same fp32 multiplications. Blocks with scale 0 are packed
as zero weights (`vec_dot` multiplies their sum by 0). A block scale outside {0, 1} is seen while packing; the whole
matmul is then recomputed on the `vec_dot` path, so a file with real block scales gets exactly the old result.
Checks: a unit test against an int64 reference and against the same rows computed alone (`vec_dot`), and
full-vocabulary logits of whole prompts, gemm vs per-row build ([E17](experiments/E17-ternary-pp-kernels.md)).

**Result** ([E17](experiments/E17-ternary-pp-kernels.md), laptop, 4 threads, same session): student pp512
1390 / 1309 tok/s (two rounds) against 301 / 308 on the per-row path and 471 / 460 for 0.5B Q4\_K\_M, i.e. 2.8–3.0×
Q4\_K\_M; 3.1–3.9× at 8 threads. Generation is unchanged code (one src1 row stays on `vec_dot`).

**Alternatives considered.**

- *Repack TQ2_0/Q2_0 at load time* (an extra buffer type, like `repack.cpp`'s Q4_0x8): saves the per-chunk
  unpack, which is already under 2% at prompt-batch sizes, but needs the extra-buffer machinery for a type whose
  matmul semantics depend on an op parameter, and keeps a second weight copy (or replaces mmap'd data).
- *Dot-product layout* (rows × tokens of 64-k vectors, horizontal sums at the end): no weight transpose, but the
  reductions cost ~14% at K = 896 and the outputs need a transpose.
- *Tokens in the vector lanes, weights broadcast*: the activations would need the transpose instead, and the
  outputs land column-wise in dst (strided stores).
- *llamafile tinyBLAS / upstream's tiled GEMM*: both are built around per-block scales (fp16/fp32 multiplies inside
  the K loop); with scale-1 blocks that work is pure overhead, and the per-row codes would have to be fed in as
  Q8_0/Q8_K blocks.
- *LUT kernels (T-MAC, bitnet.cpp TL1/TL2)*: their gain is in memory-bound generation; for prompt batches the
  laptop is compute-bound, where `vpdpbusd` at 64 MAC/cycle is the ceiling for int8 activations.

**What is left** (laptop pp512 at 4 threads): the ternary matmuls now take ~60% of the graph time at the VNNI
peak; flash attention ~24% (the same 360 ms per 4 runs as Q4\_K\_M: same attention shape), RMS norm ~8% (the
student has 4 norms per layer including the 4,864-wide FFN SubLN; ggml sums squares in double, sequentially, and
changing that order would change stock models' results), SwiGLU ~5%. q/k/v and gate/up each quantize the same input
again (~1% now). Faster prompt processing from here means attention and the norms, which are shared with stock
models and upstream's to change.

Open for upstream: ARM (`sdot`/`i8mm` tiles), AMX, a generic non-AVX2 version (today `vec_dot` everywhere else);
TQ1_0/PTQ1_0 (only the unpack differs); whether the GEMM should also serve plain TQ2_0 models without the per-row
op (it would need per-block scales).

## Getting full logits out of llama.cpp

`examples/logits-dump` adds `llama-logits-dump`: it loads a model once, reads token-id prompts from stdin
(one per line) and writes `int32 n_tokens, int32 n_vocab, float32[n_tokens][n_vocab]` for **every
position** to `--logits-out` (a file or a FIFO), evaluating each prompt from an empty memory with the
context's normal `n_batch`/`n_ubatch`. All common flags work (`-m -t -ngl -c -b -ub -ctk -ctv
--override-kv`). It uses only `llama.h` and `common`, so the identical source also builds against an
unpatched tree (used for the regression check). Alternatives rejected: `llama-perplexity
--kl-divergence` (scores only the second half of fixed-size chunks, not per prompt position),
`llama-eval-callback` (prints tensors as text), and server `n_probs` (only generated tokens, top-N only).

## Regression check on stock Qwen2

The fork must not change stock models. The check compares full-vocab logits from the unpatched build and
the fork on stock Qwen2.5-Coder-0.5B (same GGUF, same flags, CPU) on the E04 prompt set, requiring
bit-identical floats. Status and numbers are in [E04](experiments/E04-parity.md).

## Open questions for upstream

1. Arch choice (A / B / C above), and naming of the SubLN tensors (reuse `attn_sub_norm`/`ffn_sub_norm`).
2. Ternary storage for rows that are not a multiple of 256 (Q2_0 vs a new type), and the quantize fallback.
3. Whether to emulate per-token int8 activations, and if so as graph ops or a dedicated op (the fork now does it
   inside the CPU matmul, Decision 3b; the graph ops remain for other backends).
4. Whether `<tensor>.scale` is the intended way to carry a per-tensor ternary scale (it keeps fp32 precision
   and avoids repeating the scale in every block).
