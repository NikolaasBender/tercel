# E04: Parity of PyTorch fake-quant and llama.cpp logits (Gate 0)

- **Status:** **done: Gate 0 passed** under the relative-KL rule ([D033](../decisions.md#d033-gate-0-parity-relative-kl-replaces-the-absolute-top-1-threshold)), on the E16 one-hour student, 2026-12-23. Regression passed (bit-identical). Serving passed on both machines.
- **Phase:** 0 ([plan](../plan.md#phase-0-prove-the-pipeline-week-1))
- **Paper:** deployment pipeline; parity tolerance for BitDistill students in llama.cpp

## Question

Does a ternary student, converted to GGUF by the tercel llama.cpp fork, compute the same next-token
distributions in llama.cpp as the PyTorch fake-quant model it was exported from? If not, training (or the
runtime) must change before any distillation result can be trusted on the laptop.

## Protocol (fix before running)

Written 2026-12-20 after the tooling smoke tests and the debugging runs listed under Results, before any
run that counts (see Deviations).

- **Hypothesis / expected result:** top-1 agreement ≥ 99% and mean KL < 0.01 nats (plan thresholds) for the
  TQ2_0 GGUF on the CPU backend. Expected small gap from activation quantization: training quantizes per
  token, ggml per block.
- **Model(s):** the dummy student `checkpoints/dummy-student-v1` (stock Qwen2.5-Coder-0.5B, HF snapshot
  `8123ea2e`, after surgery, untrained; ternary-v1, `model.safetensors` sha256 `bfe6c08a…80ee`, made by
  Student). Reference: `tercel.student.load_ternary_v1(path, device="cpu", dtype=float32)` (C1 forward:
  W = scale·codes in fp32, per-token absmax int8 activations, SubLN with eps 1e-6), TF32 off.
- **GGUF variants** (`configs/parity_e04.json`, converted by the fork; each accepted only if two
  conversions are byte-identical):
  - `tq2_0-q8emb-cpu` (**the Gate 0 number**): q/k/v/o/gate/up Q2_0, down TQ2_0, fp32 `.scale`, Q8_0 tied embedding;
  - `tq1_0-q8emb-cpu`: PTQ1_0 / TQ1_0;
  - `tq2_0-f16emb-cpu`, `tq2_0-f32emb-cpu`: embedding precision (stands in for "Q8_0 vs Q6_K"; Q6_K is
    impossible at hidden size 896, see [design note](../llama-cpp-design.md#decision-2-storing-the-ternary-weights));
  - `tq2_0-q8emb-cuda`: same file on the RTX 3090;
  - `f32-cpu`: ternary weights dequantized to F32 (no ggml activation quantization), diagnostic.
  - All with `qwen2.activation_int8_per_token` as written by the converter (true); each GGUF variant is also
    run with `--override-kv qwen2.activation_int8_per_token=bool:false` to measure the in-graph quantizer.
- **llama.cpp:** fork `tercel/qwen2-subln-ternary` (tree `8352ccb0`) on upstream `6a72ead81`, `llama-logits-dump`,
  `-c 4096 -b 4096 -ub 1024 -t 16`, KV cache F16 (server default), one prompt per fresh memory.
- **Data:** `configs/parity_prompts.jsonl`, 200 prompts (sha256 `10d1bcb6…74a0b`), built by
  `scripts/parity_prompts.py` (seed 20261220): llama.vscode-shaped `/infill` prompts rendered by
  `tercel.infill_format.render_infill` (llama-server's own prompt), from ggml-org/llama.cpp@6a72ead8 sources,
  Python 50, C++ 40, TypeScript 30, C 20, CUDA 15, JavaScript 15, Shell 15, Swift 8, Kotlin 7; true middle +
  `<|endoftext|>` appended; 155,134 tokens, 50–3,728 per prompt (median 633).
- **Metrics:** over every position of every prompt (all positions weigh equally): top-1 agreement
  (argmax equal), mean KL(P_torch ‖ P_llama) in nats; also median/p99/max KL, middle-only positions,
  per language, the reference's top-1/top-2 margin (near-tie analysis) and whether llama's argmax is in
  the reference top-2.
- **Thresholds:** pass = top-1 ≥ 0.99 **and** mean KL < 0.01 on `tq2_0-q8emb-cpu`.
- **Regression (fork vs upstream on stock Qwen2.5-Coder-0.5B):** same F32 GGUF, same flags, CPU,
  `llama-logits-dump` built from the identical source against each tree; pass = bit-identical logits at
  every position of all 200 prompts.
- **Gate 0 serving:** the dummy student's TQ2_0 GGUF serves `/infill` from the fork's `llama-server` on the
  workstation and on the laptop (`scripts/parity_gate0.sh`, CPU), with the request and response recorded.
- **Budget:** ~10 min per CPU variant on the workstation (estimate).

### Protocol addendum for the post-fix runs (written 2026-12-22 by Inference2, before any post-fix parity run)

[D014](../decisions.md#d014-gate-0-parity-is-judged-on-a-briefly-trained-student-not-the-untrained-dummy) moved the
parity half of Gate 0 to a briefly trained student. Everything above still holds except:

- **Model:** the ternary-v1 export of E03's 30-minute run (`configs/bench_distill_30min.toml`, Student2, post-fix),
  delivered at `checkpoints/e03-student-ternary-v1/` (the config's original guess was
  `runs/e03/bench_distill_30min/d2048_mb8_30min/student-ternary-v1/`), accepted only if its `SHA256SUMS` checks and its
  sha256 matches the one Student2 reports. The dummy student is not re-run (pre-fix export; D014 made it irrelevant).
- **Gate 0 number:** `e03-tq2_0-q8emb-cpu`: Q2_0/TQ2_0 + fp32 `.scale` + Q8_0 embedding, fork CPU build, llama-server
  defaults (flash attention auto, KV F16), the in-graph per-token quantizer as the converter writes it (on). Pass =
  top-1 ≥ 0.99 **and** mean KL < 0.01 over all 200 prompts. Reference: C1 forward on the CPU in fp32, TF32 off.
- **Other variants (all 200 prompts; `configs/parity_e04.json`):**
  - storage: `e03-tq1_0-q8emb-cpu` (TQ1_0/PTQ1_0), `e03-tq2_0-f16emb-cpu` (F16 embedding), `e03-tq2_0-q8emb-cuda`
    (same GGUF on the RTX 3090; only after Student2's "E03 GPU done");
  - activation quantizer: `e03-tq2_0-q8emb-cpu-aqoff` and `e03-tq1_0-q8emb-cpu-aqoff` (in-graph per-token quantizer off,
    so only ggml's per-block Q8_0/Q8_K activation quantization remains);
  - attention and KV: `e03-tq2_0-q8emb-cpu-faoff` (flash attention off), `e03-tq2_0-q8emb-cpu-kvf32` (F32 KV),
    `e03-tq2_0-q8emb-cpu-exact` (both), `e03-tq2_0-q8emb-cpu-aqoff-exact`;
  - F32 weights (ternary dequantized, no ggml activation quantization): `e03-f32-cpu-exact` (in-graph quantizer on),
    `e03-f32-cpu-aqoff-exact` (no activation quantization at all, vs the C1 reference);
  - converter/graph exactness on the trained model: `e03-f32-cpu-refnoaq-exact` (reference *and* llama.cpp without
    activation quantization, exact attention; expected at the fp32 rounding floor);
  - ggml's per-block activation quantization alone: `e03-tq2_0-q8emb-cpu-refnoaq-aqoff` (reference without activation
    quantization vs TQ2_0 with the in-graph quantizer off).
- **Noise floor:** `scripts/parity_noise_floor.py --export <export> --tag e03 --limit 50` (PyTorch fp32 vs fp64, same
  model, C1 quantizer on and off). It says how much disagreement rounding alone causes on the trained student.
- **Regression:** `scripts/parity_regression.py --gguf checkpoints/gguf/qwen2.5-coder-0.5b-f32.gguf` on the fresh stock
  F32 GGUF (three conversions byte-identical, sha256 `1f6cbcba…5c38`), all 200 prompts, pass = bit-identical logits.
- **If Gate 0 fails**, the diagnosis attributes the gap with the variants above: per-token vs per-block activation
  quantization (aq on vs off, F32 vs TQ2_0 weights), flash attention (faoff), KV precision (kvf32), against the noise
  floor; the verdict and the next step follow from the measured contributions.
- **Threads:** 16 for both sides (the config), started only after Student2's "E03 timed runs done"
  (host-load rule); runs are sequential, never two at once.
- **Speed (D013, early signal):** `llama-bench -p 512 -n 128 -r 5`, fork CPU build, on the trained student's TQ2_0 GGUF
  with `qwen2.activation_int8_per_token` true vs false (a copy of the GGUF with that one key flipped by
  `gguf_set_metadata.py`; `llama-bench` has no `--override-kv`). Workstation only; the laptop run decides D013.

## Environment

| Field | Value |
| --- | --- |
| Date started | 2026-12-20 (tooling and debugging, pre-fix); post-fix runs from 2026-12-22 |
| Git commit | post-fix: tercel `156318f` + uncommitted work of the 2026-12-22 agents (dirty; each `summary.json` records it) |
| Machine | 3090 workstation, Ryzen 9 3950X (16 cores / 32 threads, AVX2), **48 GB after the bad DIMM was removed** (D022/D023; pre-fix: faulty RAM, D012); laptop XPS 13 9310 for serving |
| GPU, driver, CUDA | RTX 3090, 570.195.03, CUDA 12.6.85 (nvcc in `nvidia/cuda:12.6.3-devel-ubuntu24.04`) / venv runtime 12.6.77; used only by the `*-cuda` variant |
| torch / transformers / numpy | 2.14.1+cu126 / 5.27.1 / 2.5.5 (workstation, venv verified against wheel RECORD hashes 2026-12-22); laptop converter env: torch 2.11.0+cpu, transformers 5.27.1 |
| llama.cpp | upstream `6a72ead81`; fork `5a3f8e012`, tree `8352ccb0f5c58299889946949cf0ca7077d39ab1` (same on both machines). Post-fix workstation builds (clean, 2026-12-22, two O_DIRECT hash passes agree): fork build-cpu SHA256SUMS `982aed0d…22f1` (gcc 14.2.0, `-march=native`), fork build-cuda `f3723bb8…5d78`, upstream build-cpu `beab82a6…3430` ([runbook](../runbook.md#verification-log)) |
| Prompts | `configs/parity_prompts.jsonl`, sha256 `10d1bcb6…74a0b`, re-generated twice post-fix (and again after Data2's NFC tokenizer fix) with an identical hash |
| Command | `uv run python scripts/parity.py --config configs/parity_e04.json --variant <name>` |
| Run dir | `runs/parity/<variant>/` (pre-fix runs moved to `runs/parity-prefix/`) |

## Results

### Post-fix (2026-12-22, workstation after D022/D023; these are the reference numbers)

**Regression, fork vs upstream on stock Qwen2.5-Coder-0.5B: PASS.** `scripts/parity_regression.py --gguf
checkpoints/gguf/qwen2.5-coder-0.5b-f32.gguf --threads 8` (15:19–16:13): **155,134 / 155,134 positions bit-identical**
over all 200 prompts, max |Δ| = 0. Same F32 GGUF (`1f6cbcba…5c38`, O_DIRECT hash unchanged after the run), CPU, ctx 4096,
batch 4096, ubatch 1024, KV F16, flash attention auto; upstream `6a72ead81` vs fork `5a3f8e012` (tree `8352ccb0…`).
`runs/parity/regression/summary.json`. The fork's converter also writes the stock model byte-identically to upstream's
(three F32 conversions, two upstream and one fork, all `1f6cbcba…`).

**Gate 0 parity on the E03 student** (`checkpoints/e03-student-ternary-v1`, `model.safetensors` `ebc34d86…2996`, 608 steps):
running. GGUF `e03-student-tq2_0.gguf` (two conversions identical) sha256 `d3141d8a…9a5b`, 249,634,176 B. A 3-prompt smoke
check (1,695 positions; **not a result**, only a signal) gave top-1 0.868 / mean KL 0.0237 for the Gate 0 configuration and
0.881 / 0.0158 with the in-graph quantizer off, with mean reference entropy 5.17 nats. If the full runs agree, the Gate 0
thresholds are not met; the grouped diagnostics and the fp32-vs-fp64 noise floor decide why.

Numerical invariances measured for this setup (used to run variants together, see Deviations): llama.cpp CPU logits are
bit-identical at 16, 8 and 3 threads (3 prompts, Gate 0 GGUF); the PyTorch CPU reference is bit-identical at 16, 8 and 4
torch threads (2 prompts); a grouped run reproduces a single-variant run's `positions.npz` exactly.

### Pre-fix (superseded): debugging runs (workstation, faulty RAM, **untrusted**; first 10 prompts = 8,587 positions)

These ran on 2026-12-20 while the tooling was being written; they are not the protocol runs and do not
count for Gate 0. GGUF hashes were stable across each run (O_DIRECT sha256 before = after).

| reference | llama.cpp side | top-1 | mean KL | max KL |
| --- | --- | --- | --- | --- |
| C1 (per-token int8 acts) | TQ2_0/Q2_0 + Q8_0 emb, no in-graph act quant (3 prompts, 1,695 pos.) | 0.389 | 0.661 | 2.22 |
| act quant off | F32 weights, no act quant, KV F16 | 0.968 | 0.00135 | 0.077 |
| act quant off | F32 weights, no act quant, KV F32 | 0.968 | 0.00135 | 0.077 |
| C1 | F32 weights, no act quant | 0.419 | 0.584 | 3.39 |
| C1 | F32 weights, in-graph per-token int8 act quant, KV F32 | 0.354 | 0.766 | 3.77 |
| C1 | F32 weights, in-graph per-token int8 act quant, KV F16 | 0.354 | 0.766 | 3.77 |
| act quant off (GPU ref) | TQ2_0/Q2_0 + Q8_0 emb, no in-graph act quant | 0.725 | 0.095 | 0.531 |
| act quant off | F32 weights, no act quant, KV F32, **flash attention off** | 0.99988 | 6.3e-9 | 2.3e-7 |
| C1 | F32 weights, in-graph act quant, KV F32, flash attention off | 0.435 | 0.543 | 2.36 |
| **noise floor:** PyTorch fp64, C1 | PyTorch fp32, C1 (`scripts/parity_noise_floor.py`) | 0.441 | 0.526 | 2.32 |
| noise floor: PyTorch fp64, act quant off | PyTorch fp32, act quant off | 0.99988 | 2.9e-9 | 1.0e-7 |
| stock Qwen2.5-Coder-0.5B, HF fp32 | stock F32 GGUF, default flags (FA auto, KV F16) | 0.9993 | 2.1e-6 | 0.0020 |
| stock, HF fp32 | stock F32 GGUF, KV F32, flash attention off | 1.0 | 2.8e-11 | 1.2e-8 |

What these show (pending confirmation on fixed hardware):

1. **Converter and graph are exact.** Without activation quantization, llama.cpp (F32 weights, flash attention
   off, F32 KV) matches the PyTorch reference to KL 6.3e-9, the same as PyTorch fp32 vs fp64 (2.9e-9).
2. **The in-graph per-token int8 quantizer is bit-faithful where it can be:** at position 0 of every prompt (no
   attention mixing), KL is 3.8e-12 with the quantizer on in all 24 layers. From position 1 on, attention rounding
   differences flip quantizer decisions.
3. **The untrained dummy student is numerically chaotic under per-token int8 activations:** two *PyTorch*
   evaluations differing only in float precision disagree at top-1 0.441 / mean KL 0.526. The plan's thresholds
   (≥ 0.99, < 0.01) cannot be met on this model by any implementation, so it cannot decide Gate 0's parity part.
   This is the "degenerate dummy" case the task anticipated; the fix is a briefly trained student (below).
4. llama.cpp's CPU **flash attention** costs KL 1.35e-3 on the chaotic dummy and 2.1e-6 on the healthy stock model;
   KV cache F16 vs F32 made no measurable difference.

Next (post-fix): Student's `configs/bench_distill_30min.toml` (30 min, ~620 steps, `export=true`) writes a trained
ternary-v1 export to `runs/e03/bench_distill_30min/d2048_mb8_30min/student-ternary-v1/`; the `e03-*` variants in
`configs/parity_e04.json` run the protocol on it (`e03-tq2_0-q8emb-cpu` is the Gate 0 number;
`e03-tq2_0-q8emb-cpu-aqoff` measures the in-graph quantizer; `e03-f32-cpu-exact` the exact-attention floor).
Then `scripts/parity_regression.py --gguf <stock F32 GGUF>` for the bit-identity regression.

### Gate 0 serving

| Machine | Build | GGUF | Request | Response | Status |
| --- | --- | --- | --- | --- | --- |
| workstation, 2026-12-20 23:49, CPU (-t 32), **pre-fix** | fork tree `8352ccb0`, build-cpu | `dummy-student-v1-tq2_0.gguf`, two conversions identical, sha256 `093603b7…26d9`, act quant on | `runs/gate0-ws/request.json` (llama.vscode-shaped `/infill`, one extra chunk, greedy, n_predict 32) | HTTP 200, 32 tokens of garbage (`"aced__::eredKeyValue Publisher(master …"`), 49 prompt tokens | serves; decode 1,470 ms/token (machine at load ~24 with other jobs; not a latency number, but see open problems) |
| laptop, 2026-12-20 23:55 EST, CPU | fork tree `8352ccb0` (built from `patches/llama.cpp/`), native AVX-512, server build 13563 (`79aa1089`) | converted on the laptop from the sha-verified export, two conversions identical, sha256 `093603b7…26d9` (same as the workstation's), 249,634,144 bytes, act quant on | same (`~/tercel/runs/gate0/request.json`) | HTTP 200 in 0.58 s, 32 tokens of garbage (`"� leveling native Request:(coder(builderPATCH …"`), 49 prompt tokens; prompt 227.5 ms (215 tok/s), decode 346.5 ms for 32 tokens (**89.5 tok/s**) | **serves** (recorded by the parent from `~/tercel/runs/gate0/`, 2026-12-21) |

### Kernel fix: exact per-token int8 activations on the CPU (2026-12-23)

Written by Kernel (work log: [2026-12-23-Kernel](../journal/worklogs/2026-12-23-Kernel.md)); Inference2's sections
above are unchanged. Design: [llama-cpp-design.md, Decision 3b](../llama-cpp-design.md#decision-3b-exact-per-token-int8-activations-in-the-cpu-matmul-patches-00050006).

**Change.** The grouped runs put the whole gap in activation quantization, and the obvious suspect was ggml
requantizing the already-int8 activations per Q8_K/Q8_0 block inside the ternary matmuls. Fork commits `ea2b8dfbb`
and `10a613c56` (patches `0005`, `0006`) add `GGML_ACT_QUANT_INT8_PER_ROW`: on the CPU, a ternary matmul now
quantizes each token's row itself with training's quantizer (one absmax scale per row; `(1/g)·127` as torch
evaluates `127.0/g`; halves to even) into blocks of scale 1, takes the exact integer dot product, and applies
`g/127` in fp32. The in-graph fake quantization is skipped for those matmuls. Unit test
`tests/test_parity_rowquant.py` (8 cases, TQ1_0/TQ2_0/Q2_0/PTQ1_0): through a real ggml CPU matmul, an identity
weight returns `act_quant_int8(x)` exactly and a random ternary weight returns exactly `fl(Σc·q · g/127)`, on rows
with > 300 exact .5 ties, an all-zero row and a row under the 1e-5 clamp.

**Results** (workstation, fork worktree `third_party/llama.cpp-tercel-rowq` at `10a613c56`, built clean in its own
`build-cpu`; tercel `207e325` + uncommitted work; C1 reference on CPU; `configs/parity_e04_kernel.json` and
`configs/parity_e04_kernel_fp64.json`; `scripts/parity.py ... --llama-dir third_party/llama.cpp-tercel-rowq
--run-suffix=-rowq[-ref64]`; 2–4 llama.cpp threads, 4 torch threads, both measured bit-invariant):

| llama.cpp (new path) | reference | prompts (positions) | top-1 | mean KL | top-1, margin ≥ 0.1 |
| --- | --- | --- | --- | --- | --- |
| **Gate 0 file** (TQ2_0+Q2_0, Q8_0 emb, FA auto, KV F16) | C1 fp32 | 10 (8,587) | **0.8518** | **0.0234** | 0.9079 |
| TQ1_0+PTQ1_0, Q8_0 emb, defaults | C1 fp32 | 10 (8,587) | 0.8518 | 0.0234 | 0.9079 (bit-identical arrays to TQ2_0) |
| *old path, same 10 prompts* (Inference2's KV F32 run / TQ1_0 run) | C1 fp32 | 10 (8,587) | 0.8534 / 0.8485 | 0.0253 / 0.0256 | 0.9086 / 0.9018 |
| TQ2_0+Q2_0, **F32 emb**, KV F32, FA off | C1 fp32 | 3 (1,695) | 0.8779 | 0.0140 | 0.9392 |
| Gate 0 file | C1 **fp64** | 10 (8,587) | 0.8533 | 0.0237 | 0.9088 |
| TQ2_0+Q2_0, F32 emb, KV F32, FA off | C1 fp64 | 10 (8,587) | 0.8837 | 0.0142 | 0.9348 |
| *noise floor:* PyTorch C1 fp32 (Inference2, `noise-floor-e03.out`) | C1 fp64 | 50 (34,265) | 0.8843 | 0.0148 | – |

Position 0 (the same first token in every prompt, no attention mixing), F32 embedding: KL against the fp64
reference **3.3e-13**, against the fp32 reference 0.140. A probe (`scripts/parity_pos0_probe.py`) shows why: PyTorch
fp32 and fp64 agree on every int8 code at the first 10 of the 168 quantization points (7 per layer); at the 11th, the
`o_proj` input of layer 1, one value lies 9e-7 from a .5 tie and they round it differently, after which up to ~4,000 codes per point differ and KL(fp64 ‖ fp32) =
0.144. The new llama.cpp path, whose matmuls are exact integer sums, lands on the fp64 side (KL 2e-13). The old path
at position 0 differs from the new one by KL 0.18.

**Gate 0 verdict (parity half): FAIL** against D014 (top-1 ≥ 0.99, mean KL < 0.01): 0.852 / 0.0234 on the first 10
prompts for the Gate 0 file, after the fix. What is left is not the runtime:

1. The kernel is exact where exactness is checkable (codes; position 0 matches the fp64 C1 function to 3e-13; TQ1_0
   and TQ2_0, two different kernel families, now give bit-identical logits).
2. From the first attention step on, fp32-level differences (softmax, RoPE, norms, summation order) flip near-tie
   codes, and this 608-step student turns each flip into a different quantization-noise realization. With an F32
   embedding the new path sits at the PyTorch fp32-vs-fp64 noise floor (0.884 / 0.014 on 10 prompts, against
   0.884 / 0.015 for the floor on 50): no fp32 implementation, PyTorch's own included, can meet the thresholds on this model. That is D026's first
   branch: the student is too uncertain for a logit-parity gate (mean reference entropy 5.5 nats).
3. The Q8_0 tied embedding adds about 0.009 mean KL on top (0.0234 vs 0.0142; position 0 alone: 0.56 vs 3e-13).
4. The fix itself barely moves the pooled numbers (KL −7 %, top-1 unchanged on these 10 prompts): requantization
   was a smaller error than the reference's own rounding sensitivity.

### Gate 0 verdict (D033 relative KL), E16 one-hour student (2026-12-23)

Student: E16 export `student-ternary-v1-t3600s` (lr 1e-4 on the FIM distill shards, 1,296 steps, 21.2M tokens, model sha `c5c2cca0…`). Fork `10a613c56` with the per-row int8 path, CPU, 4 llama.cpp threads, Gate 0 settings. Prompts: the first 20 parity prompts (17,014 positions), the same ones the E16 noise floor used. Run by the parent with `scripts/parity.py --variant e16-t3600-tq2_0-q8emb-cpu e16-t3600-tq2_0-f32emb-cpu --limit 20` (log `runs/parity/gate0-e16-t3600-limit20.out`).

| Comparison | mean KL | ratio to floor | p99 KL | top-1 | top-1 where margin ≥ 0.1 |
| --- | --- | --- | --- | --- | --- |
| PyTorch fp32 vs fp64 (noise floor, E16) | 0.00150 | 1.00 | – | 0.971 | 0.996 |
| llama.cpp TQ2\_0+Q2\_0, **Q8\_0 embedding (deployment GGUF)** | **0.00266** | **1.78** | 0.0071 | 0.961 | 0.992 |
| llama.cpp TQ2\_0+Q2\_0, F32 embedding | 0.00191 | 1.28 | 0.0052 | 0.968 | 0.995 |

**Verdict: PASS.** For the deployment GGUF, mean KL is 0.00266 (< 0.01) and 1.78× the floor (≤ 3×). `parity.py`'s own `pass` field still applies the superseded D014 top-1 rule and says false; under D033 that number is a diagnostic. The Q8\_0 embedding accounts for most of the gap above the floor (1.78× against 1.28× with F32).

**50-prompt confirmation** (D035; same export, floor re-measured on the same 50 prompts and 34,265 positions; finished 2026-12-23 06:33 EST; `runs/parity/gate0-e16-t3600-limit50.out`, `runs/parity/noise-floor-e16-t3600-limit50-fp32-vs-fp64-limit50/`):

| Comparison | mean KL | ratio to floor | top-1 |
| --- | --- | --- | --- |
| PyTorch fp32 vs fp64 (floor) | 0.00151 | 1.00 | 0.971 |
| llama.cpp, Q8\_0 embedding (deployment) | **0.00268** | **1.78** | 0.962 |
| llama.cpp, F32 embedding | 0.00192 | 1.27 | 0.967 |

The 50-prompt numbers match the 20-prompt screen to within 0.01 in the ratio. **Gate 0: PASS** under D033 and D035.

## Deviations from protocol

- The protocol was written after the debugging runs above (same day, before any counted run).
- "TQ2_0" is a TQ2_0 + Q2_0 mix and "TQ1_0" a TQ1_0 + PTQ1_0 mix: TQ*_0 cannot hold rows of 896 values.
- "Q8_0 vs Q6_K embedding" became Q8_0 vs F16/F32: Q6_K cannot hold rows of 896 values either.
- Java, Go, Rust and C# are missing from the prompt languages (no such sources in the pinned llama.cpp tree).
- The model that decides the parity part changes from the untrained dummy to a briefly trained student (finding 3).
- No counted run before 2026-12-22: the workstation RAM was faulty (D012).
- Post-fix (2026-12-22): the regression ran with 8 llama.cpp threads instead of 16 (host-load rule; it is a bit-identity test
  between two builds with identical flags). The E04 variants run in groups that share one PyTorch reference pass
  (`scripts/parity.py --variant A B ...`), with 4 llama.cpp threads per variant and 8 PyTorch threads (config changed from 16):
  under a load average of 60–77 a single-variant run extrapolated to > 2.5 h per variant. Thread counts change no number
  (bit-identical, measured above). The export landed at `checkpoints/e03-student-ternary-v1`, not the path in the addendum's
  first draft. The `e03-tq2_0-q8emb-cuda` run was stopped (it held the GPU while CPU-starved) and is still to do.

## Takeaways

Post-fix: the fork does not change stock Qwen2 at all (bit-identical logits at 155,134 positions, byte-identical
conversions). Pre-fix debugging suggested the converter, SubLN graph, scales and in-graph quantizer reproduce the C1 forward
to rounding level; the `e03-f32-cpu-refnoaq-exact` run re-tests that on the trained student. Gate 0 verdict: **not yet
decided** (runs in progress; the 3-prompt smoke signal is below the thresholds). The serving half passed pre-fix on both
machines (dummy student; laptop 89.5 tok/s decode on one 49-token prompt, not a benchmark).
