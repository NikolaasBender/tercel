# 2026-12-20 worklog: Inference (Phase 0 inference spike, E04, Gate 0)

Append-only. Times are workstation local (CET). tercel commit at start: `f099604` (dirty: other agents' work).

## Builds (C2)

- ~22:44 Cloned `https://github.com/ggml-org/llama.cpp` to `third_party/llama.cpp`. master HEAD =
  `6a72ead8115d17ffe8d37bd32d49cd1135548f96` ("model : add Quark (QuarkForCausalLM) (#34041)", committed
  2026-12-20 22:53 +0100, build number 13559). Pinned in `configs/llama.env`.
- Workstation CPU build (host gcc 14.2.0, cmake, ninja):
  `cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF && cmake --build build-cpu -j 16`
  → ok in 78 s. 47 tools in `build-cpu/bin`.
- Laptop: `git clone` + `git checkout 6a72ead8…` in `~/tercel/third_party/llama.cpp`; no cmake on the laptop, so
  `pipx install cmake` → cmake 4.5.1 in `~/.local/bin`. gcc 13.3.0. Built under `flock ~/tercel/laptop.lock`
  with `-DGGML_NATIVE=ON` (→ `-march=native`, the log says "Adding CPU backend variant ggml-cpu: -march=native"),
  `-j 4` (laptop had ~2 GB RAM free, 3 GB swap 2 GB used). 221 s wall. `llama-cli --version` →
  `1.2.0-dev (build 13559, commit 6a72ead81) built with GNU 13.3.0`.
- Workstation CUDA build: host has no nvcc. Pulled `nvidia/cuda:12.6.3-devel-ubuntu24.04` (12.6.3 chosen to match
  the uv venv's torch cu126 wheels: `nvidia-cuda-runtime-cu12` 12.6.77, `nvidia-cublas-cu12` 12.6.4.1). Derived
  image `tercel/llama-builder:cuda12.6.3` (+cmake, ninja, git). Repo mounted at the same absolute path, run as
  my uid, so RPATHs work on the host.
  - Attempt 1 failed at link: `undefined reference to cuGetErrorString / cuMemMap ...` (no driver libcuda in
    the container). Fix: `-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined` (what upstream's
    `.devops/cuda.Dockerfile` does). Attempt 2 ok.
  - First host run failed: `libnccl.so.2: cannot open shared object file` (Data hit this too at ~23:00).
    Fix: `scripts/llama.sh` puts venv `nvidia/{cuda_runtime,cublas,nccl}/lib` on `LD_LIBRARY_PATH`.
  - `scripts/llama.sh llama-server --list-devices` → `CUDA0: NVIDIA GeForce RTX 3090 (24131 MiB, 22381 MiB free)`.
  - `scripts/llama.sh llama-bench -m checkpoints/gguf/qwen2.5-coder-0.5b-f32.upstream.gguf -ngl 99 -p 512 -n 64`
    → pp512 9872.97 ± 3720.62 t/s, tg64 292.62 ± 6.44 t/s (machine shared with other agents' jobs, load avg ~35).
  - `/infill` smoke test on that model, CUDA: `{"input_prefix":"def add(a, b):\n    return ","input_suffix":"\n","n_predict":8,"temperature":0}` → `"a + b\n"`.
- `convert_hf_to_gguf.py` with the uv env failed first: `ModuleNotFoundError: No module named 'sentencepiece'`
  (Qwen2Model.set_vocab tries sentencepiece first and only catches FileNotFoundError). Fix:
  `flock /tmp/tercel-uv.lock uv add sentencepiece` (0.2.3). Then
  `scripts/llama.sh convert ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B/snapshots/8123ea2e…/ --outtype f32 --outfile checkpoints/gguf/qwen2.5-coder-0.5b-f32.upstream.gguf` → ok, 290 tensors, 1.98 GB.
- Fork CPU build: host gcc 14.2 crashed with **internal compiler errors (segfaults) in a different file on each
  attempt** (rwkv6qwen2.cpp, mtmd unity build, common/jinja/value.cpp, stl_vector.h, stl_algobase.h), with load
  average 35–40 from other jobs; the identical upstream tree had built fine at -j16 an hour earlier. Retried in a
  loop at -j6/-j8; succeeded on the 5th overall attempt. Unexplained; possibly memory pressure or a flaky host.
  Logged in the runbook.
- Messaged SafimBaselines and EvalSets (~23:05) that the upstream builds are ready; told Data the nccl fix.

## Spike: what upstream already has, and the block-size problem

- Upstream at this SHA has: `bitnet` arch with `attn_sub_norm`/`ffn_sub_norm` (src/models/bitnet.cpp);
  generic optional per-tensor weight scales `<tensor>.scale` applied by `ggml_mul_mat_ext` (CPU + CUDA), created
  automatically by `create_tensor` for any matmul weight; ternary types TQ1_0 (block 256, 1.69 bpw), TQ2_0
  (block 256, 2.06 bpw), **Q2_0** (block 64, 2.25 bpw, values {-1,0,1,2}·d, AVX2 + CUDA MMQ/MMVQ kernels, PR
  #24448, 2026-07-07) and **PTQ1_0** (block 128, 1.75 bpw, base-3 ternary, generic C only on x86, no CUDA,
  PR #29672, 2026-12-14).
- **Finding:** Qwen2.5-Coder-0.5B has hidden size 896 = 3.5 × 256. TQ1_0/TQ2_0 need rows that are a multiple of
  256, so only `ffn_down` (input 4864 = 19 × 256) can be TQ*; q/k/v/o/gate/up (input 896) cannot. `llama-quantize`
  silently falls back to **Q4_0** for them (`fallback_type_for`, src/llama-quant.cpp), and Q4_0 does not
  represent {-s, 0, +s} exactly with its own quantizer (d = max/-8 maps one sign to ±8 and the other to ∓7·d,
  i.e. -0.875 s). Same for the embedding: Q6_K is block 256 and falls back to Q8_0, so a Q6_K embedding is
  impossible at hidden 896.
- Converter decision for the spike: `--outtype tq2_0` → TQ2_0 where the input size is a multiple of 256, else
  Q2_0; `--outtype tq1_0` → TQ1_0, else PTQ1_0. Both represent {-1,0,+1} exactly. Block scale d = 1 (exact in
  fp16) and the fp32 absmean scale goes into `<name>.scale` (F32, shape [1]) so the scale is not rounded to fp16
  either.

## Spike implementation (fork worktree `third_party/llama.cpp-tercel`, branch `tercel/qwen2-subln-ternary`)

- gguf-py: `ATTN_SUB_NORM`/`FFN_SUB_NORM` added to `MODEL_ARCH.QWEN2`; HF names `model.layers.{bid}.self_attn.sub_norm`
  and `model.layers.{bid}.mlp.sub_norm` mapped to them. New key `{arch}.activation_int8_per_token` + writer method.
- `src/models/qwen2.cpp`: optional `attn_sub_norm` {n_embd} / `ffn_sub_norm` {n_ff} (`TENSOR_NOT_REQUIRED`, both or
  neither per layer); graph wired like `bitnet.cpp` (attention with wo=NULL → RMSNorm → wo (+wo_b); FFN without down →
  RMSNorm → down). With `qwen2.activation_int8_per_token` (hparams `act_int8_per_token`) the inputs of q/k/v, o,
  gate/up and down go through a per-token absmax int8 fake quantizer built from abs/pool_1d/clamp/scale_bias/div/
  mul/round (no new kernels).
- Converter (`conversion/qwen.py`, `conversion/base.py`, `convert_hf_to_gguf.py`): ternary-v1 detection from
  `config.json["tercel"]`, validation of codes/scales/declared quantizers, direct packing (block d = 1) to
  TQ2_0|Q2_0 or TQ1_0|PTQ1_0 by row length, round-trip assert, fp32 scale as `<tensor>.scale`; Q8_0 embedding by
  default; new generic `--token-embd-type`. Non-ternary outtypes get exact fp32 `scale*codes`.
- `examples/logits-dump` → `llama-logits-dump` (full-vocab logits at every position, FIFO streaming).
- First conversion of `checkpoints/dummy-student-v1` with `--outtype tq2_0`: q/k/v/o/gate/up → Q2_0, down → TQ2_0,
  token_embd Q8_0, 249,634,112 bytes. Served `/infill` on the workstation fork CPU build (garbage output as expected:
  `"erkwarz(Createメンバー+xml(coder policy(sp"`, 8 tokens). This GGUF predates the RAM alert and is untrusted.

## Parity tooling

- `scripts/parity_prompts.py` → `configs/parity_prompts.jsonl`: 200 prompts, seed 20261220, rendered with Data's
  `tercel.infill_format` (vscode_request + render_infill, i.e. llama-server's own /infill prompt) from files of
  ggml-org/llama.cpp@6a72ead8 (MIT): python 50, cpp 40, typescript 30, c 20, cuda 15, javascript 15, shell 15,
  swift 8, kotlin 7 (no Java/Go/Rust/C# source in that tree). Middle = 1–4 lines (150) or a 1–80 char span (50),
  appended teacher-forced + <|endoftext|>. Prefix window ∈ {4,16,64,256} lines, suffix ∈ {0,8,64}, extra chunks ∈
  {0,0,1,4,16}; prompts > 4096 tokens redrawn. 155,134 tokens; length min 50 / p10 131 / p25 285 / median 633 /
  p75 1064 / p90 1664 / max 3728. File sha256 10d1bcb68c88d795683d2dffa9cd985fa9a43c33d13fed33fae8f1c257b74a0b.
- `src/tercel/parity/` (LlamaLogits FIFO runner, position_metrics, summarize), `scripts/parity.py`,
  `configs/parity_e04.json`, `tests/test_parity.py` (6 tests incl. converter exactness on a tiny 2-layer export
  for tq2_0 and tq1_0; passed twice, 55 s each).
- First runner bug: `--no-warmup` is not a flag at this SHA, the tool died and the Python side blocked forever in
  `open(fifo)`. Fixed: FIFO opened O_RDWR + select() with a liveness check.

## Hardware: workstation RAM flips (D012 per Main)

- 23:0x `sha256sum` of the HF Qwen2.5-Coder-0.5B blob looked wrong; it was my mistake: the shared-blob file name is
  the **xetHash** (f4308f5b…), the LFS sha256 is aff8914e… (HF paths-info API) and the content matches it. Told Main.
- Two F32 conversions of stock Qwen2.5-Coder-0.5B (upstream 22:50, fork 23:06): files differ in 2 tensors.
  Words with non-zero low 16 bits (impossible for bf16-origin data): upstream `blk.11.ffn_down.weight` idx 2175879
  (0xbc582000, source bf16 0xbc58) and idx 2176027 (0x3cb20400, source 0x3cb2); fork `token_embd.weight` idx
  119480043 (0x3c320400, source 0x3c32). Same 0x2000 flip at idx 2175879 seen through both files' reads.
- Same upstream GGUF hashed three times within ~15 min: cached 96dd12e3…, cached 5f13c472…, O_DIRECT 443c36be….
  The page cache itself flips bits. Main later confirmed with a RAM test (4 bad words in 2 passes of 16 GiB).
- A tq2_0 conversion at ~23:15 crashed inside numpy `isin` with `IndexError: index 70368744177664` (= 2^46, a flipped
  high bit in an index array).
- Mitigations in code: `scripts/parity.py` accepts a converted GGUF only when two conversions give identical O_DIRECT
  hashes, stores `<gguf>.sha256`, re-checks it before and after every run, and checks the export's SHA256SUMS.
- Per Main (23:2x): no results/artifacts for keeps on the workstation until the RAM is fixed; everything produced
  there today is **pre-fix, untrusted**.

## Parity debugging (workstation, untrusted, 10 prompts = 8,587 positions, CPU reference fp32, llama CPU)

| reference | llama.cpp GGUF | top-1 | mean KL | max KL |
| --- | --- | --- | --- | --- |
| C1 (per-token int8 act quant) | TQ2_0/Q2_0 + Q8_0 emb (3 prompts, 1,695 pos.) | 0.389 | 0.661 | 2.22 |
| act quant off | F32 (scale·codes), KV f16 | 0.968 | 0.00135 | 0.077 |
| C1 | F32 (scale·codes), KV f16 | 0.419 | 0.584 | 3.39 |
| act quant off | TQ2_0/Q2_0 + Q8_0 emb, KV f16 (GPU ref, pre-lock) | 0.725 | 0.0951 | 0.531 |

Reading: the converter and graph are close to right (row 2); almost all of the gap is the reference's per-token int8
activation quantizer, which llama.cpp does not apply (row 3 vs 2). The untrained student is very sensitive to it.
Hypothesis for row 2's residual: llama.cpp's default F16 KV cache. Next: f32 KV diagnostic, and the in-graph
per-token quantizer (`qwen2.activation_int8_per_token`), rebuilt 23:2x.

### Later the same evening (all still workstation, untrusted)

- Bug in my own tooling first: the per-variant `llama` overrides (KV type, `--override-kv`) were not applied in the
  first "kvf32"/"aq" runs (an edit had failed silently); rerun after fixing `lc = {**cfg["llama"], **variant["llama"]}`.
- Rebuilt the fork CPU build with the in-graph per-token int8 quantizer (1st attempt ok, 100 s).
- Results (10 prompts, 8,587 positions):

  | reference | llama.cpp | top-1 | mean KL | max KL |
  | --- | --- | --- | --- | --- |
  | act quant off | F32 weights, aq off, KV F32 | 0.9683 | 0.00135 | 0.0767 |
  | C1 | F32 weights, in-graph aq on, KV F32 | 0.3544 | 0.766 | 3.77 |
  | C1 | F32 weights, in-graph aq on, KV F16 | 0.3544 | 0.766 | 3.77 |

  KV precision changes nothing (identical to 4 digits), so it is not the residual. Turning the in-graph quantizer on
  made agreement with the C1 reference *worse* (0.419 → 0.354).
- `scripts/parity_noise_floor.py --limit 10`: PyTorch fp32 vs PyTorch fp64, same model, same C1 quantizer:
  **top-1 0.441, mean KL 0.526, max 2.32**. Without the activation quantizer: top-1 0.99988, mean KL 2.9e-9, max 1.0e-7.
  So the untrained dummy student with per-token int8 activations is numerically chaotic: rounding noise alone flips
  activation-quantizer decisions and the network amplifies them to KL ≈ 0.5. **No runtime can meet the plan's thresholds
  on this model**, PyTorch itself included. The parity thresholds need a non-degenerate (briefly trained) student.
- But the activation-free comparison (llama F32 vs torch, KL 1.35e-3, top-1 0.968) is far above that 2.9e-9 floor, so
  something in the llama.cpp path differs by more than rounding. Testing flash attention off, and the same comparison on
  the *stock* model (HF fp32 vs llama F32) to see whether it is llama.cpp's general numerics or my graph.
- Result: it was **flash attention**. Dummy, act quant off, llama F32 with `-fa off -ctk f32 -ctv f32`: top-1 0.99988,
  KL 6.3e-9, max 2.3e-7 (= the fp32/fp64 floor). Stock model, HF fp32 vs llama F32: default flags KL 2.1e-6 / top-1
  0.9993; `-fa off`, KV f32: KL 2.8e-11 / top-1 1.0. So converter + SubLN graph + `.scale` are exact.
- In-graph quantizer with exact attention vs C1: top-1 0.435, KL 0.543 (≈ fp32/fp64 floor 0.441/0.526). Position 0 of
  every prompt has KL 3.8e-12 with the quantizer active in all 24 layers → the emulation is bit-faithful; divergence
  starts at position 1 (attention rounding → quantizer flips → chaos).
- Student (23:4x): nothing trained exists (30-min run cancelled by the RAM stop). Post-fix it will produce a trained
  export via `configs/bench_distill_30min.toml` (export=true) at
  `runs/e03/bench_distill_30min/d2048_mb8_30min/student-ternary-v1/`; added `e03-*` variants to `configs/parity_e04.json`.
- Fork series committed on `tercel/qwen2-subln-ternary` (2816c00b6, 0697d78ea, f2f58ebe8, 5a3f8e012) and exported with
  `git format-patch 6a72ead81..HEAD` to `patches/llama.cpp/0001–0004`. Applied with `git am` on the laptop: same tree
  hash `8352ccb0f5c58299889946949cf0ca7077d39ab1` on both machines. Laptop fork build (cmake -j4, under the laptop lock) ok.
- Laptop converter env: `~/tercel/convert-env` (uv venv, Python 3.12, torch 2.11.0+cpu, transformers 5.27.1, numpy 2.5.5).
  Export copied to `~/tercel/checkpoints/dummy-student-v1`, `sha256sum -c SHA256SUMS` all OK on the laptop.
- Gate 0, workstation (23:49, pre-fix): `scripts/parity_gate0.sh "uv run python" third_party/llama.cpp-tercel
  checkpoints/dummy-student-v1 runs/gate0-ws` → two conversions identical (093603b7…26d9), `/infill` HTTP 200, 32
  garbage tokens; but decode 1,470 ms/token, prompt 57 ms/token at -t 32 with load ~24. Unexplained: thread
  oversubscription on a loaded host, or the single-threaded `pool_1d` in the act-quant emulation. Must be measured on
  the laptop (llama-bench with `--override-kv qwen2.activation_int8_per_token=bool:true|false`).
- Gate 0, laptop: `nohup flock ~/tercel/laptop.lock ~/tercel/scripts/parity_gate0.sh ~/tercel/convert-env/bin/python
  ~/tercel/third_party/llama.cpp-tercel ~/tercel/checkpoints/dummy-student-v1 ~/tercel/runs/gate0` queued at ~23:35
  behind EvalSets' E02 runs (pids 179193/179194). Output: `~/tercel/runs/gate0/{env.txt,request.json,response.txt,server.log}`.
- Also wrote `scripts/parity_regression.py` (upstream-vs-fork bit identity; not run: post-fix) and
  `docs/llama-cpp-design.md`, `docs/runbook.md`, `docs/experiments/E04-parity.md`.
