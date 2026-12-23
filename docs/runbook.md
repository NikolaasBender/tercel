# Runbook: llama.cpp builds

How to run, rebuild and pin the llama.cpp binaries every tercel number comes from (contract C2,
[D011](decisions.md#d011-shared-conventions-for-phase-0-and-1-work)). The pins live in
[configs/llama.env](../configs/llama.env); the wrapper is [scripts/llama.sh](../scripts/llama.sh).

## Pins

| Tree | Where | Revision |
| --- | --- | --- |
| upstream | `third_party/llama.cpp` | ggml-org/llama.cpp `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (master HEAD on 2026-12-20, build 13559, "model : add Quark (QuarkForCausalLM) (#34041)") |
| tercel fork | `third_party/llama.cpp-tercel` (git worktree of the upstream clone) | branch `tercel/qwen2-subln-ternary` on top of the same SHA; patches in [patches/llama.cpp/](../patches/llama.cpp/) |

Baselines and students run on the same build: the fork only adds code paths that a stock model never
takes (checked bit for bit, see [E04](experiments/E04-parity.md)), so use the **fork** for anything
that loads a ternary student and either tree for stock models.

## Workstation (3950X + RTX 3090)

Each tree has two builds: `build-cuda/` (RTX 3090, `sm_86`) and `build-cpu/` (host CPU, `-march=native`, AVX2).

```bash
scripts/llama.sh llama-server -m model.gguf -ngl 99 --port 8012      # upstream, CUDA (default)
scripts/llama.sh --backend cpu llama-cli -m model.gguf -p "hi"        # upstream, CPU
scripts/llama.sh --tree tercel llama-server -m student.gguf -ngl 99   # fork, CUDA
scripts/llama.sh --tree tercel --backend cpu llama-logits-dump ...    # fork, CPU
scripts/llama.sh --tree tercel convert <hf-or-ternary-v1-dir> --outtype tq2_0 --outfile x.gguf
scripts/llama.sh --print-bin llama-server                             # absolute path, for launchers
```

- **CUDA binaries run on the host.** There is no `nvcc` on the host, so `--build cuda` compiles inside
  `nvidia/cuda:12.6.3-devel-ubuntu24.04` (image `tercel/llama-builder:cuda12.6.3`, adds cmake + ninja),
  with the repo mounted at the same absolute path so the build's RPATHs stay valid. At run time the
  wrapper puts the uv venv's `nvidia-cuda-runtime-cu12` 12.6.77, `nvidia-cublas-cu12` 12.6.4.1 and
  `nvidia-nccl-cu12` libraries on `LD_LIBRARY_PATH` (the same CUDA 12.6 user-space torch cu126 uses);
  `libcuda.so.1` is the host driver's (570.195.03). Running a `build-cuda` binary directly, without the
  wrapper, fails with `libnccl.so.2` / `libcudart.so.12: cannot open shared object file`.
- Executables are linked with `-Wl,--allow-shlib-undefined` because the build container has no driver
  `libcuda` (as upstream's `.devops/cuda.Dockerfile` does).
- `convert` runs `convert_hf_to_gguf.py` of the chosen tree with the tercel uv env (`gguf` is imported
  from the tree's own `gguf-py`). It needs `sentencepiece` (added to `pyproject.toml` 2026-12-20).
- CMake flags for every build: `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF`
  (+ `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` for CUDA). No HTTPS in the server, no web UI build.

Rebuild (after a pin change or a fork commit), always from an empty build directory, then verify:

```bash
rm -rf third_party/<tree>/build-cpu && scripts/llama.sh [--tree tercel] --build cpu    # host gcc 14.2, ninja
rm -rf third_party/<tree>/build-cuda && scripts/llama.sh [--tree tercel] --build cuda  # container gcc 13.2 + nvcc 12.6.3
scripts/llama.sh [--tree tercel] --verify cpu|cuda   # two O_DIRECT sha256 passes over build-<b>/bin must agree
(cd third_party/<tree>/build-<b>/bin && sha256sum -c ../SHA256SUMS)   # later re-check of a verified build
```

`--verify` writes `build-<b>/SHA256SUMS` only if both passes agree (the D012 acceptance rule for binaries).
`LLAMA_BUILD_JOBS` (default 16) sets the parallelism; use 8 while timing-sensitive jobs run.

Don't edit `scripts/llama.sh` while a `--build` is running: bash reads the script as it executes, and an
edit makes the running wrapper fail after the build (`unexpected EOF`) even though ninja finished.

On 2026-12-20, host gcc 14.2 crashed with random internal compiler errors (segfaults in a different file on
each attempt), most likely from the faulty RAM (D012/D022): the clean post-fix builds of 2026-12-22, at -j8
while other agents' jobs kept the machine busy, had no compiler crash.

## Laptop (XPS 13 9310, i7-1185G7)

```bash
ssh nick@100.100.56.103
flock ~/tercel/laptop.lock ~/tercel/third_party/llama.cpp/build/bin/llama-server -m ~/tercel/models/x.gguf --port 8012
# fork: ~/tercel/third_party/llama.cpp-tercel/build/bin/
```

- Native CPU build (`-DGGML_NATIVE=ON`, so `-march=native`: AVX2, AVX-512 F/BW/DQ/VL/VNNI/VBMI/IFMA),
  gcc 13.3.0, cmake 4.5.1 from `pipx install cmake` (`~/.local/bin/cmake`), GNU make, `-j 4`
  (the laptop had ~2 GB of RAM free). Same CMake flags as the workstation.
- Upstream checkout: `git clone https://github.com/ggml-org/llama.cpp ~/tercel/third_party/llama.cpp && git checkout <SHA>`.
- Fork on the laptop: the patch series is applied with `git am` on a branch of the same checkout
  (`git worktree add ../llama.cpp-tercel <SHA> && git -C ../llama.cpp-tercel am <patches>`), then built the same way.
  Three fork worktrees exist there since 2026-12-23 ([E17](experiments/E17-ternary-pp-kernels.md)), each with its own
  `build/`: `llama.cpp-tercel` (patches 0001–0004, the pre-per-row path), `llama.cpp-tercel-rowq` (0001–0006, branch
  `tercel/rowq`) and `llama.cpp-tercel-pp` (0001–0007, branch `tercel/pp`, the int8 GEMM for ternary prompt batches).
  Use `llama.cpp-tercel-pp` for anything that loads a ternary student; check `git rev-parse HEAD^{tree}` against the
  workstation fork branch after applying patches.
- Take `~/tercel/laptop.lock` around anything CPU-heavy (builds, benchmarks, eval runs). Latency is only
  valid with the laptop otherwise idle.

Rebuild on the laptop:

```bash
cd ~/tercel/third_party/llama.cpp && flock ~/tercel/laptop.lock sh -c \
  '~/.local/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF && ~/.local/bin/cmake --build build -j 4'
```

## Verification log

Rows dated 2026-12-20 are from the faulty-RAM workstation (pre-fix, [D012](decisions.md#d012-artifact-integrity-checks-after-silent-bit-flips-on-the-workstation));
those build directories were deleted on 2026-12-22 and rebuilt from clean (details in
[the Inference2 work log](journal/worklogs/2026-12-22-Inference2.md)).

| Date | Check | Result |
| --- | --- | --- |
| 2026-12-22 | sources: `git fsck --full`, every tracked file re-hashed against the index, `git am patches/llama.cpp/*` on `6a72ead81` | clean; 0 mismatches; tree `8352ccb0…` = fork HEAD tree |
| 2026-12-22 | toolchain: host `dpkg -V` (gcc/g++ 14.2.0, binutils, libc, cmake 3.31.6, ninja 1.12.1); CUDA base image `dpkg -V` (222 packages); builder image rebuilt `--no-cache` | clean (image: only path-excluded man/doc files missing); builder `sha256:a5a1a925…` |
| 2026-12-22 | upstream `build-cpu`, `--verify cpu` | OK, 61 files, SHA256SUMS `beab82a6…3430`; `1.2.0-dev (build 13559, commit 6a72ead81) built with GNU 14.2.0` |
| 2026-12-22 | fork `build-cpu`, `--verify cpu` | OK, 62 files, SHA256SUMS `982aed0d…22f1`; `1.2.0-dev (build 13563, commit 5a3f8e012) built with GNU 14.2.0` |
| 2026-12-22 | upstream `build-cuda` (nvcc 12.6.85, gcc 13.2.0, cmake 3.28.3, sm_86), `--verify cuda` | OK, 62 files, SHA256SUMS `2d74030d…7e09` |
| 2026-12-22 | fork `build-cuda` (same toolchain, includes the in-graph activation quantizer), `--verify cuda` | OK, 63 files, SHA256SUMS `f3723bb8…5d78` |
| 2026-12-22 | upstream build-cpu `llama-completion -p 'def add(a, b):\n    return' -n 8 --temp 0` on the four baseline GGUFs | all `" a + b\n\ndef subtract(a,"` |
| 2026-12-20 | `scripts/llama.sh llama-server --list-devices` | `CUDA0: NVIDIA GeForce RTX 3090 (24131 MiB)` |
| 2026-12-20 | `llama-bench -ngl 99 -p 512 -n 64`, stock Qwen2.5-Coder-0.5B F32, upstream CUDA | pp512 9873 ± 3721 t/s, tg64 292.6 ± 6.4 t/s (machine shared with other jobs) |
| 2026-12-20 | `/infill` on the same model, upstream CUDA, `{"input_prefix":"def add(a, b):\n    return ","input_suffix":"\n","n_predict":8,"temperature":0}` | `"a + b\n"` |
| 2026-12-20 | laptop `llama-cli --version` | `1.2.0-dev (build 13559, commit 6a72ead81) built with GNU 13.3.0` |
