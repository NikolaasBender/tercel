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

Rebuild (after a pin change or a fork commit):

```bash
scripts/llama.sh [--tree tercel] --build cpu    # host gcc 14.2, ninja
scripts/llama.sh [--tree tercel] --build cuda   # container gcc 13.2 + nvcc 12.6.3
```

`LLAMA_BUILD_JOBS` (default 16) sets the parallelism. On 2026-12-20, with the machine loaded by other
jobs (load average ~40), host gcc 14.2 crashed with random internal compiler errors (segfaults in
different files on each attempt); rerunning resumes where ninja stopped.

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
- Take `~/tercel/laptop.lock` around anything CPU-heavy (builds, benchmarks, eval runs). Latency is only
  valid with the laptop otherwise idle.

Rebuild on the laptop:

```bash
cd ~/tercel/third_party/llama.cpp && flock ~/tercel/laptop.lock sh -c \
  '~/.local/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF && ~/.local/bin/cmake --build build -j 4'
```

## Verification log

| Date | Check | Result |
| --- | --- | --- |
| 2026-12-20 | `scripts/llama.sh llama-server --list-devices` | `CUDA0: NVIDIA GeForce RTX 3090 (24131 MiB)` |
| 2026-12-20 | `llama-bench -ngl 99 -p 512 -n 64`, stock Qwen2.5-Coder-0.5B F32, upstream CUDA | pp512 9873 ± 3721 t/s, tg64 292.6 ± 6.4 t/s (machine shared with other jobs) |
| 2026-12-20 | `/infill` on the same model, upstream CUDA, `{"input_prefix":"def add(a, b):\n    return ","input_suffix":"\n","n_predict":8,"temperature":0}` | `"a + b\n"` |
| 2026-12-20 | laptop `llama-cli --version` | `1.2.0-dev (build 13559, commit 6a72ead81) built with GNU 13.3.0` |
