#!/usr/bin/env bash
# Run a llama.cpp tool from a pinned tercel build, or (re)build one.
#
#   scripts/llama.sh [--tree upstream|tercel] [--backend cuda|cpu] <tool> [args...]
#       run build/bin/<tool> (e.g. llama-server, llama-quantize, llama-cli)
#   scripts/llama.sh [--tree ...] convert [args...]
#       run convert_hf_to_gguf.py of that tree with the tercel uv env
#   scripts/llama.sh [--tree ...] --build cuda|cpu
#       configure + build that tree (cuda: inside nvidia/cuda devel container)
#   scripts/llama.sh [--tree ...] --verify cuda|cpu
#       hash every file in build-<b>/bin twice with O_DIRECT (bypassing the page cache); write
#       build-<b>/SHA256SUMS only if both passes agree (D012 build acceptance)
#   scripts/llama.sh [--tree ...] --print-bin <tool>
#       print the absolute path of a tool (for Python launchers)
#
# Defaults: --tree upstream, --backend cuda. Everything (SHAs, image, flags) is in
# configs/llama.env; see docs/runbook.md. The CUDA binaries run on the host: they were
# compiled against CUDA 12.6.3 and load libcudart/libcublas 12.6 from the uv venv's
# nvidia-* wheels (same versions torch cu126 uses), plus the host driver's libcuda.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../configs/llama.env
source "$ROOT/configs/llama.env"

tree=upstream
backend=cuda
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tree) tree="$2"; shift 2 ;;
        --backend) backend="$2"; shift 2 ;;
        *) break ;;
    esac
done
[[ $# -gt 0 ]] || { sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 2; }

case "$tree" in
    upstream) src="$ROOT/$LLAMA_UPSTREAM_DIR" ;;
    tercel)   src="$ROOT/$LLAMA_TERCEL_DIR" ;;
    *) echo "unknown --tree $tree" >&2; exit 2 ;;
esac
case "$backend" in
    cuda|cpu) ;;
    *) echo "unknown --backend $backend" >&2; exit 2 ;;
esac
bindir="$src/build-$backend/bin"

cuda_env() {
    local sp="$ROOT/.venv/lib/python3.12/site-packages/nvidia"
    export LD_LIBRARY_PATH="$sp/cuda_runtime/lib:$sp/cublas/lib:$sp/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

build() {
    local b="$1"
    local flags=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF)
    if [[ "$b" == cpu ]]; then
        cmake -S "$src" -B "$src/build-cpu" -G Ninja "${flags[@]}"
        cmake --build "$src/build-cpu" -j "${LLAMA_BUILD_JOBS:-16}"
    else
        docker build -q -t "$LLAMA_CUDA_BUILDER_IMAGE" - <<EOF
FROM $LLAMA_CUDA_BASE_IMAGE
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build git && rm -rf /var/lib/apt/lists/*
EOF
        # no driver (libcuda) inside the build container: leave its symbols to the host's loader,
        # as upstream's .devops/cuda.Dockerfile does
        docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT:$ROOT" -w "$src" "$LLAMA_CUDA_BUILDER_IMAGE" bash -c "
            cmake -S . -B build-cuda -G Ninja ${flags[*]} -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$LLAMA_CUDA_ARCHS \
                -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined &&
            cmake --build build-cuda -j ${LLAMA_BUILD_JOBS:-16}"
    fi
}

# sha256 of every regular file in build-<b>/bin, read with O_DIRECT so the page cache is bypassed
hash_bins() {
    local d="$src/build-$1/bin" f
    find "$d" -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort | while read -r f; do
        echo "$(dd if="$d/$f" iflag=direct bs=4M status=none | sha256sum | cut -d' ' -f1)  $f"
    done
}

verify() {
    local b="$1" out="$src/build-$1/SHA256SUMS" p1 p2
    [[ -d "$src/build-$b/bin" ]] || { echo "no $src/build-$b/bin" >&2; exit 1; }
    p1="$(hash_bins "$b")"
    p2="$(hash_bins "$b")"
    if [[ "$p1" != "$p2" ]]; then
        diff <(echo "$p1") <(echo "$p2") >&2
        echo "REJECT $src/build-$b: the two O_DIRECT hash passes differ" >&2
        exit 1
    fi
    echo "$p1" > "$out"
    echo "OK $src/build-$b: $(wc -l < "$out") files, two O_DIRECT passes agree; SHA256SUMS sha256 $(sha256sum "$out" | cut -d' ' -f1)"
}

case "$1" in
    --build)
        build "${2:?--build cuda|cpu}" ;;
    --verify)
        verify "${2:?--verify cuda|cpu}" ;;
    --print-bin)
        echo "$bindir/${2:?tool}" ;;
    convert)
        shift
        exec uv run --project "$ROOT" python "$src/convert_hf_to_gguf.py" "$@" ;;
    *)
        tool="$1"; shift
        [[ -x "$bindir/$tool" ]] || { echo "no $bindir/$tool; build with: $0 --tree $tree --build $backend" >&2; exit 1; }
        [[ "$backend" == cuda ]] && cuda_env
        exec "$bindir/$tool" "$@" ;;
esac
