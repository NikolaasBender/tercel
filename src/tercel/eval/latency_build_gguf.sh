#!/usr/bin/env bash
# Build the four E02 baseline GGUFs on the LAPTOP (the workstation's RAM was found faulty on 2026-12-20).
# Recipe = the SAFIM harness's (src/tercel/eval/safim_baselines.py): HF snapshot -> convert_hf_to_gguf.py
# --outtype bf16 (pinned llama.cpp 6a72ead) -> llama-quantize Q8_0 / Q4_K_M from the bf16 GGUF, no imatrix.
# Every input is checked against Hugging Face's published hashes (LFS sha256, git blob sha1). Every output
# is produced twice and the two copies must be byte-identical.
#
#   flock ~/tercel/laptop.lock bash ~/tercel/src/tercel/eval/latency_build_gguf.sh
set -euo pipefail

T="$HOME/tercel"
L="$T/third_party/llama.cpp"
HF="$T/hf"
M="$T/models"
IMG="tercel/convert:6a72ead"
mkdir -p "$HF" "$M"

# name|repo|revision|lfs sha256 of model.safetensors
MODELS=(
  "qwen2.5-coder-0.5b|Qwen/Qwen2.5-Coder-0.5B|8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301|aff8914ec707fcaf9e2d4dc97197cded50b1c63e1d3a7a82e56f54d83ea47f80"
  "qwen2.5-coder-1.5b|Qwen/Qwen2.5-Coder-1.5B|df3ce67c0e24480f20468b6ef2894622d69eb73b|535485b26038ac24f4e8a86e1a73ed417d8992e3192f6305b7fcc4fb92efa210"
)
# git blob sha1 of the small files (HfApi.model_info(files_metadata=True), 2026-12-20)
declare -A BLOB=(
  [Qwen/Qwen2.5-Coder-0.5B/config.json]=61fedc8c09b5b30ca4251bcdad88f84df9c691db
  [Qwen/Qwen2.5-Coder-0.5B/generation_config.json]=de3f1a24e2ccfae777560a2c4a5d1a16c52d2b6d
  [Qwen/Qwen2.5-Coder-0.5B/merges.txt]=20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0
  [Qwen/Qwen2.5-Coder-0.5B/tokenizer.json]=443909a61d429dff23010e5bddd28ff530edda00
  [Qwen/Qwen2.5-Coder-0.5B/tokenizer_config.json]=1a55faee4ef66a53a45be6a4ab6a7ec3778d3552
  [Qwen/Qwen2.5-Coder-0.5B/vocab.json]=4783fe10ac3adce15ac8f358ef5462739852c569
  [Qwen/Qwen2.5-Coder-1.5B/config.json]=e05d00aea2f25388d63c239fff651f01a9ba3c4a
  [Qwen/Qwen2.5-Coder-1.5B/generation_config.json]=df3252542c682096421f5b6e7fed9482896789e6
  [Qwen/Qwen2.5-Coder-1.5B/merges.txt]=20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0
  [Qwen/Qwen2.5-Coder-1.5B/tokenizer.json]=443909a61d429dff23010e5bddd28ff530edda00
  [Qwen/Qwen2.5-Coder-1.5B/tokenizer_config.json]=a17fc944ddabb147e791b535735dcf175f0281fe
  [Qwen/Qwen2.5-Coder-1.5B/vocab.json]=4783fe10ac3adce15ac8f358ef5462739852c569
)
SMALL=(config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json)

log() { echo "[$(date -u +%FT%TZ)] $*"; }

fetch() {  # repo rev dir
  local repo=$1 rev=$2 dir=$3 lfs=$4
  mkdir -p "$dir"
  for f in "${SMALL[@]}" model.safetensors; do
    if [[ ! -s "$dir/$f" ]]; then
      curl -fsSL --retry 3 -o "$dir/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f"
      mv "$dir/$f.part" "$dir/$f"
    fi
  done
  for f in "${SMALL[@]}"; do
    got=$(git hash-object "$dir/$f")
    [[ "$got" == "${BLOB[$repo/$f]}" ]] || { log "BLOB MISMATCH $repo/$f: $got"; exit 1; }
  done
  got=$(sha256sum "$dir/model.safetensors" | cut -d' ' -f1)
  [[ "$got" == "$lfs" ]] || { log "LFS MISMATCH $repo/model.safetensors: $got != $lfs"; exit 1; }
  log "verified $repo@$rev (model.safetensors $got)"
}

twice() {  # out cmd... ; cmd must write to $OUT
  local out=$1; shift
  for k in a b; do OUT="$out.$k" bash -c "$*"; done
  cmp "$out.a" "$out.b" || { log "NONDETERMINISTIC $out"; exit 1; }
  mv "$out.a" "$out"; rm "$out.b"
  log "$(sha256sum "$out" | cut -d' ' -f1)  $(stat -c %s "$out")  $(basename "$out")"
}

if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  docker build -q -t "$IMG" - <<'EOF'
FROM python:3.12-slim
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "transformers==5.27.1" numpy sentencepiece protobuf safetensors
EOF
fi

for spec in "${MODELS[@]}"; do
  IFS='|' read -r name repo rev lfs <<<"$spec"
  dir="$HF/$name"
  fetch "$repo" "$rev" "$dir" "$lfs"
  bf16="$M/$name-bf16.gguf"
  if [[ ! -s "$bf16" ]]; then
    twice "$bf16" "docker run --rm -u $(id -u):$(id -g) -v $T:$T -e PYTHONPATH=$L/gguf-py -e HOME=/tmp $IMG \
      python $L/convert_hf_to_gguf.py $dir --outtype bf16 --outfile \$OUT >/dev/null 2>&1"
  fi
  quants=(Q4_K_M)
  [[ "$name" == qwen2.5-coder-0.5b ]] && quants=(Q8_0 Q4_K_M)
  for q in "${quants[@]}"; do
    out="$M/$name-${q,,}.gguf"
    [[ -s "$out" ]] || twice "$out" "$L/build/bin/llama-quantize $bf16 \$OUT $q >/dev/null 2>&1"
  done
done
sha256sum "$M"/*.gguf | tee "$M/SHA256SUMS"
