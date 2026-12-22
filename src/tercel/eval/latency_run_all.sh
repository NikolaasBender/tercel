#!/usr/bin/env bash
# E02 / E15: run the latency replay for the baselines on the laptop, one model at a time, each under
# ~/tercel/laptop.lock. Order fixed in the E02 protocol.
#
#   RING=8 nohup bash ~/tercel/src/tercel/eval/latency_run_all.sh > ~/tercel/runs/latency/run_all-ring8.log 2>&1 &
#
# RING = llama-vscode.ring_n_chunks: 8 is the tercel preset (D021, E02 reference), 16 the extension default,
# 4 an E15 ablation arm. MODELS="a b" restricts the model list. Results: ~/tercel/runs/latency/ring<RING>/<name>/.
set -euo pipefail

T="$HOME/tercel"
BIN="$T/third_party/llama.cpp/build/bin/llama-server"
SESS="$T/evals/own-repo/latency-sessions-v1.json"
SESS_SHA=7ec067cd4f9cdf64c9d6237351461f8770fb8eb6e52061bdf2ec0205aa31d4da
RING=${RING:-8}
read -r -a MODELS <<< "${MODELS:-qwen2.5-coder-0.5b-q4_k_m qwen2.5-coder-0.5b-q8_0 qwen2.5-coder-0.5b-bf16 qwen2.5-coder-1.5b-q4_k_m}"
OUT="$T/runs/latency/ring$RING"

[[ "$(sha256sum "$SESS" | cut -d' ' -f1)" == "$SESS_SHA" ]] || { echo "sessions file sha mismatch"; exit 1; }
(cd "$T/models" && sha256sum -c SHA256SUMS)

for name in "${MODELS[@]}"; do
  [[ -s "$OUT/$name/meta.json" ]] && { echo "skip $name (done)"; continue; }
  echo "[$(date -u +%FT%TZ)] start $name ring=$RING"
  (cd "$T/src" && flock "$T/laptop.lock" python3 -m tercel.eval.latency laptop-run --ring-n-chunks "$RING" \
     --bin "$BIN" --model "$T/models/$name.gguf" --name "$name" --sessions "$SESS" --out "$OUT/$name")
  echo "[$(date -u +%FT%TZ)] done $name"
done
