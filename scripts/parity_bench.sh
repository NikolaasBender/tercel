#!/usr/bin/env bash
# D013 speed check: llama-bench of a ternary student GGUF with the in-graph per-token int8 activation quantizer
# on vs off (pp512 / tg128 by default). llama-bench has no --override-kv, so the "off" model is a copy of the
# GGUF with qwen2.activation_int8_per_token flipped to false by gguf-py's gguf_set_metadata.py; the copy must
# differ from the original in exactly one byte.
#
#   scripts/parity_bench.sh <student.gguf> <out-dir> [threads] [extra llama-bench args...]
#
# Workstation: fork build-cpu via scripts/llama.sh. Writes <out-dir>/{env.txt,bench.aq-on.jsonl,bench.aq-off.jsonl}.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
gguf="$1"; out="$2"; threads="${3:-16}"; shift 3 || shift $#
mkdir -p "$out"
off="${gguf%.gguf}.aqoff.gguf"

cp "$gguf" "$off.tmp"
uv run --project "$ROOT" python "$ROOT/third_party/llama.cpp-tercel/gguf-py/gguf/scripts/gguf_set_metadata.py" \
    --force "$off.tmp" qwen2.activation_int8_per_token false
ndiff=$(cmp -l "$gguf" "$off.tmp" | wc -l)
[[ "$ndiff" == 1 ]] || { echo "expected 1 differing byte, got $ndiff" >&2; exit 1; }
mv "$off.tmp" "$off"

{
    echo "date: $(date '+%F %T %z')"
    echo "host: $(hostname)  cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "loadavg: $(cat /proc/loadavg)"
    echo "fork: $(git -C "$ROOT/third_party/llama.cpp-tercel" rev-parse HEAD)"
    echo "build-cpu SHA256SUMS: $(sha256sum "$ROOT/third_party/llama.cpp-tercel/build-cpu/SHA256SUMS" | cut -d' ' -f1)"
    echo "aq-on  $(dd if="$gguf" iflag=direct bs=4M status=none | sha256sum | cut -d' ' -f1)  $gguf"
    echo "aq-off $(dd if="$off" iflag=direct bs=4M status=none | sha256sum | cut -d' ' -f1)  $off"
    echo "threads: $threads  extra: $*"
} > "$out/env.txt"

for mode in on off; do
    m="$gguf"; [[ "$mode" == off ]] && m="$off"
    "$ROOT/scripts/llama.sh" --tree tercel --backend cpu llama-bench -m "$m" -p 512 -n 128 -r 5 -t "$threads" \
        -o jsonl "$@" > "$out/bench.aq-$mode.jsonl" 2> "$out/bench.aq-$mode.log"
done
echo "loadavg after: $(cat /proc/loadavg)" >> "$out/env.txt"
cat "$out/env.txt"
for mode in on off; do
    echo "aq-$mode:"; jq -r '"  pp\(.n_prompt) tg\(.n_gen)  \(.avg_ts|tostring) ± \(.stddev_ts|tostring) t/s"' "$out/bench.aq-$mode.jsonl"
done
