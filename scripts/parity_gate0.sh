#!/usr/bin/env bash
# Gate 0 serving check: convert a ternary-v1 export to GGUF (twice; the two files must be byte-identical),
# start the fork's llama-server on CPU, send one llama.vscode-shaped /infill request, record request,
# response and server log, stop the server.
#
#   scripts/parity_gate0.sh <python> <fork-dir> <export-dir> <out-dir> [outtype] [port]
#
# Workstation: scripts/parity_gate0.sh "uv run python" third_party/llama.cpp-tercel checkpoints/dummy-student-v1 runs/gate0
# Laptop (under the laptop lock):
#   flock ~/tercel/laptop.lock ~/tercel/scripts/parity_gate0.sh ~/tercel/convert-env/bin/python \
#       ~/tercel/third_party/llama.cpp-tercel ~/tercel/checkpoints/dummy-student-v1 ~/tercel/runs/gate0
set -euo pipefail

py="$1"; fork="$2"; export_dir="$3"; out="$4"; outtype="${5:-tq2_0}"; port="${6:-18490}"
mkdir -p "$out"
gguf="$out/$(basename "$export_dir")-$outtype.gguf"

{
    echo "date: $(date '+%F %T %z')"
    echo "host: $(hostname)  cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "fork HEAD: $(git -C "$fork" rev-parse HEAD)  tree: $(git -C "$fork" rev-parse 'HEAD^{tree}')"
    echo "server: $("$fork/build/bin/llama-server" --version 2>&1 | head -1)"
    (cd "$export_dir" && sha256sum -c SHA256SUMS)
} > "$out/env.txt" 2>&1

for i in 1 2; do
    $py "$fork/convert_hf_to_gguf.py" "$export_dir" --outtype "$outtype" --outfile "$gguf.$i" > "$out/convert.$i.log" 2>&1
done
h1=$(sha256sum < "$gguf.1" | cut -d' ' -f1); h2=$(sha256sum < "$gguf.2" | cut -d' ' -f1)
echo "conversion sha256: $h1 $h2" >> "$out/env.txt"
[[ "$h1" == "$h2" ]] || { echo "conversions differ: $h1 $h2" >&2; exit 1; }
mv "$gguf.1" "$gguf"; rm -f "$gguf.2"
echo "$h1  $(basename "$gguf")" > "$gguf.sha256"

"$fork/build/bin/llama-server" -m "$gguf" --port "$port" -t "$(nproc --ignore=0)" -c 4096 > "$out/server.log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
for _ in $(seq 120); do curl -sf "localhost:$port/health" > /dev/null && break; sleep 1; done

cat > "$out/request.json" <<'EOF'
{"id_slot": 0, "input_prefix": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", "input_suffix": "\n\nprint(fibonacci(10))\n", "input_extra": [{"text": "def add(a, b):\n    return a + b\n", "time": 0, "filename": "utils.py"}], "prompt": "    ", "n_predict": 32, "top_k": 1, "temperature": 0.0, "samplers": ["top_k"], "stream": false, "cache_prompt": true}
EOF
curl -s -w '\nHTTP %{http_code} in %{time_total}s\n' "localhost:$port/infill" -H 'Content-Type: application/json' \
    --data @"$out/request.json" > "$out/response.txt"
curl -s "localhost:$port/props" > "$out/props.json"
cat "$out/response.txt"
