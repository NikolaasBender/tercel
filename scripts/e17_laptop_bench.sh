#!/bin/sh
# E17 laptop benchmark (docs/experiments/E17-ternary-pp-kernels.md). Runs on the laptop:
#   scripts/e17_laptop_bench.sh [out dir]
# Two rounds (the second in reverse order) of llama-bench for the student on the old / row / gemm fork builds and
# Q4_K_M on the upstream / gemm builds. Each round starts once the 1-minute load average is below 0.5; invocations
# are 60 s apart. Every invocation holds ~/tercel/laptop.lock and records load, memory, governor, CPU MHz and the
# package temperature before and after it (env.tsv).
set -eu
T=$HOME/tercel
OUT=${1:-$T/runs/kernel2/e17}
mkdir -p "$OUT"
S=$T/models/e03-student-tq2_0.gguf
Q=$T/models/qwen2.5-coder-0.5b-q4_k_m.gguf
OLD=$T/third_party/llama.cpp-tercel/build/bin
ROW=$T/third_party/llama.cpp-tercel-rowq/build/bin
GEMM=$T/third_party/llama.cpp-tercel-pp/build/bin
UP=$T/third_party/llama.cpp/build/bin
RUNS="student-old:$OLD:$S student-row:$ROW:$S student-gemm:$GEMM:$S q4km-upstream:$UP:$Q q4km-gemm:$GEMM:$Q"

state() {
    mhz=$(awk '/cpu MHz/ {s += $4; n++} END {printf "%.0f", s/n}' /proc/cpuinfo)
    temp=$(for z in /sys/class/thermal/thermal_zone*; do [ "$(cat $z/type)" = x86_pkg_temp ] && cat $z/temp; done | head -1)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%FT%T)" "$1" "$2" "$(cut -d' ' -f1-3 /proc/loadavg)" \
        "$(awk '/MemAvailable/ {print $2}' /proc/meminfo)" "$(free -k | awk '/Swap/ {print $3}')" \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" "$mhz $temp"
}

[ -f "$OUT/env.tsv" ] || printf 'time\twhen\trun\tloadavg\tmem_available_kB\tswap_used_kB\tgovernor\tmean_MHz pkg_temp_mC\n' > "$OUT/env.tsv"
(cd $T/models && sha256sum -c SHA256SUMS --ignore-missing) > "$OUT/models.sha256check" 2>&1
sha256sum "$S" >> "$OUT/models.sha256check"
for b in $OLD $ROW $GEMM $UP; do echo "$b: $($b/llama-bench --version 2>&1 | head -1)"; done > "$OUT/builds.txt"

for round in 1 2; do
    order=$RUNS
    [ $round = 2 ] && order=$(echo $RUNS | tr ' ' '\n' | tac | tr '\n' ' ')
    "$T/runs/kernel2/laptop_waitidle.sh" 0.5
    for r in $order; do
        name=${r%%:*}; rest=${r#*:}; bin=${rest%%:*}; model=${rest#*:}
        for shape in default ub1024; do
            if [ $shape = default ]; then args="-p 512,1024 -n 128"; else args="-p 1024 -n 0 -ub 1024 -b 1024"; fi
            exec 9> "$T/laptop.lock"
            flock 9
            state before "$name-$shape-r$round" >> "$OUT/env.tsv"
            "$bin/llama-bench" -m "$model" $args -r 5 -t 4,8 -o jsonl \
                > "$OUT/$name-$shape-r$round.jsonl" 2> "$OUT/$name-$shape-r$round.err"
            state after "$name-$shape-r$round" >> "$OUT/env.tsv"
            flock -u 9
            exec 9>&-
            sleep 60
        done
    done
done
echo done
