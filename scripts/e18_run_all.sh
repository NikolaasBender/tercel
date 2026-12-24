#!/usr/bin/env bash
# E18: every CPU run, stock and teacher alternating per set (docs/experiments/E18-abstain-artifact-check.md).
# Resumable: finished sets are skipped, a killed set resumes from its .partial file.
#   systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 scripts/e18_run_all.sh [sets...]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STOCK=data/gguf/qwen2.5-coder-0.5b-bf16.gguf
TEACHER=checkpoints/teacher-0.5b-sft/teacher-0.5b-sft-bf16.gguf
SETS=("$@")
[[ ${#SETS[@]} -gt 0 ]] || SETS=(C t1_trunc_ident b1_ws b3_blank b2_noring a5_boundary a5_enter sweep_C sweep_own t2_trunc_tail a4_insert_eol capture sessions)
for s in "${SETS[@]}"; do
    for m in teacher stock; do
        model=$STOCK; [[ $m == teacher ]] && model=$TEACHER
        echo "[e18-queue] $(date '+%F %T') $m $s"
        uv run python -m tercel.eval.e18 run --model "$model" --name "$m" --sets "$s"
    done
done
echo "[e18-queue] $(date '+%F %T') all done"
