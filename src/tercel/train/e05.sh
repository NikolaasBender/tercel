#!/usr/bin/env bash
# E05 teacher LR sweep driver (docs/experiments/E05-teacher-lr-sweep.md). For each LR, in order:
#   1. train 50M tokens: flock /tmp/tercel-gpu.lock + memory-capped scope (14G, no swap); resumes from state
#   2. bf16 GGUF of the final export: two identical conversions, bitwise equal to the HF tensors (tercel.train.gguf)
#   3. evals in a 16G scope (the eval client takes the GPU lock itself; never wrap it in flock):
#      SAFIM fast subset (infill, 4 one-slot servers, D027/D029) and own-repo-v2 (editor + argmax, all 800 items)
#   4. paired comparison with stock 0.5B bf16 on the same items (tercel.train.compare)
# Every step is skipped when its output exists, so the script can be re-run after a failure.
# Launch from the repo root:  nohup bash src/tercel/train/e05.sh >> runs/teacher/e05/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=runs/teacher/e05
mkdir -p $L
stamp() { date +"%F %T %Z $*" | tee -a $L/progress.txt; }
py() { uv run python -W ignore -m "$@"; }

for lr in ${LRS:-1e-5 2e-5 5e-5}; do
  cfg=configs/train_e05_lr$lr.toml run=runs/teacher/e05-lr$lr name=teacher-e05-lr$lr
  if ! grep -qs '"done"' $run/status.json; then
    stamp "start train $lr"
    flock /tmp/tercel-gpu.lock systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
      --unit tercel-teacher-e05-$lr-$$ uv run python -W ignore -m tercel.train.finetune $cfg >> $run.train.log 2>&1
    grep -qs '"done"' $run/status.json || { stamp "FAIL train $lr"; exit 1; }
    stamp "done train $lr"
  fi
  exp=$(ls -d $run/exports/step*-50M | tail -1)
  gguf=$run/gguf/$name-bf16.gguf
  if [ ! -f $gguf.sha256 ]; then
    stamp "start gguf $lr ($exp)"
    py tercel.train.gguf $exp $gguf >> $L/gguf-$lr.log 2>&1 || { stamp "FAIL gguf $lr"; exit 1; }
    stamp "done gguf $lr"
  fi
  (cd $(dirname $gguf) && sha256sum -c --quiet $(basename $gguf).sha256) || { stamp "FAIL gguf sha $lr"; exit 1; }
  if [ ! -f runs/safim/$name/infill/api/summary-fast_eval_safim.json ] || [ ! -f runs/ownrepo/$name-full/summary.json ]; then
    stamp "start evals $lr"
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit tercel-teacher-e05-eval-$lr-$$ bash -c "
      uv run python -W ignore -m tercel.eval.safim run --model $name --gguf $gguf --mode infill \
        --ids configs/fast_eval_safim.json --slots 1 --servers 4 --score-workers 16 --note 'E05 lr $lr (Teacher 2026-12-23)' \
        >> $L/safim-$lr.log 2>&1 &&
      uv run python -W ignore -m tercel.eval.ownrepo run --model $gguf --name $name >> $L/ownrepo-$lr.log 2>&1" \
      || { stamp "FAIL evals $lr"; exit 1; }
    stamp "done evals $lr"
  fi
  py tercel.train.compare --a $name --safim-ids configs/fast_eval_safim.json --json $L/compare-$name.json > $L/compare-$name.md
  stamp "compare $lr: $(grep 'avg(b,c,a)' $L/compare-$name.md)"
done
stamp "E05 done"
