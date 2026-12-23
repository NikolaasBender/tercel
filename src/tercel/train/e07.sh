#!/usr/bin/env bash
# E07 distillation LR sweep driver (docs/experiments/E07-distill-lr-sweep.md). For each LR, in order:
#   1. distill 50M tokens (configs/train_e07_lr<lr>.toml) in a memory-capped scope (16G, no swap). The trainer takes
#      /tmp/tercel-gpu.lock itself for its whole lifetime: never wrap it in flock. It resumes from its state, writes
#      double-checked ternary-v1 exports and tensor-checked TQ2_0+Q2_0 GGUFs (Q8_0 embedding) at 25M and 50M tokens.
#   2. CPU evals of the 50M GGUF on the fork's build-cpu, in the background while the next arm trains, one arm at a
#      time (flock /tmp/tercel-e07-cpu-eval.lock), niced, in a 16G scope:
#      fast SAFIM (infill, 1 one-slot server, -c 16384 --cache-ram 0), own-repo-v2 (editor, all 800 items),
#      the parity screen (20 prompts, same-export fp32-vs-fp64 floor, D035), then paired comparisons against the
#      teacher (teacher-e06-500M) and stock bf16 with tercel.train.compare.
# Every step is skipped when its output exists, so the script can be re-run after a failure.
# Before launching: E06 must have written checkpoints/teacher-0.5b-sft (checked below) and released the GPU.
# Launch from the repo root:  mkdir -p runs/e07 && nohup bash src/tercel/train/e07.sh >> runs/e07/driver.log 2>&1 &
# Edge rule arm (page): LRS=5e-5 (or 3e-3) with the same command.
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=runs/e07/evals TEACHER=checkpoints/teacher-0.5b-sft TEACHER_REF=${TEACHER_REF:-teacher-e06-500M}
STOCK_REF=qwen2.5-coder-0.5b-bf16
mkdir -p $L
stamp() { date +"%F %T %Z $*" | tee -a $L/progress.txt; }
py() { uv run python -W ignore "$@"; }
export HF_HUB_OFFLINE=1

[ -f $TEACHER/SHA256SUMS ] || { stamp "FAIL no $TEACHER/SHA256SUMS (E06 not finished?)"; exit 1; }
(cd $TEACHER && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL $TEACHER does not verify"; exit 1; }

eval_arm() {  # eval_arm <lr>: CPU evals of one arm's 50M student; serialized across arms
  local lr=$1 run=runs/e07/lr$1 name=student-e07-lr$1
  local exp=$run/exports/step03052-50M g=$run/gguf/e07-lr$1-step03052-50M-tq2_0.gguf
  local scope="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0"
  exec 9>/tmp/tercel-e07-cpu-eval.lock
  flock 9
  (cd $(dirname $g) && sha256sum -c --quiet $(basename $g).sha256) || { stamp "FAIL gguf sha $lr"; return 1; }
  (cd $exp && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL export sha $lr"; return 1; }
  if [ ! -f runs/safim/$name/infill/api/summary-fast_eval_safim.json ]; then
    stamp "start fast SAFIM $lr"
    nice -n 10 $scope --unit tercel-e07-safim-$lr-$$ uv run python -W ignore -m tercel.eval.safim run --model $name \
      --gguf $g --mode infill --ids configs/fast_eval_safim.json --backend cpu --tree tercel --slots 1 --servers 1 \
      --score-workers 16 --note "E07 lr $lr (Distill)" >> $L/safim-$lr.log 2>&1 || { stamp "FAIL fast SAFIM $lr"; return 1; }
    stamp "done fast SAFIM $lr"
  fi
  if [ ! -f runs/ownrepo/$name-full/summary.json ]; then
    stamp "start own-repo $lr"
    TERCEL_LLAMA_SERVER="scripts/llama.sh --tree tercel --backend cpu llama-server" nice -n 10 \
      $scope --unit tercel-e07-ownrepo-$lr-$$ uv run python -W ignore -m tercel.eval.ownrepo run --model $g \
      --name $name --modes editor --threads 16 >> $L/ownrepo-$lr.log 2>&1 || { stamp "FAIL own-repo $lr"; return 1; }
    stamp "done own-repo $lr"
  fi
  if [ ! -f runs/parity/noise-floor-e07-lr$lr-fp32-vs-fp64-limit20/summary.json ]; then
    stamp "start parity floor $lr"
    nice -n 10 $scope --unit tercel-e07-floor-$lr-$$ uv run python -W ignore scripts/parity_noise_floor.py \
      --config configs/parity_e07.json --export $exp --limit 20 --threads 8 --modes per-token --tag e07-lr$lr \
      >> $L/parity-$lr.log 2>&1 || { stamp "FAIL parity floor $lr"; return 1; }
  fi
  if [ ! -f runs/parity/e07-lr$lr-tq2_0-q8emb-cpu-limit20/summary.json ]; then
    stamp "start parity $lr"
    nice -n 10 $scope --unit tercel-e07-parity-$lr-$$ uv run python -W ignore scripts/parity.py \
      --config configs/parity_e07.json --variant e07-lr$lr-tq2_0-q8emb-cpu --limit 20 --llama-threads 4 \
      --ref-threads 8 >> $L/parity-$lr.log 2>&1 || { stamp "FAIL parity $lr"; return 1; }
  fi
  for ref in $TEACHER_REF $STOCK_REF; do
    py -m tercel.train.compare --a $name --b $ref --safim-ids configs/fast_eval_safim.json \
      --json $L/compare-$name-vs-$ref.json > $L/compare-$name-vs-$ref.md
    stamp "compare $lr vs $ref: $(grep 'avg(b,c,a)' $L/compare-$name-vs-$ref.md)"
  done
  stamp "evals done $lr"
}

pids=()
for lr in ${LRS:-1e-4 3e-4 1e-3}; do
  cfg=configs/train_e07_lr$lr.toml run=runs/e07/lr$lr
  if ! grep -qs '"done"' $run/status.json; then
    stamp "start train $lr"
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit tercel-e07-train-$lr-$$ \
      uv run python -W ignore -m tercel.train.distill $cfg >> $run.train.log 2>&1
    grep -qs '"done"' $run/status.json || { stamp "FAIL train $lr (status: $(cat $run/status.json 2>/dev/null))"; continue; }
    stamp "done train $lr"
  fi
  eval_arm $lr &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
# every evaluated arm against every other (the decision's head-to-head of the top two is among these)
arms=($(ls -d runs/safim/student-e07-lr*/infill/api 2>/dev/null | sed 's|runs/safim/\(student-e07-lr[^/]*\)/.*|\1|' | sort))
for ((i = 0; i < ${#arms[@]}; i++)); do
  for ((j = i + 1; j < ${#arms[@]}; j++)); do
    a=${arms[i]} b=${arms[j]}
    py -m tercel.train.compare --a $a --b $b --safim-ids configs/fast_eval_safim.json --json $L/pair-$a-vs-$b.json \
      > $L/pair-$a-vs-$b.md
  done
done
py -m tercel.train.distill_report runs/e07/lr*/ --parity e07 --compare $L/compare-*.json $L/pair-*.json > $L/report.md
stamp "E07 done (table: $L/report.md)"
