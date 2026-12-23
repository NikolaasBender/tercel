#!/usr/bin/env bash
# E06 teacher full fine-tune driver (docs/experiments/E06-teacher-finetune.md).
#   1. Train configs/train_e06.toml in 100M-token segments (flock /tmp/tercel-gpu.lock + 14G scope, no swap).
#      Between segments the GPU lock is released so the fast eval can run; the trainer resumes bit-exactly.
#   2. After each segment: bf16 GGUF of the segment's export (double conversion, bitwise vs HF), SAFIM fast subset
#      (infill), paired comparison with stock 0.5B bf16.
#   3. At 500M: full SAFIM (4 splits, infill + standard; scoring on the CPU overlaps the next GPU job),
#      Real-FIM baseline sample, own-repo-v2, abstain-v2; all paired against stock bf16.
#   4. checkpoints/teacher-0.5b-sft: the final HF export + bf16 GGUF, SHA256SUMS, sha256sum -c.
# Evals run in a 16G scope and take the GPU lock themselves (never wrap them in flock).
# Every step is skipped when its output exists, so the script can be re-run after a failure.
# Launch from the repo root:  nohup bash src/tercel/train/e06.sh >> runs/teacher/e06/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
CFG=configs/train_e06.toml RUN=runs/teacher/e06 L=runs/teacher/e06-evals FINAL=checkpoints/teacher-0.5b-sft
mkdir -p $L
stamp() { date +"%F %T %Z $*" | tee -a $L/progress.txt; }
py() { uv run python -W ignore -m "$@"; }
scope() { local u=$1; shift; systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit $u-$$ "$@"; }
tokens_done() { python3 -c "import json;print(json.load(open('$RUN/status.json'))['tokens'])" 2>/dev/null || echo 0; }
gguf_of() {  # gguf_of <export dir> <name>: checked bf16 GGUF next to the run; prints its path
  local exp=$1 name=$2 g=$RUN/gguf/$2-bf16.gguf
  if [ ! -f $g.sha256 ]; then
    py tercel.train.gguf $exp $g >> $L/gguf-$name.log 2>&1 || { stamp "FAIL gguf $name"; exit 1; }
  fi
  (cd $(dirname $g) && sha256sum -c --quiet $(basename $g).sha256) || { stamp "FAIL gguf sha $name"; exit 1; }
  echo $g
}

for seg in 100 200 300 400 500; do
  name=teacher-e06-${seg}M
  if [ "$(tokens_done)" -lt $((seg * 1000000)) ]; then
    stamp "start train segment to ${seg}M"
    flock /tmp/tercel-gpu.lock systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
      --unit tercel-teacher-e06-$seg-$$ uv run python -W ignore -m tercel.train.finetune $CFG --until-tokens ${seg}e6 \
      >> $RUN.train.log 2>&1
    [ "$(tokens_done)" -ge $((seg * 1000000)) ] || { stamp "FAIL train segment ${seg}M"; exit 1; }
    stamp "done train segment to ${seg}M"
  fi
  exp=$(ls -d $RUN/exports/step*-${seg}M | tail -1)
  g=$(gguf_of $exp $name) || exit 1
  if [ ! -f runs/safim/$name/infill/api/summary-fast_eval_safim.json ]; then
    stamp "start fast SAFIM ${seg}M"
    scope tercel-teacher-e06-fast-$seg uv run python -W ignore -m tercel.eval.safim run --model $name --gguf $g \
      --mode infill --ids configs/fast_eval_safim.json --slots 1 --servers 4 --score-workers 16 \
      --note "E06 ${seg}M (Teacher)" >> $L/safim-fast-$name.log 2>&1 || { stamp "FAIL fast SAFIM ${seg}M"; exit 1; }
  fi
  py tercel.train.compare --a $name --safim-ids configs/fast_eval_safim.json --json $L/compare-fast-$name.json \
    > $L/compare-fast-$name.md
  stamp "fast ${seg}M: $(grep 'avg(b,c,a)' $L/compare-fast-$name.md)"
done

name=teacher-e06-500M
g=$RUN/gguf/$name-bf16.gguf
for mode in infill standard; do  # generate and score both resume (items already done are skipped)
  stamp "start full SAFIM gen $mode"
  scope tercel-teacher-e06-gen-$mode uv run python -W ignore -m tercel.eval.safim generate --model $name --gguf $g \
    --mode $mode --slots 1 --servers 4 --note "E06 final (Teacher)" >> $L/safim-full-$mode-gen.log 2>&1 \
    || { stamp "FAIL full SAFIM gen $mode"; exit 1; }
  stamp "done full SAFIM gen $mode"
  ( flock /tmp/tercel-execeval-score.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
      --unit tercel-teacher-e06-score-$mode-$$ \
      uv run python -W ignore -m tercel.eval.safim score --model $name --mode $mode --score-workers 16 \
      >> $L/safim-full-$mode-score.log 2>&1; date +"%F %T %Z score $mode exit $?" >> $L/progress.txt ) &
done
step() {  # step <summary.json> <label> <command...>
  local sum=$1 label=$2; shift 2
  [ -f "$sum" ] && return
  stamp "start $label"
  scope tercel-teacher-e06-$label uv run python -W ignore -m "$@" >> $L/$label.log 2>&1 || { stamp "FAIL $label"; exit 1; }
  stamp "done $label"
}
step runs/realfim/$name-baseline/summary.json realfim tercel.eval.realfim run --model $g --name $name --subset baseline
step runs/ownrepo/$name-full/summary.json ownrepo tercel.eval.ownrepo run --model $g --name $name
step runs/abstain/$name-full/summary.json abstain tercel.eval.abstain run --model $g --name $name
wait  # SAFIM scoring
for mode in infill standard; do
  py tercel.eval.safim summary --model $name --mode $mode >> $L/safim-full-$mode-summary.log 2>&1
done
py tercel.train.compare --a $name --modes infill standard --json $L/compare-full-$name.json > $L/compare-full-$name.md
stamp "full: $(grep 'avg(b,c,a)' $L/compare-full-$name.md | tr '\n' ' ')"

if [ ! -f $FINAL/SHA256SUMS ]; then
  exp=$(ls -d $RUN/exports/step*-500M | tail -1)
  rm -rf $FINAL.tmp && mkdir -p $FINAL.tmp
  cp $exp/* $FINAL.tmp/ && rm $FINAL.tmp/SHA256SUMS
  cp $g $FINAL.tmp/teacher-0.5b-sft-bf16.gguf
  cp $RUN/config.json $FINAL.tmp/train_config.json
  (cd $FINAL.tmp && sha256sum $(ls | sort) > SHA256SUMS && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL final copy"; exit 1; }
  mv $FINAL.tmp $FINAL
  (cd $FINAL && sha256sum -c --quiet SHA256SUMS) && stamp "saved $FINAL"
fi
stamp "E06 done"
