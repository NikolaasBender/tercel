#!/usr/bin/env bash
# D039 teacher selection driver (docs/experiments/E06-teacher-finetune.md, "Deviation: teacher selection widened").
#   1. Wait for "E06 done" in runs/teacher/e06-evals/progress.txt (stop if E06's driver logs a FAIL).
#   2. Full eval set for e05-lr5e-6's final bf16 GGUF, same harness/flags/pairing as E06's final: full SAFIM
#      (4 splits, infill + standard; scoring on the CPU overlaps the next GPU job), Real-FIM baseline sample,
#      own-repo-v2, abstain-v2. Evals run in a 16G scope and take the GPU lock themselves (never wrap them in flock).
#   3. tercel.train.select applies D039 -> runs/teacher/selection/selection.{json,md}.
#   4. Artifacts: winner -> checkpoints/teacher-0.5b-sft (HF + GGUF + SHA256SUMS, sha256sum -c); a non-winning E06
#      copy saved there by e06.sh moves to runs/teacher/e06-final/ (re-verified). The E07 teacher path goes to
#      runs/teacher/selection/teacher_path.txt.
# Every step resumes or is skipped when its output exists.
# Launch from the repo root:  setsid nohup bash src/tercel/train/e05_full.sh >> runs/teacher/selection/driver.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=runs/teacher/selection E06P=runs/teacher/e06-evals/progress.txt FINAL=checkpoints/teacher-0.5b-sft
NAME=teacher-e05-lr5e-6 RUN5=runs/teacher/e05-lr5e-6
G5=$RUN5/gguf/$NAME-bf16.gguf EXP5=$RUN5/exports/step01526-50M
mkdir -p $L
stamp() { date +"%F %T %Z $*" | tee -a $L/progress.txt; }
scope() { local u=$1; shift; systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit $u-$$ "$@"; }
verify() { (cd "$1" && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL sha256sum -c $1"; exit 1; }; }

stamp "waiting for 'E06 done' in $E06P"
until grep -qs "E06 done" $E06P; do
  grep -qs "FAIL" $E06P && { stamp "E06 driver reported FAIL; stopping (fix E06, then re-run this script)"; exit 1; }
  sleep 60
done
stamp "E06 done seen"

(cd $(dirname $G5) && sha256sum -c --quiet $(basename $G5).sha256) || { stamp "FAIL gguf sha $G5"; exit 1; }
for mode in infill standard; do  # generate and score both resume (the fast-subset items already exist)
  stamp "start full SAFIM gen $mode"
  scope tercel-teacher-sel-gen-$mode uv run python -W ignore -m tercel.eval.safim generate --model $NAME --gguf $G5 \
    --mode $mode --slots 1 --servers 4 --note "D039 selection, e05-lr5e-6 full (Teacher)" >> $L/safim-full-$mode-gen.log 2>&1 \
    || { stamp "FAIL full SAFIM gen $mode"; exit 1; }
  stamp "done full SAFIM gen $mode"
  ( flock /tmp/tercel-execeval-score.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
      --unit tercel-teacher-sel-score-$mode-$$ \
      uv run python -W ignore -m tercel.eval.safim score --model $NAME --mode $mode --score-workers 16 \
      >> $L/safim-full-$mode-score.log 2>&1; date +"%F %T %Z score $mode exit $?" >> $L/progress.txt ) &
done
step() {  # step <summary.json> <label> <module args...>
  local sum=$1 label=$2; shift 2
  [ -f "$sum" ] && { stamp "skip $label (have $sum)"; return; }
  stamp "start $label"
  scope tercel-teacher-sel-$label uv run python -W ignore -m "$@" >> $L/$label.log 2>&1 || { stamp "FAIL $label"; exit 1; }
  stamp "done $label"
}
step runs/realfim/$NAME-baseline/summary.json realfim tercel.eval.realfim run --model $G5 --name $NAME --subset baseline
step runs/ownrepo/$NAME-full/summary.json ownrepo tercel.eval.ownrepo run --model $G5 --name $NAME
step runs/abstain/$NAME-full/summary.json abstain tercel.eval.abstain run --model $G5 --name $NAME
wait  # SAFIM scoring
for mode in infill standard; do
  uv run python -W ignore -m tercel.eval.safim summary --model $NAME --mode $mode >> $L/safim-full-$mode-summary.log 2>&1
done

uv run python -W ignore -m tercel.train.select --e05 $NAME --e06 teacher-e06-500M --out $L >> $L/select.log 2>&1 \
  || { stamp "FAIL select (see $L/select.log)"; exit 1; }
WIN=$(python3 -c "import json;print(json.load(open('$L/selection.json'))['winner'])")
stamp "D039 winner: $WIN"

if [ -d $FINAL ] && [ "$WIN" != "e06-500M" ]; then  # e06.sh saved E06 there; it didn't win
  verify $FINAL
  rm -rf runs/teacher/e06-final && mv $FINAL runs/teacher/e06-final && verify runs/teacher/e06-final
  stamp "moved E06's copy to runs/teacher/e06-final (verified)"
fi
case $WIN in
  e05-lr5e-6)
    rm -rf $FINAL.tmp && mkdir -p $FINAL.tmp
    cp $EXP5/* $FINAL.tmp/ && rm $FINAL.tmp/SHA256SUMS
    cp $G5 $FINAL.tmp/teacher-0.5b-sft-bf16.gguf
    cp $RUN5/config.json $FINAL.tmp/train_config.json
    (cd $FINAL.tmp && sha256sum $(ls | sort) > SHA256SUMS) && verify $FINAL.tmp
    mv $FINAL.tmp $FINAL && verify $FINAL
    echo "$FINAL (HF dir; GGUF $FINAL/teacher-0.5b-sft-bf16.gguf) = e05-lr5e-6" > $L/teacher_path.txt ;;
  e06-500M)
    verify $FINAL
    echo "$FINAL (HF dir; GGUF $FINAL/teacher-0.5b-sft-bf16.gguf) = E06 500M" > $L/teacher_path.txt ;;
  stock)
    echo "stock: Qwen/Qwen2.5-Coder-0.5B @ 8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301 (GGUF data/gguf/qwen2.5-coder-0.5b-bf16.gguf); no teacher-0.5b-sft" > $L/teacher_path.txt ;;
esac
stamp "teacher for E07: $(cat $L/teacher_path.txt)"
stamp "selection done"
