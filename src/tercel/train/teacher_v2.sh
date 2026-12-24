#!/usr/bin/env bash
# teacher-v2 driver (D044; docs/experiments/E19-teacher-v2.md). In order:
#   0. wait until the v2 teacher shards are final ($READY_FILE, default data/shards/teacher-v2/READY, written or
#      confirmed by Data2) and the manifest exists;
#   1. train configs/train_teacher_v2.toml (E05 5e-6 recipe, 50M tokens): flock /tmp/tercel-gpu.lock + 14G scope;
#   2. bf16 GGUF (two identical conversions, bitwise vs HF; tercel.train.gguf);
#   3. GPU evals in a 16G scope (they take the GPU lock themselves): SAFIM fast subset (infill), own-repo-v2,
#      abstain-v2 (for E18's cursor-only Hard split); paired vs teacher-v1 (tercel.train.compare);
#   4. E18 core set on CPU servers pinned to cores 8-15 (e18's own server command): C, a5_boundary, a5_enter, sessions;
#   5. verdict (tercel.train.teacher_v2_verdict) -> runs/teacher/v2/verdict.md; if KEEP, save
#      checkpoints/teacher-0.5b-sft-v2 (HF + GGUF + SHA256SUMS, sha256sum -c).
# Every step resumes or is skipped when its output exists.
# Launch from the repo root:
#   setsid nohup bash src/tercel/train/teacher_v2.sh >> runs/teacher/v2-driver.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../../.."
CFG=configs/train_teacher_v2.toml RUN=runs/teacher/v2 NAME=teacher-v2 V1=teacher-e05-lr5e-6
READY_FILE=${READY_FILE:-data/shards/teacher-v2/READY} MANIFEST=${MANIFEST:-data/shards/manifest-v2.json}
FINAL=checkpoints/teacher-0.5b-sft-v2 L=$RUN-evals
mkdir -p $L
stamp() { date +"%F %T %Z $*" | tee -a $L/progress.txt; }
scope() { local u=$1; shift; systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit $u-$$ "$@"; }

stamp "waiting for $READY_FILE and $MANIFEST"
until [ -f "$READY_FILE" ] && [ -f "$MANIFEST" ]; do sleep 60; done
stamp "shards ready; manifest sha256 $(sha256sum $MANIFEST | cut -c1-64)"

if ! grep -qs '"done"' $RUN/status.json; then
  stamp "waiting for the GPU lock, then train"
  flock /tmp/tercel-gpu.lock systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
    --unit tercel-teacher-v2-$$ uv run python -W ignore -m tercel.train.finetune $CFG >> $RUN.train.log 2>&1
  grep -qs '"done"' $RUN/status.json || { stamp "FAIL train"; exit 1; }
  stamp "done train"
fi
exp=$(ls -d $RUN/exports/step*-50M | tail -1)
G=$RUN/gguf/$NAME-bf16.gguf
if [ ! -f $G.sha256 ]; then
  uv run python -W ignore -m tercel.train.gguf $exp $G >> $L/gguf.log 2>&1 || { stamp "FAIL gguf"; exit 1; }
  stamp "done gguf"
fi
(cd $(dirname $G) && sha256sum -c --quiet $(basename $G).sha256) || { stamp "FAIL gguf sha"; exit 1; }

if [ ! -f runs/safim/$NAME/infill/api/summary-fast_eval_safim.json ]; then
  stamp "start fast SAFIM"
  scope tercel-teacher-v2-safim uv run python -W ignore -m tercel.eval.safim run --model $NAME --gguf $G --mode infill \
    --ids configs/fast_eval_safim.json --slots 1 --servers 4 --score-workers 16 --note "teacher-v2 (Teacher, D044)" \
    >> $L/safim.log 2>&1 || { stamp "FAIL fast SAFIM"; exit 1; }
fi
for kind in ownrepo abstain; do
  if [ ! -f runs/$kind/$NAME-full/summary.json ]; then
    stamp "start $kind"
    scope tercel-teacher-v2-$kind uv run python -W ignore -m tercel.eval.$kind run --model $G --name $NAME \
      >> $L/$kind.log 2>&1 || { stamp "FAIL $kind"; exit 1; }
  fi
done
uv run python -W ignore -m tercel.train.compare --a $NAME --b $V1 --safim-ids configs/fast_eval_safim.json \
  --json $RUN/compare-fast.json > $RUN/compare-fast.md
stamp "fast vs v1: $(grep 'avg(b,c,a)' $RUN/compare-fast.md)"

# E18 core set on the CPU (e18 pins its servers to cores 8-15; no GPU lock); skips sets already done
stamp "start e18 core set (CPU)"
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 --unit tercel-teacher-v2-e18-$$ \
  uv run python -W ignore -m tercel.eval.e18 run --model $G --name teacher_v2 --sets C,a5_boundary,a5_enter,sessions \
  >> $L/e18.log 2>&1 || { stamp "FAIL e18 run"; exit 1; }
stamp "done e18 core set"

# E18 tables (probes, sessions, cursor-only Hard split) via Distill's pairing; reported, not part of the keep rule
uv run python -W ignore -m tercel.eval.e18 analyse --pairs teacher_v2:teacher,teacher_v2:stock \
  --gpu-names teacher_v2=$NAME >> $L/e18-analyse.log 2>&1 || stamp "WARN e18 analyse failed (verdict unaffected)"
E18MD=runs/e18/pairs/results-teacher_v2-vs-teacher.md
W=$(uv run python -W ignore -m tercel.train.teacher_v2_verdict --out $RUN --e18-md $E18MD 2>>$L/verdict.err | tail -1)
[ "$W" = KEEP ] || [ "$W" = REJECT ] || { stamp "FAIL verdict"; exit 1; }
stamp "verdict: $W"
if [ "$W" = KEEP ] && [ ! -f $FINAL/SHA256SUMS ]; then
  rm -rf $FINAL.tmp && mkdir -p $FINAL.tmp
  cp $exp/* $FINAL.tmp/ && rm $FINAL.tmp/SHA256SUMS
  cp $G $FINAL.tmp/teacher-0.5b-sft-v2-bf16.gguf
  cp $RUN/config.json $FINAL.tmp/train_config.json
  (cd $FINAL.tmp && sha256sum $(ls | sort) > SHA256SUMS && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL save"; exit 1; }
  mv $FINAL.tmp $FINAL && (cd $FINAL && sha256sum -c --quiet SHA256SUMS) && stamp "saved $FINAL (verified)"
fi
if [ "$W" = KEEP ]; then  # E10's Gate 1 pairs the student with its teacher on all SAFIM items (infill)
  stamp "start full SAFIM infill (kept v2; for E10 Gate 1)"
  scope tercel-teacher-v2-safim-full uv run python -W ignore -m tercel.eval.safim run --model $NAME --gguf $G \
    --mode infill --slots 1 --servers 4 --score-workers 16 --note "teacher-v2 full (Teacher, D044; E10 Gate 1)" \
    >> $L/safim-full.log 2>&1 || { stamp "FAIL full SAFIM infill"; exit 1; }
  stamp "done full SAFIM infill: $(grep avg_block_control_api $L/safim-full.log | tail -1)"
fi
stamp "teacher for E10: $([ "$W" = KEEP ] && echo "$FINAL" || echo "checkpoints/teacher-0.5b-sft (v1; v2 rejected)")"
stamp "teacher-v2 done"
