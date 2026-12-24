#!/usr/bin/env bash
# E10 full distillation driver (docs/experiments/E10-distill-full.md; D044). One WSD main run of 1B tokens with
# cooldown branches at 250M and 500M, run in this order on the GPU (each trainer takes /tmp/tercel-gpu.lock itself):
#   main 0 -> 250M (state saved to main/marks/) | branch b250: 250M -> 300M, decayed | main 250M -> 500M |
#   branch b500: 500M -> 600M, decayed | main 500M -> 1B (decay over 800M -> 1B).
# Each data point (300M, 600M, 1B) gets CPU evals in the background while the GPU trains on, one point at a time
# (flock /tmp/tercel-e10-cpu-eval.lock), niced, in 16G scopes, all on the fork's build-cpu:
#   fast SAFIM (infill) + own-repo-v2 (editor) + E18 core set (C, a5_boundary, a5_enter; Hard/Easy) + 20-prompt parity
#   screen, paired against the teacher (and stock) with tercel.train.compare / e18 analyse --pairs;
#   300M and 600M: the pre-registered stop rule (tercel.train.distill_report --e10-stop); if it says stop, the main
#   run gets a STOP file and nothing further trains;
#   a point within 2 fast-SAFIM points of the teacher also gets full SAFIM infill (early Gate 1);
#   1B: also full SAFIM (infill, standard), Real-FIM baseline, abstain-v2 (editor) and the 50-prompt parity gate.
# Teacher (D044): teacher-v2 if runs/teacher/v2/verdict.json says "keep": true, else teacher-v1; the choice is written
# to <root>/teacher_choice.json on the first launch and must not change afterwards.
# Every step is skipped when its output exists, so the script can be re-run after a failure.
# Launch from the repo root:  mkdir -p runs/e10 && nohup bash src/tercel/train/e10.sh >> runs/e10/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1
py() { uv run python -W ignore "$@"; }
stamp() { mkdir -p runs/e10; date +"%F %T %Z $*" | tee -a runs/e10/progress.txt; }

# ---------------------------------------------------------------- teacher choice and inputs
V=runs/teacher/v2/verdict.json
[ -f $V ] || { stamp "FAIL no $V (teacher-v2 not decided yet)"; exit 1; }
if python3 -c "import json,sys; sys.exit(0 if json.load(open('$V'))['keep'] else 1)"; then
  PRE=configs/train_e10_ ROOT=runs/e10 TAG=e10 TDIR=checkpoints/teacher-0.5b-sft-v2
  TREF=teacher-v2 E18REF=teacher_v2 TVAL=runs/teacher/v2/val.jsonl
else
  PRE=configs/train_e10_tv1_ ROOT=runs/e10-tv1 TAG=e10tv1 TDIR=checkpoints/teacher-0.5b-sft
  TREF=teacher-e05-lr5e-6 E18REF=teacher TVAL=runs/teacher/e05-lr5e-6/val.jsonl
fi
L=$ROOT/evals
mkdir -p $L
choice="{\"teacher\": \"$TDIR\", \"configs\": \"${PRE}*.toml\", \"root\": \"$ROOT\", \"verdict_sha256\": \"$(sha256sum $V | cut -d' ' -f1)\"}"
if [ -f $ROOT/teacher_choice.json ]; then
  python3 -c "import json,sys; a=json.load(open('$ROOT/teacher_choice.json')); b=json.loads('$choice'); sys.exit(0 if a['teacher']==b['teacher'] else 1)" \
    || { stamp "FAIL teacher choice changed since the first launch ($ROOT/teacher_choice.json)"; exit 1; }
else
  echo "$choice" > $ROOT/teacher_choice.json
fi
stamp "E10 teacher: $TDIR ($ROOT)"
(cd $TDIR && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL $TDIR does not verify"; exit 1; }
# Data2 writes READY (manifest-v2.json path + sha256) only after the A/B rebuild and validation pass
[ -f data/shards/distill-v2/READY ] || { stamp "FAIL no data/shards/distill-v2/READY (v2 shards not accepted)"; exit 1; }
m=$(python3 -c "import json;print(json.load(open('data/shards/distill-v2/READY'))['sha256'])")
[ "$(sha256sum data/shards/manifest-v2.json | cut -d' ' -f1)" = "$m" ] || { stamp "FAIL manifest-v2.json != READY"; exit 1; }
[ -f $ROOT/data.json ] || cp data/shards/distill-v2/READY $ROOT/data.json
cmp -s data/shards/distill-v2/READY $ROOT/data.json || { stamp "FAIL distill-v2 changed since the first launch"; exit 1; }

status_of() { python3 -c "import json;print(json.load(open('$1/status.json'))['status'])" 2>/dev/null || echo none; }
tokens_of() { python3 -c "import json;print(json.load(open('$1/status.json'))['tokens'])" 2>/dev/null || echo 0; }
train() {  # train <config suffix> <until tokens, 0 = to the end> <label>
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 --unit tercel-e10-$3-$$ \
    uv run python -W ignore -m tercel.train.distill ${PRE}$1.toml $([ "$2" != 0 ] && echo --until-tokens $2) \
    >> $ROOT/$1.train.log 2>&1
}
stopped() { [ -f $ROOT/STOPPED ]; }

# ---------------------------------------------------------------- CPU evals of one data point
eval_point() {  # eval_point <point: 300M|600M|1B> <run dir> <export name>
  local pt=$1 run=$2 ex=$3 name=student-$TAG-$1
  local exp=$run/exports/$ex g=$run/gguf/$TAG-$(basename $run)-$ex-tq2_0.gguf
  local scope="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0"
  local fork="scripts/llama.sh --tree tercel --backend cpu llama-server"
  exec 9>/tmp/tercel-e10-cpu-eval.lock
  flock 9
  (cd $(dirname $g) && sha256sum -c --quiet $(basename $g).sha256) || { stamp "FAIL gguf sha $pt"; return 1; }
  (cd $exp && sha256sum -c --quiet SHA256SUMS) || { stamp "FAIL export sha $pt"; return 1; }
  step() {  # step <done file> <label> <command...>
    local done=$1 label=$2; shift 2
    [ -f "$done" ] && return 0
    stamp "start $label $pt"
    nice -n 10 $scope --unit tercel-e10-$label-$pt-$$ "$@" >> $L/$label-$pt.log 2>&1 || { stamp "FAIL $label $pt"; return 1; }
    stamp "done $label $pt"
  }
  step runs/safim/$name/infill/api/summary-fast_eval_safim.json safim-fast uv run python -W ignore -m tercel.eval.safim \
    run --model $name --gguf $g --mode infill --ids configs/fast_eval_safim.json --backend cpu --tree tercel --slots 1 \
    --servers 1 --score-workers 16 --note "E10 $pt (Distill)" || return 1
  step runs/ownrepo/$name-full/summary.json ownrepo env TERCEL_LLAMA_SERVER="$fork" uv run python -W ignore \
    -m tercel.eval.ownrepo run --model $g --name $name --modes editor --threads 16 || return 1
  step runs/e18/runs/$name/a5_enter/items-editor.jsonl e18 uv run python -W ignore -m tercel.eval.e18 run --model $g \
    --name $name --sets C,a5_boundary,a5_enter --tree tercel || return 1
  py -m tercel.eval.e18 analyse --pairs $name:$E18REF --gpu-names $name=$name,$E18REF=$TREF > $L/e18-$pt.md 2>&1
  local lim
  for lim in 20 $([ $pt = 1B ] && echo 50); do
    step runs/parity/noise-floor-$TAG-$pt-fp32-vs-fp64-limit$lim/summary.json floor$lim uv run python -W ignore \
      scripts/parity_noise_floor.py --config configs/parity_e10.json --export $exp --limit $lim --threads 8 \
      --modes per-token --tag $TAG-$pt || return 1
    step runs/parity/$TAG-$pt-tq2_0-q8emb-cpu-limit$lim/summary.json parity$lim uv run python -W ignore scripts/parity.py \
      --config configs/parity_e10.json --variant $TAG-$pt-tq2_0-q8emb-cpu --limit $lim --llama-threads 4 \
      --ref-threads 8 || return 1
  done
  local ref
  for ref in $TREF qwen2.5-coder-0.5b-bf16; do
    py -m tercel.train.compare --a $name --b $ref --safim-ids configs/fast_eval_safim.json \
      --json $L/compare-$name-vs-$ref.json > $L/compare-$name-vs-$ref.md
    stamp "compare $pt vs $ref: $(grep 'safim/infill/avg(b,c,a)' $L/compare-$name-vs-$ref.md)"
  done
  # stop rule (pre-registered on the E10 page)
  if [ $pt = 300M ] || [ $pt = 600M ]; then
    local pts="300=$ROOT/b250:$L/compare-student-$TAG-300M-vs-$TREF.json"
    [ $pt = 600M ] && pts="$pts 600=$ROOT/b500:$L/compare-student-$TAG-600M-vs-$TREF.json"
    py -m tercel.train.distill_report --e10-stop $TVAL $pts > $L/stop-$pt.json
    if python3 -c "import json,sys; sys.exit(0 if json.load(open('$L/stop-$pt.json'))['stop'] else 1)"; then
      touch $ROOT/STOPPED $ROOT/main/STOP
      stamp "STOP RULE FIRED at $pt ($L/stop-$pt.json): main run stopped"
    else
      stamp "stop rule at $pt: continue ($L/stop-$pt.json)"
    fi
  fi
  # full SAFIM infill: always at 1B; at a branch only within 2 fast-SAFIM points of the teacher (early Gate 1)
  if [ $pt = 1B ] || python3 -c "
import json,sys
r=next(r for r in json.load(open('$L/compare-$name-vs-$TREF.json'))['rows'] if r['metric']=='safim/infill/avg(b,c,a)')
sys.exit(0 if r['diff'] >= -2.0 else 1)"; then
    step runs/safim/$name/infill/block_v2/summary.json safim-full-infill uv run python -W ignore -m tercel.eval.safim \
      run --model $name --gguf $g --mode infill --backend cpu --tree tercel --slots 1 --servers 2 --score-workers 16 \
      --note "E10 $pt full (Distill)" || return 1
    py -m tercel.train.compare --a $name --b $TREF --json $L/compare-full-$name-vs-$TREF.json \
      > $L/compare-full-$name-vs-$TREF.md
    stamp "GATE 1 input $pt (full SAFIM infill vs $TREF): $(grep 'safim/infill/avg(b,c,a)' $L/compare-full-$name-vs-$TREF.md)"
  fi
  if [ $pt = 1B ]; then
    step runs/safim/$name/standard/block_v2/summary.json safim-full-standard uv run python -W ignore -m tercel.eval.safim \
      run --model $name --gguf $g --mode standard --backend cpu --tree tercel --slots 1 --servers 2 --score-workers 16 \
      --note "E10 1B full (Distill)" || return 1
    step runs/realfim/$name-baseline/summary.json realfim env TERCEL_LLAMA_SERVER="$fork" uv run python -W ignore \
      -m tercel.eval.realfim run --model $g --name $name --subset baseline || return 1
    step runs/abstain/$name-full/summary.json abstain env TERCEL_LLAMA_SERVER="$fork" uv run python -W ignore \
      -m tercel.eval.abstain run --model $g --name $name --modes editor --threads 16 || return 1
    for ref in $TREF qwen2.5-coder-0.5b-bf16; do
      py -m tercel.train.compare --a $name --b $ref --modes infill standard --json $L/compare-full-$name-vs-$ref.json \
        > $L/compare-full-$name-vs-$ref.md
    done
    py -m tercel.eval.e18 analyse --pairs $name:$E18REF --gpu-names $name=$name,$E18REF=$TREF > $L/e18-$pt.md 2>&1
  fi
  stamp "evals done $pt"
}

# ---------------------------------------------------------------- GPU sequence
pids=()
seg() {  # seg <label> <config suffix> <until tokens> <done test>
  stopped && return 1
  if ! eval "$4"; then
    stamp "start train $1"
    train $2 $3 $1
    eval "$4" || { stopped || stamp "FAIL train $1 (status: $(status_of $ROOT/$2))"; return 1; }
    stamp "done train $1"
  fi
}
halt() {  # after a segment did not complete: the stop rule (exit 0, evals finish first) or a failure (exit 1)
  if stopped; then stamp "E10 stopped by the pre-registered rule; waiting for running evals"; wait; exit 0; fi
  exit 1
}
seg main-250M main 250e6 "[ \$(tokens_of $ROOT/main) -ge 250000000 ] && [ -f $ROOT/main/marks/step15259-250M/SHA256SUMS ]" || halt
seg b250 b250 0 "[ \$(status_of $ROOT/b250) = done ]" || halt
eval_point 300M $ROOT/b250 step18311-300M & pids+=($!)
seg main-500M main 500e6 "[ \$(tokens_of $ROOT/main) -ge 500000000 ] && [ -f $ROOT/main/marks/step30518-500M/SHA256SUMS ]" || halt
seg b500 b500 0 "[ \$(status_of $ROOT/b500) = done ]" || halt
eval_point 600M $ROOT/b500 step36622-600M & pids+=($!)
seg main-1B main 0 "[ \$(status_of $ROOT/main) = done ]" || halt
eval_point 1B $ROOT/main step61036-1000M & pids+=($!)
for p in "${pids[@]}"; do wait $p; done
py -m tercel.train.distill_report $ROOT/b250 $ROOT/b500 $ROOT/main --parity-points $TAG --curve \
  --e18 student-$TAG-300M:$E18REF student-$TAG-600M:$E18REF student-$TAG-1B:$E18REF --compare $L/compare*.json \
  > $L/report.md
stamp "E10 done (table: $L/report.md)"
