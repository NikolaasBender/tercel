#!/usr/bin/env bash
# E23 driver (docs/experiments/E23-argmax-objective.md; D052). Waits for the E20 confirmation to finish and for its
# 250M mark, then trains the E23 decay branches one after another (ctrl first), and screens every finished export
# (the confirmation's and each arm's) with `tercel.eval.ce_breakdown screen` on CPU, in the background.
# Stop cleanly between arms: touch runs/e23/STOP (never kill this shell while a trainer runs; D051).
#   mkdir -p runs/e23 && setsid nohup taskset -c 0-7,16-23 bash src/tercel/train/e23.sh >> runs/e23/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
stamp() { echo "$(date '+%F %T %Z') $*" | tee -a runs/e23/progress.txt; }
MARK=runs/e20/confirm/marks/step15260-250M
ARMS=(ctrl rkl srkl tau05 ce2)
scr=(taskset -c 4-7,20-23 nice -n 15 systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0
     uv run --offline python -W ignore -m tercel.eval.ce_breakdown screen --threads 4)

screen() {  # screen <export dir> <name>; background, serialised by a lock
  ( exec 9>/tmp/tercel-e23-screen.lock; flock 9
    [ -e "runs/e22/scores/$2.jsonl" ] && [ "$(wc -l < "runs/e22/scores/$2.jsonl")" -ge 450 ] && exit 0
    "${scr[@]}" --path "$1" --name "$2" >> runs/e23/screen-$2.log 2>&1 && stamp "screened $2" || stamp "FAIL screen $2"
  ) &
}
status_of() { python3 -c "import json;print(json.load(open('$1/status.json'))['status'])" 2>/dev/null || echo none; }
# The trainer writes status "done" on completion (its log line says "status ok"); the first launch waited on "ok" for 1.5 days.
finished() { [ "$(status_of "$1")" = done ]; }

until [ -f "$MARK/SHA256SUMS" ] && finished runs/e20/confirm; do sleep 60; done
stamp "confirmation done and mark present"
for d in runs/e20/confirm/exports/step*; do screen "$d" "confirm-$(basename "$d" | sed 's/.*-//')"; done

for a in "${ARMS[@]}"; do
  [ -f runs/e23/STOP ] && { stamp "STOP file: not starting $a"; break; }
  if ! finished runs/e23/$a; then
    stamp "start $a"
    systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 --unit tercel-e23-$a-$$ \
      uv run python -W ignore -m tercel.train.distill configs/train_e23_$a.toml >> runs/e23/$a.train.log 2>&1
    finished runs/e23/$a || { stamp "FAIL train $a ($(status_of runs/e23/$a))"; continue; }
    stamp "done $a"
  fi
  for d in runs/e23/$a/exports/step*; do screen "$d" "e23-$a-$(basename "$d" | sed 's/.*-//')"; done
done
wait
stamp "E23 done"
