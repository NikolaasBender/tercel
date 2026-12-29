#!/usr/bin/env bash
# E24 driver (D054): the 1B-token curve on recipe CB. Waits until E23 is done (a line "E23 done" in
# runs/e23/progress.txt) or runs/e24/GO exists, then, one GPU job at a time (each trainer takes /tmp/tercel-gpu.lock
# itself; never wrap it in flock):
#   1. main from the confirmation's 250M mark to its own 450M mark (configs/train_e24_main.toml --until-tokens);
#   2. b450: the 50M decay branch from that mark to 500M (configs/train_e24_b450.toml);
#   3. main from 450M to the end (1.0B, decayed over its last 50M).
# The trainer resumes bit-exactly, so interleaving costs no GPU time and delivers the decayed 500M point ~1.7 days
# before the 1B one. Every finished export is screened on CPU with `tercel.eval.ce_breakdown screen`, as in e23.sh
# (names e24-main-<tokens>, e24-b450-500M), serialised with E23's screens by the same lock.
# Stop cleanly between runs: touch runs/e24/STOP (never kill this shell while a trainer runs; D051).
#   mkdir -p runs/e24 && setsid nohup taskset -c 0-7,16-23 bash src/tercel/train/e24.sh >> runs/e24/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p runs/e24
stamp() { echo "$(date '+%F %T %Z') $*" | tee -a runs/e24/progress.txt; }
SRC_MARK=runs/e20/confirm/marks/step15260-250M
MARK=runs/e24/main/marks/step27468-450M
MARK_TOKENS=450035712  # step 27468 × 16,384 (a checkpoint step of the main run)
scr=(taskset -c 4-7,20-23 nice -n 15 systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0
     uv run --offline python -W ignore -m tercel.eval.ce_breakdown screen --threads 4)

screen() {  # screen <export dir> <name>; background, serialised with E23's screens (lock overridable for tests)
  ( exec 9>"${E24_SCREEN_LOCK:-/tmp/tercel-e23-screen.lock}"; flock 9
    [ -e "runs/e22/scores/$2.jsonl" ] && [ "$(wc -l < "runs/e22/scores/$2.jsonl")" -ge 450 ] && exit 0
    "${scr[@]}" --path "$1" --name "$2" >> runs/e24/screen-$2.log 2>&1 && stamp "screened $2" || stamp "FAIL screen $2"
  ) &
}
screen_all() {  # screen_all <run dir> <name prefix>: every finished export (a SHA256SUMS means the double export passed)
  local d
  for d in "$1"/exports/step*; do
    [ -f "$d/SHA256SUMS" ] && screen "$d" "$2-$(basename "$d" | sed 's/.*-//')"
  done
}
status_of() { python3 -c "import json;print(json.load(open('$1/status.json'))['status'])" 2>/dev/null || echo none; }
tokens_of() { python3 -c "import json;print(json.load(open('$1/status.json'))['tokens'])" 2>/dev/null || echo 0; }
# The trainer writes status "done" when a run completes (its log line says "status ok"); a segment ended by
# --until-tokens leaves "ok". The first E23 launch waited on "ok" for 1.5 days (D054).
finished() { [ "$(status_of "$1")" = done ]; }
stop_requested() { [ -f runs/e24/STOP ] && { stamp "STOP file: not starting $1"; return 0; }; return 1; }
train() {  # train <config suffix> <label> [trainer args...]
  local cfg=$1 label=$2; shift 2
  stamp "start $label"
  systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 --unit tercel-e24-$label-$$ \
    uv run python -W ignore -m tercel.train.distill configs/train_e24_$cfg.toml "$@" >> runs/e24/$cfg.train.log 2>&1
}

stamp "driver started (pid $$): waiting for 'E23 done' in runs/e23/progress.txt or runs/e24/GO"
until grep -qs "E23 done" runs/e23/progress.txt || [ -f runs/e24/GO ]; do sleep 60; done
[ -f "$SRC_MARK/SHA256SUMS" ] || { stamp "FAIL no $SRC_MARK"; exit 1; }
stamp "go"

# 1. main to the 450M mark
if [ ! -f "$MARK/SHA256SUMS" ]; then
  stop_requested "main to 450M" && exit 0
  train main main-450M --until-tokens $MARK_TOKENS
  [ -f "$MARK/SHA256SUMS" ] && [ "$(tokens_of runs/e24/main)" -ge $MARK_TOKENS ] \
    || { stamp "FAIL main to 450M ($(status_of runs/e24/main), $(tokens_of runs/e24/main) tokens)"; exit 1; }
  stamp "done main to 450M"
fi
screen_all runs/e24/main e24-main

# 2. the decayed 500M point
if ! finished runs/e24/b450; then
  stop_requested "b450" && { wait; exit 0; }
  train b450 b450
  finished runs/e24/b450 || { stamp "FAIL b450 ($(status_of runs/e24/b450))"; exit 1; }
  stamp "done b450"
fi
screen_all runs/e24/b450 e24-b450

# 3. main to 1B
if ! finished runs/e24/main; then
  stop_requested "main to 1B" && { wait; exit 0; }
  train main main-1B
  finished runs/e24/main || { stamp "FAIL main to 1B ($(status_of runs/e24/main))"; screen_all runs/e24/main e24-main; wait; exit 1; }
  stamp "done main to 1B"
fi
screen_all runs/e24/main e24-main
wait
stamp "E24 done"
