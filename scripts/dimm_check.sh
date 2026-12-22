#!/usr/bin/env bash
# Check the workstation RAM after changing which DIMMs are installed (docs/decisions.md D020).
#
#   sudo scripts/dimm_check.sh "label for this DIMM layout"      # recommended: adds physical addresses + DIMM inventory
#        scripts/dimm_check.sh "label"                           # works without root, less detail
#
# Options (env vars): ROUNDS=2 PASSES=6 PROCS=8 FRACTION=0.85 BURN=1
#
# Each round runs PROCS parallel scripts/ramtest.py processes that together cover FRACTION of
# MemAvailable, with CPU burners on the remaining threads (the bad chip failed under load). Each
# round allocates fresh memory, so more rounds test more physical pages. Logs go to
# runs/ramtest/dimm-<timestamp>/ and a one-line verdict is appended to runs/ramtest/dimm-hunt.tsv.
# Exit status: 0 = no bad words, 1 = bad words found, 2 = usage or setup error.
set -uo pipefail

label=${1:-}
[[ -n "$label" ]] || { echo "usage: [sudo] $0 \"<DIMM layout label, e.g. 'pulled B2 (16GB)'>\""; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || { echo "missing $PY (run 'uv sync' in $ROOT first)"; exit 2; }
ROUNDS=${ROUNDS:-2}; PASSES=${PASSES:-6}; PROCS=${PROCS:-8}; FRACTION=${FRACTION:-0.85}; BURN=${BURN:-1}

stamp=$(date +%Y%m%d-%H%M%S)
out="$ROOT/runs/ramtest/dimm-$stamp"
mkdir -p "$out"
owner=${SUDO_USER:-$(id -un)}
burners=()
cleanup() {
  for p in "${burners[@]}"; do kill "$p" 2>/dev/null; done
  jobs -p | xargs -r kill 2>/dev/null
  chown -R "$owner": "$ROOT/runs/ramtest" 2>/dev/null || true
}
trap cleanup EXIT
trap 'echo; echo "interrupted"; exit 2' INT TERM

{
  echo "label: $label"
  echo "date: $(date -Is)"
  echo "host: $(hostname)  kernel: $(uname -r)  boot_id: $(cat /proc/sys/kernel/random/boot_id)"
  grep -E 'MemTotal|MemAvailable' /proc/meminfo
  echo "settings: rounds=$ROUNDS passes=$PASSES procs=$PROCS fraction=$FRACTION burn=$BURN root=$([[ $EUID -eq 0 ]] && echo yes || echo no)"
} | tee "$out/env.txt"

if [[ $EUID -eq 0 ]] && command -v dmidecode >/dev/null; then
  dmidecode -t 17 > "$out/dmidecode-t17.txt"
  echo "--- installed DIMMs (dmidecode -t 17)"
  awk -F': ' '/^Memory Device/{if(l)print l; l=""} /^\t(Locator|Bank Locator|Size|Speed|Configured Memory Speed|Manufacturer|Part Number):/{gsub(/^\t/,"");l=l (l?" | ":"") $0} END{if(l)print l}' \
    "$out/dmidecode-t17.txt" | grep -v "No Module Installed" | tee "$out/dimms.txt"
else
  echo "(not root: no DIMM inventory or physical addresses; rerun with sudo for both)"
fi

total_bad=0
for r in $(seq 1 "$ROUNDS"); do
  avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  gb=$("$PY" -c "print(round($avail_kb * $FRACTION / 1048576 / $PROCS, 2))")
  echo "=== round $r/$ROUNDS: $PROCS x $gb GiB = $("$PY" -c "print(round($gb*$PROCS,1))") GiB, $PASSES passes"
  burners=()
  if [[ "$BURN" == 1 ]]; then
    nburn=$(( $(nproc) - PROCS )); (( nburn < 0 )) && nburn=0
    for _ in $(seq 1 "$nburn"); do yes > /dev/null & burners+=($!); done
  fi
  pids=()
  for p in $(seq 1 "$PROCS"); do
    "$PY" "$ROOT/scripts/ramtest.py" --gb "$gb" --passes "$PASSES" --json "$out/r$r-p$p.json" > "$out/r$r-p$p.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  for p in "${burners[@]}"; do kill "$p" 2>/dev/null; done
  burners=()
  round_bad=$("$PY" - "$out" "$r" <<'EOF'
import json, sys, glob
out, r = sys.argv[1], sys.argv[2]
tot = 0
for f in sorted(glob.glob(f"{out}/r{r}-p*.json")):
    d = json.load(open(f)); tot += d["total_bad"]
    if d["total_bad"]:
        print(f"  {f.rsplit('/',1)[1]}: {d['total_bad']} bad, bits {d['bit_hist']}, lanes {d['byte_lanes']}, phys pages {d['bad_phys_pages'][:8]}", file=sys.stderr)
print(tot)
EOF
)
  echo "round $r: $round_bad bad words"
  total_bad=$(( total_bad + round_bad ))
done

summary=$("$PY" - "$out" <<'EOF'
import json, sys, glob
hist, pages, lanes = {}, set(), set()
for f in glob.glob(f"{sys.argv[1]}/r*-p*.json"):
    d = json.load(open(f))
    for b, c in d["bit_hist"].items(): hist[int(b)] = hist.get(int(b), 0) + c
    pages.update(d["bad_phys_pages"]); lanes.update(d["byte_lanes"])
print(f"bits={dict(sorted(hist.items()))} lanes={sorted(lanes)} phys_pages={sorted(pages)}")
EOF
)
verdict=$([[ $total_bad -eq 0 ]] && echo PASS || echo FAIL)
memtotal=$(awk '/MemTotal/{print $2}' /proc/meminfo)
tsv="$ROOT/runs/ramtest/dimm-hunt.tsv"
[[ -s "$tsv" ]] || printf 'date\tlabel\tverdict\tbad_words\tmemtotal_kb\trounds\tpasses\tprocs\tdetails\tlog_dir\n' > "$tsv"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$label" "$verdict" "$total_bad" "$memtotal" "$ROUNDS" "$PASSES" "$PROCS" "$summary" "$out" >> "$tsv"
echo "$summary" > "$out/summary.txt"
echo
echo "================================================================"
echo " $verdict  [$label]  $total_bad bad words in $ROUNDS round(s)"
echo " $summary"
echo " logs: $out"
echo " history: $tsv"
echo "================================================================"
[[ $total_bad -eq 0 ]]
