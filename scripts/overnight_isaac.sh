#!/usr/bin/env bash
# Paced overnight Isaac instability sweep: process a batch of scenes in a fresh Isaac process, then
# REST with Isaac fully closed (machine idles / cools), repeat, until a wall-clock deadline or all
# scenes are done. Results accumulate in results/report_data/isaac_instability_*.csv after every
# single scene (checkpointed), so a kill at any point leaves a valid partial dataset.
#
#   bash scripts/overnight_isaac.sh <BATCH> <REST_MIN> <DEADLINE_HRS>
set -u
cd "$(dirname "$0")/.."

BATCH="${1:-10}"
REST_MIN="${2:-10}"
DEADLINE_HRS="${3:-5}"
REST_S=$(( REST_MIN * 60 ))
DEADLINE=$(( $(date +%s) + DEADLINE_HRS * 3600 ))
PY=".venv/Scripts/python"
LOG="results/report_data/_overnight_isaac.log"

echo "=== overnight isaac start $(date) batch=$BATCH rest=${REST_MIN}min deadline=${DEADLINE_HRS}h ===" | tee -a "$LOG"
cycle=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  cycle=$((cycle+1))
  echo "--- cycle $cycle $(date) ---" | tee -a "$LOG"
  # per-batch wall cap (generous: BATCH scenes * ~2min + boot) so a rare Isaac hang can't stall
  CAP=$(( BATCH * 150 + 400 ))
  OMNI_KIT_ACCEPT_EULA=YES timeout "${CAP}s" "$PY" scripts/isaac_instability_accum.py --count "$BATCH" 2>&1 \
    | grep -iE "accum|error|traceback" | tee -a "$LOG"
  # stop if nothing left to do
  if grep -q "nothing left to do" "$LOG"; then
    echo "=== all scenes processed; stopping $(date) ===" | tee -a "$LOG"
    break
  fi
  # rest, but not past the deadline
  now=$(date +%s)
  remain=$(( DEADLINE - now ))
  if [ "$remain" -le 0 ]; then break; fi
  nap=$REST_S
  if [ "$nap" -gt "$remain" ]; then nap=$remain; fi
  echo "resting ${nap}s (Isaac closed) ..." | tee -a "$LOG"
  sleep "$nap"
done
echo "=== overnight isaac done $(date) ===" | tee -a "$LOG"
# final summary echo
"$PY" - <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, pathlib
s = json.loads(pathlib.Path("results/report_data/isaac_instability_summary.json").read_text())
print("FINAL:", json.dumps(s))
PYEOF
