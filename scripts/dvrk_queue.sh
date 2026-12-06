#!/usr/bin/env bash
# Run the dVRK arm series one at a time, interleaved by seed (experiments/arms_dvrk/README.md).
# Skips runs whose directory already exists. After each launch, checks for the first
# "pretrain ... BC_L" line within 5 min (cold-GPU stall); if missing, SIGTERM, rename the dir
# to *_stalled<k> and relaunch (at most 2 retries). Stops the series if a run's EXIT is not 0.
# Usage: setsid nohup bash scripts/dvrk_queue.sh > ~/Documents/demo3/runs/dvrk_queue.log 2>&1 &
set -u
RUNS=$HOME/Documents/demo3/runs
LAUNCH=$HOME/Documents/demo3/dvrk/scripts/launch_dvrk.sh
log() { echo "[$(date '+%F %T')] $*"; }
wait_idle() { while pgrep -f "python -u demo3/train.py" > /dev/null; do sleep 60; done; }

for seed in 1 2 3 4 5; do
  for s in uniform fixed; do
    name=dvrk_${s}_seed${seed}_vivek; dir=$RUNS/$name
    wait_idle
    if [ -e "$dir" ]; then
      last=$(tail -1 "$dir/train.log" 2>/dev/null)
      [ "$last" = "EXIT 0" ] && { log "$name already done"; continue; }
      log "STOP: $name exists without EXIT 0 (last line: $last)"; exit 1
    fi
    for try in 1 2 3; do
      SEED=$seed SAMPLER=$s bash "$LAUNCH" "$name" 300000 && log "launched $name (try $try)"
      ok=0
      for i in $(seq 1 100); do
        grep -qE "BC_L" "$dir/train.log" 2>/dev/null && { ok=1; break; }
        grep -qE "Traceback|^EXIT" "$dir/train.log" 2>/dev/null && break
        sleep 3
      done
      [ $ok = 1 ] && break
      log "$name: no BC_L line in 5 min, treating as stalled"
      pkill -TERM -f "exp_name=$name" ; sleep 20; pkill -KILL -f "exp_name=$name"; sleep 5
      mv "$dir" "${dir}_stalled$try"
    done
    [ $ok = 1 ] || { log "STOP: $name stalled 3 times"; exit 1; }
    sleep 120; wait_idle
    last=$(tail -1 "$dir/train.log")
    log "$name finished: $last"
    [ "$last" = "EXIT 0" ] || { log "STOP: $name did not exit cleanly"; exit 1; }
  done
done
log "series complete"
