#!/usr/bin/env bash
# Run the dVRK arm series one at a time, interleaved by seed (experiments/arms_dvrk/README.md).
# Skips runs whose directory already exists. After each launch, checks for the first
# "pretrain ... BC_L" line within 5 min (cold-GPU stall); if missing, SIGTERM, rename the dir
# to *_stalled<k> and relaunch (at most 2 retries). Stops the series if a run's EXIT is not 0.
# Usage: setsid nohup bash scripts/dvrk_queue.sh > ~/Documents/demo3/runs/dvrk_queue.log 2>&1 &
# Env: TASK, PREFIX (see below), SEEDS (default "1 2 3 4 5"), SAMPLERS (default "uniform fixed"), LABEL (machine label in the
#      run names, default vivek), e.g. one pod per seed: SEEDS=3 LABEL=runpod bash scripts/dvrk_queue.sh
#      ARM (name used in run names instead of the sampler, e.g. floor), EXTRA (hydra args passed to every run), e.g. the floor arm:
#      SAMPLERS=adaptive ARM=floor EXTRA="stage_sampler.success_share=floor stage_sampler.lam=0 stage_sampler.floor_max=80 stage_sampler.floor_min=26"
set -u
RUNS=$HOME/Documents/demo3/runs
LAUNCH=$(cd "$(dirname "$0")" && pwd)/launch_dvrk.sh
SEEDS=${SEEDS:-1 2 3 4 5}; SAMPLERS=${SAMPLERS:-uniform fixed}; LABEL=${LABEL:-vivek}; ARM=${ARM:-}; EXTRA=${EXTRA:-}
# TASK (passed on to launch_dvrk.sh, default surrol-peg-transfer-semi) and PREFIX (run names
# <PREFIX>_<sampler>_seed<n>_<LABEL>, default dvrk), e.g. TASK=surrol-peg-transfer-simple4 PREFIX=dvrk_simple4
export TASK=${TASK:-surrol-peg-transfer-semi}; PREFIX=${PREFIX:-dvrk}
# Minutes to wait for the first BC_L line. 5 catches the laptop's cold-GPU stall; Runpod pods
# whose /workspace is network storage need ~6 min just to start the 16 simulators: use 20 there.
STALL_MIN=${STALL_MIN:-5}
log() { echo "[$(date '+%F %T')] $*"; }
wait_idle() { while pgrep -f "python -u demo3/train.py" > /dev/null; do sleep 60; done; }

for seed in $SEEDS; do
  for s in $SAMPLERS; do
    name=${PREFIX}_${ARM:-$s}_seed${seed}_${LABEL}; dir=$RUNS/$name
    wait_idle
    if [ -e "$dir" ]; then
      last=$(tail -1 "$dir/train.log" 2>/dev/null)
      [ "$last" = "EXIT 0" ] && { log "$name already done"; continue; }
      log "STOP: $name exists without EXIT 0 (last line: $last)"; exit 1
    fi
    for try in 1 2 3; do
      SEED=$seed SAMPLER=$s bash "$LAUNCH" "$name" 300000 $EXTRA && log "launched $name (try $try)"
      ok=0
      for i in $(seq 1 $((STALL_MIN * 20))); do
        grep -qE "BC_L" "$dir/train.log" 2>/dev/null && { ok=1; break; }
        grep -qE "Traceback|^EXIT" "$dir/train.log" 2>/dev/null && break
        sleep 3
      done
      [ $ok = 1 ] && break
      log "$name: no BC_L line in $STALL_MIN min, treating as stalled"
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
