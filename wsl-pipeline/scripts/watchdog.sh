#!/usr/bin/env bash
# Run a train.sh job and keep it alive through GPU faults: if the run crashes, or its log stops
# growing (hung CUDA call), kill it and warm-start from the newest checkpoint pair
# (agent_N.pt [+ disc_N.pt for demo3]). With no checkpoint yet, it restarts from scratch.
#
# Usage: bash scripts/watchdog.sh <task-key> [method=demo3] [seed=1] [extra hydra args...]
#   e.g. bash scripts/watchdog.sh mw-assembly demo3 1 +discriminator.use_reward=true
# Env knobs: STALL_MIN (default 25) minutes of log silence = hung; BURST_STALL_MIN (default 150)
#   while the post-seeding update burst runs (it prints nothing); MAX_RESTARTS (default 30).
# Events go to stdout and to $WORK_ROOT/watchdog-<task>-<method>-s<seed>.log.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/common.sh"
TASK=$1; check_task "$TASK"
METHOD=${2:-demo3}
SEED=${3:-1}
shift $(( $# < 3 ? $# : 3 ))
EXTRA=("$@")

STALL_MIN=${STALL_MIN:-25}
BURST_STALL_MIN=${BURST_STALL_MIN:-150}
MAX_RESTARTS=${MAX_RESTARTS:-30}
RUN_LOG=$WORK_ROOT/$TASK-$METHOD-s$SEED.log                  # train.sh tees here (appends)
MODELS=$WORK_ROOT/logs/$TASK-semi/$SEED/$METHOD/models
WD_LOG=$WORK_ROOT/watchdog-$TASK-$METHOD-s$SEED.log
PATTERN="train.py task=$TASK-semi obs=rgb steps=[0-9]* seed=$SEED exp_name=$METHOD( |$)"
mkdir -p "$WORK_ROOT"

say () { echo "[watchdog $(date '+%F %T')] $*" | tee -a "$WD_LOG"; }

cuda_ok () {
  timeout 180 "$(python_for "$TASK")" -c \
    "import torch; x=torch.randn(1024,1024,device='cuda'); torch.cuda.synchronize(); print(float((x@x).sum()))" \
    >/dev/null 2>&1
}

latest_ckpt_step () {  # newest step with a complete checkpoint set for this method
  local f n
  for f in $(ls -v "$MODELS"/agent_*.pt 2>/dev/null | tac); do
    n=$(basename "$f" .pt); n=${n#agent_}
    [[ "$n" =~ ^[0-9]+$ ]] || continue
    if [[ "$METHOD" == demo3* && ! -f "$MODELS/disc_$n.pt" ]]; then continue; fi
    echo "$n"; return
  done
}

if pgrep -f "$PATTERN" >/dev/null; then
  say "a run matching '$TASK $METHOD seed=$SEED' is already active; not starting another"; exit 1
fi

for attempt in $(seq 1 "$MAX_RESTARTS"); do
  # ---- (re)launch -----------------------------------------------------------------------------
  RESUME=()
  STEP=$(latest_ckpt_step)
  if [[ -n "$STEP" ]]; then
    mkdir -p "$WORK_ROOT/resume"
    cp "$MODELS/agent_$STEP.pt" "$WORK_ROOT/resume/$TASK-$METHOD-s$SEED-agent.pt"
    RESUME=(+resume_from="$WORK_ROOT/resume/$TASK-$METHOD-s$SEED-agent.pt" +resume_step="$STEP")
    if [[ "$METHOD" == demo3* ]]; then
      cp "$MODELS/disc_$STEP.pt" "$WORK_ROOT/resume/$TASK-$METHOD-s$SEED-disc.pt"
      RESUME+=(+resume_disc="$WORK_ROOT/resume/$TASK-$METHOD-s$SEED-disc.pt")
    fi
    say "attempt $attempt: warm start from step $STEP"
  else
    say "attempt $attempt: no checkpoint yet, starting from scratch"
  fi
  echo "===== watchdog attempt $attempt $(date '+%F %T') resume_step=${STEP:-none} =====" >> "$RUN_LOG"
  bash "$HERE/train.sh" "$TASK" "$METHOD" "$SEED" save_freq=50000 "${RESUME[@]}" "${EXTRA[@]}" >/dev/null 2>&1 &
  LAUNCHER=$!
  sleep 60

  # ---- supervise ------------------------------------------------------------------------------
  last_size=-1; last_change=$(date +%s); outcome=""
  while :; do
    sleep 30
    size=$(stat -c %s "$RUN_LOG" 2>/dev/null || echo 0)
    now=$(date +%s)
    if [[ "$size" != "$last_size" ]]; then last_size=$size; last_change=$now; fi
    if ! pgrep -f "$PATTERN" >/dev/null; then
      if tail -c 4000 "$RUN_LOG" | grep -q "Training completed successfully"; then outcome=done
      else outcome=crashed; fi
      break
    fi
    # the post-seeding update burst prints nothing for a long time: allow more silence then
    limit=$STALL_MIN
    if tail -c 3000 "$RUN_LOG" | tr '\r' '\n' | grep -v '^\s*$' | tail -1 | grep -q "update steps on seed data"; then
      limit=$BURST_STALL_MIN
    fi
    if (( now - last_change > limit * 60 )); then outcome=hung; break; fi
  done

  if [[ "$outcome" == done ]]; then
    say "run finished: Training completed successfully"; exit 0
  fi
  err=$(tail -c 6000 "$RUN_LOG" | tr '\r' '\n' | grep -E "Error|error:" | tail -1 | cut -c1-200)
  say "attempt $attempt $outcome at $(tr '\r' '\n' < "$RUN_LOG" | grep -E '^ *(train|eval|pretrain) ' | tail -1 | tr -s ' ' | cut -c1-120)${err:+ | $err}"

  # ---- clean up and wait for a healthy GPU --------------------------------------------------
  pkill -KILL -f "$PATTERN"; kill "$LAUNCHER" 2>/dev/null; wait "$LAUNCHER" 2>/dev/null
  sleep 15
  healthy=""
  for i in 1 2 3 4 5; do
    if cuda_ok; then healthy=1; break; fi
    say "CUDA health check failed ($i/5); waiting 2 min"; sleep 120
  done
  if [[ -z "$healthy" ]]; then
    say "CUDA still broken. Restart WSL from Windows (wsl --shutdown), then rerun this watchdog; it resumes from the last checkpoint."
    exit 2
  fi
done
say "gave up after $MAX_RESTARTS attempts"; exit 3
