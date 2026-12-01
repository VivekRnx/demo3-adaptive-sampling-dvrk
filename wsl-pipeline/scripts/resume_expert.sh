#!/usr/bin/env bash
# Warm-start an expert run from its latest (or a given) checkpoint and keep training.
# Usage: bash scripts/resume_expert.sh <task-key> [checkpoint.pt] [steps=1000000] [extra hydra args...]
# The old run's log is kept; output appends a new section to $WORK_ROOT/expert-<task>.log.
set -euo pipefail
source "$(dirname "$0")/common.sh"
TASK=$1; check_task "$TASK"
MODELS=$WORK_ROOT/experts/logs/$(dense_task "$TASK")/1/expert/models
CKPT=${2:-$(ls -v "$MODELS"/agent_*.pt | tail -1)}
STEPS_EXPERT=${3:-1000000}
shift $(( $# < 3 ? $# : 3 ))
STEP=$(basename "$CKPT" .pt | sed 's/agent_//')
# Copy so the run's own save at the resume step can't clobber the source file
SRC=$WORK_ROOT/experts/resume_from_${TASK}_${STEP}.pt
cp "$CKPT" "$SRC"
echo "Resuming $TASK from $CKPT (step $STEP) toward $STEPS_EXPERT steps"

cd "$WORK_ROOT/experts"
"$(python_for "$TASK")" "$REPO_DIR/demo3/train.py" \
  task="$(dense_task "$TASK")" obs=state steps="$STEPS_EXPERT" seed=1 exp_name=expert \
  enable_reward_learning=false demo_sampling_ratio=0.0 policy_pretraining=false \
  save_freq=50000 save_csv=true +resume_from="$SRC" +resume_step="$STEP" "$@"
