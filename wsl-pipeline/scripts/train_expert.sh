#!/usr/bin/env bash
# Step 1 of the paper's demo pipeline: train a TD-MPC2 "expert" on DENSE rewards from STATE observations.
# Usage: bash scripts/train_expert.sh <task-key> [steps] [extra hydra args...]
#   e.g. bash scripts/train_expert.sh mw-assembly 1000000
# Output: $WORK_ROOT/experts/logs/<dense task name>/1/expert/models/final.pt
# (ManiSkill: you can skip this by downloading the authors' TD-MPC2 checkpoints, see README.)
set -euo pipefail
source "$(dirname "$0")/common.sh"
TASK=$1; shift; check_task "$TASK"
STEPS_EXPERT=${1:-1000000}; shift || true

DENSE=$(dense_task "$TASK")
mkdir -p "$WORK_ROOT/experts" && cd "$WORK_ROOT/experts"
"$(python_for "$TASK")" "$REPO_DIR/demo3/train.py" \
  task="$DENSE" obs=state steps="$STEPS_EXPERT" seed=1 exp_name=expert \
  enable_reward_learning=false demo_sampling_ratio=0.0 policy_pretraining=false \
  save_freq=250000 save_csv=true "$@"
