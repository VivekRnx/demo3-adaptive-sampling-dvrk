#!/usr/bin/env bash
# Step 2 of the demo pipeline: roll out a state-based expert in the multi-stage (semi-sparse) task
# and record RGB + proprio + stage rewards. Only successful episodes are kept.
# Usage: bash scripts/collect_demos.sh <task-key> [checkpoint.pt] [n_demos]
#   checkpoint defaults to the train_expert.sh output; n_demos defaults to the paper's Table 4 count.
set -euo pipefail
source "$(dirname "$0")/common.sh"
TASK=$1; check_task "$TASK"
CKPT=${2:-$WORK_ROOT/experts/logs/$(dense_task "$TASK")/1/expert/models/final.pt}
N=${3:-${N_DEMOS[$TASK]}}
[[ -f "$CKPT" ]] || { echo "Checkpoint not found: $CKPT" >&2; exit 1; }

mkdir -p "$DEMO_DIR" && cd "$DEMO_DIR"
"$(python_for "$TASK")" "$REPO_DIR/demo3/evaluate.py" \
  task="$TASK-semi" checkpoint="$CKPT" obs=state obs_save=rgb \
  save_trajectory=true success_only=true eval_episodes="$N" log_path="$DEMO_DIR" save_video=false
ls -lh "$DEMO_DIR" | grep "$TASK"
