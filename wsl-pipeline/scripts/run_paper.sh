#!/usr/bin/env bash
# Sweep: tasks x methods x seeds, run sequentially (one 8 GB GPU => one run at a time).
# Usage: bash scripts/run_paper.sh [domain=ms|mw|humanoid|robosuite|all] [methods="demo3 modem tdmpc2"] [seeds="1 2 3 4 5"]
# Runs whose final checkpoint already exists are skipped, so the sweep can be resumed.
set -uo pipefail
source "$(dirname "$0")/common.sh"
case "${1:-all}" in
  ms) TASKS=$DOMAIN_MS ;; mw) TASKS=$DOMAIN_MW ;; humanoid) TASKS=$DOMAIN_HUMANOID ;;
  robosuite) TASKS=$DOMAIN_ROBOSUITE ;; all) TASKS=$ALL_TASKS ;; *) TASKS=$1 ;;
esac
METHODS=${2:-"demo3 modem tdmpc2"}
SEEDS=${3:-"1 2 3 4 5"}

for task in $TASKS; do for method in $METHODS; do for seed in $SEEDS; do
  if [[ -f "$WORK_ROOT/logs/$task-semi/$seed/$method/models/final.pt" ]]; then
    echo "skip $task $method s$seed (done)"; continue
  fi
  echo "=== $(date '+%F %T') $task $method seed=$seed"
  bash "$(dirname "$0")/train.sh" "$task" "$method" "$seed" || echo "!!! FAILED: $task $method s$seed"
done; done; done
