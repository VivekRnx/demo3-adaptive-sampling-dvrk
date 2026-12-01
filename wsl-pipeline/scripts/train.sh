#!/usr/bin/env bash
# Main experiment: one run of DEMO3 or a baseline on a paper task, from RGB observations, sparse stage rewards.
# Usage: bash scripts/train.sh <task-key> [method=demo3|demo3-upstream|modem|tdmpc2] [seed=1] [extra hydra args...]
#   e.g. bash scripts/train.sh ms-stack-cube demo3 1
#        bash scripts/train.sh robosuite-lift tdmpc2 3 steps=50000
# Logs/checkpoints: $WORK_ROOT/logs/<task>-semi/<seed>/<method>/
set -euo pipefail
source "$(dirname "$0")/common.sh"
TASK=$1; check_task "$TASK"
METHOD=${2:-demo3}
SEED=${3:-1}
shift $(( $# < 3 ? $# : 3 ))

case "$METHOD" in
  # Paper (Eq. 4): stage + beta*tanh(discriminator) dense reward + BC pretraining + 50% demo oversampling.
  # The discriminator term needs our opt-in patch (upstream never enables it; see scripts/patch_repo.py).
  demo3)  ALGO="enable_reward_learning=true  demo_sampling_ratio=0.5 policy_pretraining=true ++discriminator.use_reward=true" ;;
  # Released code as-is: discriminators train but contribute 0 to the reward (stage-only dense reward)
  demo3-upstream) ALGO="enable_reward_learning=true demo_sampling_ratio=0.5 policy_pretraining=true" ;;
  # MoDem(-v2): BC pretraining + demo oversampling, sparse reward only
  modem)  ALGO="enable_reward_learning=false demo_sampling_ratio=0.5 policy_pretraining=true" ;;
  # TD-MPC2: no demos at all
  tdmpc2) ALGO="enable_reward_learning=false demo_sampling_ratio=0.0 policy_pretraining=false" ;;
  *) echo "method must be demo3|demo3-upstream|modem|tdmpc2" >&2; exit 1 ;;
esac

DEMO_ARGS=()
if [[ "$METHOD" != tdmpc2 ]]; then
  DEMO=$(demo_file "$TASK")
  [[ -f "$DEMO" ]] || { echo "Demos not found: $DEMO  (run collect_demos.sh first)" >&2; exit 1; }
  DEMO_ARGS=(demo_path="$DEMO" n_demos="${N_DEMOS[$TASK]}")
fi

mkdir -p "$WORK_ROOT" && cd "$WORK_ROOT"
# shellcheck disable=SC2086
"$(python_for "$TASK")" "$REPO_DIR/demo3/train.py" \
  task="$TASK-semi" obs=rgb steps="${STEPS[$TASK]}" seed="$SEED" exp_name="$METHOD" \
  buffer_size="$(buffer_size_for "$TASK")" save_csv=true $ALGO "${DEMO_ARGS[@]}" "$@" \
  2>&1 | tee -a "$WORK_ROOT/$TASK-$METHOD-s$SEED.log"
