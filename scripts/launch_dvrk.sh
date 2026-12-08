#!/usr/bin/env bash
# Launch one 300k sampler-arm run on the SurRoL dVRK Peg Transfer task (detached, sleep inhibited).
# Same command as the ManiSkill arms (RUN_BASELINE_SEEDS.md §8 + sampler=...), with the task,
# demos and conda env swapped; ManiSkill's ik_solver override does not apply.
# Usage: SEED=<n> SAMPLER=<uniform|fixed> [OBS=rgb|state] [TASK=surrol-peg-transfer-semi|surrol-peg-transfer-semi4|surrol-peg-transfer-semi4g|surrol-peg-transfer-simple4] bash scripts/launch_dvrk.sh <run-name> <steps> [extra hydra args]
# OBS defaults to rgb (the arm runs); OBS=state is for diagnostics (goal position in the observation).
set -euo pipefail
export NAME=$1 STEPS=$2 SEED=${SEED:?set SEED} SAMPLER=${SAMPLER:?set SAMPLER} OBS=${OBS:-rgb} TASK=${TASK:-surrol-peg-transfer-semi}; shift 2
export EXTRA="$*"
export REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
export RUN=$HOME/Documents/demo3/runs/$NAME
case $TASK in surrol-peg-transfer-simple4) SUF=-simple4 ;; *) SUF=${TASK#surrol-peg-transfer-semi} ;; esac
export DEMOS=$HOME/Documents/demo3/demos/surrol/peg-transfer$SUF-$OBS-25.pkl
[ -e "$RUN/train.log" ] && { echo "refusing to overwrite $RUN" >&2; exit 1; }
pgrep -f "demo3/train.py" > /dev/null && { echo "another demo3/train.py is running" >&2; exit 1; }
mkdir -p "$RUN" && git -C "$REPO" rev-parse HEAD > "$RUN/commit.txt"

# systemd-inhibit keeps the laptop awake; containers (RunPod) have no systemd
INHIBIT=(); systemd-inhibit --what=idle true > /dev/null 2>&1 && \
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --why="DEMO3 dVRK training")
setsid nohup "${INHIBIT[@]}" bash -c '
  source $HOME/miniforge3/etc/profile.d/conda.sh
  cd "$REPO" && source env.sh > /dev/null && conda activate demo3-dvrk
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,utilization.gpu \
    --format=csv -l 60 > "$RUN/gpu_temp.csv" &
  GPU_LOG=$!
  /usr/bin/time -v python -u demo3/train.py \
    task=$TASK obs=$OBS steps=$STEPS buffer_size=150000 n_demos=25 \
    demo_path=$DEMOS use_learned_reward=true \
    eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true \
    seed=$SEED save_csv=true sampler=$SAMPLER exp_name=$NAME \
    hydra.run.dir=$RUN $EXTRA \
    > "$RUN/train.log" 2>&1
  echo "EXIT $?" >> "$RUN/train.log"
  kill $GPU_LOG
  cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml"
' > "$RUN/launch.log" 2>&1 < /dev/null &
echo "launched $NAME ($SAMPLER, seed $SEED) -> $RUN"
