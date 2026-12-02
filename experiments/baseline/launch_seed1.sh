#!/usr/bin/env bash
# DEMO3 uniform-sampling baseline, seed 1, ms-stack-cube-semi (RGB), 500k env steps.
# Launch detached and with sleep/lid-switch inhibited:
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="DEMO3 training" \
#       bash $HOME/Documents/demo3/repo/experiments/baseline/launch_seed1.sh > /dev/null 2>&1 < /dev/null &
set -u
SEED=1
RUN=/home/shilpitha/Documents/demo3/runs/baseline_seed${SEED}
REPO=/home/shilpitha/Documents/demo3/repo
DEMOS=/home/shilpitha/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl

if [ -e "$RUN/train.log" ]; then echo "refusing to overwrite $RUN" >&2; exit 1; fi
mkdir -p "$RUN"

source /home/shilpitha/miniforge3/etc/profile.d/conda.sh
cd "$REPO" && source env.sh > /dev/null

# Provenance: exact code version and launch command
git -C "$REPO" rev-parse HEAD > "$RUN/commit.txt"
git -C "$REPO" status --short > "$RUN/git_status.txt"
ARGS=(
  task=ms-stack-cube-semi obs=rgb steps=500000 buffer_size=150000
  n_demos=25 demo_path=$DEMOS
  maniskill.ik_solver=pseudo_inverse use_learned_reward=true
  eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true
  seed=$SEED save_csv=true exp_name=baseline_seed${SEED}
  hydra.run.dir=$RUN
)
echo "python -u demo3/train.py ${ARGS[*]}" > "$RUN/command.txt"

# GPU temperature / SM clock / memory every minute
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,utilization.gpu \
  --format=csv -l 60 > "$RUN/gpu_temp.csv" &
GPU_LOG=$!

/usr/bin/time -v python -u demo3/train.py "${ARGS[@]}" > "$RUN/train.log" 2>&1 &
TRAIN=$!
# Full composed config (Hydra writes it to .hydra/ at startup)
( sleep 90; cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml" ) &
wait $TRAIN
echo "EXIT $?" >> "$RUN/train.log"
kill $GPU_LOG
