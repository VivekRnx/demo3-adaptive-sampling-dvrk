# Running sampler-arm seeds (instructions for Claude Code)

> **Historical note:** this is the run guide as used in 2026-12. The branches it names (`repro/demo3-fixes`, `exp/stage-sampler`, `results/vivek`) have since been merged into `main`; the commit hashes still identify the exact code. Results are in `results/`.

You are helping run one **sampler-arm seed** of a class project on this machine. This file is a follow-up to `docs/RUN_BASELINE_SEEDS.md`, which this machine already used for baseline seeds 2 and 4. Read this whole file, and that one, before doing anything.

**Every rule in `RUN_BASELINE_SEEDS.md` still applies**, except where this file says otherwise:
- Same machine checks, conda env, pinned packages and demo file (sha256 in its §6).
- Same `env.sh` handling (local only, never committed).
- One GPU job at a time; plugged in, lid open.
- Don't modify algorithm code, configs, stage definitions or demos. Never use `to_empty()`.

**If anything here doesn't work on this machine, stop and report. Don't improvise around it.**

## 1. What is different from the baseline

- The project now compares three ways of sampling the **demo half** of each training batch. `experiments/arms/README.md` describes all three.
  - **Arm 1, uniform:** the baseline, done.
  - **Arm 2, fixed:** 25% of demo chunks from each stage 0–3.
  - **Arm 3, adaptive:** weights follow the agent's live per-stage pass rates.
- The sampler code is on branch **`exp/stage-sampler`**. Only `sampler=...` selects it. With the default `sampler=uniform`, the code path is the original one.
- **Your assignment:**

| | |
|---|---|
| Arm | **2, fixed** (`sampler=fixed`) |
| Seed | **1** |
| Steps | **300,000** |
| Machine label | `vivek` |
| Run name | `fixed_seed1_vivek` |
| Results folder | `results/fixed/seed1_vivek/`, committed on branch **`results/vivek`** |

Run only this arm and seed. Never run another one unless Vivek says so in writing.

## 2. Get the code

From the existing clone at `~/Documents/demo3/repo` (working tree clean, no run in progress):

```bash
cd ~/Documents/demo3/repo
git status --short                     # must be empty apart from env.sh (skip-worktree)
git fetch origin
git checkout exp/stage-sampler         # tracks origin/exp/stage-sampler
git log --oneline -1                   # report this commit
```

If `exp/stage-sampler` doesn't exist on `origin`, stop and tell the user. The owner hasn't pushed it yet.

## 3. Verify the code (report the output)

```bash
git diff 505b8d3 HEAD --stat -- demo3/
```

It must list exactly these 4 files, with only insertions:
- `demo3/config/demo3.yaml` (+7)
- `demo3/storage/stage_sampler.py` (new, +190)
- `demo3/train.py` (+5)
- `demo3/trainer/demo3_trainer.py` (+21)

If any other file under `demo3/` differs, stop.

Then run the CPU unit tests. They don't touch the GPU and take about 10 minutes:

```bash
conda activate demo3
CUDA_VISIBLE_DEVICES="" python tests/test_stage_sampler.py    # must end "39/39 checks passed", exit 0
```

## 4. GPU smoke test (about 30–40 min), then STOP

```bash
cd ~/Documents/demo3/repo && bash scripts/smoke_sampler.sh vivek
```

It runs two jobs, one after the other:
- a 20k-step `sampler=fixed` run (past the 16k seed phase and update burst)
- a 2k-step `sampler=uniform` run

It checks the following and exits non-zero on any failure:
- `EXIT 0` and no traceback
- the logged weights are 0.25 each
- the sampled-stage histogram is within ±3 points of 0.25
- `disc_trained == 1` and `dense_r_stage0_std > 0` after the burst
- the uniform run starts and finishes without errors and has no `sampler_*` columns

The output goes to `~/Documents/demo3/runs/smoke_sampler_{fixed,uniform}_vivek`.

**STOP here (human gate).** Report to the user:
- the commit
- the §3 diff and test result
- every PASS/FAIL line of the smoke test and its final line (`SMOKE PASS` or `SMOKE FAIL`)
- wall-clock time for the 20k run
- peak VRAM

Then **wait for Vivek to say "go"**. If the smoke test fails, report it. You may fix only machine-specific problems, as in `RUN_BASELINE_SEEDS.md` §7.

## 5. The real run (only after "go")

This is the exact baseline command from `RUN_BASELINE_SEEDS.md` §8 plus `sampler=fixed`. Only `seed`, `exp_name`, `RUN` and `sampler` differ from the baseline seeds.

```bash
export REPO=$HOME/Documents/demo3/repo
export RUN=$HOME/Documents/demo3/runs/fixed_seed1_vivek
export DEMOS=$HOME/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl
[ -e "$RUN/train.log" ] && echo "refusing to overwrite $RUN" || {
mkdir -p "$RUN" && git -C "$REPO" rev-parse HEAD > "$RUN/commit.txt"

setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="DEMO3 training" bash -c '
  source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate demo3
  cd "$REPO" && source env.sh > /dev/null
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,utilization.gpu \
    --format=csv -l 60 > "$RUN/gpu_temp.csv" &
  GPU_LOG=$!
  /usr/bin/time -v python -u demo3/train.py \
    task=ms-stack-cube-semi obs=rgb steps=300000 buffer_size=150000 n_demos=25 \
    demo_path=$DEMOS \
    maniskill.ik_solver=pseudo_inverse use_learned_reward=true \
    eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true \
    seed=1 save_csv=true sampler=fixed exp_name=fixed_seed1_vivek \
    hydra.run.dir=$RUN \
    > "$RUN/train.log" 2>&1
  echo "EXIT $?" >> "$RUN/train.log"
  kill $GPU_LOG
  cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml"
' > "$RUN/launch.log" 2>&1 < /dev/null & }
```

**Before launching:**
- `commit.txt` must be the commit you verified in §3.
- Then confirm to the user:
  - the process is running (`pgrep -af demo3/train.py`)
  - BC pretraining iterations are increasing in `train.log`
  - the GPU is busy

**After the 16k seed phase**, also check that `train.csv` has `sampler_w0..3` = 0.25 and `sampler_hist0..3` near 0.25. Report this once.

## 6. When it finishes

Same as `RUN_BASELINE_SEEDS.md` §9, with these changes:

1. **Done means `train.log` ends with `EXIT 0`.** Anything else means it crashed: report the last 50 lines and stop.
2. Go back to the results branch and copy the results there. The results go on `results/vivek`, not on `exp/stage-sampler`:
   ```bash
   cd ~/Documents/demo3/repo
   git checkout results/vivek
   git merge --ff-only origin/results/vivek 2>/dev/null || true   # pick up anything pushed from elsewhere
   mkdir -p results/fixed/seed1_vivek
   ```
   Copy into `results/fixed/seed1_vivek/`:
   - `eval.csv`, `train.csv`, `gpu_temp.csv`
   - `config.yaml`, `.hydra/overrides.yaml`, `commit.txt`
   - `tail -n 100 $RUN/train.log > results/fixed/seed1_vivek/train_log_tail.txt`
   - `curves.png` from `python tools/plot_run.py $RUN`. Use the copy of `tools/plot_run.py` on `results/vivek`.
   - `conda env export` → `env.yaml`, `pip freeze` → `pip.txt`
3. **Don't commit:** checkpoints (keep `$RUN/models/agent_300000.pt` on disk; it's needed for the 200-episode test), buffers, demos or videos.
4. Commit on `results/vivek` with the message `fixed seed 1 (vivek): <final success>% at 300k`, and push that branch only.
5. Report:
   - final success at 300k
   - mean of the last 5 evals
   - the first step where the trailing 3-eval average reaches ≥ 50%
   - wall-clock time, peak RAM, peak GPU temperature
   - the time-averaged `sampler_hist0..3`
   - anything unusual

## 7. Things you must not do

- Don't modify `stage_sampler.py`, the trainer, configs, stage definitions or demos.
- Don't change `stage_sampler.*` settings, or any setting other than those in §5.
- Don't run another arm or seed, or two GPU jobs at once.
- Don't push anywhere except `results/vivek`. In particular, don't push `exp/stage-sampler`.
