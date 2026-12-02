# Running DEMO³ baseline seeds (instructions for Claude Code)

You are helping run one **baseline seed** of a class project experiment on this machine. Read this whole file before doing anything. Follow it exactly. **If anything here doesn't work on this machine, stop and report. Don't improvise around it.**

> Placeholders like `<<FILL: ...>>` must all have been filled in by the project owner before you use this file. If you still see any, or a `<PASTE ...>` marker (such as the demo link in §6), stop and tell the user.

---

## 1. What this project is (context)

- **Paper:** DEMO³, "Multi-Stage Manipulation with Demonstration-Augmented Reward, Policy, and World Model Learning" (ICML 2025, arXiv 2503.01837). Repo upstream: https://github.com/adrialopezescoriza/demo3
- **Method in one paragraph:** TD-MPC2 (a learned world model plus an MPPI planner) trained with three uses of a few expert demos:
  1. behaviour-cloning pretraining
  2. 50% of every training batch drawn from the demos
  3. per-stage discriminators that add a learned dense bonus on top of a sparse stage reward
- **Our project:** compare DEMO³'s uniform replay sampling against a stage-aware adaptive sampler that upweights chunks from the stage the robot is currently failing at. **This file only covers the baseline (uniform sampling) seeds.** The sampler code doesn't exist yet. Don't write it.
- **Task:** ManiSkill3 `ms-stack-cube-semi`: a Panda arm stacks cube A on cube B. Stages: 0 nothing, 1 grasped, 2 A on B while grasped, 3 success.
- **Inputs:** two RGB cameras (128×128) plus robot joint state. **No privileged object state** (`obs=rgb`).

## 2. What has already been done (on the owner's laptop)

- Ported the repo to **ManiSkill 3.0.1** and **torch 2.14.1+cu130** on an RTX 5070 Laptop (Blackwell, sm_120). That took 5 `.unwrapped` fixes, because newer gymnasium stopped forwarding attributes through wrappers. See `SETUP.md` and `RUNNING.md` in this repo.
- **Fixed an upstream bug:** `Discriminator.set_trained()` was never called, so the learned dense reward was never used. Our fix is behind `use_learned_reward=true`. Trigger chosen: when the seed-phase update burst finishes (env step 16,000 = `seed_steps`), `disc.set_trained(k)` is called for every stage k = 0..n_stages−1. From then on the agent trains on stage + tanh(D_stage), via `Discriminator.get_reward`.
- **Demos:** 25 successful RGB demos generated from the authors' own TD-MPC2 StackCube checkpoint (the same way the paper made its demos), on ManiSkill 3.0.1 with `maniskill.ik_solver=pseudo_inverse`. They're untrimmed, with stage definitions unchanged.
- **Added logging:**
  - `eval.csv` gets every eval metric, including per-stage success and dense-reward stats.
  - `train.csv` gets per-stage pass rates of training episodes and the indicator flags.
  - Checkpoints are saved every 50k steps.
- **Baseline seed 1** (owner's laptop, 500k steps, 9 h 11 min):
  - **75% success** at 500k (77% average over the last 10 evals)
  - first eval ≥ 50% at 176k
  - peak RAM 22.6 GB, peak GPU temperature 67 °C
  - results in `results/baseline/seed1_shilpitha/`

Branch with all of this: `repro/demo3-fixes`, commit `505b8d31352d9f79fba5861064e3e1344a5d73c5` (`505b8d3`).

## 3. Your assignment

| | |
|---|---|
| Version | **baseline** (uniform sampling; the DEMO³ default) |
| Seed | **2** |
| Steps | **300,000** (seed 1 ran 500k; all runs are compared at 300k) |
| Machine label | `vivek` |
| Expected time | about 5.5–6 h on an RTX 5070 Laptop; yours may differ |

Run exactly one GPU training job at a time. Two at once slows both down a lot.

## 4. Machine requirements (check these first, before installing anything)

Report each of these to the user:

1. **OS:** native Linux (Ubuntu 22.04 or 24.04). **Not Windows, not WSL.** ManiSkill has no GPU simulation on Windows, and no GPU simulation or rendering on WSL.
2. **GPU:** NVIDIA, with **≥ 8 GB VRAM**. The run peaked at about 6 GB. Report the model and compute capability.
3. **System RAM:** **≥ 30 GB**, with swap. The 150k-step RGB replay buffer plus the process reached 22.6 GB. With less than about 28 GB total, stop and report. Don't shrink the buffer; that would change the experiment.
4. **Disk:** ≥ 20 GB free.
5. **Vulkan:** `vulkaninfo --summary` must list the NVIDIA GPU. On laptops with hybrid graphics, also follow the Vulkan device selection in `SETUP.md` §2 and adapt `env.sh` to this machine.

## 5. Software setup

Follow `SETUP.md` in this repo step by step. **It documents every pitfall we hit.** Key rules:

- **Python 3.10**, conda env named `demo3`.
- **torch:** pick a build whose CUDA version supports *this* GPU.
  - Blackwell (RTX 50xx) needs CUDA ≥ 12.8. We use `2.14.1+cu130`.
  - Older GPUs can use a cu12x build.
  - Pass Gate 2 in `SETUP.md` (kernels actually launch) before continuing.
- **Pinned, do not change:** `tensordict==0.6.2`, `torchrl==0.6.0`, `mani_skill==3.0.1`. Newer tensordict breaks the TD-MPC2 ensemble (`KeyError: 'weight'`). **Never** "fix" meta-tensor errors with `to_empty()`; that silently gives a model that outputs noise.
- Re-check torch after every pip install, since some packages silently downgrade it.
- Pass Gates 1–3 in `SETUP.md`.
- When done, save the exact environment:
  ```
  conda env export > results/baseline/seed2_vivek/env.yaml
  pip freeze > results/baseline/seed2_vivek/pip.txt
  ```

**Reference versions from the owner's machine:** running `python -c "import torch,mani_skill,tensordict,torchrl,gymnasium,sapien;print(torch.__version__,mani_skill.__version__,tensordict.__version__,torchrl.__version__,gymnasium.__version__,sapien.__version__)"` printed `2.14.1+cu130 3.0.1 0.6.2 0.6.0 1.4.0 3.0.3`. That is torch 2.14.1+cu130, mani_skill 3.0.1, tensordict 0.6.2, torchrl 0.6.0, gymnasium 1.4.0 and sapien 3.0.3. If anything except the torch build differs, tell the user.

## 6. Get the demos (identical file for every run)

The demo file is too large for git. **Every run must use the exact same file as seed 1. Don't regenerate it**, because a regenerated file would contain different rollouts.

- File: `stack-cube-rgb-25.pkl` (about 257 MB)
- Get it from: <PASTE YOUR DRIVE LINK HERE>
- Put it at: `$HOME/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl`
- Verify: `sha256sum` must equal **`a3327529e83ab3bb5e1ddd0f07d5680c5d610cda558266ca5b1b15f47e1892cb`**. If it doesn't, stop.
- Check it loads:
  ```
  cd repo/demo3 && python -c "from storage.data_utils import load_dataset_as_td as L; t=L('$HOME/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl', num_traj=25); print(len(t))"
  ```
  It must print `25`.

## 7. Smoke test (about 25 min)

Run the same command as in §8, but with `steps=20000`, `pretrain.n_epochs=2000`, `exp_name=smoke_vivek`, and output to `$HOME/Documents/demo3/runs/smoke_vivek`.

**Pass if all of these hold:**
- It exits cleanly.
- `eval.csv` exists and has the per-stage columns.
- After the update burst at 16k steps, the dense-reward std within a stage is **> 0**.
- No traceback in the log.

Also report:
- wall-clock hours per 100k env steps, measured after 16k steps
- peak VRAM (`nvidia-smi`)
- peak system RAM

**If the smoke test fails:** report the traceback. You may fix **only machine- or setup-specific problems**, such as Vulkan device selection, a missing system package, or an environment variable. Log every change. **Don't edit algorithm code or configs.** If a fix seems to need that, stop and ask.

## 8. The real run

Launch it detached so it survives closing the terminal, and block sleep while it runs:

These are seed 1's exact settings from `runs/baseline_seed1/.hydra/overrides.yaml`. Only `seed`, `steps`, `exp_name`, the run dir and the demo path differ. Adjust `REPO` if the repo is cloned elsewhere, and the `miniforge3` path if conda lives somewhere else. Peak RAM comes from `/usr/bin/time`; if it's missing, install it with `sudo apt install time`.

```bash
export REPO=$HOME/Documents/demo3/repo
export RUN=$HOME/Documents/demo3/runs/baseline_seed2_vivek
export DEMOS=$HOME/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl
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
    seed=2 save_csv=true exp_name=baseline_seed2_vivek \
    hydra.run.dir=$RUN \
    > "$RUN/train.log" 2>&1
  echo "EXIT $?" >> "$RUN/train.log"
  kill $GPU_LOG
  cp "$RUN/.hydra/config.yaml" "$RUN/config.yaml"
' > "$RUN/launch.log" 2>&1 < /dev/null &
```

What the keys mean:
- `eval_freq=5000 eval_episodes=32`: evaluate every 5k env steps, with 32 episodes each time.
- `save_freq=50000`: save the agent and discriminator checkpoints every 50k steps.
- `log_in_run_dir=true`: write the CSVs and `models/` into the run folder.
- BC pretraining uses the default `pretrain.n_epochs=100000`. Don't override it.

The smoke test in §7 uses the same block with these values changed: `steps=20000 pretrain.n_epochs=2000 exp_name=smoke_vivek`, and `RUN=$HOME/Documents/demo3/runs/smoke_vivek`.

**Don't change any other setting.** Every run must be identical except the seed and the machine.

Before launching, save `git rev-parse HEAD` to `commit.txt` in the run folder. It must equal `505b8d31352d9f79fba5861064e3e1344a5d73c5`, or a later commit that only adds docs, results or the offline scripts in `tools/` (plotting and demo analysis; training never imports them). Check with `git diff --stat 505b8d3 HEAD -- demo3/`, which must print nothing. If the code differs, stop.

Then confirm to the user that:
- the process is running (`pgrep -af demo3/train.py`)
- the log shows BC pretraining iterations increasing
- the GPU is busy

Machine care: keep it plugged in, lid open, on a hard surface. Don't run other GPU jobs.

## 9. When it finishes

1. The log ends with `EXIT 0`. Anything else means it crashed: report the last 50 lines and stop.
2. Copy these into `results/baseline/seed2_vivek/` in the repo:
   - `eval.csv`, `train.csv`, `gpu_temp.csv`
   - the saved config, `commit.txt`
   - `env.yaml`, `pip.txt`
   - the last 100 lines of the log, as `train_log_tail.txt`
   - plots from `tools/plot_run.py` if it's in the repo
3. **Don't commit:** checkpoints, replay buffers, demo files or videos. They're too large.
4. Commit on a new branch `results/vivek`, with message `baseline seed <seed> (vivek): <final success>% at 300k`, and push. **Don't push to `repro/demo3-fixes` or `main`.**
5. Report to the user:
   - final success at 300k
   - average of the last 5 evals
   - first step reaching 50% success
   - wall-clock time, peak RAM, peak GPU temperature
   - anything unusual

## 10. Things you must not do

- Don't modify algorithm code, configs, stage definitions or demos.
- Don't upgrade or downgrade pinned packages.
- Don't run two GPU jobs at once.
- Don't trim, regenerate or substitute demos.
- Don't write the adaptive sampler.
- Don't push anywhere except branch `results/vivek`.
