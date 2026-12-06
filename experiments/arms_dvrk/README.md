# Sampler arms on the simulated dVRK: uniform vs fixed stage weights

Arms 1 and 2 of `experiments/arms/README.md`, rerun on a second task: **Peg Transfer on a simulated da Vinci Research Kit** (SurRoL, PyBullet, one PSM arm). No dVRK hardware is involved. Written on 2026-12-06, before any 300k dVRK run.

| Arm | Override | Seeds |
|---|---|---|
| 1. uniform (baseline) | `sampler=uniform` | 1–5 |
| 2. fixed | `sampler=fixed` (demo half drawn 25% from each sampling stage 0–3) | 1–5 |

The sampler code (`demo3/storage/stage_sampler.py`), trainer, BC pretraining, discriminator and all hyperparameters are unchanged from `exp/stage-sampler` at `96deb33`. This branch only adds the task.

## Task: `surrol-peg-transfer-semi`

- **Simulator:** SurRoL at `a903fa6` (med-air/SurRoL), `PegTransfer`, installed in conda env `demo3-dvrk` (a clone of `demo3` plus SurRoL, gym 0.26.2, pybullet 3.2.7 and roboticstoolbox-python 1.5.0; no existing package changed).
- **Code:** `demo3/envs/surrol.py`, `demo3/envs/tasks/surrol_stages.py`. These are adapted from `surrol_backend/peg_transfer.py` on branch `surrol-dvrk` (`272a233`).
- **Goal:** pick up the red block and place it on the goal peg (red marker). The layout and goal are randomised every episode.
- **Episodes:** 100 steps, 5-D action (dx, dy, dz, dyaw, jaw), 16 envs in parallel (one PyBullet process each).
- **Observations (`obs=rgb`):**
  - a 3×128×128 image from SurRoL's fixed camera (640×480 render, resized)
  - 7 robot-state floats: tip position, tip orientation and jaw angle
  - No object or goal state.
- **Stage label (semi-sparse reward):**
  - 0 = not grasping the block
  - 1 = grasping it
  - 2 = grasping it, with the block more than 0.05 above its start height
  - 3 = success: the block is on the goal peg by SurRoL's placement check, was grasped earlier and is released
  - Success = stage 3 at the last step.
- **Demos:** `~/Documents/demo3/demos/surrol/peg-transfer-rgb-25.pkl`, from `tools/make_surrol_demos.py`.
  - 25 episodes of SurRoL's scripted waypoint controller, seeds 100000–100024. All 25 succeeded.
  - Label share of rows by stage 0/1/2/3: 19.7 / 1.0 / 14.7 / 64.6%. The ManiSkill demos had about 4 / 3 / 16 / 76%.
  - There are 25 valid chunk starts in stage 1, one per demo, because the scripted arm lifts right after grasping. Under `fixed`, those 25 chunks supply 32 slices per batch.
  - Two demos (seeds 100009 and 100011) have one stage-0 row between stages 2 and 3: the block is released above the peg and falls for one step.

## Checks before the 300k runs

- `tests/test_surrol_peg_transfer.py` passed 52/52 checks. It covers:
  - demo label order and flags
  - all `test_stage_sampler.py` checks on the dVRK demos
  - the vectorized env as `train.py` builds it
  - replay of a demo seed
- The original `tests/test_stage_sampler.py` is unchanged.
- `scripts/smoke_sampler_dvrk.sh` runs 20k steps with `fixed` and 2k with `uniform`, with the same pass checks as `smoke_sampler.sh`. Its results are recorded in the commit that starts the runs.

## Runs

- **Machine:** all 10 runs on one machine (RTX 5060 Laptop 8 GB, vivek), one at a time.
- **Launch:** `SEED=n SAMPLER=s bash scripts/launch_dvrk.sh dvrk_<s>_seed<n>_vivek 300000`. This is the ManiSkill arms command with the task, demos and conda env swapped (no `maniskill.ik_solver`).
- **Order:** interleaved by seed: uniform 1, fixed 1, uniform 2, fixed 2, … So if the series stops early, the finished seeds are still paired, and slow drift on the machine hits both arms equally.
- **Results:** `results/dvrk/<sampler>/seed<n>_vivek/`, with the same files as the ManiSkill arms.

## Change of machines (2026-12-06, before any result)

The series started on the laptop. At 13:24, after uniform seed 1 had started, Vivek moved most runs to Runpod to finish sooner. Each seed's two arms run on the same kind of machine:

| Seeds | Machine | Runs |
|---|---|---|
| 1 | RTX 5060 Laptop 8 GB (vivek) | uniform, then fixed, one after the other |
| 2–5 | Runpod RTX 4090 pods, Secure cloud, 16 vCPU (runpod) | one run per pod, all 8 in parallel |

Runs on Runpod are named `dvrk_<sampler>_seed<n>_runpod`. They were set up with `runpod/setup.sh dvrk` and started by `scripts/dvrk_queue.sh` at the same code commit.

In the smoke test, a 4090 pod trained at about the laptop's speed: 56 s against 52 s per 1,600 env steps. The pod's ~14-core CPU limit caps the simulators.

## Pre-registered metrics (fixed now, before any dVRK result)

These are the same three metrics as `experiments/arms/README.md`, on 0–300k env steps:

1. **Steps to 50%:**
   - The first eval step where the trailing 3-eval moving average of success is ≥ 50%.
   - A run that never gets there is reported as "> 300k". The mean is then given as a lower bound, and the count of such runs is stated.
2. **AUC 0–300k:** trapezoid on a 5k grid.
3. **Test success of the 300k checkpoint:** 200 episodes, the same seeds for every run. This uses the test script that the ManiSkill arms adopt. If it isn't ready, this metric is reported as missing.

**Reporting:**
- Per arm: the mean and a 95% percentile bootstrap CI over the 5 seeds (10,000 resamples).
- Fixed minus uniform: the same CI, with each arm's seeds resampled independently.
- Every per-seed value.
- **No significance claims, p-values or "X beats Y" statements.**
- **Resolution rule:**
  - The ManiSkill minimum detectable differences (about 25k steps, about 9 AUC points) came from the ManiSkill baseline spread, so they don't transfer to this task.
  - Here, a difference counts as resolved only if its CI excludes zero **and** it is at least as large as the uniform arm's seed range (max − min) divided by √5 × 2. That is the same rough "two standard errors" scale, computed from the dVRK uniform seeds once they finish.

Secondary (descriptive only): the last-5-eval mean, success at 300k from the regular eval, per-stage reach rates, and the logged sampler histogram.
