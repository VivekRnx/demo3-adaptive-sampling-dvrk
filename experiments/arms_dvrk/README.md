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
- **Branches:** `exp/stage-sampler`, `surrol-dvrk` and `dvrk` named in this file have since been merged into `main`; the commit hashes still identify the exact code.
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

The series started on the laptop. At 13:24, after uniform seed 1 had started, Vivek moved most runs to Runpod to finish sooner. Each seed's two arms run on the same kind of machine (originally seed 1 on the laptop; see the update below):

| Seeds | Machine | Runs |
|---|---|---|
| 1–5 | Runpod RTX 4090 pods, Secure cloud, 16 vCPU (runpod) | one run per pod: seeds 2–5 in parallel, then seed 1 on the first two pods to finish |

Runs on Runpod are named `dvrk_<sampler>_seed<n>_runpod`. They were set up with `runpod/setup.sh dvrk` and started by `scripts/dvrk_queue.sh` at the same code commit.

**Update, 16:52: seed 1 also moved to Runpod.** On the laptop, uniform seed 1 crashed with a CUDA out-of-memory error at 100.8k steps (15:53, after 2.5 h). The training process held 1.2 GB of the 8 GB card. The rest went to the 16 simulator processes, each with its own GPU (EGL) render context, and OOM warnings had been building since 14:43. A relaunch could fail the same way, so both seed-1 runs now go to Runpod. The account allows 8 GPUs at a time, so the first two pods to finish a clean run each start one seed-1 run (`dvrk_<sampler>_seed1_runpod`). All 10 runs are now on the same kind of machine. The crashed run is kept, unused, at `runs/failed/dvrk_uniform_seed1_vivek_oom100k` on the laptop. Nothing from it was used for any decision.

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

## Results (2026-12-07)

All 10 runs completed: uniform and fixed, seeds 1–5, each 300k steps on Runpod RTX 4090 pods, with exit code 0 and a 300k checkpoint.
- Data: `results/dvrk/<sampler>/seed<n>_runpod/`
- Metrics: `results/dvrk/aggregate/summary.md`, from `tools/dvrk_arms_report.py`

**Neither arm learned the task, so the pre-registered comparison doesn't resolve anything.**
- **Steps to 50%:** "> 300k" for all 10 runs.
- **Success:** AUC is 0.2% (uniform) and 0.3% (fixed); success at 300k is 0% in both arms. No eval ever exceeded 1 success in 32 episodes.
- **Fixed − uniform:** every 95% bootstrap CI includes 0. Grasp: +4.0 pts [−3.9, +11.2]. Lift: −2.3 pts [−15.6, +11.8].
- **200-episode test:** not run (the test script isn't ready), as the pre-registration allows.

What both arms do learn, with no visible difference between them:

| | uniform | fixed |
|---|---|---|
| grasp the block (last 5 evals) | 72.6% | 76.6% |
| grasp and lift it | 45.9% | 43.6% |
| place it on the goal peg | 0.1% | 0.1% |

Both arms reach their grasp and lift rates by about 100k steps and plateau there.

### Code commits

The commit hash of each run is in its `commit.txt`. Training code was the same everywhere: the commits differ only in `runpod/`, the README and `scripts/dvrk_queue.sh`.
- Seeds 2–5: 86b92fc or 519ff04.
- Seed 1: e66297c.

## Diagnosis: why placement never happens (2026-12-07, after the results)

**1. The policy lifts the block and holds it, but doesn't transport it.**
- `tools/inspect_surrol_rollouts.py` replays the 300k checkpoints of uniform seed 2 and fixed seed 4 (16 episodes each).
- Once the block is lifted, the policy keeps holding it for 60–90 steps. Steps that move it closer to the goal and steps that move it away are about 50/50.
- The scripted oracle carries the block straight to the goal in about 15 steps.
- Success needs the block within 2.5 sim-cm of the goal. In 31 of the 32 episodes, the held block stayed 5.7–40 sim-cm from the goal.
  - In the other episode (uniform seed 2, episode 7), the held block passed 0.4 sim-cm from the goal, but the policy kept going and released it 5.8 sim-cm away.
- Data: `results/dvrk/diagnosis/rollouts_*_summary.csv`. Videos are on the laptop at `runs/dvrk_inspect/`.

**2. The learned stage-2 reward doesn't reward transport.**
- The dense reward inside stage s is `1 + (3s + tanh(D_s(z)))/9`.
- The stage-s discriminator D_s is trained to separate:
  - stage-s states from episodes that later reach a higher stage, which here means only the 25 demos;
  - stage-s states from episodes that don't, which means every agent episode.
- For stage 2, every lifted state of a successful demo is a positive. That includes the step right after lifting, with the block far from the goal.
- `tools/analyze_dvrk_disc.py` ran each 300k encoder and discriminator over the demos (`results/dvrk/diagnosis/disc_summary.md`):
  - On every lifted demo state, tanh(D₂) is +0.99 to +1.00 in all 10 runs. Its correlation with the block's distance to the goal is between −0.11 and +0.05.
  - On the agents' own lifted states (eval logs), tanh(D₂) is −0.88 to −0.98.
- So D₂ is a saturated demo-versus-agent classifier. It pays for looking like a demo, never for getting closer to the goal. Stage 3 (placed) pays a further +1/3 per step, but the agent never reaches it on its own, so it never gets that signal.
- The two samplers only change which demo rows are replayed, so neither one can fix this.

**3. Given the goal position directly, the agent learns to carry the block and place it, but only late in training.**
- The goal is marked by a red sphere, which shows up as about a 2-pixel dot in the 128 px image. That dot is the same red as the block, and the robot state doesn't include the goal.
- A diagnostic run with `obs=state` (`dvrk_state_uniform_seed1_vivek`) gets the block and goal positions directly.
  - It ran on the laptop with the uniform sampler, seed 1, and the same task, reward and trainer.
  - It is one seed and was not pre-registered.
- Training evals: success stays at 0–9% until about 240k, then reaches 19–34% between 246k and 286k, and 62.5% at 300k. Grasp and lift are near 100% from about 90k.
- On 32 new episodes (seeds 7000–7031), the 250k checkpoint places the block in 1 of 32 and the 300k checkpoint in 10 of 32.
- Its D₂ is as flat as in the image runs: +0.88 to +0.94 at every distance from the goal, with a correlation of +0.17.
  - Data: `results/dvrk/followup/state_uniform_seed1_laptop/disc_on_demos_300k.csv`.
  - So the transport it learns comes from the stage-3 reward of its own occasional successes, not from D₂.
- Its failures are near misses:
  - It carries the block over the goal and lets go 4–5 sim-cm away, where success needs < 2.5. The block comes to rest 2–4 sim-cm from the peg.
  - It seldom picks the block up again after a miss.
  - In contrast, the image agents usually get no closer than 6–40 sim-cm.
- So, with D₂ flat in both, the difference between the image runs (no placement by 300k) and the state run is whether the agent can locate the goal. In the image, the goal is a 2-pixel dot the same color as the block.

**4. A stage for "lifted above the goal" gives the reward a step toward the goal, and the agent then learns to place.**
- Task `surrol-peg-transfer-semi4` (`demo3/envs/tasks/surrol_stages.py`, `goal_stage=True`) adds a stage between "lifted" and "placed":
  - Grasped, lifted, and within 1 sim-cm of the goal horizontally.
  - Success is still SurRoL's own check, so placement means the same as in the 3-stage task.
- It uses the same 25 scripted demo episodes, relabelled with 4 stages (`peg-transfer4-*-25.pkl`).
- In run `dvrk4_state_uniform_seed1_vivek`, D₂ is still flat (+0.91 to +0.98 at every distance). But reaching the new stage adds a whole stage step to the reward, so moving the block over the goal now pays.
- Two seeds, state input only, not pre-registered. Both 4-stage seeds pass 50% at about 150k. Neither 3-stage seed passes 50% by 300k (see the table below).

## Follow-up runs (not pre-registered; added after the results to find the cause)

All follow-up runs used the laptop (RTX 5060), the uniform sampler, `obs=state` (22 numbers that include the block and goal positions), and the same trainer, demos and settings as the arm runs.

Metrics are computed by `tools/dvrk_arms_report.py`'s `metrics()`. "Placed on new episodes" counts rollouts of the saved checkpoints on seeds 7000–7031 (`rollouts_*k_summary.csv`).

| Run | Task | Steps to 50% | AUC | Best eval | Success at 300k (training eval) | Placed on new episodes at 200k / 250k / 300k |
|---|---|---|---|---|---|---|
| `followup/state_uniform_seed1_laptop` | 3-stage (unchanged) | > 300k | 6.0% | 62.5% | 62.5% | 0/32 · 1/32 · 10/32 |
| `followup/state_uniform_seed2_laptop` | 3-stage (unchanged) | > 300k | 6.2% | 56.2% | 9.4% | 1/32 · 9/32 · 9/32 |
| `followup/semi4_state_uniform_seed1_laptop` | 4-stage (adds "above the goal") | 150k | 31.9% | 100% | 46.9% | 21/32 · 30/32 · 27/32 |
| `followup/semi4_state_uniform_seed2_laptop` | 4-stage (adds "above the goal") | 146k | 40.4% | 96.9% | 56.2% | 0/32 · 27/32 · 29/32 |

- The 200k checkpoint of 4-stage seed 2 is a bad snapshot: the training eval at 200k is also 0%, while the evals at 195k and 206k are 53% and 66%.
- Seed 2's D₂ on the demos' lifted states is slightly lower near the goal (+0.73 within 5 sim-cm) than far from it (+0.91 beyond 30), with a correlation of +0.39. So it points away from the goal, if anywhere.
- For comparison, the 10 image-based arm runs reach an AUC of 0.2–0.3% and never pass 50%.
- With the 4-stage task, "lifted above the goal" is reached in about 97% of eval episodes from 75k on.
- The training-eval success of the 4-stage run swings between evals (for example, 100% at 211k and 0% at 270k). Its checkpoints are steadier on new episodes.
- Videos are on the laptop in `runs/dvrk_inspect/state4_uniform_s1_300k/` and `runs/dvrk_inspect/state_uniform_s1_300k/`.

### Image input with the 4-stage task (laptop, 2026-12-07)

Two image runs (`obs=rgb`, seed 1, uniform, 300k planned), to check whether the 4-stage fix carries over to the input the arms use before spending money on pods:

- `followup/semi4_rgb_uniform_seed1_laptop`: task `surrol-peg-transfer-semi4`, unchanged image input (robot state = 7 numbers + camera).
- `followup/semi4g_rgb_uniform_seed1_laptop`: task `surrol-peg-transfer-semi4g` (commit dab904e). Same, plus the goal peg's x, y, z in the robot-state vector, because the goal is about 2 pixels in the 128-pixel image. Its demos `peg-transfer4g-rgb-25.pkl` are the 4-stage image demos with those 3 numbers added (checked in `tests/test_surrol_peg_transfer.py`, 55/55).

Neither reached 300k. The 8 GB laptop GPU fills up during image runs (16 simulator renderers plus training):

- The first run stopped with CUDA out of memory at about 125k.
- The second stopped at about 94k with a CUDA "unspecified launch failure", with GPU memory at 7.7 of 8 GB.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` did not prevent it.

| Run | Last eval | Grasp / lift / above goal / placed, mean of evals 60k–92k | Above goal, range of evals after 60k | Placed, any eval after 60k |
|---|---|---|---|---|
| image, 4-stage | 120k | 54% / 32% / 9% / 0% | 0–19% | 0–3% |
| image, 4-stage + goal | 91k | 58% / 37% / 17% / 0% | 6–31% | 0% |
| state, 4-stage, seed 1 / seed 2 (at 100.8k) | 300k | 97 / 97 / 69 / 9%, 97 / 100 / 97 / 38% | | |

- With images, neither change produced the behaviour seen with state input.
  - The state runs were above the goal in 69–97% of eval episodes by 100k and placed in 9–59% of them at 100–126k (mostly 30–50%).
  - The image runs were above the goal in 0–31% of eval episodes and placed in at most 1 of 32.
- The goal coordinates may help, with above-goal at 17% vs 9%. But each arm is a single seed, so this is not shown.
- Whether image runs place between 125k and 300k is untested, because the laptop cannot run that far. The 3-stage image arms ran to 300k on pods and never did.
- A plausible reason the image agent lags: the state input also gives the block's position and orientation, which the image agent has to read from the camera. This is a guess, not tested.

### Simplified scene with image input (laptop, 2026-12-07)

Task `surrol-peg-transfer-simple4` (commit 046b932) is the 4-stage task with the scene cut down, following how ManiSkill's StackCube sets up its camera:

- **Scene:** one block and two pegs, the start peg and the goal peg. The 3 distractor blocks are removed, and the other 10 peg links are made invisible and non-colliding. The goal peg is coloured green.
- **Camera:** zoomed in on the two pegs (distance 0.75, pitch −45°, fov 60). It renders at 256×256 and is downsampled to 128×128, instead of SurRoL's 640×480 squashed to 128.
- **Robot state:** the same as `semi4g`, the 7 robot numbers plus the goal x, y, z.
- **Demos:** `peg-transfer-simple4-rgb-25.pkl`. The scripted oracle places in 25/26 episodes. All 25 demos pass stages 1–4 (checked in `tests/test_surrol_peg_transfer.py`, 58/58).

One run, `followup/simple4_rgb_uniform_seed1_laptop` (seed 1, uniform, 300k), finished cleanly on the laptop in 4 h 13 min. Peak GPU memory was 7.8 of 8 GB.

| Evals | Grasp / lift / above goal / placed |
|---|---|
| ~100k (one eval) | 100% / 97% / 44% / 19% |
| last 5 (280k–300k, mean) | 99% / 95% / 88% / 21% |

- This is the first image-input dVRK run that places. The first non-zero placed eval was at 65.6k. After 150k, placed ranged from 6% to 28% per eval (32 episodes each).
- Placement trails above-goal by a wide margin: 88% are above the goal at the end, but 21% are placed. The final lower-and-release step is the remaining bottleneck.
- The result is a single seed, and the scene was changed, so it is not comparable to the pre-registered arms. The uniform-vs-fixed comparison on this task is run on pods for 5 seeds each.

## Simplified scene: uniform vs fixed, 5 seeds each, plus one adaptive seed (2026-12-08)

This series is not pre-registered: it was added after the main arms, and after seed 1 uniform showed placement on this task (21% over its last 5 evals; the bar set for spending on pods was 10%).
- **Task:** `surrol-peg-transfer-simple4` with image input (see the section above).
- **Runs:** 300k steps each, all exit 0 with a 300k checkpoint.
- **Code:** training code is identical across the series. The pod and adaptive runs are at eca6426, and uniform seed 1 is at 046b932; the two commits differ only in results and README.
- **Data:** `results/dvrk/simple4/{uniform,fixed,adaptive}/seed<n>_{runpod,laptop}/`
- **Metrics:** `results/dvrk/simple4/aggregate/summary.md`, from `tools/dvrk_arms_report.py` with the same metrics as the pre-registered arms.

Where the runs ran:
- uniform seed 1: laptop, 4 h 13 min.
- uniform seeds 2–5 and fixed seeds 1–5: Runpod RTX 4090 pods, 1.5–5 h each.
- adaptive seed 1: laptop, 5 h 09 min.

Per-sampler mean [95% bootstrap CI over seeds]:

| metric | uniform (5 seeds) | fixed (5 seeds) | fixed − uniform | adaptive (1 seed) |
|---|---|---|---|---|
| placed, mean of last 5 evals | 23.0% [18.1, 28.5] | 29.6% [26.2, 32.0] | +6.6 pts [+0.6, +12.0] | 26.9% |
| placed, AUC 0–300k | 12.3% [10.9, 14.0] | 12.9% [12.2, 13.5] | +0.6 pts [−1.1, +2.2] | |
| placed, single eval at 300k | 16.2% [13.1, 20.6] | 30.6% [20.6, 38.1] | +14.4 pts [+3.8, +22.5] | 25.0% |
| best single eval | 40.6% | 42.5% | +1.9 pts [−7.5, +10.6] | |
| grasped / lifted / above goal, last 5 evals | 98.8 / 95.7 / 89.5% | 99.6 / 97.5 / 92.0% | | 98.1 / 94.4 / 85.6% |

Last-5-eval placed rate per seed:
- uniform: 20.6, 17.5, 28.1, 31.2, 17.5%
- fixed: 30.0, 31.9, 30.0, 23.1, 33.1%

What the numbers show:
- **Placement:** every run on this task learns to place, unlike all runs on the full scene. No run reaches 50% (steps-to-50% is "> 300k" for all 10).
- **Bottleneck:** both samplers reach the spot above the goal in about 90% of episodes but place in 23–30%. Lowering the block onto the peg and releasing it remains the bottleneck.
- **AUC:** the area under the learning curve, the primary pre-registered metric for the main arms, is about the same for both samplers (difference +0.6 pts, CI includes 0).
- **End of training:** fixed is higher. The last-5-eval CI for the difference just excludes 0 at +0.6 pts.
- **Statistical caveat:**
  - This is 5 seeds per sampler with bootstrap CIs, on a series that was not pre-registered.
  - Several metrics were looked at.
  - So this is a lead to follow up, not an established difference.
- **Single-eval metric:** the 300k single-eval number is 32 episodes per run and swings by ±15 pts between neighbouring evals, so it is the least reliable row.
- **Adaptive:** one seed, so it can only be placed in the range of the other two samplers, not compared with them.

### Adaptive sampler, 5 seeds (2026-12-08)

Adaptive seeds 2–5 were added to the simplified-scene series.
- **Where they ran:** seeds 2–4 on Runpod RTX 4090 pods, seed 5 on the laptop. All four used code at f1c702f, which has the same training code as the rest of the series.
- **Report:** all three samplers are compared in `results/dvrk/simple4/aggregate/summary.md`, from `tools/dvrk_simple4_report.py`. It replaces the 2-sampler summary; uniform and fixed means are unchanged, and some of their CI ends move by 0.1–0.6 pts because the bootstrap draws in a different order.
- **Laptop sleep:** the laptop suspended for 3 minutes during adaptive seed 5 (lid closed; `systemd-inhibit` was overridden). The run continued and exited 0.

Mean over 5 seeds [95% bootstrap CI]:

| metric | uniform | fixed | adaptive |
|---|---|---|---|
| placed, mean of last 5 evals | 23.0% [18.1, 27.9] | 29.6% [26.2, 32.1] | 27.6% [23.4, 34.0] |
| placed, AUC 0–300k | 12.3% [10.9, 14.0] | 12.9% [12.1, 13.5] | 13.2% [11.8, 14.5] |
| above goal, last 5 evals | 89.5% | 92.0% | 87.0% |

Last-5-eval placed rate per adaptive seed: 26.9, 40.0, 22.5, 23.1, 25.6%.

Differences in placed rate over the last 5 evals, with 95% CIs:

| comparison | difference | 95% CI |
|---|---|---|
| fixed − uniform | +6.6 pts | [+0.6, +12.2] |
| adaptive − uniform | +4.6 pts | [−2.4, +12.4] |
| adaptive − fixed | −2.0 pts | [−7.5, +5.0] |

What the numbers show:
- **AUC:** the area under the learning curve is about the same for all three samplers, at 12–13%. Every pairwise CI includes 0.
- **Last 5 evals:** both stage-aware samplers end higher than uniform on placing. The CI excludes 0 only for fixed − uniform, and only just. Adaptive and fixed are within noise of each other.
- **Above goal:** adaptive reaches the spot above the goal slightly less often than fixed (−5.0 pts, CI [−6.5, −3.4]) while placing about as often. A reading consistent with this, but not tested, is that its extra weight on the release stage converts more above-goal episodes into placements.
- **Caveats:** this series is not pre-registered, it has 5 seeds per sampler, and several metrics were examined. These are leads, not established differences.

### Floor arm, 5 seeds (2026-12-09)

The final arm-3 design (`sampler=adaptive` with `stage_sampler.success_share=floor`, from `c2513f0`) was run on the same simplified-scene task.
- **Overrides:** `stage_sampler.success_share=floor stage_sampler.lam=0 stage_sampler.floor_max=80 stage_sampler.floor_min=26`, started with `ARM=floor EXTRA="..."` in `scripts/dvrk_queue.sh` (`5c10c6a`).
- **Where they ran:** seeds 1–5 on Runpod RTX 4090 pods, 300k steps each, all exit 0.
- **Data:** `results/dvrk/simple4/floor/seed<n>_runpod/`. **Report:** the floor section of `results/dvrk/simple4/aggregate/summary.md`, from `tools/dvrk_simple4_report.py`. It is computed after the three-sampler tables, so those numbers are unchanged.

| metric | floor | floor − uniform | floor − fixed | floor − adaptive |
|---|---|---|---|---|
| placed, mean of last 5 evals | 24.6% [20.6, 27.8] | +1.6 [−4.9, +7.5] | −5.0 [−9.9, −0.3] | −3.0 [−10.3, +2.9] |
| placed, AUC 0–300k | 12.5% [10.7, 14.0] | +0.2 [−2.0, +2.3] | −0.4 [−2.1, +1.3] | −0.7 [−2.8, +1.3] |
| above goal, last 5 evals | 88.9% [86.2, 91.0] | −0.6 [−4.2, +2.8] | −3.1 [−6.0, −0.6] | +1.9 [−1.0, +4.3] |

Last-5-eval placed rate per floor seed: 16.9, 23.8, 27.5, 28.7, 26.2%.

What the numbers show:
- **AUC:** floor sits with the other three samplers at 12–13%. Every CI includes 0.
- **Last 5 evals:** floor places about as often as uniform and adaptive. It is 5.0 pts below fixed, with a CI that only just excludes 0.
- **Caveats:** as for the rest of this series, it is not pre-registered, has 5 seeds, and several metrics were examined.
