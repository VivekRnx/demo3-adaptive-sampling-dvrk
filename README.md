# Stage-Aware Demo Sampling for DEMO³ on a Simulated da Vinci Surgical Robot (dVRK)


This repository brings [DEMO³](https://adrialopezescoriza.github.io/demo3/) (ICML 2025), a demonstration-augmented, world-model-based RL method for multi-stage manipulation, to **surgical robotics**. It runs on **Peg Transfer with a simulated da Vinci Research Kit (dVRK) arm** in [SurRoL](https://github.com/med-air/SurRoL) (PyBullet). On that task it tests whether **stage-aware replay sampling** (reweighting which demonstration stages the learner replays) speeds up learning.

The repo holds the full pipeline: environment integration, demonstration generation, training, the sampler arms, cloud GPU orchestration, 37 dVRK training runs (most 300k steps), analysis tools and the write-ups.

<p align="center">
  <img src="assets/dvrk/peg_transfer.gif" width="85%"><br>
  <em>The task: a simulated da Vinci PSM picks the red block off its start peg and places it on the green goal peg (<code>surrol-peg-transfer-simple4</code>). The right panel shows the 128 px image the agent sees and the DEMO³ stage label at each step. The arm here is SurRoL's scripted expert, which recorded the 25 demonstrations. <a href="assets/dvrk/peg_transfer.mp4">MP4 video</a> · made with <a href="tools/record_dvrk_video.py"><code>tools/record_dvrk_video.py</code></a></em>
</p>

<p align="center">
  <img src="results/dvrk/figures/simple4_curves.png" width="95%"><br>
  <em>dVRK Peg Transfer, image input. Learning curves for three replay samplers, 5 seeds each (mean, band = seed min–max).</em>
</p>

---

## Highlights

- **New domain for DEMO³: surgical robotics.** I wrote a SurRoL dVRK Peg Transfer task with semi-sparse stage rewards (grasp → lift → [above goal] → place), batched PyBullet simulators, and image plus proprioception observations, all plugged into the DEMO³ / TD-MPC2 trainer.
- **Five task variants** for controlled diagnosis: `semi` (3 stages), `semi4` (adds "lifted above the goal"), `semi4g` (adds the goal position to the state), `simple4` (a cleaned-up scene with a close, square camera), plus state-input variants.
- **Scripted demonstrations** in DEMO³'s format, from SurRoL's waypoint oracle, with stage labels checked step by step (58/58 tests).
- **Pre-registered sampler experiments** (uniform vs fixed vs adaptive vs floor stage weights). Metrics and resolution rules were fixed before any result. I report 95% bootstrap CIs and make no p-value claims.
- **Root-cause diagnosis of a failure.** On the full scene no run placed the block. I traced the cause to (1) a saturated stage-2 discriminator that rewards "looking like a demo" rather than progress toward the goal, and (2) a goal marker only about 2 pixels wide in the 128 px image. A 4-stage reward and a simplified scene then took placement **from 0% to 23–30%** with image input.
- **Cloud-scale execution.** I wrote Runpod GPU provisioning, deploy and harvest scripts, ran up to 8 RTX 4090 pods in parallel, and made every run self-documenting (commit, config, overrides, GPU telemetry).

---

## Results at a glance

### 1. Full scene, image input (pre-registered arms, 10 runs × 300k steps)

| | uniform | fixed |
|---|---|---|
| grasp the block (last 5 evals) | 72.6% | 76.6% |
| grasp and lift | 45.9% | 43.6% |
| place on goal peg (success) | 0.1% | 0.1% |

Both arms learn to grasp and lift but never place, so the sampler comparison can't resolve anything. → [diagnosis](experiments/arms_dvrk/README.md#diagnosis-why-placement-never-happens-2026-12-07-after-the-results)

<p align="center"><img src="results/dvrk/figures/eval_curves.png" width="95%"><br>
<em>Image arms (thin) plateau at grasp and lift. With state input, the 4-stage reward (purple) learns to place by about 150k steps.</em></p>

### 2. Why: the learned stage reward ignores the goal

<p align="center"><img src="results/dvrk/figures/disc_vs_distance.png" width="55%"><br>
<em>On demo states, tanh(D₂) sits at about +1 whatever the block's distance to the goal. The stage-2 reward pays for looking like a demo, not for transport.</em></p>

| Diagnostic run (state input) | Steps to 50% | AUC | Placed on 32 new episodes at 300k |
|---|---|---|---|
| 3-stage, seed 1 / 2 | > 300k / > 300k | 6.0% / 6.2% | 10/32 · 9/32 |
| **4-stage (adds "above goal"), seed 1 / 2** | **150k / 146k** | **31.9% / 40.4%** | **27/32 · 29/32** |

### 3. Simplified scene, image input (5 seeds per sampler, 20 runs)

| metric | uniform | fixed | adaptive | floor |
|---|---|---|---|---|
| placed, mean of last 5 evals | 23.0% [18.1, 27.9] | 29.6% [26.2, 32.1] | 27.6% [23.4, 34.0] | 24.6% [20.6, 27.8] |
| placed, AUC 0–300k | 12.3% [10.9, 14.0] | 12.9% [12.1, 13.5] | 13.2% [11.8, 14.5] | 12.5% [10.7, 14.0] |
| above goal, last 5 evals | 89.5% | 92.0% | 87.0% | 88.9% |

<p align="center"><img src="results/dvrk/figures/simple4_final.png" width="85%"></p>

- Every run in the simplified scene learns to place with image input. None did on the full scene.
- All four samplers have the same AUC within noise. On the last 5 evals, fixed ends highest; only its gap over uniform (+6.6 pts, CI [+0.6, +12.2]) just excludes zero.
- The remaining bottleneck is the final lower-and-release step: about 90% of episodes reach the spot above the goal, but only 23–30% place.
- The series isn't pre-registered and several metrics were examined, so these are leads, not established differences.

Full tables: [results/dvrk/simple4/aggregate/summary.md](results/dvrk/simple4/aggregate/summary.md) · [results/dvrk/aggregate/summary.md](results/dvrk/aggregate/summary.md) · [results/dvrk/diagnosis/disc_summary.md](results/dvrk/diagnosis/disc_summary.md)

The full write-up (task definition, pre-registration, machine changes, diagnosis and every follow-up) is in **[experiments/arms_dvrk/README.md](experiments/arms_dvrk/README.md)**.

---

## How the method works (short)

DEMO³ learns a dense reward from demonstrations: one discriminator per stage, giving reward `1 + (3s + tanh(D_s(z)))/9` in stage *s*. It trains a TD-MPC2 world model and policy, and fills half of every batch from demonstrations. **Stage-aware sampling** changes only that demo half:

| sampler | demo half drawn from stages 0–3 |
|---|---|
| `uniform` | proportional to how often each stage appears in the demos (about 20/1/15/65% on dVRK) |
| `fixed` | 25% from each stage |
| `adaptive` | more weight on stages the agent currently fails to pass (live pass rates over the last 64 episodes) |
| `floor` | adaptive, with a floor on the success-stage share |

Sampler code: [demo3/storage/stage_sampler.py](demo3/storage/stage_sampler.py) · definition: [experiments/arms/README.md](experiments/arms/README.md)

---

## Repository map: dVRK work

| Area | Files |
|---|---|
| **SurRoL task for DEMO³** | [demo3/envs/surrol.py](demo3/envs/surrol.py) (vectorized env, one PyBullet process per env) · [demo3/envs/tasks/surrol_stages.py](demo3/envs/tasks/surrol_stages.py) (stage labels, task variants, camera and scene) · `surrol:` block in [demo3/config/tdmpc2.yaml](demo3/config/tdmpc2.yaml) · registered in [demo3/envs/\_\_init\_\_.py](demo3/envs/__init__.py) |
| **Standalone simulator backend** | [surrol_backend/peg_transfer.py](surrol_backend/peg_transfer.py) (Gymnasium interface and scripted oracle) · [surrol_backend/smoke.py](surrol_backend/smoke.py) |
| **Demonstrations and video** | [tools/make_surrol_demos.py](tools/make_surrol_demos.py) · [tools/record_dvrk_video.py](tools/record_dvrk_video.py) (task video with stage labels and agent view; [assets/dvrk/](assets/dvrk/)) |
| **Launch and queueing** | [scripts/launch_dvrk.sh](scripts/launch_dvrk.sh) · [scripts/dvrk_queue.sh](scripts/dvrk_queue.sh) (stall detection, sampler, arm and seed queues) · [scripts/smoke_sampler_dvrk.sh](scripts/smoke_sampler_dvrk.sh) |
| **Cloud GPUs (Runpod)** | [runpod/](runpod/) (pinned envs, setup, launch) · [runpod/simple4_ops/](runpod/simple4_ops/) (deploy, provision with pod self-stop, harvest) |
| **Tests** | [tests/test_surrol_peg_transfer.py](tests/test_surrol_peg_transfer.py) (demo labels, sampler checks on dVRK demos, vectorized env, demo replay) |
| **Analysis** | [tools/dvrk_arms_report.py](tools/dvrk_arms_report.py) (pre-registered metrics, bootstrap) · [tools/dvrk_simple4_report.py](tools/dvrk_simple4_report.py) · [tools/analyze_dvrk_disc.py](tools/analyze_dvrk_disc.py) (discriminator vs goal distance) · [tools/inspect_surrol_rollouts.py](tools/inspect_surrol_rollouts.py) (per-step rollouts, videos, live GUI) · [tools/dvrk_figures.py](tools/dvrk_figures.py) · [tools/dvrk_dashboard_data.py](tools/dvrk_dashboard_data.py) |
| **Results** | [results/dvrk/](results/dvrk/): `uniform/`, `fixed/` (full-scene arms) · `followup/` (diagnostic runs) · `simple4/{uniform,fixed,adaptive,floor}/` · `diagnosis/` · `figures/` · `dashboard/` |
| **Docs** | [experiments/arms_dvrk/README.md](experiments/arms_dvrk/README.md) · [docs/SURROL_DVRK.md](docs/SURROL_DVRK.md) · [runpod/README.md](runpod/README.md) |

Each run folder holds `eval.csv`, `train.csv`, `config.yaml`, `overrides.yaml`, `commit.txt`, `checkpoints.txt`, `gpu_temp.csv` and a tail of the training log, so every number traces back to its code and command.

---

## Quick start (dVRK)

Requires Linux with an NVIDIA GPU (CUDA 12.4+). An 8 GB GPU fits state runs but runs out of memory on image runs after about 100k steps; use 16 GB or more for `obs=rgb`.

```bash
# 1. Environment: DEMO3 env plus SurRoL (pinned versions in runpod/requirements-demo3-dvrk.txt)
conda env create -f docker/environment.yaml -n demo3-dvrk && conda activate demo3-dvrk
git clone https://github.com/med-air/SurRoL.git && git -C SurRoL checkout a903fa6
pip install -e SurRoL 'gym==0.26.2' 'pybullet==3.2.7' 'roboticstoolbox-python==1.5.0'
# or, on a fresh GPU box:  bash runpod/setup.sh dvrk

# 2. Demonstrations (25 scripted, successful episodes)
python tools/make_surrol_demos.py --obs rgb --n 25 --out demos/surrol/peg-transfer-simple4-rgb-25.pkl

# 3. Tests and smoke run
CUDA_VISIBLE_DEVICES="" python tests/test_surrol_peg_transfer.py
bash scripts/smoke_sampler_dvrk.sh

# 4. Train (300k env steps)
SEED=1 SAMPLER=fixed TASK=surrol-peg-transfer-simple4 bash scripts/launch_dvrk.sh dvrk_simple4_fixed_seed1 300000

# 5. Inspect a checkpoint
python tools/inspect_surrol_rollouts.py --run ~/Documents/demo3/runs/dvrk_simple4_fixed_seed1 --episodes 8 --video

# Record the task video (scripted expert, no GPU or checkpoint needed): writes assets/dvrk/peg_transfer.{mp4,gif}
python tools/record_dvrk_video.py
```

`launch_dvrk.sh` reads demos from `~/Documents/demo3/demos/surrol/`. Put them there or edit `DEMOS` in the script. To regenerate the reports from the checked-in results:

```bash
python tools/dvrk_simple4_report.py results/dvrk/simple4 results/dvrk/simple4/aggregate
```

---

## Other work in this repository

- **DEMO³ reproduction and baseline** on ManiSkill `ms-stack-cube-semi` (RGB, 5 seeds): [experiments/baseline/](experiments/baseline/README.md), [results/baseline/](results/baseline/aggregate_5seeds/README.md). I ran seeds 2 and 4.
- **Stage-sampler arms on ManiSkill**: [experiments/arms/](experiments/arms/README.md), [results/fixed/](results/fixed/).
- **WSL2 reproduction pipeline** for Meta-World and Robosuite (setup, expert training, demo collection, watchdog): [wsl-pipeline/](wsl-pipeline/README.md).
- **Code map** of DEMO³'s replay sampling and training loop: [docs/code_map.md](docs/code_map.md).
- The original DEMO³ README (supported tasks, generic train and eval commands): [docs/DEMO3_UPSTREAM_README.md](docs/DEMO3_UPSTREAM_README.md).

---

## Credits

- **DEMO³** and its training code (`demo3/`, built on [TD-MPC2](https://github.com/nicklashansen/tdmpc2)) are by Adrià López Escoriza, Nicklas Hansen, Stone Tao, Tongzhou Mu and Hao Su ([paper](https://arxiv.org/abs/2503.01837), MIT License).
- The **stage-aware sampler** (`demo3/storage/stage_sampler.py`), its CPU tests and the ManiSkill sampler arms were developed together with [shilpitha-03](https://github.com/shilpitha-03) in the shared project repo [shilpitha-03/demo3-adaptive-sampling](https://github.com/shilpitha-03/demo3-adaptive-sampling), from which this repository continues with full history.
- **SurRoL** is by med-air ([github.com/med-air/SurRoL](https://github.com/med-air/SurRoL)).
- The dVRK integration, task variants, demos, experiments, diagnosis, Runpod tooling and analysis in this repo are my work (see `git log --author="Vivek"`).

```bibtex
@inproceedings{escoriza2025multistage,
  title     = {Multi-Stage Manipulation with Demonstration-Augmented Reward, Policy, and World Model Learning},
  author    = {L{\'o}pez Escoriza, Adri{\`a} and Hansen, Nicklas and Tao, Stone and Mu, Tongzhou and Su, Hao},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025}
}
```

License: MIT, see [LICENSE](LICENSE). SurRoL and other third-party code keep their own licenses.
