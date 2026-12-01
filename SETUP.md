# DEMO3 reproduction setup

Getting the [DEMO3](https://github.com/adrialopezescoriza/demo3) (ICML 2025) codebase
running on a current Linux + Blackwell-GPU machine.

The upstream repo was published in early 2025 and pins libraries that have since
moved. Installing it as written does not work. This file lists the exact versions
and source edits that do.

Verified working: 2026-11, Ubuntu 24.04, RTX 5070 Laptop (sm_120), driver 595.91.07.

---

## 0. Hardware and OS assumptions

| | |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX 5070 Laptop, 8 GB VRAM, compute capability sm_120 (Blackwell) |
| RAM | 30 GB + 30 GB swap |
| CPU | 16 cores |
| Graphics | Hybrid: AMD Radeon 780M iGPU drives the display, NVIDIA dGPU on demand |

Two things here cause most of the trouble:

- **sm_120 is Blackwell.** CUDA added sm_120 kernels in **12.8**. Any PyTorch wheel
  built against cu121/cu124/cu126 has no kernels for this card and fails with
  `no kernel image is available for execution on the device`.
- **Hybrid graphics.** Vulkan enumerates the AMD iGPU first. SAPIEN (ManiSkill's
  renderer) does CUDA–Vulkan interop, which requires the Vulkan device and the CUDA
  device to be the *same physical GPU*. If Vulkan picks the iGPU, rendering either
  fails or silently falls back to something very slow.

ROS is not involved. ManiSkill3, MuJoCo and Robosuite are standalone Python.

---

## 1. System packages

```bash
sudo apt install mesa-utils vulkan-tools
```

`glxinfo` and `vulkaninfo` are diagnostics only — not installing them does not mean
OpenGL/Vulkan are missing.

---

## 2. Vulkan device selection — `env.sh`

Create `env.sh` at the repo root (`~/Documents/demo3/repo/env.sh`), so it travels with
the repo. **Source it before every run.** Do not put it in `.bashrc` — other projects
on this machine have their own setup files and these exports would interfere.

```bash
#!/usr/bin/env bash
# source this before any DEMO3 work

export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=$VK_DRIVER_FILES        # older loader name
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export CUDA_VISIBLE_DEVICES=0

conda activate demo3
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "DEMO3 env active — $(vulkaninfo --summary 2>/dev/null | grep deviceName | head -1)"
```

### Gate 1

```bash
source ~/Documents/demo3/repo/env.sh
vulkaninfo --summary
```

**Pass:** exactly **one** device listed, the NVIDIA GPU. The AMD iGPU and `llvmpipe`
entries must be gone. If you see three devices, the exports did not take and nothing
downstream will be reliable.

---

## 3. Clone

```bash
mkdir -p ~/Documents/demo3 && cd ~/Documents/demo3
git clone https://github.com/adrialopezescoriza/demo3.git repo
mkdir -p ~/Documents/demo3/checkpoints        # keep weights OUT of the repo
```

The repo has no `setup.py` / `pyproject.toml` — it runs from source. `pip install -e .`
will fail and that is expected.

---

## 4. Conda environment

Do **not** run `conda env create -f docker/environment.yaml` unmodified. Edit it first.

```bash
cp docker/environment.yaml /tmp/demo3-env.yaml
```

Reduce `/tmp/demo3-env.yaml` to just this:

```yaml
name: demo3
channels:
  - conda-forge
  - defaults
dependencies:
  - glew=2.2.0
  - glib=2.78.4
  - pip=24.0
  - python=3.10.0
```

What was removed and why:

| Removed | Reason |
|---|---|
| `pytorch`, `pytorch-cuda=12.4`, `torchvision` | cu124 has no sm_120 kernels. Install torch separately from the cu130 index. |
| channels `pytorch-nightly`, `nvidia` | Nothing left needs them; they only slow the solve. |
| `mujoco==2.3.7`, Metaworld git line | Meta-World needs a Robosuite version that conflicts with this MuJoCo. Not needed for ManiSkill. |
| `tensordict-nightly`, `torchrl-nightly` | Unpinned nightlies resolve against early-2025 torch and will overwrite your install. Pinned explicitly in step 6. |
| `mani_skill` git pin `@0de43f1f...` | Superseded by stable 3.0.1, which works. |
| `numpy==1.24.4` | torchvision pulls numpy 2.2.6 and everything works. |
| `imageio-ffmpeg==0.4.9` | Broken on setuptools ≥ 81 (see step 6). |

```bash
conda env create -f /tmp/demo3-env.yaml
conda activate demo3
```

---

## 5. PyTorch — install and verify before anything else

Take the command from <https://pytorch.org/get-started/locally> with
**Stable / Linux / Pip / Python / CUDA 13.0**.

CUDA 12.6 and below will not work (no sm_120). 13.0 and 13.2 both work; 13.0 has more
ecosystem testing behind it.

### Gate 2

```bash
python -c "
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_capability())
print(torch.randn(4096, 4096, device='cuda').sum())
"
```

**Pass:**
```
2.14.1+cu130 13.0
(12, 0)
tensor(-855.8745, device='cuda:0')
```

`(12, 0)` is sm_120. The third line proves kernels actually launch. **Do not continue
past this gate** — every later failure becomes ambiguous if torch is wrong.

---

## 6. Remaining Python packages

Install `mani_skill` on its own first — it ships compiled CUDA physics and is the
most likely thing to break.

```bash
pip install --upgrade mani_skill          # → 3.0.1
python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability())"
```

Re-check torch after *every* install below. Several of these declare torch bounds and
can silently downgrade you.

```bash
pip install absl-py==2.1.0 glfw==2.7.0 imageio==2.34.1 \
  h5py hydra-core==1.3.2 hydra-submitit-launcher==1.2.0 submitit==1.5.1 \
  omegaconf==2.3.0 moviepy==1.0.3 kornia termcolor==2.4.0 tqdm==4.66.4 \
  pandas wandb matplotlib seaborn gpustat==1.1.1

pip install "tensordict==0.6.2" "torchrl==0.6.0"
pip install --upgrade imageio-ffmpeg       # → 0.6.0
```

### Why those two pins matter

**`tensordict==0.6.2` / `torchrl==0.6.0`** — TD-MPC2's `Ensemble` class builds a
hollow module template whose parameters live on the meta device, with the real
weights in a stacked `TensorDict` injected per call by `vmap`:

```python
self.params = from_modules(*modules, as_module=True)
with self.params[0].data.to("meta").to_module(modules[0]):
    self.module = deepcopy(modules[0])
```

tensordict 0.14.x changed `to_module` semantics and this raises
`KeyError: 'weight'` inside `tensordict/_td.py:_to_module`. **Do not try to patch
around this** with `to_empty()` — that allocates uninitialised memory and gives you a
model that loads a checkpoint, runs without error, and outputs noise. Pin the library.

**`imageio-ffmpeg`** — 0.4.9 imports `pkg_resources`, removed in setuptools 81. It
fails to import entirely, which surfaces as the misleading
`Could not find a backend to open ...mp4`. Upgrade to 0.6.0.

### Gate 3

```bash
python -c "
import gymnasium as gym, mani_skill.envs
env = gym.make('StackCube-v1', num_envs=4, obs_mode='rgb')
obs, _ = env.reset(seed=0)
print(obs['sensor_data']['base_camera']['rgb'].shape, env.unwrapped.device)
env.close()
"
```

**Pass:** `torch.Size([4, 128, 128, 3]) cuda`

First run downloads the PhysX GPU library to `~/.sapien/` — takes a few minutes.

---

## 7. Source edits

All of these are API drift, not bugs in DEMO3. Two root causes:

1. **Newer gymnasium stopped auto-forwarding attributes through wrappers.** Any
   ManiSkill-specific attribute read off a wrapped env needs `.unwrapped`.
2. **mani_skill 3.0.1 moved/renamed some classes.**

> **The `.unwrapped` rule has an exception.** Only add it when the attribute exists
> *solely* on the raw env. If an intermediate wrapper defines its own version of the
> method, `.unwrapped` skips that wrapper's work. See the warning at the end.

### 7.1 `demo3/envs/__init__.py` — line 36

```python
-    gym.logger.set_level(40)
+    gym.logger.min_level = 40
```

### 7.2 `demo3/envs/__init__.py` — unhide import errors (strongly recommended)

The file wraps each env factory in a bare `except:` and substitutes a
`missing_dependencies` stub. Any real ImportError becomes a misleading
*"Missing dependencies for task ...; install dependencies to use this environment."*
This cost hours. Make the ManiSkill one talk:

```python
 try:
     from envs.maniskill import make_env as make_maniskill_env
-except:
+except Exception:
+    import traceback; traceback.print_exc()
     make_maniskill_env = missing_dependencies
```

Leave the Meta-World and Robosuite branches silent — those are *expected* to fail.

Same treatment for the factory loop around line 38–46, which swallows construction
errors the same way:

```python
         except Exception as e:
             print(f"{fn.__name__} FAILED: {type(e).__name__}: {e}")
```

### 7.3 `demo3/envs/tasks/maniskill_stages.py` — drop the humanoid tasks

Line ~432 does `from mani_skill.envs.tasks.humanoid import UnitreeG1PlaceAppleInBowlEnv`,
which no longer exists in 3.0.1. Because it sits at module scope, it kills the whole
import — including the six non-humanoid tasks that register fine above it.

**Comment out both humanoid sections** (Humanoid Place Apple and Humanoid Transport
Box): the two `from mani_skill.envs.tasks.humanoid import ...` lines, their
`@register_env` decorators, and their full class bodies through end of file.

Verify it still parses:

```bash
python -c "import ast; ast.parse(open('demo3/envs/tasks/maniskill_stages.py').read()); print('ok')"
cd demo3 && python -c "import envs.maniskill" && cd ..
```

Expect "already registered, skip registration" warnings for 7 envs and **no traceback**.

Removing these makes `ms-humanoid-place-apple-semi` and
`ms-humanoid-transport-box-semi` unavailable. The upstream README references the
latter in its demo-collection example. Neither fits in 8 GB VRAM anyway.

### 7.4 `demo3/envs/maniskill.py` — `.unwrapped` on ManiSkill attributes

| Line | Change |
|---|---|
| 167 | `env.single_action_space` → `env.unwrapped.single_action_space` |
| 179 | `env.single_observation_space.shape` → `env.unwrapped.single_observation_space.shape` |
| 182 | `env.single_observation_space.shape` → `env.unwrapped.single_observation_space.shape` |
| 191 | `self.num_envs` → `self.env.unwrapped.num_envs` |
| 194 | `self.env.device` → `self.env.unwrapped.device` |
| 209 | `self.num_envs` → `self.env.unwrapped.num_envs` |
| 213 | `self.env.get_reward` → `self.env.unwrapped.get_reward` |
| 214 | `self.env.get_obs()` → `self.env.unwrapped.get_obs()` |
| 216 | `self.env.get_info()` → `self.env.unwrapped.get_info()` |
| 220 | `self.env.get_obs()` → `self.env.unwrapped.get_obs()` |

As a one-liner for most of them (then check lines 191/194/209 by hand):

```bash
sed -i 's/env\.single_action_space/env.unwrapped.single_action_space/g; \
        s/env\.single_observation_space/env.unwrapped.single_observation_space/g' \
        demo3/envs/maniskill.py
```

Leave alone: `self.env.reset`, `self.env.step`, `self.env.render`,
`self.env.action_space`, `self.env.observation_space` (standard gymnasium, forwarded
correctly), and line 224 `return self.env.unwrapped` (already right).

### 7.5 `demo3/evaluate.py` — line 65

`ObservationConverter` copies raw simulator state from the state-based env into a
second RGBD env so it can render matching frames. Both sides need unwrapping:

```python
-            self.env_obs.set_state_dict(env.get_state_dict())
+            self.env_obs.unwrapped.set_state_dict(env.unwrapped.get_state_dict())
```

### ⚠️ Do NOT add `.unwrapped` here

`demo3/envs/wrappers/tensor.py` line 64 must stay:

```python
return self._obs_to_tensor(self.env.get_obs(*args, **kwargs))
```

`ManiSkillWrapper` defines its **own** `get_obs` (maniskill.py:219) which runs
`select_obs` to flatten and filter the observation dict. Adding `.unwrapped` here
skips that wrapper entirely, `select_obs` never runs, and you get
`AttributeError: 'dict' object has no attribute 'dtype'` deeper in `_try_f32_tensor`.

---

## 8. Checkpoints

Download from the upstream Drive folder:
<https://drive.google.com/drive/folders/1SQukMBzW2D-aeS_7X_7GbGGaEoqEGKeu>

Put them in `~/Documents/demo3/checkpoints/` (outside the repo — they are large and
`.gitignore`d).

**These are TD-MPC2 checkpoints, not DEMO3 checkpoints.** Upstream ships the baseline
weights, primarily so `evaluate.py` can be used to collect demonstrations. Expect
baseline-level performance, not the paper's headline numbers.

| Checkpoint | Task string |
|---|---|
| `StackCube.pt` | `ms-stack-cube-semi` |
| `PickCube.pt` | `ms-pick-place-semi` |
| `PegInsertionSide.pt` | `ms-peg-insertion-semi` |

Full task list is the dict at the top of `demo3/envs/maniskill.py` (lines 12–114).
Each task has a `-semi` (staged/semi-sparse reward) and a plain (dense) variant.

---

## 9. Run it

### Gate 4

```bash
source ~/Documents/demo3/repo/env.sh
python demo3/evaluate.py \
  task=ms-stack-cube-semi \
  checkpoint=$HOME/Documents/demo3/checkpoints/StackCube.pt \
  save_video=true obs=state eval_episodes=10
```

**Pass:**
```
Evaluating agent on ms-stack-cube-semi:
100%|██████████████████| 10/10 [00:71<00:00,  7.17s/it]
  ms-stack-cube-semi    	R: 111.0  	S: 0.00
```

**Where the output goes.** Hydra `chdir`s the process into
`outputs/<date>/<time>/` before the script runs, so every relative path the code
writes to resolves *inside that folder* — not the repo root. The video is at:

```
outputs/<date>/<time>/videos/<task>-<seed>.mp4
```

Find the latest one:

```bash
find outputs -name "*.mp4" -printf "%T@ %p\n" | sort -n | tail -5
```

That same folder also gets `.hydra/` config dumps and an `evaluate.log`. Those are
created **before** anything runs, so their presence does not mean the eval succeeded.
An `.mp4` does.

Notes:

- `obs=state` — `obs=rgb` wants 32 GB RAM per the upstream README; this machine has 30.
- **Always use `eval_episodes≥10`.** The default is `1`, which gives a meaningless
  0-or-1 success rate.
- `~` may not expand through Hydra. Use `$HOME` or a fully written-out absolute path.
  Never paste a `<placeholder>` into bash — `<` is input redirection and you get
  `bash: user: No such file or directory`.
- Run from the repo root — Hydra resolves config paths relative to the working dir.
- `obs_save` defaults to `rgbd` independently of `obs`, so a second RGBD env gets
  built for video regardless of `save_video`.

### Playing the videos

384×384 h264 at 15 fps, one episode per file — a few seconds each, so slow them down.

```bash
sudo apt install mpv
cd outputs/<date>/<time>
mpv --loop --speed=0.25 videos/ms-stack-cube-semi-1.mp4
```

Arrow keys step frames, space pauses. Worth watching closely rather than just
confirming it plays — where the policy stalls tells you whether a `S: 0.00` was a
near-miss or the arm never reaching the cube.

---

## 10. Freeze the working state

The moment Gate 4 passes:

```bash
conda env export > ~/Documents/demo3/working-env.yaml
pip freeze > ~/Documents/demo3/working-pip.txt
```

---

## Training (not yet run)

From the upstream README, for reference:

```bash
python demo3/train.py task=ms-stack-cube-semi steps=1000000 \
  demo_path=/path/to/ms-demos/stack-cube-200.pkl enable_reward_learning=true

# TD-MPC2 baseline — DEMO3's three components switched off
python demo3/train.py task=ms-stack-cube-semi steps=1000000 \
  enable_reward_learning=false demo_sampling_ratio=0.0 policy_pretraining=False
```

Note the default example uses **200** demos and 1M steps. The paper's "as few as five
demonstrations" is its extreme case, not the default config.

Collect demos with `evaluate.py` and `save_trajectory=true`:

```bash
python demo3/evaluate.py task=ms-stack-cube-semi checkpoint=/path/to/ckpt.pt \
  save_video=true save_trajectory=true obs="state" obs_save="rgb"
```

Expect further drift errors in the training path — it has not been exercised yet.
The three `self.env.rand_act()` / `self.env.reward()` calls in
`demo3/envs/wrappers/tensor.py` (lines 21, 67) are untested and are likely candidates.

---

## Debugging guide

| Symptom | Cause |
|---|---|
| `no kernel image is available for execution on the device` | torch built for < CUDA 12.8. Reinstall from the cu130 index. |
| `Missing dependencies for task Config(...)` + huge config dump | **Lying error.** A bare `except:` swallowed a real ImportError. Apply fix 7.2. |
| `Failed to make environment "<task>"` | Same. Apply fix 7.2. |
| `AttributeError: 'XWrapper' object has no attribute 'Y'` | gymnasium attribute forwarding. Add `.unwrapped` — **unless** a wrapper defines its own `Y`. |
| `KeyError: 'weight'` in `tensordict/_td.py` | tensordict too new. Pin 0.6.2. |
| `Cannot copy out of meta tensor` | Same root cause. Pin tensordict; do not use `to_empty()`. |
| `Could not find a backend to open ...mp4` | imageio-ffmpeg 0.4.9 failing to import. Upgrade to 0.6.0. |
| `'dict' object has no attribute 'dtype'` | `.unwrapped` added to `tensor.py:64`. Revert it. |
| Rendering extremely slow / Vulkan device errors | `env.sh` not sourced in this shell. Re-check Gate 1. |
| `Cannot open file 'videos/....mp4'` | Hydra `chdir`s into `outputs/<date>/<time>/`; the video is in there, not at the repo root. |
| `Unknown task: <name>` | Real. Check the dict at `demo3/envs/maniskill.py:12-114`. |

Everything above was hit in sequence on a clean install. The failures get deeper as
you go — import → env construction → model construction → eval loop → video writing —
and each layer, once cleared, stays cleared.
