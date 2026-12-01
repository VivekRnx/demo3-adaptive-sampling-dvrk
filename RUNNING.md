# Running DEMO3 checkpoints

Day-to-day commands. Assumes `SETUP.md` is done and all four gates pass.

---

## Every session, first command

```bash
source ~/Documents/demo3/repo/env.sh
```

This activates the conda env, points Vulkan at the NVIDIA GPU, and `cd`s to the repo
root. The exports do **not** survive between terminals — a new tab means sourcing
again.

Quick confirmation that it took:

```bash
vulkaninfo --summary | grep deviceName
```

One line, the RTX 5070. If the AMD 780M or `llvmpipe` appears, stop and fix that
first — rendering will be wrong or extremely slow otherwise.

---

## Checkpoints

Stored outside the repo at `~/Documents/demo3/checkpoints/`.

| File | Task string | Stages |
|---|---|---|
| `StackCube.pt` | `ms-stack-cube-semi` | grasp → hover over cube → stack |
| `PickCube.pt` | `ms-pick-place-semi` | grasp → move to bowl → place |
| `PegInsertionSide.pt` | `ms-peg-insertion-semi` | grasp → align with hole → insert |

These are **TD-MPC2 baseline checkpoints**, not DEMO3 checkpoints. Upstream ships the
baseline weights so `evaluate.py` can be used for demo collection. Treat their
numbers as the floor DEMO3 is measured against, not as the paper's results.

Full task list: the dict at `demo3/envs/maniskill.py:12-114`. Every task has a
`-semi` variant (staged / semi-sparse reward) and a plain one (dense reward).

---

## Basic evaluation

```bash
python demo3/evaluate.py \
  task=ms-stack-cube-semi \
  checkpoint=$HOME/Documents/demo3/checkpoints/StackCube.pt \
  obs=state \
  eval_episodes=10 \
  save_video=true
```

Swap the task string and checkpoint together — they must match. The other two:

```bash
# pick and place
task=ms-pick-place-semi     checkpoint=$HOME/Documents/demo3/checkpoints/PickCube.pt

# peg insertion (hardest single-arm task in the paper)
task=ms-peg-insertion-semi  checkpoint=$HOME/Documents/demo3/checkpoints/PegInsertionSide.pt
```

Roughly 7 s per episode, so 10 episodes ≈ 70 s.

---

## Flags that matter

| Flag | Notes |
|---|---|
| `task=` | Must be a key from the dict in `demo3/envs/maniskill.py`. A wrong name gives `Unknown task:`. |
| `checkpoint=` | Use `$HOME/...` or a fully written path. `~` does not expand through Hydra, and never paste a `<placeholder>` — bash reads `<` as redirection. |
| `eval_episodes=` | **Default is 1.** One episode gives a success rate of 0.0 or 1.0, which means nothing. Use ≥10, 20+ for anything you'll report. |
| `obs=state` / `obs=rgb` | `rgb` wants ~32 GB RAM per upstream; this machine has 30, so it will swap. Start with `state`. |
| `obs_save=` | Defaults to `rgbd` **independently of `obs`**, so a second RGBD env is built for rendering regardless of `save_video`. Set `obs_save=state` to skip it. |
| `save_video=true` | Writes one `.mp4` per episode. |
| `save_trajectory=true` | Writes demonstrations (see below). |
| `seed=` | Default 1. Change it for independent runs. |

Run from the **repo root** — Hydra resolves its config paths relative to the working
directory.

---

## Where output goes

Hydra `chdir`s the process into a fresh timestamped folder before the script runs, so
every relative path resolves inside it:

```
outputs/<YYYY-MM-DD>/<HH-MM-SS>/
├── .hydra/           config dumps
├── evaluate.log
└── videos/
    └── ms-stack-cube-semi-1.mp4
```

`.hydra/` and the log are created **before** anything executes — their presence does
not mean the run succeeded. An `.mp4` does.

Latest video:

```bash
find outputs -name "*.mp4" -printf "%T@ %p\n" | sort -n | tail -5
```

Each run gets its own folder, so nothing is ever clobbered — but it also means
comparing runs is manual. For the experiments, either override `hydra.run.dir` to a
stable path or turn on wandb (`disable_wandb=false`, configure the project in
`demo3.yaml`).

---

## Watching the videos

384×384 h264, 15 fps, one episode per file — a few seconds each.

```bash
cd outputs/<date>/<time>
mpv --loop --speed=0.25 videos/ms-stack-cube-semi-1.mp4
```

Arrow keys step frames, space pauses.

Worth watching properly, not just confirming playback. Where the policy stalls is the
information: a failure at reach, at grasp, or at the final placement are three
different problems, and that distinction is the whole premise of stage-weighted
sampling.

---

## Reading the result line

```
  ms-stack-cube-semi    	R: 111.0  	S: 0.00
```

- **R** — mean cumulative reward per episode. Under a `-semi` task this is the sum of
  stage indicators over the episode, so partial credit for reaching and grasping
  shows up here even when the task fails. R ≈ 111 over a 100-step, 3-stage episode
  means it was consistently clearing an early stage and stopping.
- **S** — success rate, the task's own terminal success condition. Binary per
  episode, averaged. This is the number that matters.

A high R with S = 0 is the signature of a policy that reliably gets partway. Which
stage it dies at is visible in the video.

---

## Dense vs. staged reward

Every task has both variants. Running the same checkpoint under each shows exactly
what the stage decomposition changes:

```bash
python demo3/evaluate.py task=ms-stack-cube-semi  checkpoint=... obs=state eval_episodes=10
python demo3/evaluate.py task=ms-stack-cube       checkpoint=... obs=state eval_episodes=10
```

S should be comparable; R will differ because the reward functions differ.

---

## Collecting demonstrations

`evaluate.py` doubles as the demo collector. Run a state-based policy while saving
RGB observations:

```bash
python demo3/evaluate.py \
  task=ms-stack-cube-semi \
  checkpoint=$HOME/Documents/demo3/checkpoints/StackCube.pt \
  save_trajectory=true \
  save_video=true \
  obs=state \
  obs_save=rgb \
  eval_episodes=50
```

`success_only=true` (the default) keeps only successful episodes — relevant, since
the baseline checkpoints do not succeed often. Expect to run many more episodes than
the demos you need.

---

## Training

Not yet exercised on this machine. Expect further API-drift errors in this path;
`SETUP.md` §7 has the pattern for fixing them.

```bash
# DEMO3
python demo3/train.py task=ms-stack-cube-semi steps=1000000 \
  demo_path=/path/to/ms-demos/stack-cube-200.pkl enable_reward_learning=true

# TD-MPC2 baseline — all three DEMO3 components off
python demo3/train.py task=ms-stack-cube-semi steps=1000000 \
  enable_reward_learning=false demo_sampling_ratio=0.0 policy_pretraining=False
```

The second command is the ablation that isolates what DEMO3 adds, and is the
comparison the adaptive-sampling experiments build on.

Note the upstream example uses **200** demos and 1M steps. The paper's "as few as five
demonstrations" is its extreme case, not the default configuration.

---

## If something breaks

`SETUP.md` has a debugging table mapping every error seen during installation to its
cause. The three most common in daily use:

| Symptom | Fix |
|---|---|
| Vulkan errors, or rendering crawls | `env.sh` not sourced in this shell |
| `bash: user: No such file or directory` | A `<placeholder>` got pasted into the command |
| `Cannot open file 'videos/....mp4'` | Look under `outputs/<date>/<time>/videos/` |
