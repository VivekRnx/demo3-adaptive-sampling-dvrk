# DEMO3 code map: replay sampling and training loop

Scope: the DEMO3 path that `train.py` takes with `enable_reward_learning=true` and
`demo_sampling_ratio > 0`. That path uses `Demo3Trainer` and `EnsembleBuffer`, on
ManiSkill `ms-stack-cube-semi`. Paths are relative to `repo/demo3/`. Line numbers
refer to the working tree as of 2026-12-01, after the four `.unwrapped` edits.
Those edits change no line counts.

Default values come from `config/demo3.yaml`, which overrides `config/tdmpc2.yaml`.

| Key | Value | Meaning |
|---|---|---|
| `batch_size` | 256 | sub-sequences (slices) per agent update |
| `horizon` (H) | 3 | each slice has H+1 = 4 consecutive timesteps |
| `num_envs` | 16 | parallel GPU envs; one loop iteration = 16 env steps |
| `steps_per_update` | 4 | updates per iteration = `num_envs / steps_per_update` = 4 |
| `demo_sampling_ratio` | 0.5 | share of each batch drawn from demos |
| `buffer_size` | 300,000 | online capacity, in timesteps (`min(buffer_size, steps)`) |
| `maniskill.action_repeat` | 2 | one policy step = 2 sim control steps |
| `maniskill.max_episode_steps` | 100 | policy steps per episode |
| `maniskill.max_bc_steps` | 3e4 | length of the BC→planner anneal, in env steps |
| `pretrain.n_epochs` | 100,000 | BC pretraining iterations (they are iterations, not epochs) |

---

## 1. Where `sample()` is and how a batch is drawn

The base class is `storage/buffer.py`, built on torchrl 0.6 `ReplayBuffer` with `LazyTensorStorage`.

- **Sampler**, `buffer.py:17-23`: `SliceSampler(num_slices=cfg.batch_size, traj_key="episode", strict_length=True)`.
  It picks `num_slices` start positions uniformly at random over all valid
  positions. A slice never crosses an episode boundary, because `episode` ids are
  written in `Buffer.add`, `buffer.py:105`. With `strict_length=True`, a slice must
  have exactly H+1 steps.
- **Batch size**, `buffer.py:24`: `self._batch_size = cfg.batch_size * (cfg.horizon + 1)`,
  the total number of timesteps drawn.
- **`sample()`**, `buffer.py:124-127`:
  `self._buffer.sample().view(-1, H+1).permute(1, 0)` gives a `(H+1, B)` TensorDict.
- **`_prepare_batch`**, `buffer.py:89`, keeps only `obs`, `action`, `reward`, `task`.
  It returns `obs[0:H+1]`, `action[1:]`, `reward[1:]`, with shapes `(4,B,·)`,
  `(3,B,7)` and `(3,B,1)`. The `stage` field is **not** passed to the agent.
- **`sample_single()`**, `buffer.py:129`, draws `_batch_size` independent timesteps
  with no slicing. Only the discriminator uses it.

**Demo/online mixing**, `storage/ensemble_buffer.py`. `EnsembleBuffer` *is* the
online `Buffer`, and it holds the demo `Buffer` as `self._offline_buffer`.

- `EnsembleBuffer.sample()`, `ensemble_buffer.py:47-63`, calls
  `self._offline_buffer.sample()` and `super().sample()` and concatenates them on
  the batch dim. With ratio 0.5 that gives **128 demo slices + 128 online slices
  = 256 slices × 4 steps**.
- The caller is `TDMPC2.update`, `tdmpc2.py:490-504`, which calls `buffer.sample()`
  and then `_update`. Inside `_update`, `tdmpc2.py:390-391` swaps the sampled
  reward for `modify_reward(next_z, reward)`, which is `Discriminator.get_reward`.

**Separate discriminator batch.** `Demo3Trainer.train`, `trainer/demo3_trainer.py:280`,
calls `disc.update(buffer)`, which leads to `EnsembleBuffer.sample_for_disc`,
`ensemble_buffer.py:65-99`.

- It calls `sample_single()` on both buffers: 512 demo timesteps + 512 online
  timesteps (the slice count × 4).
- For each stage k it builds two sets:
  - success = `reward == k` and `stage > k`
  - fail = `reward == k` and `stage <= k`
- Both sets are trimmed to equal size. `Discriminator._update` then caps each set
  at `discriminator.batch_size` (256).

**Storage layout.** Online episodes are stored with 101 rows per env:
- row 0: reset obs, with action and reward set to NaN
- rows 1–100: `(obs_t, a_{t-1}, r_{t-1})`

Demo episodes, built in `storage/data_utils.py`, have 100 rows of
`(next_obs_t, a_t, r_t)`, with no reset row. In both cases, the action stored on a
row is the one that produced that row's obs.

## 2. Demo/online split: key, constant or annealed?

- **Config key:** `demo_sampling_ratio`, `config/demo3.yaml:21`, default 0.5.
  `train.py:55-59` reads and validates it. `train.py:56` sets
  `use_demos = ratio > 0`, and `train.py:71` picks `EnsembleBuffer`.
- **It is constant.** The split is fixed once in `EnsembleBuffer.__init__`,
  `ensemble_buffer.py:15-16`:
  `online = int(256 * (1 - ratio))`, `demo = 256 - online`.
  Nothing changes it during training. Each sub-buffer's `SliceSampler` is built
  with its own fixed `num_slices`.
- What *is* annealed is the action source during data collection. That is
  `alpha`, covered in section 5, not the replay ratio.

## 3. Does each stored timestep keep `r_t` and `s_t`?

Yes, both are stored per timestep in the online and demo buffers.

- **`r_t` (stage index)** is the stored `reward`. With `reward_mode="semi_sparse"`,
  `envs/tasks/maniskill_stages.py:64-79` computes it as
  `sum(stage indicators) + success`, which is in `{0,1,2,3}` for StackCube
  (`n_stages = 3`).
  - It is the stage of the obs on that row, evaluated *after* the action.
  - StackCube indicators, `maniskill_stages.py:144-155`: `is_grasped` and
    `is_cube_A_placed`. Both are OR'd with success.
- **`s_t` (max stage reached in the episode)** is the stored `stage` field. It is
  the same value for every row of an episode.
  - Online: `trainer/demo3_trainer.py:230-233`,
    `tds["stage"] = ones_like(reward) * np.nanmax(reward, axis=0)`. This runs once
    per finished episode, just before `buffer.add`, `demo3_trainer.py:234`.
  - Demos: `storage/data_utils.py:50-53`, the same formula at load time.
- **Consumers:** `s_t` is read **only** by `sample_for_disc`. The agent batch drops
  it in `_prepare_batch`. `r_t` is used by the agent as the reward to modify, and
  as `stage_idx` in `Discriminator.get_reward`.

## 4. Seed/warmup phase and updates per env step

`Demo3Trainer.train`, `demo3_trainer.py:196-294`:

1. **Optional BC pretraining** first, when `policy_pretraining=true`. See section 5.
2. **Seed phase:** `cfg.seed_steps = max(1000, 5*episode_length) * num_envs`,
   set at `envs/__init__.py:56`. That is **16,000 env steps** (1,000 loop
   iterations).
   - Actions come from the BC policy when `policy_pretraining=true`
     (`demo3_trainer.py:258-259`), otherwise from `env.rand_act()`.
   - No gradient updates happen in this phase.
3. **One-time burst at `_step == seed_steps`**, `demo3_trainer.py:267-274`:
   `seed_steps / steps_per_update` = **4,000** discriminator+agent updates.
4. **Steady state**, `demo3_trainer.py:276-278`:
   `num_updates = num_envs / steps_per_update` = **4 updates per loop iteration
   (16 env steps)**. That is **0.25 updates per env step**.
   - Each "update" is one `disc.update` and one `agent.update`
     (`demo3_trainer.py:279-289`).
   - Each draws its own fresh batch.
5. `self._step += num_envs` at `demo3_trainer.py:292`.

Practical consequence: a run with `steps <= 16000` never performs a gradient update.

## 5. BC pretraining and the BC→planner anneal (`alpha`)

**BC pretraining** is `Demo3Trainer.pretrain`, `demo3_trainer.py:145-193`, called
at `:199-200` when `policy_pretraining=true` (the default).

- It runs `pretrain.n_epochs` = 100,000 iterations of `agent.init_bc(demo_buffer)`.
  `init_bc` is at `tdmpc2.py:122-136`.
- Each iteration samples from the **demo buffer only**: 128 slices × 4 at ratio
  0.5. The loss is MSE between `bc_model.pi(encode(obs[:-1]))` and the demo
  actions.
- After each step, the BC weights are copied into `agent.model`.
- It evaluates every `n_epochs // 25` iterations and keeps the weights with the
  best `episode_reward`. Those weights are loaded into both `agent.model` and
  `agent.bc_model`.
- Finally it starts `seed_scheduler` from the best seed. `seed_scheduler` is
  `false` in `demo3.yaml`, so resets still use random seeds.

**Anneal**, `demo3_trainer.py:247-256`:
```python
self._alpha = max(0, max_bc_steps - self._step) / max_bc_steps    # linear 1 → 0
if self._step > seed_steps:
    if random() < alpha and policy_pretraining: action = agent.policy_action(obs)   # frozen BC policy
    else:                                       action = agent.act(obs)             # MPPI planner
```
- `max_bc_steps` comes from `config/tdmpc2.yaml:109` (`maniskill.max_bc_steps: 3e4`)
  and is copied in at `envs/maniskill.py:262-263`.
- Because the anneal is measured from step 0, but the planner can only act after
  `seed_steps`, the planner takes over with probability 1 − α:
  - α ≈ 0.47 at 16k steps
  - α = 0 at **30k env steps**
- `policy_action` (`tdmpc2.py:150`) uses `bc_model`, which is not updated during
  online RL.

## 6. Cleanest place to insert a custom sampler

**Recommendation:** subclass `EnsembleBuffer` and override **only** `sample()`.
Pick the class in `train.py:66-71` via a new config key, e.g.
`sampler: uniform | stage_aware`.

Why this spot:
- `EnsembleBuffer.sample()` is the single entry point for agent batches. It
  already separates the demo half from the online half.
- So you can make the online half (or both halves) stage-aware and leave
  everything else alone: the uniform baseline, `sample_for_disc`, BC pretraining
  (which samples `_offline_buffer` directly), and the agent update.
- Avoid swapping the `SliceSampler` in `Buffer.__init__`. That would also change
  BC pretraining and the demo half silently, and torchrl 0.6 `SliceSampler`
  internals are awkward to extend with the pinned versions.

Suggested signature:
```python
class StageAwareBuffer(EnsembleBuffer):
    def sample(self, return_td=False):
        """Same return contract as Buffer.sample():
        obs (H+1,B,obs_dim), action (H,B,A), reward (H,B,1), task|None."""

    def _sample_online_slices(
        self,
        num_slices: int,                 # online share, e.g. 128
        horizon: int,                    # cfg.horizon (3)
        weight_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                                         # (r_start, s_episode) -> unnormalised weight per start index
    ) -> TensorDict:                     # shape (H+1, num_slices), keys obs/action/reward/stage/episode
        ...
```
Implementation sketch:
1. Read `episode`, `reward` and `stage` from `self._buffer.storage` up to
   `len(self._buffer)`.
2. Valid starts are indices i where `episode[i] == episode[i+H]`. Respect the
   circular write position once the storage wraps.
3. Draw starts with
   `torch.multinomial(weight_fn(reward[i], stage[i]), num_slices, replacement=True)`.
4. Gather `i + arange(H+1)` and feed the result to the existing `_prepare_batch`.

Optionally return importance weights if you want to correct the bias in the TD
loss. The current `_update` has no hook for per-sample weights, so that would be
a second change, in `tdmpc2.py:380-460`.

---

## Caveats found while mapping

These affect how to interpret any uniform-vs-adaptive comparison.

1. **The discriminator reward is never switched on.** `Discriminator.get_reward`
   (`common/discriminator.py:113-142`) uses a stage's network only if
   `self.trained[i]` is True. Nothing ever calls `set_trained()`, here or in the
   upstream initial commit. So the agent's reward is always
   `stage/n_stages + 1`, a rescaled semi-sparse stage reward. The discriminators
   train, and their loss is logged, but their output is unused.
2. **Metrics persistence.** With wandb disabled (it is also not installed), the
   only file output is `eval.csv`, written when `save_csv=true`.
   - Upstream wrote only `step` and `episode_reward`. Since 2026-12-01,
     `Logger.log` (`common/logger.py:319-326`) writes every scalar eval metric.
     That includes `episode_success`, `episode_max_reward`, `stage_{k}_success`,
     `episode` and `total_time`.
   - `stage_{k}_success` is the fraction of eval episodes whose max reward
     reached ≥ k, computed at `demo3_trainer.py:114-118`.
   - The console still prints only `S` (success) and not the stage metrics.
   - Checkpoints go to `repo/logs/<task>/<seed>/<exp_name>/models/` (`cfg.work_dir`,
     `common/parser.py:66-72`), not to `hydra.run.dir`. They are written every
     `save_freq` steps and at the end.
3. **Stage 2 is nearly invisible for StackCube with these demos.**
   - Stage 2 means cube A is on B *and still grasped*. In the 25 converted demos it
     occurs in 3 of 2,500 timesteps. The planner releases immediately, and
     `action_repeat=2` skips past that window.
   - About half of the demo timesteps (1,237) are the post-success hold, because
     demos are padded to 100 steps to match online episodes.
   - The stage-2 discriminator therefore gets almost no demo positives.
4. `eval_freq: 2000` with 16 envs means an eval (one 100-step batch with the
   planner) roughly every 1.25 training episodes. That is a large share of
   wall-clock time.
