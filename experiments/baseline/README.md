# DEMO3 baseline (uniform replay sampling): ms-stack-cube-semi, RGB

This is the reference run that stage-aware adaptive sampling will be compared against. The only thing that changes between the two is the replay sampler.

## Run

| | |
|---|---|
| Code commit | `505b8d31352d9f79fba5861064e3e1344a5d73c5` (branch `repro/demo3-fixes`) |
| Run folder | `/home/shilpitha/Documents/demo3/runs/baseline_seed1` |
| Launched | 2026-12-02 02:12 local time, seed 1 |

The run folder holds:

- `commit.txt`, `git_status.txt`, `command.txt`
- `config.yaml` and `.hydra/`: the full composed config
- `eval.csv` and `train.csv`
- `models/`: agent and discriminator checkpoints every 50k env steps, plus `final.pt` and `disc_final.pt`
- `gpu_temp.csv`: GPU temperature, SM clock, memory and utilization, sampled every minute
- `train.log`

### Exact command

Run it detached, with sleep and lid-switch inhibited:

```bash
setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="DEMO3 training" \
    bash $HOME/Documents/demo3/repo/experiments/baseline/launch_seed1.sh > /dev/null 2>&1 < /dev/null &
```

[`launch_seed1.sh`](launch_seed1.sh) runs this command from the repo root, inside the `demo3` conda env with `env.sh` sourced:

```bash
python -u demo3/train.py task=ms-stack-cube-semi obs=rgb steps=500000 buffer_size=150000 \
  n_demos=25 demo_path=/home/shilpitha/Documents/demo3/demos/authors-teacher/stack-cube-rgb-25.pkl \
  maniskill.ik_solver=pseudo_inverse use_learned_reward=true \
  eval_freq=5000 eval_episodes=32 save_freq=50000 log_in_run_dir=true \
  seed=1 save_csv=true exp_name=baseline_seed1 \
  hydra.run.dir=/home/shilpitha/Documents/demo3/runs/baseline_seed1
```

Everything not listed above uses the defaults in `demo3/config/demo3.yaml` and `tdmpc2.yaml`:

- BC pretraining: 100k iterations
- demo sampling ratio: 0.5
- BC→planner anneal: over 30k steps
- `num_envs`: 16
- `steps_per_update`: 4
- batch: 256
- horizon: 3
- seed steps: 16k

## Deviations from the paper

1. **Simulator and demos.** We use ManiSkill 3.0.1, a port from the authors' pinned pre-release. The paper's demos were not available. We regenerated 25 successful demos by running the authors' released TD-MPC2 StackCube checkpoint on ManiSkill 3.0.1 with the pseudo-inverse delta-IK solver (`maniskill.ik_solver=pseudo_inverse`). Training uses the same solver.
   - With this solver, the checkpoint scores 95% success over 20 episodes, and 85% with the default Levenberg–Marquardt solver.
   - The demos are 100 steps each, untrimmed, with stage definitions unchanged. Success is reached at a median of step 22, so about 77% of each demo comes after success.
2. **Replay buffer.** The buffer holds 150k transitions, against the paper's 300k. With RGB observations, 300k transitions would need about 36 GB of RAM, more than this machine has.
3. **Update rate.** We use the code's default of 0.25 gradient updates per env step (`steps_per_update=4` with 16 parallel envs, i.e. 4 updates per 16 env steps). The paper states 1 update per env step.
   - The seed-phase burst is 16,000 / `steps_per_update` = 4,000 updates.
   - We haven't measured yet whether the paper's update rate is affordable.
4. **Learned-reward bug fixed.** In the released code `Discriminator.set_trained()` was never called, so agents trained on the stage-only reward and the `β·tanh(D_k)` term of Eq. 4 was always zero.
   - **Trigger chosen:** with `use_learned_reward=true` (the default), every stage discriminator is marked trained right after the seed-phase update burst finishes, at env step 16,000. From then on the agent trains on stage + tanh(D_stage), as computed by `Discriminator.get_reward`.
   - Each eval logs the dense reward's mean and std for each stage label: `dense_r_stage{k}_{n,mean,std}` in `eval.csv`.
5. **Eval protocol.** We evaluate every 5,000 env steps with 32 episodes in eval mode: no exploration noise, and planner mean actions with TD-MPC2's usual elite selection.
   - In the released code `step % eval_freq == 0` skipped most evals, because the step counter advances by 16. Evals now fire at the first episode boundary after each 5k crossing, plus one final eval.
6. **Training length.** The run lasts 500k env steps, matching the paper.

## Other changes on this branch (no effect on the algorithm)

- **gymnasium fix:** `.unwrapped` is used to reach ManiSkill-only attributes, because newer gymnasium no longer forwards them through wrappers.
- **IK solver option:** `maniskill.ik_solver` selects the delta-IK solver.
- **CSV logging:** `eval.csv` records every eval metric. `train.csv` records training metrics, stage pass rates and indicator flags over the last 64 training episodes:
  - `train_reach_stage{s}`
  - `train_pass_stage{s}`
  - `train_flag_*_{ever,step_frac}`
- **Run folder:** `log_in_run_dir=true` writes CSVs and checkpoints into the Hydra run folder, and checkpoint saves fire at any `save_freq`.

## Smoke test (20k steps, before launch)

The smoke test used the same command with `steps=20000 pretrain.n_epochs=500 save_freq=10000`. Its run folder is `/home/shilpitha/Documents/demo3/runs/smoke_baseline`.

- **Clean finish:** it exited with code 0 after 26 min. Checkpoints were saved at 10k and 20k steps, plus the final ones.
- **Learned reward switched on:** it turned on at step 16,000. In the final eval, the stage-0 dense reward varies: std 0.068 over 3,194 steps, where it had been exactly 0 before.
- **Discriminators on demo frames:** we checked the saved discriminator on the 25 demos. The stage-0 and stage-1 rewards vary (std 0.011 and 0.020). Stage 2 is still almost flat (std 0.0005), because online data hadn't reached stage 2 by 20k steps.
