from collections import deque
from time import time

from common.logger import timeit

import numpy as np
import torch
from termcolor import colored
from tensordict.tensordict import TensorDict
from functools import partial
from copy import deepcopy

from common.discriminator import Discriminator
from storage.stage_sampler import pass_rates_from_max_labels
from trainer.base import Trainer


class Demo3Trainer(Trainer):
    """Trainer class for DEMO3 training. Assumes semi-sparse reward environment."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        assert self.env.unwrapped.reward_mode in [
            "semi_sparse"
        ], "Reward mode is incompatible with DEMO3"

        self._step = 0
        self._pretrain_step = 0
        self._ep_idx = 0
        self._start_time = time()
        self._alpha = 1
        # Rolling window of finished training episodes for stage/flag statistics
        self._stat_window = self.cfg.get("train_stats_window", 64)
        self._recent_max_label = deque(maxlen=self._stat_window)
        self._recent_flags = deque(maxlen=self._stat_window)
        self._ep_flags = None
        # Stage-aware demo sampling (sampler=fixed|adaptive); uniform leaves training unchanged
        self._sampler_mode = self.cfg.get("sampler", "uniform")
        if self._sampler_mode != "uniform":
            assert self.cfg.stage_sampler.window <= self._stat_window, (
                "stage_sampler.window must be <= train_stats_window"
            )

        self.disc = Discriminator(
            self.env,
            self.cfg.discriminator,
            state_shape=(self.cfg.latent_dim,),
            compile=self.cfg.compile,
        )

        print("Discriminator Architecture:", self.disc)
        print(
            "Learnable parameters: {:,}".format(
                self.agent.model.total_params + self.disc.total_params
            )
        )

    def common_metrics(self):
        """Return a dictionary of current metrics."""
        return dict(
            step=self._step,
            episode=self._ep_idx,
            total_time=time() - self._start_time,
        )

    def eval(self, pretrain=False):
        """Evaluate agent."""
        ep_rewards, ep_max_rewards, ep_successes, ep_seeds = [], [], [], []
        dense_rewards, dense_labels = [], []
        for i in range(max(1, self.cfg.eval_episodes // self.cfg.num_envs)):
            seed = np.random.randint(2**31)
            obs, done, ep_reward, ep_max_reward, t = (
                self.env.reset(seed=seed),
                torch.tensor(False),
                0,
                None,
                0,
            )
            if self.cfg.save_video:
                self.logger.video.init(self.env, enabled=True)
            while not done.any():
                torch.compiler.cudagraph_mark_step_begin()
                action = (
                    self.agent.policy_action(obs, eval_mode=True)
                    if pretrain
                    else self.agent.act(obs, t0=t == 0, eval_mode=True)
                )
                obs, reward, done, info = self.env.step(action)
                if not pretrain:
                    # Dense reward the agent is trained on: f(stage label, D(z_{t+1}))
                    with torch.no_grad():
                        z = self.agent.model.encode(
                            obs.to(self.agent.device, non_blocking=True), None
                        )
                        label = reward.to(z.device).view(-1, 1)
                        dense_rewards.append(self.disc.get_reward(z, label).view(-1).cpu())
                        dense_labels.append(label.view(-1).cpu())
                ep_reward += reward
                ep_max_reward = (
                    torch.maximum(ep_max_reward, reward)
                    if ep_max_reward is not None
                    else reward
                )
                t += 1
                if self.cfg.save_video:
                    self.logger.video.record(self.env)
            assert (
                done.all()
            ), "Vectorized environments must reset all environments at once."
            ep_rewards.append(ep_reward)
            ep_max_rewards.append(ep_max_reward)
            ep_successes.append(info["success"].float().mean())
            ep_seeds.append(seed)

        if self.cfg.save_video:
            if pretrain:
                self.logger.video.save(
                    "pretrain/iteration",
                    self._pretrain_step,
                    key="videos/pretrain_video",
                )
            else:
                self.logger.video.save("eval/step", self._step)

        eval_metrics = dict(
            episode_reward=torch.cat(ep_rewards).mean(),
            episode_max_reward=torch.cat(ep_max_rewards).max(),
            episode_success=torch.stack(ep_successes).mean(),
            best_seed=(
                ep_seeds[torch.argmax(torch.stack(ep_rewards).mean(dim=1)).item()]
                if pretrain
                else None
            ),
        )

        stage_success = {
            f"stage_{s}_success": ((torch.cat(ep_max_rewards) >= s).float().mean())
            for s in range(1, self.env.unwrapped.n_stages + 1)
        }
        eval_metrics.update(stage_success)

        if not pretrain:
            r, lab = torch.cat(dense_rewards), torch.cat(dense_labels).round().long()
            eval_metrics["disc_trained"] = float(all(self.disc.trained))
            for s in range(self.env.unwrapped.n_stages + 1):
                rs = r[lab == s]
                eval_metrics[f"dense_r_stage{s}_n"] = len(rs)
                eval_metrics[f"dense_r_stage{s}_mean"] = (
                    rs.mean().item() if len(rs) else float("nan")
                )
                eval_metrics[f"dense_r_stage{s}_std"] = (
                    rs.std(unbiased=False).item() if len(rs) else float("nan")
                )

        return eval_metrics

    def _accumulate_flags(self, info):
        """Track, per env, whether each boolean indicator (grasped / on B / success ...)
        was ever true this episode and for how many steps."""
        for k in info.keys():
            v = info[k]
            if not (torch.is_tensor(v) and v.dtype == torch.bool):
                continue
            v = v.reshape(-1).cpu()
            if k not in self._ep_flags:
                self._ep_flags[k] = [torch.zeros_like(v), torch.zeros(len(v))]
            self._ep_flags[k][0] |= v
            self._ep_flags[k][1] += v.float()

    def _episode_stats(self, max_label, n_steps):
        """Per-stage pass rates and indicator flags over the last N training episodes."""
        for i in range(len(max_label)):
            self._recent_max_label.append(int(max_label[i]))
            self._recent_flags.append(
                {k: (bool(e[i]), float(c[i]) / n_steps) for k, (e, c) in self._ep_flags.items()}
            )
        m = np.array(self._recent_max_label)
        stats = {"train_stats_n_episodes": len(m)}
        n_stages = self.env.unwrapped.n_stages
        for s in range(n_stages + 1):
            stats[f"train_reach_stage{s}"] = float((m >= s).mean())
        for s in range(n_stages):
            reached = m >= s
            # of the episodes that reached stage s, the fraction that went on to s+1
            stats[f"train_pass_stage{s}"] = (
                float((m[reached] >= s + 1).mean()) if reached.any() else float("nan")
            )
        for k in self._recent_flags[-1].keys():
            vals = [f[k] for f in self._recent_flags if k in f]
            stats[f"train_flag_{k}_ever"] = float(np.mean([v[0] for v in vals]))
            stats[f"train_flag_{k}_step_frac"] = float(np.mean([v[1] for v in vals]))
        return stats

    def to_td(self, obs, action=None, reward=None, device="cpu"):
        """Creates a TensorDict for a new episode."""
        if isinstance(obs, dict):
            obs = TensorDict(obs, batch_size=())
        else:
            obs = obs.unsqueeze(0)
        if action is None:
            action = torch.full_like(self.env.rand_act(), float("nan"))
        if reward is None:
            reward = torch.tensor(float("nan")).repeat(self.cfg.num_envs)
        td = TensorDict(
            dict(
                obs=obs,
                action=action.unsqueeze(0),
                reward=reward.unsqueeze(0),
            ),
            batch_size=(
                1,
                self.cfg.num_envs,
            ),
        )
        return td.to(torch.device(device))

    def pretrain(self):
        """Pretrains agent policy with demonstration data"""
        demo_buffer = self.buffer._offline_buffer
        n_iterations = self.cfg.pretrain.n_epochs
        self.cfg.pretrain.eval_freq = n_iterations // 25
        start_time = time()
        best_model, best_score = deepcopy(self.agent.bc_model.state_dict()), 0

        print(
            colored(
                f"Policy pretraining: {n_iterations} iterations", "red", attrs=["bold"]
            )
        )

        self.agent.bc_model.train()
        for self._pretrain_step in range(n_iterations):
            metrics = self.agent.init_bc(demo_buffer)

            if self._pretrain_step % self.cfg.pretrain.eval_freq == 0:
                eval_metrics = self.eval(pretrain=True)
                eval_metrics.update({"iteration": self._pretrain_step})
                self.logger.log(eval_metrics, category="pretrain")

                if eval_metrics["episode_reward"] > best_score:
                    best_model = deepcopy(self.agent.bc_model.state_dict())
                    best_score = eval_metrics["episode_reward"]
                    best_seed = eval_metrics["best_seed"]

            if self._pretrain_step % self.cfg.pretrain.log_freq == 0:
                metrics.update(
                    {
                        "iteration": self._pretrain_step,
                        "total_time": time() - start_time,
                    }
                )
                self.logger.log(metrics, category="pretrain")

        eval_metrics = self.eval(pretrain=True)
        eval_metrics.update({"iteration": self._pretrain_step})
        self.logger.log(eval_metrics, category="pretrain")

        if best_score == 0:
            best_model = deepcopy(self.agent.bc_model.state_dict())
            best_seed = eval_metrics["best_seed"]

        self.agent.model.eval()
        self.agent.model.load_state_dict(best_model)
        self.agent.bc_model.load_state_dict(best_model)
        self.seed_scheduler.start(init_seed=best_seed, max_seeds=1e4)

    def train(self):
        """Train agent and discriminator"""

        # Policy pretraining
        if self.cfg.get("policy_pretraining", False):
            self.pretrain()

        # Start interactive training
        print(colored("\nReplay buffer seeding", "yellow", attrs=["bold"]))
        train_metrics, done, eval_next = {}, torch.tensor(True), False
        next_save = self.cfg.save_freq
        next_eval = 0
        while self._step <= self.cfg.steps:

            # Evaluate agent periodically: flag the first step at/after each multiple of
            # eval_freq (step advances by num_envs, so step % eval_freq == 0 can be skipped,
            # e.g. eval_freq=5000 with 16 envs would only fire every 10k); the eval itself
            # runs at the next episode boundary.
            if self._step >= next_eval:
                next_eval += self.cfg.eval_freq
                eval_next = True

            # Save Disc and Agent periodically (first step at/after each multiple of
            # save_freq, so intervals that are not multiples of num_envs still work)
            if self._step >= next_save:
                next_save += self.cfg.save_freq
                print(f"Saving agent and discriminator checkpoints (step {self._step})...")
                self.logger.save_agent(self.disc, identifier=f"disc_{self._step}")
                self.logger.save_agent(self.agent, identifier=f"agent_{self._step}")

            # Reset environment
            if done.any():
                assert (
                    done.all()
                ), "Vectorized environments must reset all environments at once."
                if eval_next:
                    eval_metrics = self.eval()
                    eval_metrics.update(self.common_metrics())
                    self.logger.log(eval_metrics, "eval")
                    eval_next = False

                if self._step > 0:
                    tds = torch.cat(self._tds)
                    tds["stage"] = (
                        torch.ones_like(tds["reward"])
                        * np.nanmax(tds["reward"], axis=0)
                    ).int()
                    self._ep_idx = self.buffer.add(tds)
                    train_metrics.update(
                        episode_reward=np.nansum(tds["reward"], axis=0).mean(),
                        episode_max_reward=np.nanmax(tds["reward"], axis=0).max(),
                        episode_success=info["success"].float().nanmean(),
                    )
                    train_metrics.update(
                        self._episode_stats(
                            np.nanmax(tds["reward"], axis=0), len(self._tds) - 1
                        )
                    )
                    if self._sampler_mode != "uniform":
                        # Live pass rates over the last `window` episodes -> demo weights
                        recent = list(self._recent_max_label)[
                            -self.cfg.stage_sampler.window :
                        ]
                        self.buffer.set_pass_rates(
                            pass_rates_from_max_labels(
                                recent,
                                self.env.unwrapped.n_stages,
                                self.cfg.stage_sampler.prior,
                            ),
                            len(recent),
                        )
                        train_metrics.update(self.buffer.sampler_metrics())
                    train_metrics.update(self.common_metrics())
                    self.logger.log(train_metrics, "train")
                    self.seed_scheduler.step(train_metrics["episode_success"].item())

                obs = self.env.reset(seed=self.seed_scheduler.sample())
                self._tds = [self.to_td(obs, device="cpu")]
                self._ep_flags = {}

            self._alpha = (
                max(0, self.cfg.max_bc_steps - self._step) / self.cfg.max_bc_steps
            )
            # Collect experience
            if self._step > self.cfg.seed_steps:
                if np.random.random() < self._alpha and self.cfg.get(
                    "policy_pretraining", False
                ):
                    action = self.agent.policy_action(obs, eval_mode=True)
                else:
                    action = self.agent.act(obs, t0=len(self._tds) == 1)
            elif self.cfg.get("policy_pretraining", False):
                action = self.agent.policy_action(obs, eval_mode=True)
            else:
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            self._tds.append(self.to_td(obs, action, reward, device="cpu"))
            self._accumulate_flags(info)

            # Update discriminator and agent
            if self._step >= self.cfg.seed_steps:
                if self._step == self.cfg.seed_steps:
                    num_updates = max(
                        1, int(self.cfg.seed_steps / self.cfg.steps_per_update)
                    )
                    print(colored("\nTraining DEMO3 Agent", "green", attrs=["bold"]))
                    print(
                        f"Pretraining agent with {num_updates} update steps on seed data..."
                    )
                else:
                    num_updates = max(
                        1, int(self.cfg.num_envs / self.cfg.steps_per_update)
                    )
                for _ in range(num_updates):
                    disc_train_metrics = self.disc.update(
                        self.buffer,
                        encoder_function=partial(self.agent.model.encode, task=None),
                    )
                    agent_train_metrics = self.agent.update(
                        self.buffer,
                        modify_reward=self.disc.get_reward,
                        action_penalty=self.cfg.action_penalty,
                    )
                train_metrics.update(disc_train_metrics)
                train_metrics.update(agent_train_metrics)

                # Learned dense reward (paper Eq. 4): switch every stage discriminator on
                # once the seed-phase update burst has trained them.
                if (
                    self._step == self.cfg.seed_steps
                    and self.cfg.get("use_learned_reward", True)
                ):
                    for k in range(self.disc.n_stages):
                        self.disc.set_trained(k)
                    print(
                        colored(
                            f"Learned reward enabled for stages 0..{self.disc.n_stages - 1}"
                            f" at step {self._step}",
                            "green",
                            attrs=["bold"],
                        )
                    )

            self._step += self.cfg.num_envs

        # Final eval if one was due but no episode boundary came before the end
        if eval_next:
            eval_metrics = self.eval()
            eval_metrics.update(self.common_metrics())
            self.logger.log(eval_metrics, "eval")

        self.logger.save_agent(self.disc, identifier="disc_final")
        self.logger.finish(self.agent)
