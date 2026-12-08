"""
SurRoL dVRK tasks (simulated da Vinci Research Kit, PyBullet). One simulator per process:
SurRoL uses PyBullet's default connection, so the envs run in an AsyncVectorEnv.

Tasks:
  surrol-peg-transfer-semi   Peg Transfer, semi-sparse stage reward 0..3 (envs/tasks/surrol_stages.py)
  surrol-peg-transfer-semi4  same, plus a stage for "lifted and above the goal peg" (reward 0..4)
  surrol-peg-transfer-semi4g semi4, and with obs=rgb the goal peg position is part of "state"
  surrol-peg-transfer-simple4 semi4g in a simpler scene: one block, start + green goal peg only,
                              close square camera (envs/tasks/surrol_stages.py)
"""
import numpy as np
import torch

from envs.wrappers.vectorized import Vectorized

SURROL_TASKS = {
    "surrol-peg-transfer-semi": "peg_transfer",
    # 4 stages: adds "lifted and above the goal peg" before success (diagnostic, 2026-12-07)
    "surrol-peg-transfer-semi4": "peg_transfer",
    # semi4 + goal peg xyz in the rgb agent's "state" vector (2026-12-07)
    "surrol-peg-transfer-semi4g": "peg_transfer",
    # semi4g, one block, two visible pegs, green goal peg, close camera (2026-12-07)
    "surrol-peg-transfer-simple4": "peg_transfer",
}


class SurrolVectorized(Vectorized):
    """Vectorized SurRoL envs. Exposes n_stages / reward_mode through `unwrapped`, which
    the DEMO3 trainer reads (the generic Vectorized returns the AsyncVectorEnv there)."""

    @property
    def unwrapped(self):
        return self

    def step(self, action):
        action = action.numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        obs, r, terminated, truncated, info = self.env.step(action)
        # Keep only the per-env values; drop gymnasium's "_key" masks
        info = {k: v for k, v in info.items() if not k.startswith("_")}
        return obs, r, terminated, truncated, info


def _make_env(cfg):
    from envs.tasks.surrol_stages import SurrolPegTransfer

    return SurrolPegTransfer(
        obs=cfg.obs,
        image_size=cfg.surrol.camera.image_size,
        horizon=cfg.surrol.max_episode_steps,
        seed=cfg.seed,
        goal_stage=cfg.task.startswith(("surrol-peg-transfer-semi4", "surrol-peg-transfer-simple4")),
        goal_in_state=cfg.task in ("surrol-peg-transfer-semi4g", "surrol-peg-transfer-simple4"),
        simple_scene=cfg.task == "surrol-peg-transfer-simple4",
    )


def make_env(cfg):
    if cfg.task not in SURROL_TASKS:
        raise ValueError("Unknown task:", cfg.task)
    if cfg.obs not in ("rgb", "state"):
        raise ValueError(f"SurRoL tasks support obs=rgb or obs=state, not {cfg.obs}")
    env = SurrolVectorized(cfg, _make_env)
    cfg.action_penalty = cfg.surrol.get("action_penalty", False)
    if isinstance(cfg.max_bc_steps, str):
        cfg.max_bc_steps = cfg.surrol.max_bc_steps
    return env
