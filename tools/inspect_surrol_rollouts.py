"""
Roll out a trained dVRK Peg Transfer checkpoint (or SurRoL's scripted oracle) and show what
happens in each episode: per-step log, summary, MP4 videos, or the live PyBullet GUI.

Diagnostic only: it does not touch training code, configs or results.

  conda activate demo3-dvrk; cd <repo>
  # 8 episodes of a 300k checkpoint: videos + per-step CSV + summary
  python tools/inspect_surrol_rollouts.py --run ~/Documents/demo3/runs/dvrk_uniform_seed2_runpod \
      --episodes 8 --video
  # watch it live in the PyBullet window (rotate/zoom with the mouse)
  python tools/inspect_surrol_rollouts.py --run ... --episodes 3 --gui
  # the scripted oracle that made the demos, for comparison
  python tools/inspect_surrol_rollouts.py --oracle --episodes 4 --video

Per step it records the stage label, grasp flag, block position, goal (peg) position and the
two distances SurRoL's success check uses: horizontal distance block-goal (< 0.025 to pass)
and height difference (|dz| < 0.020 to pass). SurRoL scales the world x5 (SCALING), so
"sim-cm" (0.01 sim units) is 2 mm of the real dVRK workspace.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo3"))
os.environ.setdefault("MUJOCO_GL", "egl")

XY_TOL, Z_TOL = 5e-3 * 5, 4e-3 * 5  # PegTransfer._is_success with SCALING = 5


def make_env(gui, seed, obs="rgb", goal_stage=False, goal_in_state=False, simple_scene=False):
    import surrol.tasks.psm_env as psm_env
    from envs.tasks.surrol_stages import SurrolPegTransfer

    if gui:  # SurrolPegTransfer builds PegTransfer(render_mode=None); open the GUI instead
        orig = psm_env.PsmEnv.__init__
        psm_env.PsmEnv.__init__ = lambda self, render_mode=None: orig(self, render_mode="human")
        try:
            env = SurrolPegTransfer(obs=obs, image_size=128, horizon=100, seed=seed, goal_stage=goal_stage,
                                    goal_in_state=goal_in_state, simple_scene=simple_scene)
        finally:
            psm_env.PsmEnv.__init__ = orig
    else:
        env = SurrolPegTransfer(obs=obs, image_size=128, horizon=100, seed=seed, goal_stage=goal_stage,
                                    goal_in_state=goal_in_state, simple_scene=simple_scene)
    return env


def load_agent(run, step):
    import torch
    from omegaconf import OmegaConf
    from common.parser import parse_cfg
    from tdmpc2 import TDMPC2

    c = Path(run) / "config.yaml"
    cfg = OmegaConf.load(c if c.exists() else Path(run) / ".hydra" / "config.yaml")  # run still going
    cfg.num_envs = 1
    cfg.compile = False
    cfg.log_in_run_dir = False  # parse_cfg would ask Hydra for the run dir; nothing is written
    import hydra.utils
    hydra.utils.get_original_cwd = lambda: str(run)
    cfg = parse_cfg(cfg)
    # set after parsing, as train.py's make_env does (obs_shape must stay a plain dict)
    cfg.obs_shape = ({"state": (22,)} if cfg.obs == "state"
                     else {"state": (10 if cfg.task.endswith(("semi4g", "simple4")) else 7,), "rgb_base": (3, 128, 128)})
    cfg.action_dim = 5
    cfg.episode_length = 100
    cfg.seed_steps = 500
    cfg.n_stages = 4 if cfg.task.endswith(("semi4", "semi4g", "simple4")) else 3
    agent = TDMPC2(cfg)
    agent.load(str(Path(run) / "models" / f"agent_{step}.pt"))
    agent.model.eval()
    return agent, torch


def to_agent_obs(obs, torch):
    from tensordict.tensordict import TensorDict

    if not isinstance(obs, dict):  # obs=state: one 22-float vector
        return torch.from_numpy(obs)[None]
    return TensorDict(
        {"state": torch.from_numpy(obs["state"])[None],
         "rgb_base": torch.from_numpy(obs["rgb_base"])[None]},
        batch_size=1,
    )


def overlay(frame, agent_view, lines):
    import cv2

    f = frame.copy()
    if agent_view is None:
        agent_view = np.zeros((3, 128, 128), np.uint8)
    inset = cv2.resize(agent_view.transpose(1, 2, 0), (160, 160), interpolation=cv2.INTER_NEAREST)
    f[-170:-10, -170:-10] = inset
    cv2.rectangle(f, (f.shape[1] - 171, f.shape[0] - 171), (f.shape[1] - 9, f.shape[0] - 9), (255, 255, 255), 1)
    cv2.putText(f, "agent view 128px", (f.shape[1] - 170, f.shape[0] - 176),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    h = 12 + 22 * len(lines)
    f[:h, :400] = (0.35 * f[:h, :400]).astype(np.uint8)  # dark panel behind the text
    for i, (text, color) in enumerate(lines):
        cv2.putText(f, text, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return f


STAGE_NAMES = {0: "0 not grasping", 1: "1 grasping", 2: "2 grasped + lifted", 3: "3 PLACED (success)"}
STAGE_NAMES4 = {0: "0 not grasping", 1: "1 grasping", 2: "2 grasped + lifted", 3: "3 lifted above goal peg",
                4: "4 PLACED (success)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run dir with config.yaml and models/")
    ap.add_argument("--step", type=int, default=300000)
    ap.add_argument("--oracle", action="store_true", help="roll out SurRoL's scripted controller instead")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7000, help="episode seeds are seed, seed+1, ...")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--gui", action="store_true", help="live PyBullet window")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", help="output dir (default: <run>/inspect_<step> or runs/inspect_oracle)")
    a = ap.parse_args()
    assert a.oracle or a.run, "give --run or --oracle"

    name = "oracle" if a.oracle else Path(a.run).name
    out = Path(a.out or (Path(a.run) / f"inspect_{a.step}" if a.run and not a.oracle
                         else Path.home() / "Documents/demo3/runs/inspect_oracle"))
    out.mkdir(parents=True, exist_ok=True)
    agent, torch = (None, None) if a.oracle else load_agent(a.run, a.step)
    obs_mode = agent.cfg.obs if agent else "rgb"
    goal_stage = bool(agent) and agent.cfg.task.endswith(("semi4", "semi4g", "simple4"))
    task = agent.cfg.task if agent else ""
    env = make_env(a.gui, a.seed, obs_mode, goal_stage, task.endswith(("semi4g", "simple4")), task.endswith("simple4"))
    top = 4 if goal_stage else 3
    if a.video:
        import imageio

    rows, summary = [], []
    for ep in range(a.episodes):
        seed = a.seed + ep
        obs, _ = env.reset(seed=seed)
        frames = []
        best = dict(xy=np.inf, dz=np.inf, max_stage=0, min_xy_grasped=np.inf)
        releases = []  # (t, xy, dz) whenever a grasp ends
        prev_grasp = False
        for t in range(100):
            if a.oracle:
                act = env.oracle_action()
            else:
                with torch.no_grad():
                    act = agent.act(to_agent_obs(obs, torch), t0=t == 0, eval_mode=True)[0].numpy()
            obs, stage, _, trunc, info = env.step(act)
            raw = env._raw_obs
            block, goal = raw["achieved_goal"], raw["desired_goal"]
            xy = float(np.linalg.norm(block[:2] - goal[:2]))
            dz = float(block[2] - goal[2])
            grasp = bool(info["is_grasped"])
            if prev_grasp and not grasp:
                releases.append((t, xy, dz))
            prev_grasp = grasp
            best["max_stage"] = max(best["max_stage"], int(stage))
            best["xy"] = min(best["xy"], xy)
            if grasp:
                best["min_xy_grasped"] = min(best["min_xy_grasped"], xy)
            rows.append(dict(source=name, episode=ep, seed=seed, t=t + 1, stage=int(stage),
                             grasped=int(grasp), success=int(info["success"]),
                             block_x=block[0], block_y=block[1], block_z=block[2],
                             goal_x=goal[0], goal_y=goal[1], goal_z=goal[2],
                             xy_to_goal=xy, dz_to_goal=dz,
                             tip_x=raw["observation"][0], tip_y=raw["observation"][1],
                             tip_z=raw["observation"][2],
                             a_dx=act[0], a_dy=act[1], a_dz=act[2], a_yaw=act[3], a_jaw=act[4]))
            if a.video or a.gui:
                ok = lambda c: (80, 255, 80) if c else (255, 120, 120)
                lines = [
                    (name.replace("dvrk_", "").replace("_runpod", ""), (255, 255, 255)),
                    (f"episode {ep} (seed {seed})   t = {t + 1}/100", (255, 255, 255)),
                    (f"stage {(STAGE_NAMES4 if goal_stage else STAGE_NAMES)[int(stage)]}", (255, 255, 0)),
                    (f"jaw cmd {act[4]:+.2f} ({'close' if act[4] < 0 else 'open'})  grasped={grasp}", (255, 255, 255)),
                    (f"block-goal xy {100 * xy:5.1f} sim-cm (need < {100 * XY_TOL:.1f})", ok(xy < XY_TOL)),
                    (f"block-goal dz {100 * dz:+5.1f} sim-cm (need |dz| < {100 * Z_TOL:.1f})", ok(abs(dz) < Z_TOL)),
                ]
                if a.video:
                    frames.append(overlay(env.render(), obs["rgb_base"] if isinstance(obs, dict) else None, lines))
                if a.gui:
                    time.sleep(1.0 / a.fps)
            if trunc:
                break
        rel = min(releases, key=lambda r: r[1]) if releases else None
        summary.append(dict(
            source=name, episode=ep, seed=seed, max_stage=best["max_stage"],
            success_at_end=int(stage == top),
            min_xy_any_cm=round(100 * best["xy"], 1),
            min_xy_while_grasped_cm=round(100 * best["min_xy_grasped"], 1) if np.isfinite(best["min_xy_grasped"]) else "",
            n_releases=len(releases),
            best_release_xy_cm=round(100 * rel[1], 1) if rel else "",
            best_release_dz_cm=round(100 * rel[2], 1) if rel else "",
            final_xy_cm=round(100 * xy, 1), final_dz_cm=round(100 * dz, 1)))
        print(" ".join(f"{k}={v}" for k, v in summary[-1].items() if k != "source"), flush=True)
        if a.video:
            path = out / f"{name}_ep{ep}_seed{seed}.mp4"
            imageio.mimsave(path, frames, fps=a.fps, macro_block_size=1)
    env.close()
    for fname, data in (("steps.csv", rows), ("summary.csv", summary)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
