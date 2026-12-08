"""
Record SurRoL Peg Transfer demonstrations with SurRoL's scripted waypoint controller, in the
DEMO3 demo format (same layout as the ManiSkill demo pickles):
  list of dicts with keys observations, states, actions, next_observations, rewards, dones, infos
  row 0 is the reset row: reset observation, action = NaN, reward = NaN, done = False
  rows 1..H: observation after the action, its stage label (reward), done = (row == H)
Only episodes that end in success are kept (and the run stops at N kept).
Episode seeds start at --seed0 (default 100000, away from the trainer's random eval seeds).

Usage (from the repo root, env with SurRoL installed):
  python tools/make_surrol_demos.py --obs rgb --n 25 --out demos/surrol-peg-transfer-rgb-25.pkl
"""
import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo3"))
from envs.tasks.surrol_stages import SurrolPegTransfer  # noqa: E402


def to_t(obs):
    if isinstance(obs, dict):
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in obs.items()}
    return torch.from_numpy(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", choices=("rgb", "state"), default="rgb")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--goal-stage", action="store_true", help="4-stage labels (task surrol-peg-transfer-semi4)")
    ap.add_argument("--goal-in-state", action="store_true",
                    help="rgb: goal peg xyz in the state vector (task surrol-peg-transfer-semi4g)")
    ap.add_argument("--simple-scene", action="store_true",
                    help="one block, two pegs, close camera (task surrol-peg-transfer-simple4)")
    a = ap.parse_args()

    env = SurrolPegTransfer(obs=a.obs, image_size=a.image_size, horizon=a.horizon,
                            goal_stage=a.goal_stage, goal_in_state=a.goal_in_state,
                            simple_scene=a.simple_scene)
    nan_act = torch.full(env.action_space.shape, float("nan"))
    trajs, tried, seed = [], 0, a.seed0
    while len(trajs) < a.n:
        obs, info = env.reset(seed=seed)
        tr = dict(observations=[], states=[], actions=[nan_act.clone()], next_observations=[to_t(obs)],
                  rewards=[torch.tensor(float("nan"))], dones=[torch.tensor(False)], infos=[{}])
        done = False
        while not done:
            act = env.oracle_action()
            obs, r, _, done, info = env.step(act)
            tr["actions"].append(torch.from_numpy(act))
            tr["next_observations"].append(to_t(obs))
            tr["rewards"].append(torch.tensor(r, dtype=torch.float32))
            tr["dones"].append(torch.tensor(done))
            tr["infos"].append({k: torch.tensor(v) for k, v in info.items()})
        tried += 1
        labels = [int(x) for x in tr["rewards"][1:]]
        ok = bool(info["success"])
        print(f"seed {seed}: success={ok} first(1..{env.n_stages})="
              f"{[labels.index(s) + 1 if s in labels else None for s in range(1, env.n_stages + 1)]}", flush=True)
        if ok:
            tr["seed"] = seed
            trajs.append(tr)
        seed += 1
    env.close()

    rows = Counter(int(x) for t in trajs for x in t["rewards"][1:])
    tot = sum(rows.values())
    print(f"kept {len(trajs)}/{tried} episodes; label share of rows "
          + " ".join(f"{s}:{100 * rows[s] / tot:.1f}%" for s in range(env.n_stages + 1)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(trajs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
