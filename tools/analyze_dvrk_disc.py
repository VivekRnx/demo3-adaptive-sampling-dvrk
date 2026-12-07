"""
What does the learned dense reward say along the scripted demos? For a trained dVRK run, encode
every demo row with the agent's encoder and evaluate the stage discriminators, then relate the
stage-2 (lifted) discriminator to the block's horizontal distance from the goal peg.

If tanh(D2) does not rise as the demo carries the block toward the goal, the dense reward gives
the agent no direction while it holds the block, and "lift and hold" is as good as transporting.

  python tools/analyze_dvrk_disc.py --run ~/Documents/demo3/runs/dvrk_uniform_seed2_runpod [--step 300000]
Diagnostic only; writes <run>/disc_on_demos.csv.
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo3"))
sys.path.insert(0, str(REPO / "tools"))
DEMOS = Path.home() / "Documents/demo3/demos/surrol"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=300000)
    a = ap.parse_args()
    import torch
    from types import SimpleNamespace
    from tensordict.tensordict import TensorDict
    from inspect_surrol_rollouts import load_agent
    from common.discriminator import Discriminator

    agent, _ = load_agent(a.run, a.step)
    cfg = agent.cfg
    obs_mode = cfg.obs
    ns = 4 if cfg.task.endswith(("semi4", "semi4g", "simple4")) else 3
    pre = "peg-transfer" + {"semi": "", "semi4": "4", "semi4g": "4g", "simple4": "-simple4"}[cfg.task.removeprefix("surrol-peg-transfer-")]
    disc = Discriminator(SimpleNamespace(unwrapped=SimpleNamespace(n_stages=ns)), cfg.discriminator,
                         state_shape=(cfg.latent_dim,))
    sd = torch.load(Path(a.run) / "models" / f"disc_{a.step}.pt")["discriminator"]
    disc.load_state_dict(sd)
    disc.eval()

    state = pickle.load(open(DEMOS / f"{pre}-state-25.pkl", "rb"))
    other = pickle.load(open(DEMOS / f"{pre}-{obs_mode}-25.pkl", "rb")) if obs_mode == "rgb" else state
    by_seed = {t["seed"]: t for t in other}
    rows = []
    for ts in state:
        to = by_seed[ts["seed"]]
        S = torch.stack(ts["next_observations"]).numpy()  # 22 = 19 obs + 3 goal
        lab = torch.stack(ts["rewards"]).numpy()
        if obs_mode == "rgb":
            obs = TensorDict({k: torch.stack([o[k] for o in to["next_observations"]]) for k in ("state", "rgb_base")},
                             batch_size=len(S))
        else:
            obs = torch.stack(to["next_observations"]).float()
        with torch.no_grad():
            z = agent.model.encode(obs.to(agent.device), None)
            d = torch.cat([torch.tanh(disc(z, i)) for i in range(ns)], dim=-1).cpu().numpy()
        for t in range(1, len(S)):  # row 0 is the reset row (no label)
            block, goal = S[t, 7:10], S[t, 19:22]
            rows.append(dict(seed=ts["seed"], t=t, stage=int(lab[t]),
                             xy=float(np.linalg.norm(block[:2] - goal[:2])), dz=float(block[2] - goal[2]),
                             **{f"d{i}": d[t, i] for i in range(ns)}))
    with open(Path(a.run) / "disc_on_demos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"run {Path(a.run).name}  step {a.step}  obs {obs_mode}")
    for s in range(ns + 1):
        r = [x for x in rows if x["stage"] == s]
        if r:
            print(f"  stage {s}: n={len(r):4d}" + "".join(
                f"  tanh(D{i}) {np.mean([x[f'd{i}'] for x in r]):+.2f}" for i in range(ns)))
    r2 = [x for x in rows if x["stage"] == 2]
    xy, d2 = np.array([x["xy"] for x in r2]), np.array([x["d2"] for x in r2])
    print(f"  stage-2 rows: corr(tanh D2, xy to goal) = {np.corrcoef(xy, d2)[0, 1]:+.2f}"
          f"  (negative = reward rises toward the goal);  tanh D2 range {d2.min():+.2f}..{d2.max():+.2f}")
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, 1)):
        m = (xy >= lo) & (xy < hi)
        if m.any():
            print(f"    xy {100 * lo:4.0f}-{100 * hi:3.0f} sim-cm: n={m.sum():4d}  mean tanh D2 {d2[m].mean():+.2f}")


if __name__ == "__main__":
    main()
