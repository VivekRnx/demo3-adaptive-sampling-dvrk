"""CPU tests for the SurRoL dVRK Peg Transfer task (envs/surrol.py, envs/tasks/surrol_stages.py)
and for storage/stage_sampler.py on its demos. Needs SurRoL installed (conda env demo3-dvrk).
Usage (from the worktree root):
    CUDA_VISIBLE_DEVICES="" python tests/test_surrol_peg_transfer.py

1. Demo stage labels: every demo goes 0 -> 1 -> 2 -> 3 one step at a time, ends in success,
   and the label agrees with the info flags (is_grasped / is_lifted / success). The only drop
   allowed is 2 -> 0 -> 3: released above the goal peg, block still falling for one step
   (2 of the 25 demos, seeds 100009 and 100011).
2. The sampler checks of test_stage_sampler.py (chunk histogram, 10k-sample histogram vs w,
   no episode crossing, natural-weight equivalence, adaptive math) on the SurRoL demos.
3. The vectorized env as train.py builds it: spaces, n_stages, reward_mode, step/reset shapes,
   and a scripted episode in a single env that reaches success with labels matching the demos.
"""
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import _common  # noqa: E402

DEMO_DIR = os.path.expandvars("$HOME/Documents/demo3/demos/surrol")
_common.DEMOS.update(rgb=f"{DEMO_DIR}/peg-transfer-rgb-25.pkl", state=f"{DEMO_DIR}/peg-transfer-state-25.pkl")
import test_stage_sampler as T  # noqa: E402  (reuses its checks; imports demo3/ from this worktree)

check = T.check
# Label counts over the 25 demos (rows 1..100 of each), pinned from the recorded pickles
EXPECT_LABELS = [493, 25, 368, 1614]


def test_demo_labels(path):
    trajs = pickle.load(open(path, "rb"))
    ok_order = ok_end = ok_flags = True
    tr_falls = []
    for tr in trajs:
        lab = [int(r) for r in tr["rewards"][1:]]
        steps = list(zip(lab, lab[1:]))
        ok_order &= lab[0] in (0, 1) and all(
            b - a in (0, 1) or ((a, b) == (2, 0) and lab[i + 2] == 3) or ((a, b) == (0, 3) and lab[i - 1] == 2)
            for i, (a, b) in enumerate(steps))
        n_fall = sum((a, b) == (2, 0) for a, b in steps)
        tr_falls.append(n_fall)
        ok_end &= lab[-1] == 3 and bool(tr["infos"][-1]["success"])
        for l, inf in zip(lab, tr["infos"][1:]):
            want = 3 if inf["success"] else 2 if inf["is_lifted"] else int(bool(inf["is_grasped"]))
            ok_flags &= want == l
        ok_order &= np.isnan(float(tr["rewards"][0])) and torch.isnan(tr["actions"][0]).all()
    name = os.path.basename(path)
    check(f"{name}: {len(trajs)} demos, labels rise 0->1->2->3 one step at a time, reset row NaN",
          ok_order and len(trajs) == 25)
    check(f"{name}: one-row 2->0->3 release transient in exactly 2 demos",
          sorted(tr_falls)[-3:] == [0, 1, 1] and sum(tr_falls) == 2, f"{sum(tr_falls)}")
    check(f"{name}: every demo ends in stage 3 with info success", ok_end)
    check(f"{name}: label == stage from info flags on every row", ok_flags)


def test_vector_env():
    from omegaconf import OmegaConf

    from envs import make_env

    cfg = OmegaConf.create(dict(
        task="surrol-peg-transfer-semi", obs="rgb", num_envs=2, seed=1, max_bc_steps="from-env",
        surrol=dict(max_episode_steps=100, action_penalty=False, max_bc_steps=3e4,
                    camera=dict(image_size=128))))
    env = make_env(cfg)
    u = env.unwrapped
    check("make_env: n_stages 3, semi_sparse, 2 envs, horizon 100",
          (u.n_stages, u.reward_mode, env.num_envs, env.max_episode_steps) == (3, "semi_sparse", 2, 100))
    check("make_env: obs_shape state (7,), rgb_base (3,128,128); action_dim 5",
          cfg.obs_shape == {"state": (7,), "rgb_base": (3, 128, 128)} and cfg.action_dim == 5
          and cfg.max_bc_steps == 30000, f"{cfg.obs_shape} {cfg.action_dim} {cfg.max_bc_steps}")
    obs = env.reset(seed=5)
    o2, r, d, info = env.step(env.rand_act())
    check("step: rgb uint8 (2,3,128,128), state f32 (2,7), reward/done (2,), info success bool (2,)",
          obs["rgb_base"].shape == (2, 3, 128, 128) and o2["rgb_base"].dtype == torch.uint8
          and o2["state"].shape == (2, 7) and o2["state"].dtype == torch.float32
          and r.shape == (2,) and d.shape == (2,) and info["success"].dtype == torch.bool
          and info["success"].shape == (2,) and "is_grasped" in info.keys())
    n = 1
    while not d.any():
        o2, r, d, info = env.step(env.rand_act())
        n += 1
    check("done after exactly 100 steps, in every env at once", n == 100 and bool(d.all()), f"{n}")
    env.env.close()

    # one scripted episode in a single env: same layout seed as demo 0 -> same labels
    from envs.tasks.surrol_stages import SurrolPegTransfer

    demo = pickle.load(open(_common.DEMOS["state"], "rb"))
    tr = next(t for t in demo if t["seed"] == 100000)
    e = SurrolPegTransfer(obs="state", horizon=100)
    e.reset(seed=100000)
    lab = []
    for _ in range(100):
        _, r1, _, _, inf = e.step(e.oracle_action())
        lab.append(int(r1))
    e.close()
    check("scripted episode replays demo seed 100000 exactly (labels)",
          lab == [int(x) for x in tr["rewards"][1:]] and inf["success"])


def test_goal_in_state():
    """Task surrol-peg-transfer-semi4g: rgb "state" = the 7 robot floats + goal peg xyz, and its demos
    equal the semi4 rgb demos except for those 3 floats (same seeds, actions, labels, images)."""
    from omegaconf import OmegaConf

    from envs import make_env

    cfg = OmegaConf.create(dict(
        task="surrol-peg-transfer-semi4g", obs="rgb", num_envs=2, seed=1, max_bc_steps="from-env",
        surrol=dict(max_episode_steps=100, action_penalty=False, max_bc_steps=3e4,
                    camera=dict(image_size=128))))
    env = make_env(cfg)
    obs = env.reset(seed=5)
    o2, *_ = env.step(env.rand_act())
    goal = env.unwrapped.env.get_attr("_raw_obs")  # unwrapped = SurrolVectorized, .env = AsyncVectorEnv
    check("semi4g: n_stages 4, obs_shape state (10,), step state (2,10)",
          env.unwrapped.n_stages == 4 and cfg.obs_shape["state"] == (10,) and o2["state"].shape == (2, 10))
    check("semi4g: state[7:] is the goal and stays fixed within the episode",
          torch.equal(obs["state"][:, 7:], o2["state"][:, 7:])
          and np.allclose(o2["state"][:, 7:].numpy(), [g["desired_goal"] for g in goal]))
    env.env.close()

    new = pickle.load(open(f"{DEMO_DIR}/peg-transfer4g-rgb-25.pkl", "rb"))
    old = pickle.load(open(f"{DEMO_DIR}/peg-transfer4-rgb-25.pkl", "rb"))
    same = len(new) == len(old) == 25 and all(
        a["seed"] == b["seed"]
        and torch.equal(torch.stack(a["rewards"][1:]), torch.stack(b["rewards"][1:]))
        and torch.equal(torch.stack(a["actions"][1:]), torch.stack(b["actions"][1:]))
        and all(torch.equal(x["state"][:7], y["state"]) and torch.equal(x["rgb_base"], y["rgb_base"])
                and x["state"].shape == (10,)
                for x, y in zip(a["next_observations"], b["next_observations"]))
        for a, b in zip(new, old))
    check("semi4g demos == semi4 rgb demos + 3 goal floats (seeds, actions, labels, images)", same)


def test_simple_scene():
    """Task surrol-peg-transfer-simple4: one block, only the start and goal pegs visible and solid,
    4 stages, goal xyz in "state", and 25 demos that each pass through stages 1..4 and end placed."""
    import pybullet as p
    from omegaconf import OmegaConf

    from envs import make_env
    from envs.tasks.surrol_stages import SurrolPegTransfer

    cfg = OmegaConf.create(dict(
        task="surrol-peg-transfer-simple4", obs="rgb", num_envs=2, seed=1, max_bc_steps="from-env",
        surrol=dict(max_episode_steps=100, action_penalty=False, max_bc_steps=3e4,
                    camera=dict(image_size=128))))
    env = make_env(cfg)
    obs = env.reset(seed=5)
    o2, *_ = env.step(env.rand_act())
    check("simple4: n_stages 4, state (2,10), rgb (2,3,128,128)",
          env.unwrapped.n_stages == 4 and o2["state"].shape == (2, 10) and o2["rgb_base"].shape == (2, 3, 128, 128))
    env.env.close()

    e = SurrolPegTransfer(obs="rgb", goal_stage=True, goal_in_state=True, simple_scene=True)
    e.reset(seed=100000)
    t = e._task
    board = t.obj_ids["fixed"][1]
    keep = {int(t._pegs[0]), int(t._pegs[6])}
    # a vertical ray onto each peg's top hits the board's peg link only where collision is kept
    from surrol.utils.pybullet_utils import get_link_pose
    solid = set()
    for i in range(12):
        x, y, z = get_link_pose(board, i)[0]
        hit = p.rayTest((x, y, z + 0.5), (x, y, z - 0.05))[0]
        if hit[0] == board and hit[1] == i:
            solid.add(i)
    img = e.render().astype(int)
    green = int(((img[..., 1] > 150) & (img[..., 0] < 80) & (img[..., 2] < 100)).sum())
    check("simple4: one block; only start + goal pegs solid; green goal peg in the image",
          len(t._blocks) == 1 and solid == keep and green > 20, f"solid {solid} keep {keep} green px {green}")
    e.close()

    demo = pickle.load(open(f"{DEMO_DIR}/peg-transfer-simple4-rgb-25.pkl", "rb"))
    ok = len(demo) == 25 and all(
        {int(x) for x in t["rewards"][1:]} >= {1, 2, 3, 4} and int(t["rewards"][-1]) == 4
        and bool(t["infos"][-1]["success"]) and t["next_observations"][0]["state"].shape == (10,)
        for t in demo)
    check("simple4 demos: 25, each reaches stages 1..4 and ends placed (label 4, success)", ok)


if __name__ == "__main__":
    for d in ("state", "rgb"):
        test_demo_labels(_common.DEMOS[d])
    T.test_relabel()
    T.test_chunk_histogram("state", EXPECT_LABELS)
    buf = T.test_chunk_histogram("rgb", EXPECT_LABELS)
    T.test_histogram_matches_w(buf)
    T.test_no_crossing(buf)
    T.test_natural_equivalence()
    T.test_adaptive_and_warmup(buf)
    test_vector_env()
    test_goal_in_state()
    test_simple_scene()
    n_fail = sum(not ok for _, ok in T.RESULTS)
    print(f"\n{len(T.RESULTS) - n_fail}/{len(T.RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)
