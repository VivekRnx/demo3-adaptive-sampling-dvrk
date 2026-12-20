"""
Record a video of the dVRK Peg Transfer task (SurRoL, PyBullet) with the stage labels DEMO3 learns from.

The arm is driven by SurRoL's scripted waypoint controller, the same oracle that recorded the 25
demonstrations (tools/make_surrol_demos.py). Each frame shows the current stage label and, in a side
panel, the 128 x 128 image the agent receives (obs=rgb). The main view is the task's own camera rendered
at video resolution. No trained checkpoint or PyTorch needed.

  python tools/record_dvrk_video.py --out assets/dvrk/peg_transfer          # writes .mp4 and .gif
  python tools/record_dvrk_video.py --episodes 5 --seed0 100000

Needs SurRoL (conda env demo3-dvrk, or any Python with SurRoL, gymnasium, opencv and imageio).
Scenes: simple4 (default) = surrol-peg-transfer-simple4: one red block, its start peg and the green goal
        peg, close square camera (the task of the final sampler series);
        full = surrol-peg-transfer-semi4: SurRoL's full board (12 pegs, 4 blocks).
"""
import argparse
import importlib.util
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

REPO = Path(__file__).resolve().parents[1]
# load the task module directly: demo3/envs/__init__.py imports the trainer stack (PyTorch etc.)
_spec = importlib.util.spec_from_file_location("surrol_stages", REPO / "demo3/envs/tasks/surrol_stages.py")
surrol_stages = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(surrol_stages)

SCENES = {
    "full": dict(kw=dict(goal_stage=True), title="full scene (surrol-peg-transfer-semi4)"),
    "simple4": dict(kw=dict(goal_stage=True, goal_in_state=True, simple_scene=True),
                    title="simplified scene (surrol-peg-transfer-simple4)"),
}
STAGES = ["reaching", "grasped", "lifted", "above goal peg", "placed (success)"]
COLORS = [(200, 200, 200), (255, 200, 60), (255, 140, 0), (80, 170, 255), (60, 220, 90)]  # RGB
W, H, TOP, SCENE_W, SCENE_H = 1280, 784, 60, 960, 720  # output frame; scene area on the left, panel on the right


def put(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def camera_frame(env):
    """The task's own camera (same view and field of view as the agent's), rendered at video resolution."""
    import pybullet as p
    task = env._task
    square = env._image_size and hasattr(task, "RENDER_SIZE")  # simple4: square camera
    w, h = (SCENE_H, SCENE_H) if square else (SCENE_W, SCENE_H)
    task._render_callback("rgb_array")
    _, _, px, _, _ = p.getCameraImage(w, h, viewMatrix=task._view_matrix, projectionMatrix=task._proj_matrix,
                                      shadow=1, lightDirection=(10, 0, 10), renderer=p.ER_BULLET_HARDWARE_OPENGL)
    return np.reshape(np.asarray(px, dtype=np.uint8), (h, w, 4))[..., :3]


def compose(frame, agent_view, title, episode, t, stage, best):
    out = np.full((H, W, 3), 22, np.uint8)
    h, w = frame.shape[:2]
    x0 = (SCENE_W - w) // 2
    out[TOP:TOP + h, x0:x0 + w] = frame
    put(out, "dVRK Peg Transfer  |  SurRoL simulated da Vinci PSM  |  " + title, (20, 40), 0.75, (255, 255, 255), 2)
    px = SCENE_W + 32  # right panel
    put(out, "agent input (128 x 128)", (px, TOP + 28), 0.6, (220, 220, 220))
    out[TOP + 40:TOP + 296, px:px + 256] = cv2.resize(agent_view, (256, 256), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(out, (px - 1, TOP + 39), (px + 256, TOP + 296), (120, 120, 120), 1)
    put(out, "DEMO3 stage label", (px, TOP + 344), 0.6, (220, 220, 220))
    for k, name in enumerate(STAGES):
        y = TOP + 384 + 40 * k
        reached = k <= best
        col = COLORS[k] if reached else (90, 90, 90)
        cv2.circle(out, (px + 10, y - 6), 9, col, -1 if reached else 2, cv2.LINE_AA)
        put(out, f"{k}  {name}", (px + 30, y), 0.62, col if reached else (130, 130, 130), 2 if k == stage else 1)
        if k == stage:
            cv2.rectangle(out, (px - 8, y - 26), (W - 16, y + 12), COLORS[k], 2)
    put(out, f"episode {episode}   step {t:3d} / 100", (px, H - 64), 0.6, (220, 220, 220))
    put(out, "policy: scripted expert (demo source)", (px, H - 32), 0.55, (170, 170, 170))
    return out


def record(scene, episodes, seed0, hold):
    cfg = SCENES[scene]
    env = surrol_stages.SurrolPegTransfer(obs="rgb", image_size=128, horizon=100, **cfg["kw"])
    frames, results = [], []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed0 + e)
        stage, best = 0, 0
        frames.append(compose(camera_frame(env), obs["rgb_base"].transpose(1, 2, 0), cfg["title"], e + 1, 0, 0, 0))
        for t in range(1, env.max_episode_steps + 1):
            obs, r, _, trunc, info = env.step(env.oracle_action())
            stage, best = int(r), max(best, int(r))
            frames.append(compose(camera_frame(env), obs["rgb_base"].transpose(1, 2, 0), cfg["title"], e + 1, t, stage,
                                  best))
            if info["success"] or trunc:
                break
        frames += [frames[-1]] * hold  # pause on the final frame
        results.append((seed0 + e, t, best, info["success"]))
        print(f"{scene} seed {seed0 + e}: {t} steps, max stage {best}, success {info['success']}")
    env.close()
    return frames, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "assets/dvrk/peg_transfer"), help="output path without extension")
    ap.add_argument("--scenes", nargs="+", default=["simple4"], choices=list(SCENES))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--gif-width", type=int, default=640)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for sc in args.scenes:
        f, _ = record(sc, args.episodes, args.seed0, hold=args.fps)
        frames += f
    imageio.mimwrite(f"{out}.mp4", frames, fps=args.fps, codec="libx264", quality=8,
                     macro_block_size=16, pixelformat="yuv420p")
    gw = args.gif_width
    small = [cv2.resize(fr, (gw, gw * H // W), interpolation=cv2.INTER_AREA) for fr in frames]
    imageio.mimwrite(f"{out}.gif", small, duration=1000 / args.fps, loop=0)
    print(f"wrote {out}.mp4 and {out}.gif ({len(frames)} frames)")


if __name__ == "__main__":
    main()
