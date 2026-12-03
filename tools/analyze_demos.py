"""
Inspect a DEMO3 demo pickle (list of trajectory dicts as written by
common/trajectory_saver.py or tools/convert_ms_demos.py) and report per-demo
stage statistics, post-success behaviour and action ranges. Optionally write
videos with the stage label drawn on each frame (needs RGB observations).

Usage:
  python tools/analyze_demos.py DEMOS.pkl [--json OUT.json] [--videos OUT_DIR --n-videos 2]

Stage label = semi-sparse reward r_t in {0,1,2,3} for StackCube_DEMO3. It is a SUM of indicators:
  (grasped or success) + (A on B or success) + success
so label 1 means either "grasped" or "on B, released, not yet static"; 3 = success.
A row whose reward is NaN is the reset row written by evaluate.py (no action yet).

State-obs layout used for motion analysis (StackCube, obs_mode=state, 48 dims):
  qpos 0:9 (fingers 7,8) | qvel 9:18 | tcp_pose 18:25 | cubeA_pose 25:32 | cubeB_pose 32:39 | ...
"""
import argparse
import json
import pickle
import sys

import numpy as np
import torch


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def runs(labels):
    """Run-length encode a label sequence -> [(label, length), ...]."""
    out = []
    for l in labels:
        if out and out[-1][0] == l:
            out[-1][1] += 1
        else:
            out.append([l, 1])
    return [(int(a), b) for a, b in out]


def state_matrix(traj):
    obs = traj["next_observations"] if "next_observations" in traj else traj["observations"]
    if hasattr(obs[0], "keys"):
        if "state" not in obs[0].keys():
            return None
        obs = [o["state"] for o in obs]
    m = np.stack([to_np(o).reshape(-1) for o in obs])
    return m if m.shape[1] == 48 else None


def analyze(trajs, state_trajs=None):
    report, per_demo = {}, []
    tot = np.zeros(4, dtype=int)
    all_actions = []
    for i, tr in enumerate(trajs):
        r = np.array([float(to_np(x)) for x in tr["rewards"]])
        valid = ~np.isnan(r)
        lab = r[valid].astype(int)
        counts = np.bincount(lab, minlength=4)[:4]
        tot += counts
        succ = np.array([bool(to_np(inf.get("success", False))) for inf in tr["infos"]])
        first_succ = int(np.argmax(succ)) if succ.any() else None
        a = np.stack([to_np(x).reshape(-1) for x in tr["actions"]])
        a = a[~np.isnan(a).any(1)]
        all_actions.append(a)
        seq = runs(lab)
        backwards = sum(1 for (x, _), (y, _) in zip(seq, seq[1:]) if y < x)
        skipped = sorted({x + 1 for (x, _), (y, _) in zip(seq, seq[1:]) if y > x + 1})
        d = dict(
            demo=i,
            length=len(r),
            reset_row=bool((~valid).any()),
            success_last=bool(succ[-1]),
            stage_counts=counts.tolist(),
            stage2_frames=int(counts[2]),
            first_success_frame=first_succ,
            frames_after_success=(len(r) - 1 - first_succ) if first_succ is not None else None,
            success_lost_after_first=(int((~succ[first_succ:]).sum()) if first_succ is not None else None),
            stage_sequence=" -> ".join(f"{s}x{n}" for s, n in seq),
            backward_transitions=backwards,
            skipped_stages=skipped,
        )
        # post-success behaviour from state obs (this file or a parallel state file)
        sm = state_matrix(tr)
        if sm is None and state_trajs is not None and i < len(state_trajs):
            sm = None  # different rollouts; only usable if the same episode
        if sm is not None and first_succ is not None:
            # obs rows are aligned with rewards (both include the reset row if present)
            post = sm[first_succ:]
            tcp, cubeA = post[:, 18:21], post[:, 25:28]
            fingers = post[:, 7:9].sum(1)
            grasped = np.array([bool(to_np(inf.get("is_cubeA_grasped", False))) for inf in tr["infos"][first_succ:]])
            d.update(
                post_tcp_max_disp_cm=float(np.linalg.norm(tcp - tcp[0], axis=1).max() * 100),
                post_tcp_final_disp_cm=float(np.linalg.norm(tcp[-1] - tcp[0]) * 100),
                post_tcp_rise_cm=float((tcp[-1, 2] - tcp[0, 2]) * 100),
                post_cubeA_max_disp_cm=float(np.linalg.norm(cubeA - cubeA[0], axis=1).max() * 100),
                post_gripper_open_m=[float(fingers.min()), float(fingers.max())],
                post_grasped_frac=float(grasped.mean()) if len(grasped) else None,
                post_arm_speed_rad_s=float(np.abs(post[:, 9:16]).mean()),
            )
        per_demo.append(d)
    A = np.concatenate(all_actions)
    report["n_demos"] = len(trajs)
    report["lengths"] = sorted({d["length"] for d in per_demo})
    report["all_success_last"] = all(d["success_last"] for d in per_demo)
    report["stage_counts_total"] = tot.tolist()
    report["demos_visiting_stage2"] = sum(d["stage2_frames"] > 0 for d in per_demo)
    report["stage2_frames_per_visiting_demo"] = [d["stage2_frames"] for d in per_demo if d["stage2_frames"] > 0]
    fs = [d["first_success_frame"] for d in per_demo if d["first_success_frame"] is not None]
    fa = [d["frames_after_success"] for d in per_demo if d["frames_after_success"] is not None]
    report["first_success_frame_min_med_max"] = [int(np.min(fs)), float(np.median(fs)), int(np.max(fs))] if fs else None
    report["frames_after_success_min_med_max"] = [int(np.min(fa)), float(np.median(fa)), int(np.max(fa))] if fa else None
    report["demos_with_backward_transitions"] = sum(d["backward_transitions"] > 0 for d in per_demo)
    report["action_min"] = A.min(0).round(3).tolist()
    report["action_max"] = A.max(0).round(3).tolist()
    report["action_mean_abs"] = np.abs(A).mean(0).round(3).tolist()
    report["action_frac_saturated(|a|>=0.999)"] = (np.abs(A) >= 0.999).mean(0).round(3).tolist()
    return report, per_demo


def write_videos(trajs, out_dir, n):
    import cv2
    import imageio
    import os

    os.makedirs(out_dir, exist_ok=True)
    written = []
    for i, tr in enumerate(trajs[:n]):
        obs = tr["next_observations"]
        if not hasattr(obs[0], "keys"):
            print("no RGB in these demos; skipping videos")
            return written
        frames = []
        for t, (o, r, inf) in enumerate(zip(obs, tr["rewards"], tr["infos"])):
            imgs = [to_np(o[k]) for k in sorted(o.keys()) if str(k).startswith("rgb")]
            imgs = [im.transpose(1, 2, 0) if im.shape[0] in (3, 4) else im for im in imgs]
            img = np.concatenate([im[..., :3] for im in imgs], axis=1).astype(np.uint8)
            img = cv2.resize(img, (img.shape[1] * 3, img.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
            rv = float(to_np(r))
            label = "reset" if np.isnan(rv) else str(int(rv))
            # stage label is a sum of indicators, so show the underlying flags too
            flags = "".join(
                f" {name}" for key, name in
                [("is_cubeA_grasped", "grasped"), ("is_cubeA_on_cubeB", "onB"), ("success", "SUCCESS")]
                if bool(to_np(inf.get(key, False)))
            )
            cv2.putText(img, f"t={t:3d} stage {label}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, flags.strip() or "-", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            frames.append(img)
        p = f"{out_dir}/demo_{i}.mp4"
        imageio.mimsave(p, frames, fps=10)
        written.append(p)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("--videos", default=None)
    ap.add_argument("--n-videos", type=int, default=2)
    ap.add_argument("--json", default=None, help="write the full per-demo report here")
    args = ap.parse_args()
    with open(args.pkl, "rb") as f:
        trajs = pickle.load(f)
    report, per_demo = analyze(trajs)
    print(json.dumps(report, indent=1))
    print("\nper demo:")
    for d in per_demo:
        print(json.dumps(d))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(summary=report, per_demo=per_demo), f, indent=1)
    if args.videos:
        print("videos:", write_videos(trajs, args.videos, args.n_videos))
