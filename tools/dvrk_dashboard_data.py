"""
Flatten the dVRK results into the small CSVs the results dashboard draws.

  python tools/dvrk_dashboard_data.py    # writes results/dvrk/dashboard/*.csv

evals.csv      one row per eval: run, group (arm | follow-up | simple4), obs, task, seed, step, success and
               stage reach rates (grasp, lift, over_goal (4-stage tasks only), placed).
               group simple4 = the simplified-scene series (uniform / fixed / adaptive, 5 seeds each),
               run "simple4 <sampler> seed <n>".
simple4_runs.csv  per simple4 run: sampler, seed, machine, last-5-eval means and AUC (from
               results/dvrk/simple4/aggregate/arm_metrics.csv).
disc_bins.csv  mean tanh(D2) on lifted demo states by the block's distance from the goal, per run.
closest.csv    per rolled-out episode: closest block-goal distance while held, and success.
"""
import csv
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results" / "dvrk"
OUT = R / "dashboard"
BINS = ((0, 5), (5, 15), (15, 30), (30, 100))  # sim-cm


def rd(p):
    return list(csv.DictReader(open(p)))


def follow_ups():
    """(run label, dir, obs, task, seed) for each follow-up run present."""
    f = R / "followup"
    for d in sorted(f.glob("*")) if f.exists() else []:
        if not (d / "eval.csv").exists() or d.name.startswith("simple4"):
            continue  # the simple4 seed-1 run is part of the simple4 series below
        four = d.name.startswith("semi4")
        seed = int(d.name.split("seed")[1].split("_")[0])
        task = "4-stage + goal" if d.name.startswith("semi4g") else "4-stage" if four else "3-stage"
        obs = "rgb" if "_rgb_" in d.name else "state"
        yield f"{obs} {task} seed {seed}", d, obs, task, seed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = []
    runs = [(f"rgb {a} seed {s}", R / a / f"seed{s}_runpod", "rgb", "3-stage", s, a)
            for a in ("uniform", "fixed") for s in range(1, 6)]
    runs += [(n, d, o, t, s, "follow-up") for n, d, o, t, s in follow_ups()]
    for a in ("uniform", "fixed", "adaptive"):
        for d in sorted((R / "simple4" / a).glob("seed*")):
            s = int(d.name.split("seed")[1].split("_")[0])
            runs.append((f"simple4 {a} seed {s}", d, "rgb", "simple scene, 4-stage", s, "simple4"))
    for name, d, obs, task, seed, group in runs:
        for r in rd(d / "eval.csv"):
            four = "stage_4_success" in r
            ev.append(dict(run=name, group=group, obs=obs, task=task, seed=seed,
                           step=int(float(r["step"])),
                           success=float(r["episode_success"]),
                           grasp=float(r["stage_1_success"]), lift=float(r["stage_2_success"]),
                           over_goal=float(r["stage_3_success"]) if four else "",
                           placed=float(r["episode_success"])))
    with open(OUT / "evals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev[0]))
        w.writeheader()
        w.writerows(ev)

    db = []
    srcs = [(f"rgb {a} seed {s}", R / "diagnosis" / f"disc_on_demos_{a}_seed{s}.csv")
            for a in ("uniform", "fixed") for s in range(1, 6)]
    srcs += [(n, d / "disc_on_demos_300k.csv") for n, d, *_ in follow_ups()
             if (d / "disc_on_demos_300k.csv").exists()]
    for name, p in srcs:
        rows = rd(p)
        lifted = max(int(r["stage"]) for r in rows) - 1  # the stage before success
        rows = [r for r in rows if int(r["stage"]) == 2] if lifted >= 2 else []
        xy = np.array([100 * float(r["xy"]) for r in rows])
        d2 = np.array([float(r["d2"]) for r in rows])
        for lo, hi in BINS:
            m = (xy >= lo) & (xy < hi)
            if m.any():
                db.append(dict(run=name, bin=f"{lo}-{hi}", bin_lo=lo, n=int(m.sum()),
                               mean_tanh_d2=round(float(d2[m].mean()), 3)))
    with open(OUT / "disc_bins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(db[0]))
        w.writeheader()
        w.writerows(db)

    cl = []
    srcs = [("scripted oracle", R / "diagnosis" / "rollouts_oracle_summary.csv"),
            ("rgb uniform seed 2, 300k", R / "diagnosis" / "rollouts_dvrk_uniform_seed2_runpod_summary.csv"),
            ("rgb fixed seed 4, 300k", R / "diagnosis" / "rollouts_dvrk_fixed_seed4_runpod_summary.csv")]
    for n, d, *_ in follow_ups():
        for p in sorted(d.glob("rollouts_*k_summary.csv")):
            srcs.append((f"{n}, {p.name.split('_')[1]}", p))
    for name, p in srcs:
        for r in rd(p):
            v = r["min_xy_while_grasped_cm"]
            cl.append(dict(policy=name, episode=int(r["episode"]), seed=int(r["seed"]),
                           closest_held_cm=float(v) if v else "", success=int(r["success_at_end"])))
    with open(OUT / "closest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cl[0]))
        w.writeheader()
        w.writerows(cl)
    am = R / "simple4" / "aggregate" / "arm_metrics.csv"
    if am.exists():
        keep = ("sampler", "seed", "machine", "last5_success", "auc", "success_300k", "max_eval_success",
                "last5_stage1", "last5_stage2", "last5_stage3")
        with open(OUT / "simple4_runs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sampler", "seed", "machine", "placed_last5", "placed_auc", "placed_300k", "placed_best",
                        "grasp_last5", "lift_last5", "over_goal_last5"])
            for r in rd(am):
                w.writerow([r[k] if k in ("sampler", "seed", "machine") else round(float(r[k]), 4) for k in keep])
    print(f"wrote {OUT}: {len(ev)} eval rows, {len(db)} disc bins, {len(cl)} episodes")


if __name__ == "__main__":
    main()
