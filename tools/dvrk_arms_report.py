"""
Pre-registered comparison for the dVRK sampler arms (experiments/arms_dvrk/README.md).

  python tools/dvrk_arms_report.py RUNS_DIR OUT_DIR
reads RUNS_DIR/dvrk_<sampler>_seed<n>_runpod/eval.csv for both arms, seeds 1-5, and writes
OUT_DIR/arm_metrics.csv (one row per run) and OUT_DIR/summary.md.

Metrics (0-300k env steps): steps to 50% (first eval where the trailing 3-eval moving average of
success is >= 50%; "> 300k" if never), AUC of success on a 5k grid (trapezoid, normalised to
0..1), success at 300k (last eval). Secondary: last-5-eval mean of success and of each stage's
reach rate. Per arm: mean and 95% percentile bootstrap CI over seeds (10,000 resamples);
fixed - uniform: same CI with each arm resampled independently. No significance claims.
"""
import csv
import sys
from pathlib import Path

import numpy as np

B, GRID = 300_000, np.arange(0, 300_001, 5000)
ARMS, SEEDS = ("uniform", "fixed"), range(1, 6)
rng = np.random.default_rng(0)


def metrics(path):
    rows = list(csv.DictReader(open(path)))
    step = np.array([float(r["step"]) for r in rows])
    keep = step <= B + 100
    step = step[keep]
    succ = np.array([float(r["episode_success"]) for r in rows])[keep]
    ma3 = np.convolve(succ, np.ones(3) / 3, mode="valid")
    hit = np.nonzero(ma3 >= 0.5)[0]
    m = dict(
        steps_to_50=float(step[hit[0] + 2]) if len(hit) else np.nan,
        auc=float(np.trapezoid(np.interp(GRID, step, succ), GRID) / B),
        success_300k=float(succ[-1]),
        last5_success=float(succ[-5:].mean()),
        max_eval_success=float(succ.max()),
        last_step=int(step[-1]),
    )
    for k in (1, 2, 3):
        v = np.array([float(r[f"stage_{k}_success"]) for r in rows])[keep]
        m[f"last5_stage{k}"] = float(v[-5:].mean())
    return m


def boot(x, n=10_000):
    x = np.asarray(x, float)
    return np.percentile(rng.choice(x, (n, len(x))).mean(1), [2.5, 97.5])


def boot_diff(a, b, n=10_000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(b, (n, len(b))).mean(1) - rng.choice(a, (n, len(a))).mean(1)
    return np.percentile(d, [2.5, 97.5])


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for arm in ARMS:
        for s in SEEDS:
            p = runs / f"dvrk_{arm}_seed{s}_runpod" / "eval.csv"
            if p.exists():
                table[(arm, s)] = metrics(p)
    keys = list(next(iter(table.values())))
    with open(out / "arm_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + keys)
        for (arm, s), m in sorted(table.items()):
            w.writerow([arm, s] + [m[k] for k in keys])

    L = ["# dVRK Peg Transfer: uniform vs fixed, pre-registered metrics", "",
         f"Runs: {', '.join(f'{a} {sum(1 for (x, _) in table if x == a)} seeds' for a in ARMS)}. "
         "32 eval episodes every ~5k env steps, 0-300k.", ""]
    never = {a: sum(np.isnan(table[(a, s)]["steps_to_50"]) for s in SEEDS if (a, s) in table) for a in ARMS}
    L += ["## Steps to 50% (3-eval moving average)", ""]
    for a in ARMS:
        n = sum(1 for (x, _) in table if x == a)
        L.append(f"- {a}: {never[a]} of {n} runs never reach 50% by 300k (reported as > 300k).")
    L += ["", "## Per-arm mean [95% bootstrap CI] and fixed - uniform", "",
          "| metric | uniform | fixed | fixed - uniform |", "|---|---|---|---|"]
    for k in ("auc", "success_300k", "last5_success", "max_eval_success",
              "last5_stage1", "last5_stage2", "last5_stage3"):
        v = {a: [table[(a, s)][k] for s in SEEDS if (a, s) in table] for a in ARMS}
        cells = []
        for a in ARMS:
            lo, hi = boot(v[a])
            cells.append(f"{100 * np.mean(v[a]):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]")
        lo, hi = boot_diff(v["uniform"], v["fixed"])
        d = np.mean(v["fixed"]) - np.mean(v["uniform"])
        L.append(f"| {k} | {cells[0]} | {cells[1]} | {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    L += ["", "stage1 = grasped, stage2 = grasped and lifted, stage3 = placed (success), each the share of",
          "eval episodes that reached the stage, averaged over the last 5 evals (~280-300k).", "",
          "## Per run", "", "| arm | seed | AUC | success 300k | best eval | grasp | lift | place |",
          "|---|---|---|---|---|---|---|---|"]
    for (a, s), m in sorted(table.items()):
        L.append(f"| {a} | {s} | {100 * m['auc']:.2f}% | {100 * m['success_300k']:.1f}% | "
                 f"{100 * m['max_eval_success']:.1f}% | {100 * m['last5_stage1']:.0f}% | "
                 f"{100 * m['last5_stage2']:.0f}% | {100 * m['last5_stage3']:.1f}% |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
