"""
Per-seed spread of the pre-registered metrics on eval.csv files, up to a step budget.

  steps_to_50   first eval step where the trailing 3-eval moving average of success is >= 50%
  success_300k  success of the last eval at or before the budget (32 episodes)
  auc           mean success over 0..budget (trapezoid on a 5k grid, linear interpolation)

Usage (repo root): python tools/baseline_spread.py OUT_TXT NAME=EVAL_CSV@MACHINE [...] [--budget 300000]
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("runs", nargs="+")
ap.add_argument("--budget", type=int, default=300_000)
a = ap.parse_args()
B = a.budget; grid = np.arange(0, B + 1, 5000)
rows = []
for spec in a.runs:
    name, rest = spec.split("=", 1); path, machine = rest.split("@", 1)
    e = pd.read_csv(path); e = e[e.step <= B + 100].reset_index(drop=True)
    s = e.episode_success.values
    ma3 = pd.Series(s).rolling(3, min_periods=3).mean().values
    hit = np.nonzero(ma3 >= 0.5)[0]
    rows.append(dict(seed=name, machine=machine, last_eval_step=int(e.step.iloc[-1]),
                     steps_to_50=int(e.step[hit[0]]) if len(hit) else np.nan,
                     success_300k=s[-1], auc=np.trapezoid(np.interp(grid, e.step, s), grid) / B))
m = pd.DataFrame(rows).set_index("seed")
L = [f"Baseline (uniform) spread, budget {B:,} env steps, 32-episode evals every ~5k steps", "",
     f"{'seed':8s} {'machine':28s} {'steps to 50% (3-eval MA)':>25s} {'success @300k':>14s} {'AUC 0-300k':>11s}"]
for sd, r in m.iterrows():
    L.append(f"{sd:8s} {r.machine:28s} {r.steps_to_50 / 1e3:24.0f}k {r.success_300k:14.1%} {r.auc:11.1%}"
             + ("" if r.last_eval_step >= B - 100 else f"  (last eval {r.last_eval_step:,})"))
for nm, f in [("mean", np.mean), ("min", np.min), ("max", np.max)]:
    L.append(f"{nm:8s} {'':28s} {f(m.steps_to_50) / 1e3:24.0f}k {f(m.success_300k):14.1%} {f(m.auc):11.1%}")
L.append(f"{'sd':8s} {'':28s} {m.steps_to_50.std() / 1e3:24.0f}k {m.success_300k.std():14.1%} {m.auc.std():11.1%}")
open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
m.to_csv(a.out.replace(".txt", ".csv"), float_format="%.4f")
