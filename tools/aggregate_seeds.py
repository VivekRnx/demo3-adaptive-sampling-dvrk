"""
Aggregate DEMO3 eval curves across seeds up to a fixed step budget.

Usage: python tools/aggregate_seeds.py OUT_DIR NAME=EVAL_CSV [NAME=EVAL_CSV ...] [--budget 300000]
Writes OUT_DIR/seed_metrics.csv, OUT_DIR/summary.txt and OUT_DIR/seeds_curves.png.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

S = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("runs", nargs="+")
ap.add_argument("--budget", type=int, default=300_000)
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
B = args.budget
GRID_STEPS = np.arange(0, B + 1, 5000)

runs, rows = {}, []
for spec in args.runs:
    name, path = spec.split("=", 1)
    e = pd.read_csv(path)
    e = e[e.step <= B + 100].reset_index(drop=True)
    runs[name] = e
    s = e.episode_success.values
    roll = pd.Series(s).rolling(5, min_periods=5).mean()
    interp = np.interp(GRID_STEPS, e.step, s)
    rows.append(dict(
        seed=name,
        n_evals=len(e),
        final=s[-1],
        last5=s[-5:].mean(),
        last10=s[-10:].mean(),
        best=s.max(),
        best_step=int(e.step[s.argmax()]),
        first_eval_ge50=int(e.step[s >= 0.5].min()) if (s >= 0.5).any() else np.nan,
        first_roll5_ge50=int(e.step[roll >= 0.5].min()) if (roll >= 0.5).any() else np.nan,
        first_success=int(e.step[s > 0].min()) if (s > 0).any() else np.nan,
        auc=np.trapezoid(interp, GRID_STEPS) / B,  # mean success over 0..budget
        last10_eval_sd=s[-10:].std(ddof=1),
        **{f"at_{k // 1000}k": np.interp(k, e.step, s) for k in (150_000, 200_000, 250_000)},
    ))
m = pd.DataFrame(rows).set_index("seed")
m.to_csv(out / "seed_metrics.csv")

n = len(m)
tcrit = stats.t.ppf(0.975, n - 1)
lines = [f"{n} seeds, budget {B:,} env steps, 32 episodes per eval", ""]
metrics = ["last5", "last10", "final", "best", "auc", "at_150k", "at_200k", "at_250k",
           "first_eval_ge50", "first_roll5_ge50", "first_success"]
lines.append(f"{'metric':18s} " + " ".join(f"{s:>10s}" for s in m.index) + f" {'mean':>9s} {'sd':>8s} {'95% CI':>20s}")
for k in metrics:
    v = m[k].astype(float).values
    mu, sd = v.mean(), v.std(ddof=1)
    half = tcrit * sd / np.sqrt(n)
    pct = not k.startswith("first")
    f = (lambda x: f"{x:10.1%}") if pct else (lambda x: f"{x / 1e3:9.0f}k")
    ci = f"[{mu - half:.1%}, {mu + half:.1%}]" if pct else f"[{(mu - half) / 1e3:.0f}k, {(mu + half) / 1e3:.0f}k]"
    lines.append(f"{k:18s} " + " ".join(f(x) for x in v) + f" {f(mu)[1:]:>9s} {(f'{sd:.1%}' if pct else f'{sd / 1e3:.0f}k'):>8s} {ci:>20s}")

# eval noise vs seed spread
p = m.last10.mean()
binom_sd = np.sqrt(p * (1 - p) / 32)
lines += ["",
          f"Single-eval binomial noise at p={p:.0%}, 32 episodes: sd = {binom_sd:.1%}",
          f"Observed sd of last 10 evals within a seed: " + ", ".join(f"{s} {x:.1%}" for s, x in m.last10_eval_sd.items()),
          f"sd of a 5-eval average from eval noise alone ~ {binom_sd / np.sqrt(5):.1%}"]
# detectable difference for a two-group comparison with n seeds each (two-sided t, alpha .05, power .8)
sd = m.last5.std(ddof=1)
for k in (3, 5, 10):
    df = 2 * k - 2
    d = (stats.t.ppf(0.975, df) + stats.t.ppf(0.8, df)) * sd * np.sqrt(2 / k)
    lines.append(f"Min. detectable difference in last5 (alpha .05, power .8) with {k} seeds per method: ~{d:.0%} points")
(out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# plot: individual seeds + mean +- sd band
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
ax = axs[0]
curves, ends = [], []
for i, (name, e) in enumerate(runs.items()):
    sm = e.episode_success.rolling(5, min_periods=1, center=True).mean() * 100
    ax.plot(e.step / 1e3, sm, color=S[i], lw=1.8, label=name)
    curves.append(np.interp(GRID_STEPS, e.step, e.episode_success.rolling(5, min_periods=1, center=True).mean()))
    ends.append([sm.iloc[-1], name, e.step.iloc[-1] / 1e3])
ends.sort()
for j in range(1, len(ends)):
    ends[j][0] = max(ends[j][0], ends[j - 1][0] + 4.5)
for yv, name, xv in ends:
    ax.annotate(name, (xv, yv), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
ax.set_title("Eval success per seed (5-eval rolling mean)")
ax.set_xlabel("env steps (k)"); ax.set_ylabel("% success at end of episode")
ax.set_ylim(-3, 103); ax.set_xlim(0, B / 1e3 * 1.15); ax.legend(loc="upper left")

ax = axs[1]
C = np.array(curves) * 100
mu, sd = C.mean(0), C.std(0, ddof=1)
ax.fill_between(GRID_STEPS / 1e3, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=S[0], alpha=0.18, lw=0,
                label="± 1 sd across seeds")
ax.fill_between(GRID_STEPS / 1e3, C.min(0), C.max(0), color=S[0], alpha=0.08, lw=0, label="min–max")
ax.plot(GRID_STEPS / 1e3, mu, color=S[0], lw=2.2, label=f"mean of {n} seeds")
ax.annotate(f"{mu[-1]:.0f}%", (B / 1e3, mu[-1]), xytext=(6, 0), textcoords="offset points", va="center",
            fontsize=9, color=TEXT)
ax.set_title(f"Baseline mean across {n} seeds")
ax.set_xlabel("env steps (k)"); ax.set_ylabel("% success")
ax.set_ylim(-3, 103); ax.set_xlim(0, B / 1e3 * 1.08); ax.legend(loc="upper left")
fig.savefig(out / "seeds_curves.png", dpi=130, facecolor="white")
print(out / "seeds_curves.png")
