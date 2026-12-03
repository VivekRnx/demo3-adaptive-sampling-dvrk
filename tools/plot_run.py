"""
Plot learning curves of a DEMO3 run from its eval.csv / train.csv.

Usage: python tools/plot_run.py RUN_DIR   ->  RUN_DIR/plots/curves.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

S = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # categorical slots (fixed order)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9,
})

run = Path(sys.argv[1])
e = pd.read_csv(run / "eval.csv")
t = pd.read_csv(run / "train.csv")
SMOOTH = 5  # evals (~25k steps)


def curves(ax, df, cols, labels, smooth=SMOOTH, pct=True, ylim=(-3, 103)):
    if ylim: ax.set_ylim(*ylim)
    k = df["step"] / 1e3
    ends = []
    for i, (c, lab) in enumerate(zip(cols, labels)):
        y = df[c] * (100 if pct else 1)
        if smooth > 1:
            ax.plot(k, y, color=S[i], lw=1, alpha=0.25)
            y = y.rolling(smooth, min_periods=1, center=True).mean()
        ax.plot(k, y, color=S[i], lw=2, label=lab)
        last = y.dropna()
        ends.append([last.iloc[-1], lab, k[last.index[-1]]])
    # direct end labels, nudged apart so they never collide
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + gap)
    for yv, lab, xv in ends:
        ax.annotate(lab, (xv, yv), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("env steps (k)")
    ax.axvline(16, color=TEXT2, lw=1, ls=":")
    ax.set_xlim(0, df["step"].max() / 1e3 * 1.18)


fig, axs = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

ax = axs[0, 0]
curves(ax, e, ["episode_success", "stage_3_success", "stage_2_success", "stage_1_success"],
       ["success at end", "reached stage 3", "reached stage ≥2", "reached stage ≥1"])
ax.set_title("Eval (32 episodes, every ~5k steps)")
ax.set_ylabel("% of episodes"); ax.set_ylim(-3, 103)
best = e.loc[e.episode_success.idxmax()]
ax.annotate(f"best {best.episode_success:.0%} @ {best.step/1e3:.0f}k",
            (best.step / 1e3, best.episode_success * 100), xytext=(45, -130),
            textcoords="offset points", fontsize=8.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
ax.legend(loc="lower right")

ax = axs[0, 1]
curves(ax, t, ["train_reach_stage1", "train_reach_stage2", "train_reach_stage3"],
       ["reached stage ≥1", "reached stage ≥2", "reached stage 3"], smooth=1)
ax.set_title("Training episodes (last 64): stage reach")
ax.set_ylabel("% of episodes"); ax.set_ylim(-3, 103); ax.legend(loc="lower right")

ax = axs[1, 0]
curves(ax, t, ["train_pass_stage0", "train_pass_stage1", "train_pass_stage2"],
       ["0 → 1", "1 → 2", "2 → 3"], smooth=1)
ax.set_title("Training episodes (last 64): pass rate, P(reach s+1 | reached s)")
ax.set_ylabel("%"); ax.set_ylim(-3, 103); ax.legend(loc="lower right")

ax = axs[1, 1]
curves(ax, e, ["dense_r_stage0_std", "dense_r_stage1_std", "dense_r_stage2_std"],
       ["stage 0", "stage 1", "stage 2"], smooth=1, pct=False, ylim=(0, 0.125))
ax.set_title("Learned dense reward: std within each stage label (eval)")
ax.set_ylabel("std of reward"); ax.legend(loc="lower right")

fig.suptitle(f"{run.name}: ms-stack-cube-semi, RGB  (dotted line = learned reward on, 16k)",
             x=0.01, ha="left", fontsize=12, color=TEXT)
out = run / "plots"; out.mkdir(exist_ok=True)
fig.savefig(out / "curves.png", dpi=130, facecolor="white")
print(out / "curves.png")
