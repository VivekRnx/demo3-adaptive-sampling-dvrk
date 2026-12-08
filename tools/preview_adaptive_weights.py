"""
Preview of sampler=adaptive weights on the uniform-baseline runs (no training).

Feeds each seed's logged training pass rates (train_pass_stage{k} in train.csv: the same
64-episode window and definition the sampler uses) into storage/stage_sampler.adaptive_weights.
Caveat: under adaptive sampling the pass rates themselves would change; this shows only what the
weights would have been along the baseline's trajectory.

Usage (repo root): python tools/preview_adaptive_weights.py OUT_DIR NAME=TRAIN_CSV [...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo3"))
from storage.stage_sampler import adaptive_weights  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # stage 0..3 (validated categorical slots 1-4)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})
CONFIGS = {"default (lam 0.3, eps 0.05)": dict(lam=0.3, eps=0.05),
           "lam 0.1 (eps 0.05)": dict(lam=0.1, eps=0.05),
           "eps 0.01 (lam 0.3)": dict(lam=0.3, eps=0.01)}
WINDOW, PRIOR, SLICES, BUDGET, SLICE_BUDGET = 64, 0.5, 128, 300_000, 250_000
NATURAL_RGB = np.array([109, 80, 397, 1864]) / 2450  # uniform sampler's chunk-stage share (RGB demos)

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
runs = {}
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    t = pd.read_csv(path)
    runs[name] = t[t.step <= BUDGET + 100].reset_index(drop=True)


def weights(t, lam, eps):
    P = t[[f"train_pass_stage{k}" for k in range(3)]].fillna(PRIOR).values
    W = np.array([adaptive_weights(p, 0.25, lam, eps) for p in P])
    W[t.train_stats_n_episodes.values < WINDOW] = 0.25  # warmup: fixed weights
    return W


rows = []
fig, axs = plt.subplots(len(CONFIGS), len(runs), figsize=(3.1 * len(runs), 2.5 * len(CONFIGS)),
                        sharex=True, sharey=True, constrained_layout=True)
for i, (cname, kw) in enumerate(CONFIGS.items()):
    for j, (name, t) in enumerate(runs.items()):
        W = weights(t, **kw)
        s = t.step.values
        tavg = W.mean(0)  # rows are evenly spaced (one per 16-episode batch = 1,600 steps)
        m250 = s <= SLICE_BUDGET + 100
        d = (W[m250] - 0.25) * SLICES  # slices per batch vs fixed 32/32/32/32
        rows.append(dict(config=cname, seed=name,
                         **{f"w{k}_avg_0_300k": tavg[k] for k in range(4)},
                         **{f"dslices{k}_0_250k": d[:, k].mean() for k in range(4)},
                         moved_slices_0_250k=0.5 * np.abs(d).sum(1).mean(),
                         max_moved_slices=0.5 * np.abs(d).sum(1).max()))
        ax = axs[i, j]
        ax.axhline(0.25, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
        for k in range(4):
            ax.plot(s / 1e3, W[:, k], color=C[k], lw=1.6, label=f"stage {k}")
        if j == 0:
            ax.set_ylabel(f"{cname}\nweight", fontsize=8.5)
        if i == 0:
            ax.set_title(name)
        if i == len(CONFIGS) - 1:
            ax.set_xlabel("env steps (k)")
axs[0, -1].legend(loc="upper right", fontsize=7.5)
axs[0, 0].set_ylim(0, 0.62)
fig.suptitle("sampler=adaptive weights replayed on the uniform-baseline pass rates "
             "(dashed: fixed 0.25; stage 3 fixed at 0.25)", x=0.01, ha="left", fontsize=10, color=TEXT)
fig.savefig(out / "adaptive_weights_preview.png", dpi=130, facecolor="white")

m = pd.DataFrame(rows)
m.to_csv(out / "preview_metrics.csv", index=False, float_format="%.4f")
lines = ["Adaptive weights replayed on uniform-baseline training pass rates (no training).",
         f"Uniform sampler's natural demo chunk-stage share (RGB demos): {np.round(NATURAL_RGB, 3)}"
         f" = {np.round(NATURAL_RGB * SLICES, 1)} slices of {SLICES}", ""]
for cname in CONFIGS:
    g = m[m.config == cname].set_index("seed")
    lines.append(f"== {cname}")
    lines.append(f"{'seed':18s} {'avg w0':>7s} {'w1':>6s} {'w2':>6s} {'w3':>6s} | slices/batch vs 32 each, 0-250k:"
                 f" {'s0':>6s} {'s1':>6s} {'s2':>6s} {'s3':>5s} {'moved':>6s} {'max':>5s}")
    for sd, r in g.iterrows():
        lines.append(f"{sd:18s} " + " ".join(f"{r[f'w{k}_avg_0_300k']:6.3f}" for k in range(4)) +
                     " | " + " " * 33 + " ".join(f"{r[f'dslices{k}_0_250k']:+6.1f}" for k in range(3)) +
                     f" {r['dslices3_0_250k']:+5.1f} {r['moved_slices_0_250k']:6.1f} {r['max_moved_slices']:5.1f}")
    mu = g.mean(numeric_only=True)
    lines.append(f"{'mean':18s} " + " ".join(f"{mu[f'w{k}_avg_0_300k']:6.3f}" for k in range(4)) + " | " + " " * 33 +
                 " ".join(f"{mu[f'dslices{k}_0_250k']:+6.1f}" for k in range(3)) +
                 f" {mu['dslices3_0_250k']:+5.1f} {mu['moved_slices_0_250k']:6.1f} {mu['max_moved_slices']:5.1f}")
    lines.append("")
lines.append("moved = slices per batch reassigned vs [32,32,32,32] = 64 * sum_k |w_k - 0.25|, averaged over 0-250k;"
             " max = largest single value.")
(out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
