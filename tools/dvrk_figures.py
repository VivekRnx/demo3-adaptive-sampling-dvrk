"""
Figures for the dVRK write-up, from the CSVs tools/dvrk_dashboard_data.py writes.

  python tools/dvrk_figures.py     # writes results/dvrk/figures/*.png and .pdf
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results" / "dvrk"
D, OUT = R / "dashboard", R / "figures"
C = {"uniform": "#2a6fdb", "fixed": "#e07b16", "state 3-stage": "#1a9e5c", "state 4-stage": "#9b3fc9",
     "rgb 4-stage": "#c2185b", "rgb 4-stage + goal": "#00838f"}


def rd(name):
    return list(csv.DictReader(open(D / name)))


def key(run):
    for k in ("uniform", "fixed"):
        if k in run:
            return k
    return run.split(" seed")[0]  # follow-ups: "<obs> <task>"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves():
    runs = defaultdict(list)
    for r in rd("evals.csv"):
        runs[r["run"]].append(r)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (col, title) in zip(axs, (("grasp", "Grasped"), ("lift", "Grasped and lifted"), ("success", "Placed (success)"))):
        for run, rs in runs.items():
            rs.sort(key=lambda r: int(r["step"]))
            k = key(run)
            follow = key(run) not in ("uniform", "fixed")
            ax.plot([int(r["step"]) / 1000 for r in rs], [100 * float(r[col]) for r in rs], color=C[k],
                    lw=2.2 if follow else 1.0, alpha=1 if follow else 0.6, zorder=3 if follow else 2)
        ax.set_title(title)
        ax.set_xlabel("env steps (k)")
        ax.set_xlim(0, 300)
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("% of 32 eval episodes")
    hs = [plt.Line2D([], [], color=C[k], lw=2) for k in C if any(key(r) == k for r in runs)]
    fig.legend(hs, [{"uniform": "image, uniform (5 seeds)", "fixed": "image, fixed (5 seeds)"}.get(k, k.replace("rgb ", "image, ") + ", seed " +
               ",".join(sorted({run.split("seed ")[1] for run in runs if key(run) == k})))
               for k in C if any(key(r) == k for r in runs)],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, "eval_curves")


def disc():
    runs = defaultdict(list)
    for r in rd("disc_bins.csv"):
        runs[r["run"]].append(r)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    bins = ["0-5", "5-15", "15-30", "30-100"]
    for run, rs in runs.items():
        rs.sort(key=lambda r: int(r["bin_lo"]))
        k = key(run)
        ax.plot([bins.index(r["bin"]) for r in rs], [float(r["mean_tanh_d2"]) for r in rs], "o-", color=C[k],
                lw=2.2 if run.startswith("state") else 1, ms=4, alpha=0.8)
    ax.set_xticks(range(4), [b + " cm" for b in bins])
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("block distance from goal peg (sim-cm), demo lifted states")
    ax.set_ylabel("mean tanh(D$_2$)")
    ax.set_title("Lifted-stage reward vs distance to goal (300k)")
    ax.grid(alpha=0.3)
    save(fig, "disc_vs_distance")


def closest():
    rows = rd("closest.csv")
    pols = list(dict.fromkeys(r["policy"] for r in rows))
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(pols) + 1.2))
    for i, p in enumerate(pols):
        rs = [r for r in rows if r["policy"] == p and r["closest_held_cm"]]
        for j, r in enumerate(rs):
            y = i + ((j * 37) % 11) / 10 * 0.5 - 0.25
            ok = r["success"] == "1"
            ax.scatter(float(r["closest_held_cm"]), y, s=22, facecolors="#1a9e5c" if ok else "none",
                       edgecolors="#1a9e5c" if ok else "#888", lw=1)
    ax.axvline(2.5, ls="--", color="k", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(pols)), pols)
    ax.invert_yaxis()
    ax.set_xlabel("closest block-goal distance while held (sim-cm, log); success needs < 2.5")
    ax.set_title("Closest approach per episode (filled = placed)")
    ax.grid(alpha=0.3, axis="x")
    save(fig, "closest_approach")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    disc()
    closest()
    print("wrote", OUT)
