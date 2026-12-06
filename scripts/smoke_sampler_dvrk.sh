#!/usr/bin/env bash
# GPU smoke test for the stage-aware sampler on the SurRoL dVRK Peg Transfer task
# (copy of smoke_sampler.sh: conda env demo3-dvrk, task surrol-peg-transfer-semi, dVRK demos). Exits non-zero if any check fails.
#   1) 20k env steps with sampler=fixed (runs past the 16k seed phase / update burst):
#        EXIT 0, no traceback; train.csv has sampler_* columns; every logged w_k == 0.25;
#        every row with draws has a sampled-stage histogram within +-3 pts of 0.25;
#        eval.csv after the burst: disc_trained == 1 and dense_r_stage0_std > 0.
#   2) 2k env steps with sampler=uniform: EXIT 0, no traceback, no sampler_* columns.
# Usage: bash scripts/smoke_sampler_dvrk.sh [LABEL]      (LABEL names the run dirs; default: $USER)
# Env:   DEMOS=<path to peg-transfer-rgb-25.pkl>   RUNS=<runs root, default $HOME/Documents/demo3/runs>
set -euo pipefail
LABEL=${1:-$USER}
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
RUNS=${RUNS:-$HOME/Documents/demo3/runs}
DEMOS=${DEMOS:-$HOME/Documents/demo3/demos/surrol/peg-transfer-rgb-25.pkl}
FIXED=$RUNS/smoke_dvrk_fixed_$LABEL
UNIF=$RUNS/smoke_dvrk_uniform_$LABEL

fail() { echo "SMOKE FAIL: $*" >&2; exit 1; }
[ -f "$DEMOS" ] || fail "demo file not found: $DEMOS"
for d in "$FIXED" "$UNIF"; do [ -e "$d/train.log" ] && fail "refusing to overwrite $d"; done
pgrep -f "demo3/train.py" > /dev/null && fail "another demo3/train.py is running (one GPU job at a time)"

source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate demo3
cd "$REPO" && source env.sh > /dev/null && conda activate demo3-dvrk
echo "code: $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))  repo: $REPO"

COMMON=(task=surrol-peg-transfer-semi obs=rgb buffer_size=150000 n_demos=25 demo_path=$DEMOS
        use_learned_reward=true eval_freq=5000 eval_episodes=32
        save_freq=50000 log_in_run_dir=true seed=1 save_csv=true pretrain.n_epochs=2000)

run() {  # run DIR args...  -> foreground training, sleep inhibited, EXIT line appended
  local dir=$1; shift; mkdir -p "$dir"; git rev-parse HEAD > "$dir/commit.txt"
  echo "[$(date +%H:%M)] start $dir"
  set +e
  local inh=(); systemd-inhibit --what=idle true > /dev/null 2>&1 && \
    inh=(systemd-inhibit --what=sleep:idle:handle-lid-switch --why="DEMO3 smoke")
  "${inh[@]}" python -u demo3/train.py "${COMMON[@]}" "$@" hydra.run.dir=$dir > "$dir/train.log" 2>&1
  local rc=$?; set -e
  echo "EXIT $rc" >> "$dir/train.log"; echo "[$(date +%H:%M)] $dir: EXIT $rc"
}

# ---------------------------------------------------------------- 1) sampler=fixed, 20k steps
run "$FIXED" steps=20000 sampler=fixed exp_name=smoke_dvrk_fixed_$LABEL
python - "$FIXED" <<'PY' || fail "sampler=fixed checks (see above)"
import sys, pandas as pd, numpy as np
R = sys.argv[1]; log = open(f"{R}/train.log").read(); bad = []
def chk(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok: bad.append(name)
chk("train.log ends with EXIT 0", log.rstrip().splitlines()[-1] == "EXIT 0", log.rstrip().splitlines()[-1])
chk("no Traceback in train.log", "Traceback" not in log)
t = pd.read_csv(f"{R}/train.csv"); e = pd.read_csv(f"{R}/eval.csv")
cols = [f"sampler_{a}{k}" for a in ("w", "hist", "reuse") for k in range(4)] + [f"sampler_p{k}" for k in range(3)]
miss = [c for c in cols if c not in t.columns]
chk("train.csv has sampler_w/hist/reuse/p columns", not miss, f"missing {miss}" if miss else "")
if miss: sys.exit(1)
chk("training ran past the seed phase (train.csv step > 16000)", t.step.max() > 16000, f"max step {t.step.max()}")
W = t[[f"sampler_w{k}" for k in range(4)]].values
chk("every logged w_k == 0.25", np.allclose(W, 0.25, atol=1e-6), f"range [{W.min():.4f}, {W.max():.4f}]")
Hh = t[[f"sampler_hist{k}" for k in range(4)]].values; drew = Hh.sum(1) > 0
chk("sampled-stage histogram logged after updates start", drew.sum() >= 1, f"{drew.sum()} rows with draws")
dev = np.abs(Hh[drew] - 0.25).max() if drew.any() else np.inf
chk("every histogram row within +-3 pts of 0.25", dev <= 0.03, f"max dev {dev * 100:.2f} pts; "
    f"mean hist {np.round(Hh[drew].mean(0), 4)}")
R0 = t[[f"sampler_reuse{k}" for k in range(4)]].iloc[-1].values
chk("reuse counts increase (draws per chunk start > 0)", (R0 > 0).all(), f"last row {np.round(R0, 1)}")
last = e.iloc[-1]
chk("eval after the burst: disc_trained == 1", last.step > 16000 and last.disc_trained == 1,
    f"step {last.step}, disc_trained {last.disc_trained}")
chk("eval after the burst: dense_r_stage0_std > 0", last.dense_r_stage0_std > 0, f"{last.dense_r_stage0_std}")
sys.exit(1 if bad else 0)
PY

# ---------------------------------------------------------------- 2) sampler=uniform, 2k steps
run "$UNIF" steps=2000 sampler=uniform exp_name=smoke_dvrk_uniform_$LABEL
python - "$UNIF" <<'PY' || fail "sampler=uniform checks (see above)"
import sys, os, pandas as pd
R = sys.argv[1]; log = open(f"{R}/train.log").read(); bad = []
def chk(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok: bad.append(name)
chk("uniform: train.log ends with EXIT 0", log.rstrip().splitlines()[-1] == "EXIT 0", log.rstrip().splitlines()[-1])
chk("uniform: no Traceback in train.log", "Traceback" not in log)
if os.path.exists(f"{R}/train.csv"):
    t = pd.read_csv(f"{R}/train.csv")
    chk("uniform: no sampler_* columns (original path)", not any(c.startswith("sampler_") for c in t.columns))
sys.exit(1 if bad else 0)
PY
echo "SMOKE PASS (fixed: $FIXED, uniform: $UNIF)"
