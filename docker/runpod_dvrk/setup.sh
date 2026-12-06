#!/usr/bin/env bash
# Set up a RunPod GPU pod for the dVRK sampler arms (branch dvrk). Run once per pod, as root:
#   bash /workspace/demo3/dvrk/docker/runpod_dvrk/setup.sh
# Expects: the repo cloned at /workspace/demo3/dvrk (branch dvrk) and the demo pickle uploaded to
# /workspace/demo3/demos/surrol/peg-transfer-rgb-25.pkl. Everything goes on the /workspace volume;
# ~/Documents/demo3 and ~/miniforge3 are symlinks to it, so the laptop paths in the scripts work.
# The pod template needs NVIDIA_DRIVER_CAPABILITIES=all, or SurRoL cannot render on the GPU (EGL).
set -euo pipefail
W=/workspace
REPO=$W/demo3/dvrk
DEMO=$W/demo3/demos/surrol/peg-transfer-rgb-25.pkl
DEMO_MD5=47c8959d49288e612a7ab5abb0fabfbf
SURROL_COMMIT=a903fa6de40b41e1cad12ddd2d4a6758ec78e817
say() { echo; echo "== $*"; }

say "checks"
[ -d "$REPO/.git" ] || { echo "clone the repo first (see RUNPOD.md)"; exit 1; }
[ "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)" = dvrk ] || { echo "repo is not on branch dvrk"; exit 1; }
[ -f "$DEMO" ] || { echo "upload the demo pickle to $DEMO first"; exit 1; }
[ "$(md5sum < "$DEMO" | cut -d' ' -f1)" = $DEMO_MD5 ] || { echo "demo pickle md5 mismatch"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}"
nproc

say "system packages"
apt-get update -qq
apt-get install -y -qq --no-install-recommends git wget ca-certificates time tmux \
  libegl1 libgl1 libglib2.0-0 libgomp1 > /dev/null

say "laptop-style paths"
mkdir -p "$HOME/Documents"
[ -e "$HOME/Documents/demo3" ] || ln -s $W/demo3 "$HOME/Documents/demo3"
mkdir -p $W/demo3/runs

say "miniforge + conda env demo3-dvrk (python 3.10)"
if [ ! -x $W/miniforge3/bin/conda ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p $W/miniforge3
fi
[ -e "$HOME/miniforge3" ] || ln -s $W/miniforge3 "$HOME/miniforge3"
source $W/miniforge3/etc/profile.d/conda.sh
conda env list | grep -q "^demo3-dvrk " || conda create -y -q -n demo3-dvrk python=3.10
conda activate demo3-dvrk
pip install -q --extra-index-url https://download.pytorch.org/whl/cu130 \
  -r "$REPO/docker/runpod_dvrk/requirements.txt"

say "SurRoL $SURROL_COMMIT"
[ -d $W/SurRoL ] || git clone -q https://github.com/med-air/SurRoL.git $W/SurRoL
git -C $W/SurRoL checkout -q $SURROL_COMMIT
pip install -q --no-deps -e $W/SurRoL

say "CUDA"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

say "SurRoL renders on the GPU (EGL)?"
cd "$REPO"
python - <<'PY' 2>&1 | grep -E "GL_RENDERER|RENDER_OK|Traceback|Error" || true
import sys; sys.path.insert(0, "demo3")
from envs.tasks.surrol_stages import SurrolPegTransfer
e = SurrolPegTransfer(obs="rgb"); o, _ = e.reset(seed=0); e.step(e.oracle_action())
print("RENDER_OK", o["rgb_base"].shape, int(o["rgb_base"].std() > 5))
PY
echo "(GL_RENDERER must name the NVIDIA GPU; llvmpipe/Mesa or no GL_RENDERER line = CPU rendering: fix the pod template)"

say "CPU tests"
CUDA_VISIBLE_DEVICES="" python tests/test_surrol_peg_transfer.py 2>&1 | grep -E "FAIL|checks passed"

say "done. Next: bash scripts/smoke_sampler_dvrk.sh <label>   (see docker/runpod_dvrk/RUNPOD.md)"
