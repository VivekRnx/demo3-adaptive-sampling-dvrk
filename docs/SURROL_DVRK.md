# SurRoL dVRK setup

This setup uses `surrol_backend/` (now on `main`). It gives you a standalone
simulator interface for Peg Transfer with a simulated dVRK arm. It requires
Python 3.10 and runs without dVRK hardware.

From the repo root, recreate the isolated environment with:

```bash
git clone --branch main https://github.com/med-air/SurRoL.git .surrol/upstream
git -C .surrol/upstream switch --detach a903fa6de40b41e1cad12ddd2d4a6758ec78e817
python3.10 -m venv .surrol/venv
.surrol/venv/bin/python -m pip install 'numpy==2.2.6' 'scipy==1.15.3' 'gym==0.26.2' gymnasium 'roboticstoolbox-python==1.5.0' -e .surrol/upstream
```

Use the isolated interpreter to check a reset and one scripted action in
each observation mode. These commands select Mesa software rendering on
the Ubuntu workstation so the checks use no training GPU resources.

```bash
export LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
.surrol/venv/bin/python -m surrol_backend.smoke --obs state
.surrol/venv/bin/python -m surrol_backend.smoke --obs rgb
```

SurRoL's upstream Gym import emits a NumPy 2 compatibility warning. The
adapter uses Gymnasium externally and calls the legacy task directly.

## Environment interface

`surrol_backend.peg_transfer.PegTransferEnv` provides a Gymnasium interface,
a continuous action space, and `oracle_action()` for scripted demonstrations.
RGB observations contain a channel-first uint8 image under `rgb_base`
(default 64 × 64). State observations contain the simulator observation and
desired goal.

The proposed stage reward is 0 before grasp, 1 while grasping, 2 while
holding the block above the lift threshold, and 3 when the block is released
at the target according to SurRoL's placement check. The stage describes the
current transition. Keep each episode's maximum stage separately to compute
conditional pass rates. Validate the stage predicates over full scripted
episodes before using them for a learning experiment.

Run one simulator per process because the pinned upstream uses PyBullet's
default connection. To integrate with DEMO³, adapt this interface to the
trainer's batched tensors and reset/step conventions, then generate matching
Peg Transfer demonstrations using the oracle. This setup provides the simulator
side of that work.

## DEMO³ integration

The trainer integration is on `main` (developed on a `dvrk` branch, since merged). Task `surrol-peg-transfer-semi`
(`demo3/envs/surrol.py`, `demo3/envs/tasks/surrol_stages.py`) runs SurRoL inside DEMO³'s
conda env `demo3-dvrk` (a clone of `demo3` with SurRoL installed), not this venv.

- Demos: `tools/make_surrol_demos.py`
- Tests: `tests/test_surrol_peg_transfer.py`
- Smoke test: `scripts/smoke_sampler_dvrk.sh`
- Launch one run: `scripts/launch_dvrk.sh`
- Run the arm series: `scripts/dvrk_queue.sh`
- Run on Runpod GPU pods: `runpod/README.md` (`bash runpod/setup.sh dvrk`)
- Plan and pre-registered metrics: `experiments/arms_dvrk/README.md`

