# Running the dVRK arms on Runpod

Each 300k run uses one GPU and 16 PyBullet processes. The fastest plan is **one pod per run**, or one pod per seed running uniform then fixed. All runs should use the **same GPU type**.

## 1. Create the pod (Runpod console → Pods → Deploy)

- **GPU:** one per pod, the same type for every run (for example, RTX 4090 or L40S).
  - Pick a type with **at least 16 vCPUs**: the 16 simulators run on the CPU.
  - Under **Filters → CUDA version**, choose **13.0 or newer**. The env's PyTorch is built for CUDA 13.
- **Template:** any Ubuntu 22.04 template with SSH, for example "Runpod PyTorch". The setup script builds its own conda env, so the template's Python doesn't matter.
- **Environment variable:** `NVIDIA_DRIVER_CAPABILITIES=all`. **This is required.** Without it, SurRoL can't render on the GPU and falls back to slow CPU rendering.
- **Disk:**
  - Container disk: 30 GB.
  - Volume (`/workspace`): 60 GB. This holds the conda env, checkpoints and logs.
- **SSH:** add your public key (Settings → SSH Public Keys) and expose TCP port 22.

## 2. Put the code and demos on the pod

The repo is private, so copy the `dvrk` branch over SSH as a git bundle. That way no GitHub token goes on the pod.

Take the IP and port from the pod's **Connect** tab, then run this from the laptop:

```bash
git -C ~/Documents/demo3/dvrk bundle create /tmp/dvrk.bundle dvrk
ssh -p <port> root@<pod-ip> mkdir -p /workspace/demo3/demos/surrol
scp -P <port> /tmp/dvrk.bundle root@<pod-ip>:/workspace/
scp -P <port> ~/Documents/demo3/demos/surrol/peg-transfer-rgb-25.pkl \
    root@<pod-ip>:/workspace/demo3/demos/surrol/      # 130 MB, md5 47c8959d49288e612a7ab5abb0fabfbf
ssh -p <port> root@<pod-ip> git clone -b dvrk /workspace/dvrk.bundle /workspace/demo3/dvrk
```

## 3. Set up and check (about 10–15 min)

```bash
bash /workspace/demo3/dvrk/docker/runpod_dvrk/setup.sh
```

This script:
- installs Miniforge and the `demo3-dvrk` env (the same pinned packages as the laptop)
- installs SurRoL at `a903fa6`
- checks CUDA, checks that SurRoL renders on the **NVIDIA** GPU, and runs the 52 CPU tests

Check two things in its output: `GL_RENDERER=` must name the NVIDIA GPU, and the tests must report `52/52 checks passed`.

## 4. Smoke test (first pod only, about 20–30 min)

```bash
cd ~/Documents/demo3/dvrk && bash scripts/smoke_sampler_dvrk.sh runpod
```

It must end with `SMOKE PASS`.

## 5. Start the runs (detached; they survive closing the terminal)

```bash
cd ~/Documents/demo3/dvrk
SEEDS=1 LABEL=runpod setsid nohup bash scripts/dvrk_queue.sh > ~/Documents/demo3/runs/queue_seed1.log 2>&1 < /dev/null &
```

Use `SEEDS=2`, `3`, … on the other pods. Add `SAMPLERS=fixed` (or `uniform`) to run one arm only. Run names come out as `dvrk_<sampler>_seed<n>_runpod`.

Watch a run with:
- `tail -f ~/Documents/demo3/runs/dvrk_uniform_seed1_runpod/train.log`
- `grep -E "^ eval" .../train.log | tail`

## 6. Bring the results back, then stop the pod

From the laptop:

```bash
rsync -av -e "ssh -p <port>" --exclude 'models/' \
  root@<pod-ip>:/workspace/demo3/runs/dvrk_*_runpod ~/Documents/demo3/runs/
```

Leave out `--exclude 'models/'` if you want the checkpoints. The 200-episode test needs `agent_300000.pt`.

Then **Stop** and **Terminate** the pod in the console. A stopped pod with a volume still costs storage.
