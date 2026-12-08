"""Shared CPU-only setup for the sampler tests (run with CUDA_VISIBLE_DEVICES="").

Buffer hardcodes cuda:0 and calls torch.cuda.mem_get_info() when it first allocates storage;
both are redirected to the CPU here. Nothing else in the buffer code is changed.
"""
import os
import random
import sys

import torch

assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "run with CUDA_VISIBLE_DEVICES=\"\""

DEMO_DIR = os.path.expandvars("$HOME/Documents/demo3/demos/authors-teacher")
DEMOS = {
    "rgb": f"{DEMO_DIR}/stack-cube-rgb-25.pkl",
    "state": f"{DEMO_DIR}/stack-cube-state-25.pkl",
}
CPU = torch.device("cpu")


def use_code_root(root):
    """Import demo3/ modules from `root` (a checkout or worktree)."""
    sys.path.insert(0, os.path.join(root, "demo3"))
    torch.cuda.mem_get_info = lambda *a, **k: (0, 1)  # -> storage on CPU


def make_cfg(demo="rgb", sampler="uniform", **over):
    from omegaconf import OmegaConf

    d = dict(
        batch_size=256, demo_sampling_ratio=0.5, buffer_size=150_000, steps=300_000,
        horizon=3, demo_path=DEMOS[demo], n_demos=25, demo_success_only=False, n_stages=3,
        sampler=sampler,
        stage_sampler=dict(success_share=0.25, lam=0.3, eps=0.05, window=64, prior=0.5),
    )
    d.update(over)
    return OmegaConf.create(d)


def to_cpu(buf):
    buf._device = CPU
    if hasattr(buf, "_offline_buffer"):
        buf._offline_buffer._device = CPU
    return buf


def add_online(buf, n_eps=4):
    """Deterministic online data: the demo episodes 0..n_eps-1 again, as an n_eps-env batch (T x B)."""
    rb = buf._offline_buffer._buffer
    data = rb._storage._storage[: len(rb)]
    ep = data["episode"].reshape(-1)
    tds = [data[ep == e].exclude("episode") for e in range(n_eps)]
    buf.add(torch.stack(tds, dim=1))


def seed_all(s):
    random.seed(s)
    torch.manual_seed(s)
