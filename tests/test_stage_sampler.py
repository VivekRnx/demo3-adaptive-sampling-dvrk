"""CPU tests for storage/stage_sampler.py.  Usage (from the worktree root):
    CUDA_VISIBLE_DEVICES="" python tests/test_stage_sampler.py
"""
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from _common import add_online, make_cfg, seed_all, to_cpu, use_code_root  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
use_code_root(ROOT)
from storage.ensemble_buffer import EnsembleBuffer  # noqa: E402
from storage.stage_sampler import (  # noqa: E402
    StageAwareBuffer, adaptive_weights, pass_rates_from_max_labels, redistribute_empty,
    relabel_episode,
)

H1 = 4
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


INT_MIN = int(torch.tensor(float("nan")).int())  # what the reset row's NaN reward becomes


def build(cls, demo="rgb", sampler="fixed", seed=0):
    seed_all(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        buf = to_cpu(cls(make_cfg(demo, sampler)))
    add_online(buf)
    return buf


# ------------------------------------------------------------------ 1. relabel rules
def test_relabel():
    R = INT_MIN
    cases = {
        "0,1,2,1,3 -> on-B release keeps 2": ([R, 0, 1, 2, 1, 3], [0, 0, 1, 2, 2, 3]),
        "3->1->3 flicker keeps 3": ([R, 1, 2, 3, 1, 3, 1], [0, 1, 2, 3, 3, 3, 3]),
        "0,1,2,0,1,2,3 re-grasp resets memory": ([R, 0, 1, 2, 0, 1, 2, 3], [0, 0, 1, 2, 0, 1, 2, 3]),
        "reset row is 0 whatever its label": ([3, 1, 2], [0, 1, 2]),
        "label-1 with no earlier 2/3 stays 1": ([R, 1, 1, 0, 1], [0, 1, 1, 0, 1]),
    }
    for name, (lab, want) in cases.items():
        got = relabel_episode(lab)
        check(f"relabel: {name}", got == want, f"got {got}")


# ------------------------------------------------------------------ 2. chunk-start histogram on real demos
def test_chunk_histogram(demo, expect_labels):
    buf = build(StageAwareBuffer, demo)
    rb = buf._offline_buffer._buffer
    reward = rb._storage._storage["reward"][: len(rb)].reshape(-1).numpy()
    ep = buf.row_episode
    not_reset = np.ones(len(reward), bool)
    for e in np.unique(ep):
        not_reset[np.nonzero(ep == e)[0][0]] = False
    labels = np.bincount(reward[not_reset], minlength=4)
    relab = np.bincount(buf.row_stage, minlength=4)
    starts = buf.bucket_sizes
    n_eps = len(np.unique(ep))
    print(f"\n  {demo} demos: {n_eps} episodes, {len(reward)} rows")
    print(f"  {'':34s} {'s0':>6s} {'s1':>6s} {'s2':>6s} {'s3':>6s} {'total':>6s}")
    for nm, v in [("label counts (excl. reset rows)", labels), ("sampling stage, all rows", relab),
                  ("valid chunk starts", starts)]:
        print(f"  {nm:34s} " + " ".join(f"{x:6d}" for x in v) + f" {v.sum():6d}")
    nat = buf.natural_weights()
    print(f"  natural chunk-start share          " + " ".join(f"{x:6.3f}" for x in nat))
    check(f"{demo}: label counts == {expect_labels}", list(labels) == expect_labels, f"got {list(labels)}")
    check(f"{demo}: valid starts == rows - {H1 - 1} per episode",
          starts.sum() == len(reward) - (H1 - 1) * n_eps, f"{starts.sum()}")
    check(f"{demo}: starts per stage <= rows per sampling stage", (starts <= relab).all())
    # every bucketed start really has that stage and a same-episode, contiguous chunk
    ok = True
    for k, b in enumerate(buf.buckets):
        b = b.numpy()
        ok &= (buf.row_stage[b] == k).all()
        ok &= (ep[b] == ep[b + H1 - 1]).all()
    check(f"{demo}: every bucketed start has its stage and stays in its episode", ok)
    return buf


# ------------------------------------------------------------------ 3. 10k sample() calls: histogram matches w
def test_histogram_matches_w(buf):
    for name, w in [("fixed", np.full(4, 0.25)), ("adaptive example", adaptive_weights([0.9, 0.5, 0.2]))]:
        buf._set_weights(w)
        cnt = np.zeros(4)
        torch.manual_seed(1)
        for _ in range(10_000):
            idx, st = buf.sample_demo_indices()
            cnt += np.bincount(st.numpy(), minlength=4)
        h = cnt / cnt.sum()
        dev = np.abs(h - w).max()
        check(f"10k sample() calls ({int(cnt.sum()):,} chunks), {name}: |hist - w| < 1 pt",
              dev < 0.01, f"w={np.round(w, 4)} hist={np.round(h, 4)} max dev {dev * 100:.3f} pts")
        # the drawn stage is the stage of the chunk's first row
        idx = idx.view(-1, H1)
        check(f"{name}: chunk stage == sampling stage of its first row",
              (buf.row_stage[idx[:, 0].numpy()] == st.numpy()).all())


# ------------------------------------------------------------------ 4. natural weights == original, statistically
def test_natural_equivalence():
    orig = build(EnsembleBuffer, sampler="uniform", seed=0)
    new = build(StageAwareBuffer, sampler="fixed", seed=0)
    new._set_weights(new.natural_weights())

    # capture the original demo-half indices from torchrl's SliceSampler
    cap = []
    s = orig._offline_buffer._buffer._sampler
    f0 = s.sample
    def rec(storage, bs):
        out = f0(storage, bs)
        cap.append(out[0][0] if isinstance(out[0], tuple) else out[0])
        return out
    s.sample = rec

    N = 3000
    torch.manual_seed(2)
    n_rows = len(new.row_stage)
    vo, vn = np.zeros(n_rows), np.zeros(n_rows)
    for i in range(N):
        o = orig.sample()
        n = new.sample()
        io = cap[-1].reshape(-1).numpy()
        inn, _ = new.sample_demo_indices()
        np.add.at(vo, io, 1)
        np.add.at(vn, inn.numpy(), 1)
        if i == 0:
            same = all(a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                       for a, b in zip(o[:3], n[:3]))
            check("layout: obs/action/reward shapes, dtypes, devices identical", same,
                  ", ".join(f"{tuple(a.shape)} {a.dtype}" for a in o[:3]))
            check("layout: task is None in both", o[3] is None and n[3] is None)
            oi = io.reshape(-1, H1)
            check("original demo half is slice-major consecutive rows (what we reproduce)",
                  (np.diff(oi, axis=1) == 1).all())
    # row visitation: expected share per row is identical under both; compare to it
    expect = np.zeros(n_rows)
    for k, b in enumerate(new.buckets):
        for j in range(H1):
            np.add.at(expect, b.numpy() + j, 1)
    expect /= expect.sum()
    tot = N * 128 * H1
    chi_o = (((vo - tot * expect) ** 2) / (tot * expect + 1e-12))[expect > 0].sum()
    chi_n = (((vn - tot * expect) ** 2) / (tot * expect + 1e-12))[expect > 0].sum()
    dof = int((expect > 0).sum()) - 1
    tv = 0.5 * np.abs(vo / vo.sum() - vn / vn.sum()).sum()
    lim = dof + 5 * np.sqrt(2 * dof)  # ~5 sd above the chi-square mean
    check("per-row visitation: original vs expected (chi2)", chi_o < lim, f"chi2 {chi_o:.0f}, dof {dof}")
    check("per-row visitation: new vs expected (chi2)", chi_n < lim, f"chi2 {chi_n:.0f}, dof {dof}")
    print(f"  total-variation distance original vs new row visitation: {tv:.4f} over {N} batches")
    # stage-of-chunk proportions under the original equal the natural weights
    st_o = new.row_stage[np.array([c.reshape(-1, H1)[:, 0].numpy() for c in cap]).reshape(-1)]
    h_o = np.bincount(st_o, minlength=4) / len(st_o)
    check("original's chunk-stage histogram == natural weights (< 1 pt)",
          np.abs(h_o - new.natural_weights()).max() < 0.01,
          f"orig {np.round(h_o, 4)} natural {np.round(new.natural_weights(), 4)}")
    # sampled tensors are exactly the storage rows at the indices (gather correctness)
    torch.manual_seed(3); idx, _ = new.sample_demo_indices()
    torch.manual_seed(3); obs, act, rew, _ = new.sample()
    data = new._offline_buffer._buffer._storage._storage
    i2 = idx.view(-1, H1).T  # (H+1, slices)
    eq = lambda a, b: bool((a == b).all())  # works for tensors and TensorDict obs
    ok = eq(obs[:, :128], data["obs"][i2]) and eq(act[:, :128], data["action"][i2[1:]]) \
        and eq(rew[:, :128], data["reward"][i2[1:]].unsqueeze(-1))
    check("gathered demo half == storage rows (obs[t], action[1:], reward[1:])", ok)


# ------------------------------------------------------------------ 5. no chunk crosses an episode boundary
def test_no_crossing(buf):
    buf._set_weights(np.full(4, 0.25))
    torch.manual_seed(4)
    bad = 0
    for _ in range(2000):
        idx, _ = buf.sample_demo_indices()
        idx = idx.view(-1, H1).numpy()
        e = buf.row_episode[idx]
        bad += int(((e != e[:, :1]).any(1) | (np.diff(idx, axis=1) != 1).any(1)).sum())
    check("no sampled chunk crosses an episode boundary (2000 batches)", bad == 0, f"{bad} bad chunks")


# ------------------------------------------------------------------ 6. adaptive math, warmup, empty stage
def test_adaptive_and_warmup(buf):
    w = adaptive_weights([0.9, 0.5, 0.2], 0.25, 0.3, 0.05)
    f = np.array([0.15, 0.55, 0.85]); q = 0.1 + 0.7 * f / f.sum()
    want = np.r_[0.75 * q, 0.25]
    check("adaptive weights match hand computation", np.allclose(w, want), f"{np.round(w, 4)}")
    check("adaptive weights sum to 1, success share 0.25", np.isclose(w.sum(), 1) and w[3] == 0.25)
    wmin = adaptive_weights([1, 1, 0])  # extreme: stage 0,1 solved
    check("lam floor: every stage <3 keeps >= 0.75*lam/3", wmin[:3].min() >= 0.75 * 0.1 - 1e-12,
          f"{np.round(wmin, 4)}")
    p = pass_rates_from_max_labels([0, 1, 2, 3, 3, 1], 3)
    check("pass rates P(reach k+1 | reached k)", np.allclose(p, [5 / 6, 3 / 5, 2 / 3]), f"{np.round(p, 4)}")
    p = pass_rates_from_max_labels([0, 0, 0], 3, prior=0.5)
    check("undefined pass rate -> prior 0.5", np.allclose(p, [0, 0.5, 0.5]), f"{p}")

    buf.mode = "adaptive"
    p = np.array([0.9, 0.5, 0.2])
    buf.set_pass_rates(p, 63)
    check("warmup: 63 episodes -> fixed 0.25", np.allclose(buf.w_eff, 0.25))
    buf.set_pass_rates(p, 64)
    check("64 episodes -> adaptive weights live", np.allclose(buf.w_eff, adaptive_weights(p)))
    buf.mode = "fixed"
    buf.set_pass_rates(p, 64)
    check("sampler=fixed ignores p: stays 0.25", np.allclose(buf.w_eff, 0.25))

    # metrics
    buf._hist[:] = 0
    for _ in range(10):
        buf.sample()
    m = buf.sampler_metrics()
    keys = {f"sampler_{a}{k}" for a in ("w", "hist", "reuse") for k in range(4)} | \
        {f"sampler_p{k}" for k in range(3)} | {"sampler_n_episodes"}
    check("sampler_metrics has w/hist/reuse per stage, p per stage, n_episodes", set(m) == keys)
    check("sampler_metrics hist sums to 1 and resets",
          np.isclose(sum(m[f"sampler_hist{k}"] for k in range(4)), 1) and buf._hist.sum() == 0)

    # empty stage: weight redistributed proportionally, with a warning
    check("redistribute_empty", np.allclose(redistribute_empty([0.1, 0.2, 0.3, 0.4], [5, 0, 5, 5]),
                                            np.array([0.1, 0, 0.3, 0.4]) / 0.8))
    buf.buckets[1] = buf.buckets[1][:0]; buf.bucket_sizes[1] = 0; buf._warned.clear()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        buf.set_pass_rates(p, 64)
    check("empty stage 1 -> warning", any("stage 1" in str(x.message) for x in wl))
    check("empty stage 1 -> weights 1/3,0,1/3,1/3", np.allclose(buf.w_eff, [1 / 3, 0, 1 / 3, 1 / 3]))
    torch.manual_seed(5)
    st = torch.cat([buf.sample_demo_indices()[1] for _ in range(200)])
    check("empty stage never drawn", int((st == 1).sum()) == 0)


if __name__ == "__main__":
    test_relabel()
    test_chunk_histogram("state", [92, 156, 350, 1902])
    buf = test_chunk_histogram("rgb", [84, 135, 353, 1928])
    test_histogram_matches_w(buf)
    test_no_crossing(buf)
    test_natural_equivalence()
    test_adaptive_and_warmup(buf)
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)
