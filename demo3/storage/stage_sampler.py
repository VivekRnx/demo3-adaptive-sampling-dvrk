"""
Stage-aware sampling of the DEMO half of each batch (sampler=fixed | adaptive).

Only the demo half (128 slices of H+1 rows) is reweighted by sampling stage; the online
half is drawn by the unchanged Buffer.sample(). sampler=uniform never constructs this
class: train.py keeps the original, unmodified EnsembleBuffer.

Sampling stage of a demo row (labels are the semi-sparse stage label 0..n_stages):
  - each demo's first (reset) row is stage 0;
  - a label-1 row that follows an earlier label-2/3 row in the same episode takes that
    most recent higher label ("on B, just released" / success flicker), and this memory
    is reset by any label-0 row (re-grasp);
  - otherwise the stage is the label.
Chunk stage = sampling stage of the chunk's first row.

Weights over stages {0..K} (K = n_stages):
  fixed:    w_k = 1/(K+1)
  adaptive: w_K = success_share; for k < K: f_k = (1 - p_k) + eps,
            q_k = lam/K + (1 - lam) f_k / sum(f),  w_k = (1 - success_share) q_k
  p_k = P(reach k+1 | reached k) over the last `window` training episodes (prior if
  undefined). Fixed weights are used until `window` episodes exist.
"""
import warnings

import numpy as np
import torch

from storage.buffer import Buffer
from storage.ensemble_buffer import EnsembleBuffer


# ---------------------------------------------------------------- pure functions
def relabel_episode(labels):
    """Sampling stage of every row of one demo episode (row 0 = reset row)."""
    out, mem = [], None
    for t, lab in enumerate(labels):
        lab = int(lab)
        if t == 0 or lab <= 0:  # reset row (NaN label cast to INT_MIN) or label 0
            s, mem = 0, None
        elif lab == 1:
            s = mem if mem is not None else 1
        else:
            s, mem = lab, lab
        out.append(s)
    return out


def pass_rates_from_max_labels(max_labels, n_stages, prior=0.5):
    """p_k = P(max label >= k+1 | max label >= k), k = 0..n_stages-1."""
    m = np.asarray(list(max_labels), dtype=float)
    p = []
    for k in range(n_stages):
        reached = m >= k
        p.append(float((m[reached] >= k + 1).mean()) if reached.any() else float(prior))
    return np.array(p)


def adaptive_weights(p, success_share=0.25, lam=0.3, eps=0.05):
    """Weights over stages 0..K from pass rates p_0..p_{K-1}."""
    p = np.nan_to_num(np.asarray(p, dtype=float), nan=0.5)
    K = len(p)
    f = (1.0 - p) + eps
    q = lam / K + (1.0 - lam) * f / f.sum()
    return np.concatenate([(1.0 - success_share) * q, [success_share]])


def redistribute_empty(w, sizes):
    """Give the weight of empty stages to the non-empty ones, proportionally."""
    w = np.asarray(w, dtype=float)
    nonempty = np.asarray(sizes) > 0
    if not nonempty.any():
        raise RuntimeError("No valid demo chunk starts in any stage")
    w = w * nonempty
    return w / w.sum()


# ---------------------------------------------------------------- buffer
class StageAwareBuffer(EnsembleBuffer):
    """EnsembleBuffer whose demo half is drawn per sampling stage."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.mode = cfg.sampler
        assert self.mode in ("fixed", "adaptive"), f"unknown sampler {self.mode}"
        sc = cfg.stage_sampler
        self.success_share = float(getattr(sc, "success_share", 0.25))
        self.lam = float(getattr(sc, "lam", 0.3))
        self.eps = float(getattr(sc, "eps", 0.05))
        self.window = int(getattr(sc, "window", 64))
        self.prior = float(getattr(sc, "prior", 0.5))

        self._K = int(cfg.n_stages)  # stage labels 0..K
        self._H1 = int(cfg.horizon) + 1
        self._n_slices = int(self._offline_buffer.cfg.batch_size)
        self._build_index()

        self._p = np.full(self._K, self.prior)
        self._n_ep_seen = 0
        self._warned = set()
        self._set_weights(np.full(self._K + 1, 1.0 / (self._K + 1)))
        self._hist = np.zeros(self._K + 1, dtype=np.int64)  # since last metrics call
        self._draws = np.zeros(self._K + 1, dtype=np.int64)  # cumulative

    # -- index of valid chunk starts, bucketed by stage (computed once)
    def _build_index(self):
        rb = self._offline_buffer._buffer
        n = len(rb)
        data = rb._storage._storage  # TensorDict backing the LazyTensorStorage
        reward = data["reward"][:n].reshape(-1).cpu().numpy()
        episode = data["episode"][:n].reshape(-1).cpu().numpy()
        stage = np.zeros(n, dtype=np.int64)
        buckets = [[] for _ in range(self._K + 1)]
        for e in np.unique(episode):
            rows = np.nonzero(episode == e)[0]  # storage order == time order
            stage[rows] = relabel_episode(reward[rows])
            for j in range(len(rows) - self._H1 + 1):
                if rows[j + self._H1 - 1] - rows[j] == self._H1 - 1:  # contiguous, same episode
                    buckets[min(stage[rows[j]], self._K)].append(rows[j])
        self.row_stage = stage
        self.row_episode = episode
        self.buckets = [torch.as_tensor(b, dtype=torch.long) for b in buckets]
        self.bucket_sizes = np.array([len(b) for b in buckets])

    def natural_weights(self):
        """Stage proportions of valid chunk starts (what uniform sampling gives)."""
        return self.bucket_sizes / self.bucket_sizes.sum()

    def _set_weights(self, w):
        self.w = np.asarray(w, dtype=float)
        empty = [k for k in range(self._K + 1) if self.bucket_sizes[k] == 0 and self.w[k] > 0]
        for k in empty:
            if k not in self._warned:
                warnings.warn(f"StageAwareBuffer: demo stage {k} has no valid chunk starts; "
                              f"its weight is redistributed proportionally")
                self._warned.add(k)
        self.w_eff = redistribute_empty(self.w, self.bucket_sizes)
        self._w_t = torch.as_tensor(self.w_eff, dtype=torch.float)

    def set_pass_rates(self, p, n_episodes):
        """Called by the trainer after each finished batch of training episodes."""
        self._p = np.nan_to_num(np.asarray(p, dtype=float), nan=self.prior)
        self._n_ep_seen = int(n_episodes)
        if self.mode == "adaptive" and self._n_ep_seen >= self.window:
            self._set_weights(adaptive_weights(self._p, self.success_share, self.lam, self.eps))
        else:
            self._set_weights(np.full(self._K + 1, 1.0 / (self._K + 1)))

    def sample_demo_indices(self):
        """Storage row indices of the demo half, slice-major (n_slices * (H+1),) + chunk stages."""
        stages = torch.multinomial(self._w_t, self._n_slices, replacement=True)
        starts = torch.empty(self._n_slices, dtype=torch.long)
        for k in range(self._K + 1):
            m = stages == k
            c = int(m.sum())
            if c:
                b = self.buckets[k]
                starts[m] = b[torch.randint(len(b), (c,))]
        idx = (starts[:, None] + torch.arange(self._H1)[None, :]).reshape(-1)
        return idx, stages

    def sample(self, return_td=False):
        if return_td:
            raise NotImplementedError("TensorDict return not implemented for EnsembleBuffer")
        idx, stages = self.sample_demo_indices()
        cnt = np.bincount(stages.numpy(), minlength=self._K + 1)
        self._hist += cnt
        self._draws += cnt
        td = self._offline_buffer._buffer._storage[idx]
        td = td.view(-1, self._H1).permute(1, 0)  # same layout as Buffer.sample()
        obs0, action0, reward0, task0 = self._offline_buffer._prepare_batch(td)
        obs1, action1, reward1, task1 = Buffer.sample(self)  # online half, unchanged
        return (
            torch.cat([obs0, obs1], dim=1),
            torch.cat([action0, action1], dim=1),
            torch.cat([reward0, reward1], dim=1),
            torch.cat([task0, task1], dim=0) if task0 and task1 else None,
        )

    def sampler_metrics(self):
        """w_k, p_k, sampled-stage histogram since last call, reuse per chunk start."""
        out = {"sampler_n_episodes": self._n_ep_seen}
        h = self._hist / max(1, self._hist.sum())
        for k in range(self._K + 1):
            out[f"sampler_w{k}"] = float(self.w_eff[k])
            out[f"sampler_hist{k}"] = float(h[k])
            out[f"sampler_reuse{k}"] = float(self._draws[k] / max(1, self.bucket_sizes[k]))
        for k in range(self._K):
            out[f"sampler_p{k}"] = float(self._p[k])
        self._hist[:] = 0
        return out
