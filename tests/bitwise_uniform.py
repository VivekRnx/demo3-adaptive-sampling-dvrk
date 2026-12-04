"""Bit-for-bit check of the sampler=uniform path against another code root.

    CUDA_VISIBLE_DEVICES="" python tests/bitwise_uniform.py dump  <code_root> <out.pt>
    CUDA_VISIBLE_DEVICES="" python tests/bitwise_uniform.py compare <a.pt> <b.pt>

`dump` builds the buffer that <code_root>'s train.py builds for sampler=uniform with a fixed seed, adds
the same online data, calls sample() 100 times, and saves every index set drawn by both SliceSamplers
(demo half and online half) plus a SHA-256 of every returned tensor. Run it in a separate process per
code root so the imports cannot mix.
"""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from _common import add_online, make_cfg, seed_all, to_cpu, use_code_root  # noqa: E402

N = 100


def sha(x):
    if hasattr(x, "items"):  # TensorDict obs
        return hashlib.sha256(b"".join(sha(v).encode() for _, v in sorted(x.items(True, True)))).hexdigest()
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def dump(root, out):
    use_code_root(root)
    import storage.ensemble_buffer as eb
    try:  # the new code imports this in train.py; import it so any import side effect would show up
        import storage.stage_sampler  # noqa: F401
        has_new = True
    except ImportError:
        has_new = False
    cfg = make_cfg("rgb", "uniform")
    # train.py: buffer_cls = EnsembleBuffer (use_demos); the new code only switches if sampler != uniform
    buffer_cls = eb.EnsembleBuffer
    seed_all(1)
    buf = to_cpu(buffer_cls(cfg))
    add_online(buf)
    assert type(buf) is eb.EnsembleBuffer
    cap = {"demo": [], "online": []}
    for name, s in [("demo", buf._offline_buffer._buffer._sampler), ("online", buf._buffer._sampler)]:
        f0 = s.sample
        def rec(storage, bs, f0=f0, name=name):
            r = f0(storage, bs)
            cap[name].append((r[0][0] if isinstance(r[0], tuple) else r[0]).clone())
            return r
        s.sample = rec
    torch.manual_seed(1234)
    hashes = []
    for _ in range(N):
        obs, act, rew, task = buf.sample()
        hashes.append((sha(obs), sha(act), sha(rew), task is None))
    torch.save(dict(root=root, has_stage_sampler=has_new, idx=cap, hashes=hashes,
                    rng_after=torch.get_rng_state()), out)
    print(f"{root}: {len(cap['demo'])} demo + {len(cap['online'])} online index sets saved to {out}")


def compare(a, b):
    A, B = torch.load(a, weights_only=False), torch.load(b, weights_only=False)
    print(f"A = {A['root']} (stage_sampler.py present: {A['has_stage_sampler']})")
    print(f"B = {B['root']} (stage_sampler.py present: {B['has_stage_sampler']})")
    ok = True
    for half in ("demo", "online"):
        same = [torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(A["idx"][half], B["idx"][half])]
        n = len(A["idx"][half])
        good = n == N and len(B["idx"][half]) == N and all(same)
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {half} half: {sum(same)}/{N} index sets identical "
              f"({A['idx'][half][0].numel()} indices each)")
    hs = [x == y for x, y in zip(A["hashes"], B["hashes"])]
    ok &= all(hs) and len(hs) == N
    print(f"[{'PASS' if all(hs) else 'FAIL'}] returned obs/action/reward tensors: {sum(hs)}/{N} SHA-256 identical")
    r = torch.equal(A["rng_after"], B["rng_after"])
    ok &= r
    print(f"[{'PASS' if r else 'FAIL'}] torch RNG state after 100 samples identical")
    print("BIT-FOR-BIT IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
