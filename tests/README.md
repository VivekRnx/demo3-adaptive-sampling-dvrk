# Sampler tests (CPU only)

Run from the worktree root with the `demo3` conda env. Nothing touches the GPU.

```bash
CUDA_VISIBLE_DEVICES="" python tests/test_stage_sampler.py      # 39 checks, ~10 min
# bit-for-bit check of sampler=uniform against the baseline training code (505b8d3):
git worktree add --detach ../repo-505b8d3 505b8d3
CUDA_VISIBLE_DEVICES="" python tests/bitwise_uniform.py dump ../repo-505b8d3 /tmp/a.pt
CUDA_VISIBLE_DEVICES="" python tests/bitwise_uniform.py dump .               /tmp/b.pt
CUDA_VISIBLE_DEVICES="" python tests/bitwise_uniform.py compare /tmp/a.pt /tmp/b.pt
```

Both exit non-zero on failure. `output/` holds the output of the runs at the commit that added them.
The tests redirect `Buffer`'s hardcoded `cuda:0` device and `torch.cuda.mem_get_info()` to the CPU
(`_common.py`); the buffer code itself is not modified.
