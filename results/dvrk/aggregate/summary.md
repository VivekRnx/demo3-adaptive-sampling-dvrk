# dVRK Peg Transfer: uniform vs fixed, pre-registered metrics

Runs: uniform 5 seeds, fixed 5 seeds. 32 eval episodes every ~5k env steps, 0-300k.

## Steps to 50% (3-eval moving average)

- uniform: 5 of 5 runs never reach 50% by 300k (reported as > 300k).
- fixed: 5 of 5 runs never reach 50% by 300k (reported as > 300k).

## Per-arm mean [95% bootstrap CI] and fixed - uniform

| metric | uniform | fixed | fixed - uniform |
|---|---|---|---|
| auc | 0.2% [0.1, 0.3] | 0.3% [0.2, 0.4] | +0.1 pts [-0.1, +0.2] |
| success_300k | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0 pts [+0.0, +0.0] |
| last5_success | 0.1% [0.0, 0.4] | 0.1% [0.0, 0.4] | +0.0 pts [-0.3, +0.3] |
| max_eval_success | 3.1% [3.1, 3.1] | 3.1% [3.1, 3.1] | +0.0 pts [+0.0, +0.0] |
| last5_stage1 | 72.6% [67.5, 76.2] | 76.6% [69.6, 81.5] | +4.0 pts [-3.9, +11.2] |
| last5_stage2 | 45.9% [34.5, 54.6] | 43.6% [34.0, 50.8] | -2.3 pts [-15.6, +11.8] |
| last5_stage3 | 0.1% [0.0, 0.4] | 0.1% [0.0, 0.4] | +0.0 pts [-0.3, +0.3] |

stage1 = grasped, stage2 = grasped and lifted, stage3 = placed (success), each the share of
eval episodes that reached the stage, averaged over the last 5 evals (~280-300k).

## Per run

| arm | seed | AUC | success 300k | best eval | grasp | lift | place |
|---|---|---|---|---|---|---|---|
| fixed | 1 | 0.30% | 0.0% | 3.1% | 81% | 51% | 0.0% |
| fixed | 2 | 0.15% | 0.0% | 3.1% | 80% | 42% | 0.0% |
| fixed | 3 | 0.43% | 0.0% | 3.1% | 76% | 46% | 0.6% |
| fixed | 4 | 0.30% | 0.0% | 3.1% | 82% | 53% | 0.0% |
| fixed | 5 | 0.10% | 0.0% | 3.1% | 63% | 26% | 0.0% |
| uniform | 1 | 0.16% | 0.0% | 3.1% | 72% | 46% | 0.6% |
| uniform | 2 | 0.32% | 0.0% | 3.1% | 78% | 57% | 0.0% |
| uniform | 3 | 0.26% | 0.0% | 3.1% | 76% | 55% | 0.0% |
| uniform | 4 | 0.15% | 0.0% | 3.1% | 74% | 48% | 0.0% |
| uniform | 5 | 0.10% | 0.0% | 3.1% | 63% | 23% | 0.0% |
