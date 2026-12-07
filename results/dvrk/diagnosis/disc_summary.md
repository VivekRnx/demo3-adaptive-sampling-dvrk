# Stage-2 discriminator at 300k: demo states vs the agent's own states

tanh(D2) is the learned bonus within stage 2 (reward = 1 + (3*stage + tanh(D_stage)) / 9).

| run | demo lifted states: mean tanh(D2) | corr with demo block-goal xy | agent lifted states (eval, last 5): mean tanh(D2) |
|---|---|---|---|
| uniform seed 1 | +1.00 | +0.02 | -0.96 |
| uniform seed 2 | +1.00 | +0.05 | -0.93 |
| uniform seed 3 | +0.99 | +0.02 | -0.93 |
| uniform seed 4 | +1.00 | +0.01 | -0.97 |
| uniform seed 5 | +0.99 | +0.04 | -0.98 |
| fixed seed 1 | +1.00 | -0.11 | -0.96 |
| fixed seed 2 | +1.00 | -0.01 | -0.97 |
| fixed seed 3 | +1.00 | +0.01 | -0.88 |
| fixed seed 4 | +0.99 | -0.04 | -0.92 |
| fixed seed 5 | +1.00 | -0.02 | -0.96 |
