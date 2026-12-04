# Baseline (uniform sampling): 5 seeds, ms-stack-cube-semi, RGB

All five seeds use the same training code (`505b8d3` under `demo3/`) and identical settings apart from the seed. Each ran for 300k env steps. Seeds 1, 3 and 5 ran on an RTX 5070 Laptop; seeds 2 and 4 on an RTX 5060 Laptop.

To regenerate the files in this folder, run from the repo root:

```bash
B=results/baseline
python tools/aggregate_seeds.py $B/aggregate_5seeds seed1=$B/seed1_shilpitha/eval.csv \
  seed2=$B/seed2_vivek/eval.csv seed3=$B/seed3_shilpitha/eval.csv \
  seed4=$B/seed4_vivek/eval.csv seed5=$B/seed5_shilpitha/eval.csv
```

## Results

Budget: 300k env steps. Each eval runs 32 episodes, every ~5k steps.

| Metric | S1 | S2 | S3 | S4 | S5 | Mean ± sd (across seeds) |
|---|---|---|---|---|---|---|
| Mean of last 5 evals | 70.0% | 80.0% | 86.9% | 73.1% | 74.4% | **76.9% ± 6.7%** |
| Mean success over 0–300k (area under curve) | 29.0% | 33.8% | 40.9% | 34.0% | 38.8% | **35.3% ± 4.7%** |
| First step where the 5-eval average reaches ≥ 50% | 200k | 186k | 166k | 186k | 171k | **182k ± 13k** |
| First success | 131k | 106k | 115k | 101k | 91k | 109k ± 15k |

`summary.txt` has more metrics and 95% confidence intervals. `seed_metrics.csv` has the per-seed values. `seeds_curves.png` shows each seed's curve and the mean with its spread.

## How to read it

- **The seeds differ mostly in timing.** Success first appears between 91k and 131k steps. All five seeds then plateau at 70–87% success.
- **The spread across seeds** is largest mid-run (sd 15 points at 150k) and small late in the run (sd about 6 points at 250k).
- **A single eval is noisy:** about ±7.5 points of binomial noise. Always average several evals; never use the best single eval.
- **Smallest detectable improvement with 5 seeds per method** (two-sided t-test, α = .05, power = .8):
  - about 13 points on the last-5-eval mean
  - about 9 points on the area under the curve
  - about 25k steps on the first step reaching 50%

## Proposed metrics for comparing samplers

To be fixed before the adaptive-sampler results come in:

- **Primary:** mean success over 0–300k (area under curve), or the first step where the 5-eval average reaches ≥ 50%.
- **Secondary:** mean of the last 5 evals up to 300k.
