# Pod scripts for the simple4 series (2026-12-07/08)

Copies of the scripts that ran the `surrol-peg-transfer-simple4` uniform/fixed series on Runpod.
They were run from `~/Documents/demo3/runs/simple4_ops/` (paths inside point there). The only change since is the
bundled branch: `BR` (default `main`); the original runs bundled the since-merged `dvrk` branch (`BR=dvrk`).

- `deploy.sh seed:sampler ...` — bundles branch `$BR` (default `main`), provisions one RTX 4090 pod per run for the
  first 8 (account limit), queues the rest in `next.txt`, then starts the harvester.
- `provision_pod.sh <seed> <sampler>` — creates the pod, copies code bundle + demos, runs `runpod/setup.sh`
  (requires 58/58 checks and NVIDIA GL), starts `scripts/dvrk_queue.sh`. Terminates the pod on any failure.
- `harvest.sh` — every 10 min, rsyncs finished runs back, terminates clean pods (or reuses one for a
  queued run), stops unclean ones with the disk kept.

Command used: `bash deploy.sh 1:fixed 2:uniform 2:fixed 3:uniform 3:fixed 4:uniform 4:fixed 5:uniform 5:fixed`
(uniform seed 1 ran on the laptop via `scripts/launch_dvrk.sh`).

Adaptive seeds 2–4 (2026-12-08) used `bash deploy.sh 2:adaptive 3:adaptive 4:adaptive`, with a self-stop added
to `provision_pod.sh`: 45 min after a pod's run ends, the pod stops itself (`runpodctl pod stop`, using the pod's
own id and pod-scoped key read from its environment), so a laptop that is off cannot leave it billing for the GPU.
The harvester normally copies and terminates the pod before then.
