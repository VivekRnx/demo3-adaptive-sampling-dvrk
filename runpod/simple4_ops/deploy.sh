#!/usr/bin/env bash
# [BR=main] deploy.sh <seed:sampler> ... : bundle branch $BR (default main; the 2026-12 runs used dvrk), provision one 4090 pod per run for the first 8
# (account limit: 8 GPUs at once), queue the rest in next.txt for the harvester to start on the first
# pods that finish cleanly, then start the harvester. Each pod create is retried (GPU stock) for ~1 h.
# Log: ~/Documents/demo3/runs/simple4_ops/deploy.log
set -u
export BR=${BR:-main}
OPS=$HOME/Documents/demo3/runs/simple4_ops
cd $OPS
git -C $HOME/Documents/demo3/dvrk bundle create $OPS/dvrk.bundle $BR 2>&1 | tail -1
echo "[$(date '+%F %T')] deploy: $* ($BR at $(git -C $HOME/Documents/demo3/dvrk rev-parse --short $BR))"
n=0
for job in "$@"; do
  seed=${job%%:*}; s=${job##*:}; n=$((n + 1))
  if [ $n -le 8 ]; then
    ( bad=0
      for try in $(seq 1 30); do
        bash $OPS/provision_pod.sh $seed $s; rc=$?
        [ $rc = 0 ] && exit 0
        [ $rc = 3 ] && { bad=$((bad + 1)); [ $bad -ge 2 ] && { echo "GIVING UP on $s seed $seed: setup failed twice"; exit 1; }; }
        [ $rc = 2 ] || [ $rc = 3 ] || exit 1   # 2 = create/ssh/copy failed, 3 = setup failed; pod terminated
        sleep 120
      done ) &
    sleep 20
  else
    echo "dvrk_simple4_${s}_seed${seed}_runpod $seed $s" >> $OPS/next.txt
    echo "[$(date '+%F %T')] queued dvrk_simple4_${s}_seed${seed}_runpod for the first free pod"
  fi
done
wait
echo "[$(date '+%F %T')] deploy: provisioning finished; pods:"; cat $OPS/pods.txt
setsid nohup bash $OPS/harvest.sh >> $OPS/harvest.log 2>&1 < /dev/null &
echo "[$(date '+%F %T')] harvester started (pid $!)"
