#!/usr/bin/env bash
# Every 10 min: for each Runpod pod running a dVRK arm run, when the run ends, copy the run dir
# back to ~/Documents/demo3/runs/ and then terminate the pod (clean EXIT 0 and eval reached 300k)
# or stop it (anything else; disk kept for inspection). Log: ~/Documents/demo3/runs/simple4_ops/harvest.log (simple4 series)
# Pods: one line per pod in $PODS: <pod-name> <pod-id> <ip> <ssh-port> <run-name>
# Reuse: if $NEXT has lines "<run-name> <seed> <sampler>", a pod whose run ended cleanly is not
# terminated; the first queued run is started on it (STALL_MIN=20) and its line in $PODS updated.
set -u
PODS=$HOME/Documents/demo3/runs/simple4_ops/pods.txt
R=$HOME/.local/bin/runpodctl
K=$HOME/.ssh/id_ed25519_runpod
OUT=$HOME/Documents/demo3/runs
NEXT=$HOME/Documents/demo3/runs/simple4_ops/next.txt; touch $NEXT
log() { echo "[$(date '+%F %T')] $*"; }
done_file=$HOME/Documents/demo3/runs/simple4_ops/harvest.done; touch $done_file

while true; do
  left=0
  while read -r pod id ip port run; do
    [ -z "$pod" ] && continue
    grep -qx "$pod" $done_file && continue
    left=$((left + 1))
    S="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 -p $port root@$ip"
    st=$(timeout 60 $S "L=/workspace/demo3/runs/$run/train.log; q=/workspace/demo3/runs/queue.log;
         if tail -1 \$L 2>/dev/null | grep -q '^EXIT'; then tail -1 \$L;
         elif grep -q 'STOP:' \$q 2>/dev/null; then echo QUEUESTOP; else echo RUNNING; fi" < /dev/null 2>/dev/null)
    [ -z "$st" ] && { log "$pod: unreachable"; continue; }
    [ "$st" = RUNNING ] && continue
    log "$pod: run $run ended ($st); copying"
    rsync -a -e "ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -p $port" \
      root@$ip:/workspace/demo3/runs/$run root@$ip:/workspace/demo3/runs/queue.log "$OUT/" 2>&1 | tail -2
    mv -f "$OUT/queue.log" "$OUT/$run/queue_pod.log" 2>/dev/null
    last=$(python3 -c "import csv; print(max(int(float(r['step'])) for r in csv.DictReader(open('$OUT/$run/eval.csv'))))" 2>/dev/null || echo 0)
    if [ "$st" = "EXIT 0" ] && [ "$last" -ge 299000 ] && [ -f "$OUT/$run/models/agent_300000.pt" ]; then
      log "$pod: copied ($(du -sh $OUT/$run | cut -f1), last eval $last)"
      if read -r nrun nseed nsamp < $NEXT && [ -n "$nrun" ]; then
        if timeout 60 $S "cd /workspace/demo3/dvrk && mv /workspace/demo3/runs/queue.log /workspace/demo3/runs/queue_$run.log; TASK=surrol-peg-transfer-simple4 PREFIX=dvrk_simple4 SEEDS=$nseed SAMPLERS=$nsamp LABEL=runpod STALL_MIN=20 setsid nohup bash scripts/dvrk_queue.sh > /workspace/demo3/runs/queue.log 2>&1 < /dev/null &" < /dev/null; then
          sed -i 1d $NEXT
          sed -i "s/^$pod \(.*\) $run\$/$pod \1 $nrun/" $PODS
          log "$pod: reused, started $nrun"; continue
        fi
        log "$pod: REUSE FAILED; terminating"
      fi
      log "$pod: terminating pod $id"
      $R pod remove $id > /dev/null 2>&1 && log "$pod: terminated" || log "$pod: TERMINATE FAILED"
    else
      log "$pod: NOT CLEAN (status '$st', last eval $last); stopping pod $id, disk kept"
      $R pod stop $id > /dev/null 2>&1 && log "$pod: stopped" || log "$pod: STOP FAILED"
    fi
    echo "$pod" >> $done_file
  done < <(cat $PODS)
  [ $left = 0 ] && { log "all pods harvested"; exit 0; }
  sleep 600
done
