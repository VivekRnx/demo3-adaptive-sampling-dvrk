#!/usr/bin/env bash
# provision_pod.sh <seed> <sampler>: create a 4090 pod, copy code + demos, run setup + tests, start the
# simple4 run dvrk_simple4_<sampler>_seed<seed>_runpod. Appends "<pod> <id> <ip> <port> <run>" to pods.txt.
# (Adapted from the 2026-12-06 arms provisioning script; task surrol-peg-transfer-simple4.)
set -uo pipefail
BR=${BR:-main}  # branch inside the bundle (set by deploy.sh; the 2026-12 runs used dvrk)
SEED=$1; S=$2; NAME=simple4-${S:0:1}${SEED}; RUN=dvrk_simple4_${S}_seed${SEED}_runpod
OPS=$HOME/Documents/demo3/runs/simple4_ops
R=$HOME/.local/bin/runpodctl
K=$HOME/.ssh/id_ed25519_runpod
B=$OPS/dvrk.bundle
D=$HOME/Documents/demo3/demos/surrol
log() { echo "[$(date '+%F %T')] $NAME: $*"; }
# any failure: terminate the pod (so nothing bills unattended), drop it from pods.txt, exit 2 = retry
fail() { log "$*"; [ -n "${ID:-}" ] && { $R pod remove $ID > /dev/null 2>&1 && log "terminated $ID" || log "TERMINATE FAILED $ID"; }
         [ -n "${ID:-}" ] && sed -i "/ $ID /d" $OPS/pods.txt; exit ${CODE:-2}; }
ID=""
ENV=$(python3 -c "import json,sys; print(json.dumps({'NVIDIA_DRIVER_CAPABILITIES':'all','PUBLIC_KEY':sys.argv[1]}))" "$(cat $K.pub)")

out=$($R pod create --template-id runpod-torch-v280 --gpu-id "NVIDIA GeForce RTX 4090" --cloud-type SECURE \
  --min-cuda-version 13.0 --name $NAME --container-disk-in-gb 40 --volume-in-gb 80 --volume-mount-path /workspace \
  --ports "22/tcp" --env "$ENV" --wait --wait-timeout 15m 2>$OPS/$NAME.create.err)
rc=$?
ID=$(echo "$out" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])" 2>/dev/null)
[ -z "$ID" ] && ID=$(grep -o '"id": *"[a-z0-9]*"' $OPS/$NAME.create.err | head -1 | cut -d'"' -f4)
[ $rc = 0 ] || fail "CREATE FAILED rc=$rc id=${ID:-none}: $(grep -v 'is available' $OPS/$NAME.create.err | tail -1)"
read IP PORT VC < <($R pod get $ID 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['ssh']['ip'], d['ssh']['port'], d.get('vcpuCount'))")
log "created $ID ssh $IP:$PORT vcpu $VC"
echo "$NAME $ID $IP $PORT $RUN" >> $OPS/pods.txt
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $PORT root@$IP"
for i in $(seq 1 20); do $SSH true 2>/dev/null && break; sleep 10; done
$SSH 'mkdir -p /workspace/demo3/demos/surrol /workspace/demo3/runs' || fail "SSH FAILED"
scp -q -i $K -o IdentitiesOnly=yes -P $PORT $B root@$IP:/workspace/dvrk.bundle && \
scp -q -i $K -o IdentitiesOnly=yes -P $PORT $D/peg-transfer-{rgb,state}-25.pkl $D/peg-transfer4-rgb-25.pkl \
    $D/peg-transfer4g-rgb-25.pkl $D/peg-transfer-simple4-rgb-25.pkl root@$IP:/workspace/demo3/demos/surrol/ \
  || fail "COPY FAILED"
log "copied; running setup"
$SSH 'git clone -q -b '$BR' /workspace/dvrk.bundle /workspace/demo3/dvrk && bash /workspace/demo3/dvrk/runpod/setup.sh dvrk > /workspace/setup.log 2>&1; grep -aE "GL_RENDERER|RENDER_OK|checks passed|True NVIDIA" /workspace/setup.log' > $OPS/$NAME.setup 2>&1
grep -q "58/58 checks passed" $OPS/$NAME.setup && grep -q "GL_RENDERER=NVIDIA" $OPS/$NAME.setup \
  || CODE=3 fail "SETUP CHECK FAILED: $(tr '\n' ' ' < $OPS/$NAME.setup)"
log "setup ok; starting $RUN"
# self-stop: 45 min after the queue ends (harvester polls every 10 min and terminates clean pods first),
# the pod stops itself so a powered-off laptop cannot leave it billing for the GPU. Pod env (pod id + pod key)
# is read from PID 1 because ssh sessions do not inherit it.
$SSH 'tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(POD_ID|API_KEY)=" | sed "s/^/export /" > /workspace/podenv.sh; . /workspace/podenv.sh; command -v runpodctl > /dev/null && [ -n "$RUNPOD_POD_ID" ] && [ -n "$RUNPOD_API_KEY" ] && echo SELFSTOP_OK' | grep -q SELFSTOP_OK && log "self-stop available" || log "WARNING: self-stop unavailable (runpodctl or pod env missing); harvester only"
timeout 60 $SSH "cd /workspace/demo3/dvrk && setsid nohup bash -c 'TASK=surrol-peg-transfer-simple4 PREFIX=dvrk_simple4 SEEDS=$SEED SAMPLERS=$S LABEL=runpod STALL_MIN=20 bash scripts/dvrk_queue.sh > /workspace/demo3/runs/queue.log 2>&1; echo QUEUE_DONE >> /workspace/demo3/runs/queue.log; sleep 2700; . /workspace/podenv.sh; runpodctl pod stop \$RUNPOD_POD_ID >> /workspace/selfstop.log 2>&1 || runpodctl stop pod \$RUNPOD_POD_ID >> /workspace/selfstop.log 2>&1' > /dev/null 2>&1 < /dev/null &"
for i in $(seq 1 40); do $SSH "grep -aq BC_L /workspace/demo3/runs/$RUN/train.log" 2>/dev/null && { log "RUNNING $RUN"; exit 0; }; sleep 30; done
log "NO BC_L after 20 min; check /workspace/demo3/runs/queue.log"
