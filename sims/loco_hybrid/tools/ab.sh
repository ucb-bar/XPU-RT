#!/bin/bash
# ab.sh TAG "B_SERVER_ARGS" [plan_ab args]: fresh host-library server A and gmpc_k3_server.py B (args), plan_ab.py.
source /scratch2/sam/rockydata/hil/hil_env.sh; L=$RISKYBIRD_SIM/scripts/loco_hybrid; T=$1; BA=$2; shift 2
export GMPC_COSTV1=0.1 GMPC_THREADS=${GMPC_THREADS:-2} JAX_PLATFORMS=cpu
PA=$((7700 + RANDOM % 200)); PB=$((PA + 300))
$CTRL_PY -u $L/gmpc_server.py --port $PA --snapshot $SNAP4 > $OUT/logs/ab_${T}_a.log 2>&1 & A=$!
$CTRL_PY -u $L/gmpc_k3_server.py --port $PB --snapshot $SNAP4 $BA --trace $OUT/logs/ab_${T}_trace.npz > $OUT/logs/ab_${T}_b.log 2>&1 & B=$!
for i in $(seq 60); do grep -q "plan server on" $OUT/logs/ab_${T}_a.log && grep -q "plan server on" $OUT/logs/ab_${T}_b.log && break; sleep 1; done
$CTRL_PY $(dirname $0)/plan_ab.py $PA $PB --json $OUT/logs/ab_${T}.json "$@" | tail -${AB_TAIL:-1}
kill $A $B 2>/dev/null; wait 2>/dev/null
