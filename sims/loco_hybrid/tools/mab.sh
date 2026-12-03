#!/bin/bash
# mab.sh TAG "B_MAP_SERVER_ARGS" [FRAMES]: map servers A = --backend mini (MiniMap, torch) and B (args, e.g. --backend k3
# --exec ... or --sock ...), map_ab.py on recorded frames (default the 106x60 set, the Isaac camera size).
source /scratch2/sam/rockydata/hil/hil_env.sh; L=$RISKYBIRD_SIM/scripts/loco_hybrid; T=$1; BA=$2
FR=${3:-/scratch2/sam/rockydata/k3/emap/frames_106x60.bin}
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
PA=$((7400 + RANDOM % 100)); PB=$((PA + 100))
$CTRL_PY -u $L/map_server.py --port $PA --backend mini --device ${MAB_DEV:-cuda:0} --snapshot $SNAP > $OUT/logs/mab_${T}_a.log 2>&1 & A=$!
$CTRL_PY -u $L/map_server.py --port $PB $BA --snapshot $SNAP > $OUT/logs/mab_${T}_b.log 2>&1 & B=$!
for i in $(seq 60); do grep -q "map server" $OUT/logs/mab_${T}_a.log && grep -q "map server" $OUT/logs/mab_${T}_b.log && break; sleep 1; done
$CTRL_PY $(dirname $0)/map_ab.py $FR $PA $PB --json $OUT/logs/mab_${T}.json
kill $A $B 2>/dev/null; wait 2>/dev/null
