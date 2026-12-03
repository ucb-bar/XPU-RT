#!/bin/bash
# servers.sh <n_plan> <port0> [map_port] [map_backend]: copy of Dima's isaac_hybrid/jobs/servers.sh with env paths.
# n plan servers (ports port0..) + optionally a map server, controller venv, no JAX preallocation; logs in $OUT/logs.
# PLANNER=mjx (MJX plan_server of the snapshot) | gmpc (host gmpc, v4 s1cap, COSTV1 0.1) | k3 (gmpc_k3_server.py: the K3
# gmpc_serve through $GMPC_K3_SOCK, sims/loco_hybrid/board_k3). Prints the PIDs.
N=$1; P0=$2; MP=${3:-}; MB=${4:-emc}
mkdir -p $OUT/logs
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
L=$RISKYBIRD_SIM/scripts/loco_hybrid
for i in $(seq 0 $((N-1))); do
  case "${PLANNER:-mjx}" in
  gmpc) GMPC_COSTV1=0.1 GMPC_THREADS=${GMPC_THREADS:-4} JAX_PLATFORMS=cpu \
          nohup $CTRL_PY -u $L/gmpc_server.py --port $((P0+i)) --seed $i --snapshot $SNAP4 > $OUT/logs/gmpc_$((P0+i)).log 2>&1 & ;;
  k3)   GMPC_COSTV1=0.1 JAX_PLATFORMS=cpu \
          nohup $CTRL_PY -u $L/gmpc_k3_server.py --port $((P0+i)) --seed $i --snapshot $SNAP4 --slot $i > $OUT/logs/gmpck3_$((P0+i)).log 2>&1 & ;;
  *)    nohup $CTRL_PY -u $SNAP/plan_server.py --port $((P0+i)) > $OUT/logs/plan_$((P0+i)).log 2>&1 & ;;
  esac
  echo $!
done
if [ -n "$MP" ]; then
  nohup $CTRL_PY -u $L/map_server.py --port $MP --backend $MB --snapshot $SNAP > $OUT/logs/map_$MP.log 2>&1 &
  echo $!
fi
