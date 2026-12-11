#!/bin/bash
# p2_cells.sh: the iso_V4G_hf cells with the MPC on the K3 (session up on $GMPC_K3_SOCK): one plan server, 8 X100
# threads (the one-robot deployment), envs served in turn. --lat none (planner swap only) and --lat k3board.
J=$(dirname $0)
CELLS="--scenario hfgrid --cells stairs:0.3,rough:1.0,rubble:0.5 --seeds 0,1,2"
export PLANNER=k3 GMPC_THREADS=8 GMPC_K3_PINS="0,1,2,3,4,5,6,7"
bash $J/job.sh iso_V4G_hf_k3 1 8300 none $CELLS --arb fixed --cfg N256_H25_D4_w --map grid
bash $J/job.sh iso_V4G_hf_k3board 1 8400 none $CELLS --arb fixed --cfg N256_H25_D4_w --map grid --lat k3board
echo "$(date -u +%T) P2_CELLS_DONE" >> $OUT/progress.log
