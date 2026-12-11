#!/bin/bash
# k3mmserve_periodic_remote.sh: started by serve_mm.sh's socat (K3_SERVE_SCRIPT); the periodic lockstep session:
# the XPU-RT table $K3_TABLE on a virtual clock in 20 ms windows (canonical walker `mm --serve-periodic`), SCHED_FIFO 20
# as the K3 study's walker runs.
exec $ARBITER_SSH "cd $K3_REMOTE && exec ./k3ir mm --models ${K3_MODELS:-mm/p2/models_c2.txt} --tables $K3_TABLE --serve-periodic ${K3_SPEC:-mm/p2/serve_spec_p.txt} --window-ms 20 --fifo ${K3_FIFO:-20} --shed ${K3_SHED:-0} --pool 1 --out /tmp/sam_mmp"
