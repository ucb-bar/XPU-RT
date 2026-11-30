#!/bin/bash
# A14: L128 = trained FastDepth (SKIPS=1, width 1.0, decoder 512) at 128, width-1 isolated latency on cluster 0 and
# cluster 1, measured once alongside the 224 profile (same flow, MB_IR, ITERS=5). Not a solver input.
source /scratch2/dima/vsros_sweep/k1/env.sh
O=$VS/a8_fd128; L=$VS/logs/fd128; mkdir -p $L; export PROFILE_OUT_ROOT=$O/profile
cd $MB_ROOT
for c in 0 4; do
  hw=rvv_x60_c0; [ $c = 4 ] && hw=rvv_x60_c1
  G=$O/run_c$c/fastdepth/int8; mkdir -p $G; cp $O/build/fastdepth/int8/{graph.json,weights.npz,io.npz} $G/
  while :; do ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); awk "BEGIN{exit !($mb < 20)}" && break; sleep 30; done
  flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O/run_c$c MB_IR=$G/graph.json PROFILE_HW_NAME=$hw ITERS=5 \
    timeout 1800 bash scripts/run_model_k1.sh fastdepth int8 rvv_x60 $c > $L/fd128_c$c.log 2>&1
  echo "fd128 c$c rc=$? $(grep -a '^TOTAL' $L/fd128_c$c.log | awk '{print $NF}') ticks"
  flock /scratch2/dima/vsros_sweep/.k1_board timeout 30 ssh k1 "rm -f $MODELBLASTER_K1_REMOTE_ROOT/bin/fastdepth_int8_rvv_x60_harness*" </dev/null
  rm -rf $O/run_c$c/fastdepth_int8_rvv_x60_harness*
done
for d in $(find $PROFILE_OUT_ROOT/rvv_x60_c1 -type d -name topo_4); do mv $d $(dirname $d)/topo_0; done
