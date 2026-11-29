#!/bin/bash
# Width-1 profiles of every network on cluster 0 (hart 0) and cluster 1 (hart 4), clean ModelBlaster kernels.
# Solver inputs + period derivation (PREDECLARE: profiling runs are not results).
source /scratch2/dima/vsros_sweep/k1/env.sh
cd $MB_ROOT
export PROFILE_OUT_ROOT=$XPURT_ROOT/gen_k1c/profile MB_TOPO_RELATIVE=1
L=$VS/logs/prof
MODELS=${MODELS:-"mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth vint"}
for m in $MODELS; do
  for c in 0 4; do
    hw=rvv_x60_c0; [ $c = 4 ] && hw=rvv_x60_c1
    f=$(ls $PROFILE_OUT_ROOT/$hw/spacemit_x60/$m/$m.int8/*/topo_[04]/results.csv 2>/dev/null | head -1)
    [ -n "$f" ] && { echo "SKIP $m c$c"; continue; }
    it=5; case $m in vint|yolov8_nano_sh) it=3;; esac
    while :; do
      ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+')
      echo "$(date -Is) $m c$c idle: $ic" >> $L/idle.log
      awk "BEGIN{exit !($mb < 20)}" && break
      echo "busy ($mb), waiting"; sleep 60
    done
    T0=$(date +%s)
    PROFILE_HW_NAME=$hw ITERS=$it timeout 3600 bash scripts/run_model_k1.sh $m int8 rvv_x60 $c > $L/${m}_c$c.log 2>&1
    rc=$?
    echo "$m c$c rc=$rc $(( $(date +%s)-T0 ))s $(grep -ao 'max_abs_err=[0-9]*' $L/${m}_c$c.log | head -1) $(grep -a '^TOTAL' $L/${m}_c$c.log)"
    timeout 30 ssh k1 "rm -f $MODELBLASTER_K1_REMOTE_ROOT/bin/${m}_int8_rvv_x60_harness*" </dev/null
  done
done
echo PROFILE_ALL_DONE
# K1 single-core runs file cluster-1 profiles under topo_4 (MB_TOPO_RELATIVE is ignored on k1
# without MB_CORES); XPU-RT looks width-1 up as topo_0, so move them.
for d in $(find $PROFILE_OUT_ROOT/rvv_x60_c1 -type d -name topo_4); do rm -rf $(dirname $d)/topo_0; mv $d $(dirname $d)/topo_0; done
