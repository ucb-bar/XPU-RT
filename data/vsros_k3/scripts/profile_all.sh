#!/bin/bash
# vsros_sweep K3: isolated profiles (solver inputs, not results), every (model, kind, width), one board job at a time.
source /scratch2/dima/vsros_sweep/k3/env.sh
export PROFILE_OUT_ROOT=$XPURT_ROOT/gen_vs/profile ITERS=${ITERS:-11}
mkdir -p $VS/logs/prof; cd $MB_ROOT
for m in ${MODELS:-mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth}; do
 for kind in x100 a100; do
  if [ $kind = x100 ]; then tgt=ime_k3_x100; base=0; else tgt=ime_k3_a100; base=8; fi
  for w in ${WIDTHS:-1 2 4 8}; do
    log=$VS/logs/prof/profile_${m}_${kind}_w${w}.log
    [ -f $log.done ] && continue
    if [ $w = 1 ]; then flock /scratch2/dima/mb_k3_ports/.board_queue timeout 900 bash scripts/run_model_k3.sh $m int8 $tgt $base > $log 2>&1
    else MB_CORES=${base}-$((base+w-1)) MB_SHARD_FACTOR=$w flock /scratch2/dima/mb_k3_ports/.board_queue timeout 900 bash scripts/run_model_k3.sh $m int8 $tgt $base > $log 2>&1; fi
    rc=$?; [ $rc = 0 ] && touch $log.done
    echo "$m $kind w$w rc=$rc $(grep -E '^(PASS|FAIL)|^TOTAL|wall_clock|in-binary' $log | tr '\n' ' ')"
    # prune the harness binary this run built (disk); keep the IR and the profile
    rm -rf $MB_ROOT/build/k3/${m}_int8_*_harness* 2>/dev/null
    sleep 3
  done
 done
done
echo "=== profiles done $(date -Is)"
