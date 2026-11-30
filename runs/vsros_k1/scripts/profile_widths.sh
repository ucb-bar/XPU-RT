#!/bin/bash
# A6: width-2 and width-4 profiles (solver-input profiles, not results) of every network of the
# 8 runnable families, on cluster 0 (harts 0,1 / 0-3) and cluster 1 (harts 4,5 / 4-7), through
# run_model_k1.sh MB_CORES=<team> MB_SHARD_FACTOR=<width> (POOL=1 path), from the SAME staged IR
# as every other arm (MB_IR; weights/io copied), in a separate OUT_ROOT per width so the staged
# IRs in build/k1 are never touched. The generated sources are reused for the tuned ROS 2 objects.
source /scratch2/dima/vsros_sweep/k1/env.sh
T=$VS/${TUNED:-tuned}; L=$VS/logs/prof_widths${TUNED#tuned}; mkdir -p $L
export PROFILE_OUT_ROOT=$T/profile
MODELS=${MODELS:-"mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth"}
cd $MB_ROOT
for w in 2 4; do
  for c in 0 1; do
    if [ $w = 2 ]; then cores=$([ $c = 0 ] && echo 0,1 || echo 4,5); else cores=$([ $c = 0 ] && echo 0-3 || echo 4-7); fi
    O=$T/w${w}_c$c
    for m in $MODELS; do
      [ -f $O/$m/.done ] && { echo "SKIP $m w$w c$c"; continue; }
      SRC=$MB_ROOT/build/${STAGE:-k1}/$m/int8
      q=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("quant") or "int8")' $SRC/graph.json)   # A13a: fp32 trained net
      mkdir -p $O/$m/$q; cp $SRC/{graph.json,weights.npz,io.npz} $O/$m/$q/
      while :; do ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); echo "$(date -Is) $m w$w c$c $ic" >> $L/idle.log; awk "BEGIN{exit !($mb < 20)}" && break; sleep 30; done
      it=5; [ $m = yolov8_nano_sh ] && it=3
      flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O MB_IR=$O/$m/$q/graph.json MB_CORES=$cores MB_SHARD_FACTOR=$w ITERS=$it \
        timeout 1800 bash scripts/run_model_k1.sh $m $q rvv_x60 ${cores%%[-,]*} > $L/${m}_w${w}_c$c.log 2>&1
      rc=$?
      [ $rc = 0 ] || [ $m = fastdepth ] && touch $O/$m/.done
      echo "$m w$w c$c rc=$rc $(grep -ao 'max_abs_err=[0-9]*' $L/${m}_w${w}_c$c.log | head -1) $(grep -a '^TOTAL' $L/${m}_w${w}_c$c.log | awk '{print $NF}')"
      flock /scratch2/dima/vsros_sweep/.k1_board timeout 30 ssh k1 "rm -f $MODELBLASTER_K1_REMOTE_ROOT/bin/${m}_${q}_rvv_x60_harness*" </dev/null
      rm -rf $O/${m}_${q}_rvv_x60_harness*
    done
  done
done
echo PROFILE_WIDTHS_DONE
