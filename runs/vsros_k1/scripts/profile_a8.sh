#!/bin/bash
# A11 rerun inputs: width-1 profiles (cluster 0 hart 0, cluster 1 hart 4) of every network on the A8 builds
# (a8_recal/build, staged unchanged into modelblaster/build/k1_a8), via run_model_k1.sh MB_IR, filed in
# xpurt/gen_k1c_a8 (solver input, not results), plus dispatch graphs from the same IRs. Then width-2/4 profiles
# (profile_widths.sh with STAGE=k1_a8 TUNED=tuned_a8). Every run holds the K1 board lock; idle check per run.
source /scratch2/dima/vsros_sweep/k1/env.sh
A=/scratch2/dima/vsros_sweep/a8_recal; S=$MB_ROOT/build/k1_a8; L=$VS/logs/prof_a8; mkdir -p $L
export PROFILE_OUT_ROOT=$XPURT_ROOT/gen_k1c_a8/profile
# Sources (A8 / A11 / A13a): dronet*, yolov8_nano*, fastdepth = a8_recal/build (int8); mlp_control_sa/_sf = a11_mlp/build
# (int8, real-rollout calibration); mlp_control, mlp_control_sd = fp32 codegen build (A13a), extracted into build/k1_a8/<m>/fp32.
# A13a fp32 IRs from the mlp agent (byte-identical to an own extract, checked); A14 fastdepth 224 trained (a8_fd224).
src_of() { case $1 in mlp_control|mlp_control_sd) echo /scratch2/dima/vsros_sweep/a11_mlp/a13a/fp32/k1/$1/fp32;; mlp_control_s[abf]) echo /scratch2/dima/vsros_sweep/a11_mlp/build/$1/int8;; fastdepth) echo $VS/a8_fd224/build/fastdepth/int8;; yolov8_nano*) echo /scratch2/dima/vsros_sweep/a15_chunkfix/build/k1/$1/int8;; *) echo $A/build/$1/int8;; esac; }
q_of() { case $1 in mlp_control|mlp_control_sd) echo fp32;; *) echo int8;; esac; }
MODELS=${MODELS:-"mlp_control mlp_control_sa mlp_control_sd mlp_control_sf dronet dronet_sb dronet_sc dronet_sd dronet_se dronet_sf dronet_sg yolov8_nano yolov8_nano_sc yolov8_nano_se yolov8_nano_sf yolov8_nano_sh fastdepth"}
cd $MB_ROOT
for m in $MODELS; do
  q=$(q_of $m); src=$(src_of $m)
  mkdir -p $S/$m/int8; for f in graph.json weights.npz io.npz; do cmp -s $src/$f $S/$m/int8/$f || cp $src/$f $S/$m/int8/; done
  # build/k1_a8/<m>/int8 = the staged IR every A8 build uses (named int8 for the walker's staging; graph.json carries its own quant)
  $PY -m modelblaster.pipeline.emit_dispatch_graph --ir $S/$m/int8/graph.json --out-root $XPURT_ROOT/gen_k1c_a8/vmfb --target spacemit_x60 --hw rvv_x60 > /dev/null
  for c in 0 4; do
    hw=rvv_x60_c0; [ $c = 4 ] && hw=rvv_x60_c1
    O=$VS/a8_prof/c$c; mkdir -p $O/$m/$q; cp $S/$m/int8/{graph.json,weights.npz,io.npz} $O/$m/$q/
    [ -n "$(ls $PROFILE_OUT_ROOT/$hw/spacemit_x60/$m/$m.$q/*/topo_[04]/results.csv 2>/dev/null)" ] && { echo "SKIP $m c$c"; continue; }
    it=5; [ $m = yolov8_nano_sh ] && it=3
    while :; do ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); echo "$(date -Is) $m c$c $ic" >> $L/idle.log; awk "BEGIN{exit !($mb < 20)}" && break; sleep 30; done
    flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O MB_IR=$O/$m/$q/graph.json PROFILE_HW_NAME=$hw ITERS=$it \
      timeout 3600 bash scripts/run_model_k1.sh $m $q rvv_x60 $c > $L/${m}_c$c.log 2>&1
    echo "$m c$c rc=$? $(grep -aoE 'max_abs_err=[0-9.eE+-]+( max_rel_err=[0-9.eE+-]+)?' $L/${m}_c$c.log | head -1) $(grep -a '^TOTAL' $L/${m}_c$c.log | awk '{print $NF}')"
    flock /scratch2/dima/vsros_sweep/.k1_board timeout 30 ssh k1 "rm -f $MODELBLASTER_K1_REMOTE_ROOT/bin/${m}_int8_rvv_x60_harness*" </dev/null
    rm -rf $O/${m}_${q}_rvv_x60_harness*
  done
done
for d in $(find $PROFILE_OUT_ROOT/rvv_x60_c1 -type d -name topo_4); do rm -rf $(dirname $d)/topo_0; mv $d $(dirname $d)/topo_0; done
echo A8_W1_DONE
STAGE=k1_a8 TUNED=tuned_a8 MODELS="$MODELS" $VS/scripts/profile_widths.sh
