#!/bin/bash
# A21 variant profiles on K1 (solver-input profiles, reported next to int8): yolov8 rungs {int8 (per-channel), mixed},
# fastdepth {int8 (per-channel), mixed, mixed_rule}; width 1 on cluster 0 (hart 0) and cluster 1 (hart 4).
# Code: own worktree of ModelBlaster a21-islands-k1 (a3aa4e56) at /scratch/dima/vsros_k1_bulk/mb_a21.
# Host: run_model_k1.sh builds the binary (MB_IR, ITERS=5); its deploy step is cut off by the ssh shim outside a job.
# Board: ONE arbiter job per (net, variant, cluster) runs ModelBlaster's own k1_runner (same args as run_model_k1.sh
# step 5) with the ssh/scp shims, i.e. through $ARBITER_SSH.
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
export ARBITER_AGENT=claude-k1; A=/scratch2/sam/arbiter/bin/arbiter
M=/scratch/dima/vsros_k1_bulk/mb_a21; export PYTHONPATH=$M/src:$M
SRC=/scratch/dima/vsros_sweep_a21/build/k1; O=/scratch/dima/vsros_k1_bulk/a21_prof; PO=$VS/xpurt/gen_k1c_a21/profile
L=$VS/logs/a21_prof; mkdir -p $O $L $PO $VS/arb
JOBS=()
for nv in yolov8_nano:int8 yolov8_nano:mixed yolov8_nano_sc:int8 yolov8_nano_sc:mixed yolov8_nano_se:int8 yolov8_nano_se:mixed \
          yolov8_nano_sf:int8 yolov8_nano_sf:mixed yolov8_nano_sh:int8 yolov8_nano_sh:mixed fastdepth:int8 fastdepth:mixed fastdepth:mixed_rule; do
  m=${nv%%:*}; v=${nv##*:}
  for c in 0 4; do
    hw=rvv_x60_c0_$v; [ $c = 4 ] && hw=rvv_x60_c1_$v
    [ -n "$(ls $PO/$hw/spacemit_x60/$m/$m.int8/*/topo_[04]/results.csv 2>/dev/null)" ] && continue
    OR=$O/${v}_c$c; G=$OR/$m/int8; mkdir -p $G; cp $SRC/$m/$v/{graph.json,weights.npz,io.npz} $G/
    it=5; [ $m = yolov8_nano_sh ] && it=3
    # host build (deploy refused by the shim: no ARBITER_SSH here)
    ( cd $M && PATH=$VS/arb/shim:$PATH OUT_ROOT=$OR MB_IR=$G/graph.json PROFILE_HW_NAME=$hw ITERS=$it \
        timeout 3600 bash scripts/run_model_k1.sh $m int8 rvv_x60 $c > $L/${m}_${v}_c${c}_build.log 2>&1 )
    BIN=$OR/${m}_int8_rvv_x60_harness; [ -x $BIN ] || { echo "$m $v c$c BUILD_FAIL"; continue; }
    grep -a "picks\|reference" $G/generated/kernel_picks.json > /dev/null 2>&1
    J=$VS/arb/prof_${m}_${v}_c$c.sh
    cat > $J <<JOB
#!/bin/bash
export PATH=$VS/arb/shim:/scratch2/dima/k3_rt/venv/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=$M/src:$M MODELBLASTER_BOARD=k1 PROFILE_HW_NAME=$hw
cd $M && python3 -m modelblaster.validation.k1_runner --elf $BIN --host k1 --remote-root /root/dima_vsros_k1 --cpu $c \\
  --profile-hw-name $hw --io $G/io.npz --quant int8 --profile-csv $G/profile_k1.csv --model-name $m --gen-dir $G/generated \\
  --repo-root $M --iters $it --profile-out-root $PO --profile-backend rvv_x60
rc=\$?; \$ARBITER_SSH "rm -f /root/dima_vsros_k1/bin/${m}_int8_rvv_x60_harness"; exit \$rc
JOB
    id=$($A submit k1 --json --title "vsros K1 A21 prof $m $v c$c" -t 1200 -- bash $J | $PY -c 'import json,sys;print(json.load(sys.stdin)["id"])')
    JOBS+=("$id:$m:$v:$c")
  done
done
for x in "${JOBS[@]:-}"; do [ -z "$x" ] && continue; id=${x%%:*}
  while :; do $A wait $id > $L/job_$id.txt 2>&1; [ $? = 75 ] || break; done
  echo "$x $(head -1 $L/job_$id.txt) $(grep -aoE 'max_abs_err=[0-9.eE+-]+( max_rel_err=[0-9.eE+-]+)?' $L/job_$id.txt | head -1)"
done
for d in $(find $PO -type d -name topo_4); do rm -rf $(dirname $d)/topo_0; mv $d $(dirname $d)/topo_0; done
echo A21_PROF_DONE
