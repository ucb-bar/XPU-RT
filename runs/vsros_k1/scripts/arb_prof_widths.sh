#!/bin/bash
# Width-2/4 profiles through Sam's arbiter (layout of profile_widths.sh): for each model in $MODELS and (w, cluster),
# host build with run_model_k1.sh MB_CORES/MB_SHARD_FACTOR (MB_IR from $STAGE; deploy refused by the ssh shim outside a
# job), then ONE arbiter job running ModelBlaster's k1_runner (same args as run_model_k1.sh step 5) via the shims.
#   STAGE=<build/... name> TUNED=<dir name> MODELS="..." arb_prof_widths.sh
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
export ARBITER_AGENT=claude-k1; A=/scratch2/sam/arbiter/bin/arbiter
T=$VS/${TUNED:?}; L=$VS/logs/arbprof_${TUNED}; mkdir -p $L $VS/arb; export PROFILE_OUT_ROOT=$T/profile
cd $MB_ROOT
JOBS=()
for w in 2 4; do for c in 0 1; do
  if [ $w = 2 ]; then cores=$([ $c = 0 ] && echo 0,1 || echo 4,5); else cores=$([ $c = 0 ] && echo 0-3 || echo 4-7); fi
  O=$T/w${w}_c$c
  for m in ${MODELS:?}; do
    [ -f $O/$m/.done ] && continue
    SRC=$MB_ROOT/build/${STAGE:?}/$m/int8
    q=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("quant") or "int8")' $SRC/graph.json)
    mkdir -p $O/$m/$q; cp $SRC/{graph.json,weights.npz,io.npz} $O/$m/$q/
    it=5; [ $m = yolov8_nano_sh ] && it=3
    PATH=$VS/arb/shim:$PATH OUT_ROOT=$O MB_IR=$O/$m/$q/graph.json MB_CORES=$cores MB_SHARD_FACTOR=$w ITERS=$it \
      timeout 1800 bash scripts/run_model_k1.sh $m $q rvv_x60 ${cores%%[-,]*} > $L/${m}_w${w}_c${c}_build.log 2>&1
    topo=$(echo $cores | $PY -c 'import sys; s=sys.stdin.read().strip(); a,b=(s.split("-")+[None])[:2] if "-" in s else (None,None); print("_".join(map(str, range(int(a), int(b)+1))) if a else s.replace(",","_"))')
    BIN=$(ls $O/${m}_${q}_rvv_x60_harness_pool* 2>/dev/null | head -1); [ -x "$BIN" ] || { echo "$m w$w c$c BUILD_FAIL"; continue; }
    G=$O/$m/$q; J=$VS/arb/pw_${TUNED}_${m}_w${w}_c$c.sh
    cat > $J <<JOB
#!/bin/bash
export PATH=$VS/arb/shim:/scratch2/dima/k3_rt/venv/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=$MB_ROOT/src:$MB_ROOT MODELBLASTER_BOARD=k1
cd $MB_ROOT && python3 -m modelblaster.validation.k1_runner --elf $BIN --host k1 --remote-root /root/dima_vsros_k1 --cpu $cores \\
  --profile-cores $topo --io $G/io.npz --quant $q --profile-csv $G/profile_k1.csv --model-name $m --gen-dir $G/generated \\
  --repo-root $MB_ROOT --iters $it --profile-out-root $PROFILE_OUT_ROOT --profile-backend rvv_x60
rc=\$?; \$ARBITER_SSH "rm -f /root/dima_vsros_k1/bin/\$(basename $BIN)"; [ \$rc = 0 ] || [ $m = fastdepth ] && touch $O/$m/.done; exit \$rc
JOB
    id=$($A submit k1 --json --title "vsros K1 $TUNED prof $m w$w c$c" -t 1500 -- bash $J | $PY -c 'import json,sys;print(json.load(sys.stdin)["id"])')
    JOBS+=("$id:$m:w$w:c$c")
  done
done; done
for x in "${JOBS[@]:-}"; do [ -z "$x" ] && continue; id=${x%%:*}
  while :; do $A wait $id > $L/job_$id.txt 2>&1; [ $? = 75 ] || break; done
  echo "$x $(head -1 $L/job_$id.txt) $(grep -aoE 'max_abs_err=[0-9.eE+-]+' $L/job_$id.txt | head -1)"
done
echo ARB_PROF_WIDTHS_DONE
