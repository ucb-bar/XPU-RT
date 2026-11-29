#!/bin/bash
# vsros_sweep K3: build one walker binary for a family (no deploy, no run). From k3_ros2/scripts/build_arm2.sh.
#   build.sh <cell> <name: xpurt|thr> <schedule.json> <nets,comma> <hyper_ms>
# xpurt = static walker (XPU-RT arm); thr = threads harness (its objects become libk3rt.a for the ROS 2 arm)
set -eo pipefail
source /scratch2/dima/vsros_sweep/k3/env.sh
CELL=$1; NAME=$2; SCHED=$3; NETS=$4; HYPER=$5
OUT=$VS/bins/$CELL; mkdir -p $OUT $VS/logs/build
SNAME=vs_${CELL}_$NAME
cp $SCHED $OUT/$SNAME.json
STAGED=""
for net in ${NETS//,/ }; do STAGED="${STAGED:+$STAGED,}$net:$MB_ROOT/build/k3_stage/$net/int8"; done
if [ $NAME = xpurt ] || [ $NAME = xpcp ]; then W=static; MO=""; else W=""; MO=$OUT/threads_main.c
  $PY $VS/scripts/gen_threads_main.py --networks $NETS --backends ime_k3_x100,ime_k3_a100 --out $MO; fi
( cd $MB_ROOT && MB_XPURT_BUILD_ONLY=1 K3RT_BIN_NAME=bin_$NAME XPURT_WALKER=$W XPURT_HYPER_MS=$HYPER \
    K3RT_HYPER_MS=$HYPER K3RT_MAIN_OVERRIDE=$MO \
    bash scripts/run_xpurt_k3.sh --schedule $OUT/$SNAME.json --models $NETS \
    --staged-ir $STAGED --backends ime_k3_x100,ime_k3_a100 > $VS/logs/build/build_${CELL}_$NAME.log 2>&1 ) \
  || { echo "[$CELL] build $NAME FAILED: $(tail -5 $VS/logs/build/build_${CELL}_$NAME.log | tr '\n' ' ' | cut -c1-600)"; exit 1; }
G=$MB_ROOT/build/k3_xpurt/_gen/$SNAME
cp $G/bin_$NAME $OUT/bin_$NAME
${CROSS}strip -o $OUT/bin_${NAME}.s $OUT/bin_$NAME 2>/dev/null && mv $OUT/bin_${NAME}.s $OUT/bin_$NAME || true
cp $G/${SNAME}.c $OUT/${SNAME}_table.c 2>/dev/null || true
if [ $NAME = thr ]; then
  B=$MB_ROOT/build/k3_xpurt/_build/$SNAME/xpurt_harness.d; Wd=$OUT/rosobj; rm -rf $Wd; mkdir -p $Wd
  for o in $B/*.o; do case $(basename $o) in
      xpurt_main.o) ${CROSS}objcopy --redefine-sym main=k3rt_threads_main $o $Wd/threads_main.o ;;
      xpurt_sched.o) ;;
      *) cp $o $Wd/ ;; esac; done
  rm -f $OUT/libk3rt.a; ${CROSS}ar rcsD $OUT/libk3rt.a $Wd/*.o; rm -rf $Wd
fi
# prune build intermediates of this cell (disk)
rm -rf $MB_ROOT/build/k3_xpurt/_build/$SNAME $G
echo "[$CELL] built $NAME -> $OUT/bin_$NAME"
