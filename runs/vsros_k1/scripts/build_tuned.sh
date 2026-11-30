#!/bin/bash
# A6 tuned ROS 2: placement + objects + board link for one cell.   build_tuned.sh <family> <config>
# Per network at its placed width w: the generated sources of the POOL build at MB_SHARD_FACTOR=w
# (w>1: the very sources profiled by profile_widths.sh; w=1: generated here, same commands, no shard
# factor), compiled as harness_linux POOL=1 does (-DMODELBLASTER_USE_POOL -DMODELBLASTER_PLATFORM_LINUX,
# backend kernel_cflags on kernels.c) plus the backend_rename map so several models link together.
set -uo pipefail
source /scratch2/dima/vsros_sweep/k1/env.sh
FAM=$1; CFG=$2; CELL=${PFX:-k1v}_${FAM}_${CFG}
SPEC=$XPURT_ROOT/data/toplevel/vsros_k1/networks_$CELL.json
B=$VS/bins/$CELL; T=$VS/${TUNED:-tuned}; LOG=$VS/logs/build/${CELL}_tuned.log; : > $LOG
NETS=$($PY $VS/scripts/tuned_place.py $SPEC --json $B/tuned_placement.json) || { echo "$CELL PLACE_FAIL"; exit 1; }
echo "$NETS" > $B/tuned_nets.txt
R=$B/rost_objs; rm -rf $R; mkdir -p $R/stage
KCF=$($PY - "$MB_ROOT" <<'PYEOF'
import sys; sys.path.insert(0, sys.argv[1] + "/src"); sys.path.insert(0, sys.argv[1])
from modelblaster.pipeline import backends
print(" ".join(backends.get("rvv_x60").resolved_kernel_cflags(sys.argv[1])))
PYEOF
)
CF="-O2 -std=gnu11 -DMODELBLASTER_USE_POOL -DMODELBLASTER_PLATFORM_LINUX -DMODELBLASTER_DISABLE_UNMANGLED -pthread -I$MB_ROOT/runtime -I$MB_ROOT/runtime/modelblaster_pool"
MODELS=""
for tok in ${NETS//,/ }; do
  IFS=: read -r m hart per inst w <<< "$tok"; MODELS="$MODELS $m"
  c=0; [ $hart -ge 4 ] && c=1
  if [ $w = 1 ]; then
    G=$T/w1/$m/int8/generated
    if [ ! -f $G/kernels.c ]; then
      mkdir -p $T/w1/$m/int8; cp $MB_ROOT/build/${STAGE:-k1}/$m/int8/{graph.json,weights.npz,io.npz} $T/w1/$m/int8/
      ( cd $MB_ROOT && $PY -m modelblaster.pipeline.generate_skeleton --ir $T/w1/$m/int8/graph.json --weights $T/w1/$m/int8/weights.npz \
          --io $T/w1/$m/int8/io.npz --out-dir $G --backend rvv_x60 --platform linux && \
        $PY -m modelblaster.pipeline.generate_kernels --ir $T/w1/$m/int8/graph.json --out-dir $G --target rvv_x60 \
          --backend reference --quant $($PY -c 'import json,sys; print(json.load(open(sys.argv[1])).get("quant") or "int8")' $T/w1/$m/int8/graph.json) --global-curated-dir $MB_ROOT/kernels ) >> $LOG 2>&1 || { echo "$CELL GEN_FAIL $m"; exit 1; }
    fi
    IR=$T/w1/$m/int8/graph.json
  else
    q=int8; [ -d $T/w${w}_c$c/$m/fp32 ] && q=fp32   # A13a fp32 trained net (profile_widths files it under its own quant)
    G=$T/w${w}_c$c/$m/$q/generated; IR=$T/w${w}_c$c/$m/$q/graph.json
    [ -f $G/kernels.c ] || { echo "$CELL NO_WIDTH_SOURCES $m w$w c$c"; exit 1; }
  fi
  REN=$(cd $MB_ROOT && $PY -m modelblaster.pipeline.backend_rename --ir $IR --backend rvv_x60 --separator ' ')
  for f in model weights buffers; do ${CROSS}gcc $CF $REN -I$G -c $G/$f.c -o $R/${m}_$f.o >> $LOG 2>&1 || { echo "$CELL CC_FAIL $m $f"; tail -5 $LOG; exit 1; }; done
  ${CROSS}gcc $CF $REN $KCF -I$G -c $G/kernels.c -o $R/${m}_kernels.o >> $LOG 2>&1 || { echo "$CELL CC_FAIL $m kernels"; tail -5 $LOG; exit 1; }
  sed -E 's|(\.incbin[[:space:]]+")[^"]*/([^"/]+")|\1\2|' $G/test_io.S > $R/${m}_test_io.S
  ( cd $G && ${CROSS}gcc -c $R/${m}_test_io.S -o $R/${m}_test_io.o ) >> $LOG 2>&1 || { echo "$CELL AS_FAIL $m"; exit 1; }
  rm -f $R/${m}_test_io.S
  cp $G/model.h $R/stage/${m}_model.h; sed "s|#include \"model.h\"|#include \"${m}_model.h\"|" $G/test_io.h > $R/stage/${m}_test_io.h
  echo "$REN" > $R/${m}.rename
  echo "$m w$w c$c src=$G" >> $R/sources.txt
done
${CROSS}gcc $CF -c $MB_ROOT/runtime/modelblaster_pool/modelblaster_pool.c -o $R/modelblaster_pool.o >> $LOG 2>&1
${CROSS}gcc -O2 -DMODELBLASTER_PLATFORM_LINUX -DMODELBLASTER_AI_CPUS=\"\" -I$MB_ROOT/runtime -c $MB_ROOT/runtime/mb_placement.c -o $R/mb_placement.o >> $LOG 2>&1
$PY $VS/scripts/mk_ros_registry.py $R/ros_registry.c $MODELS
${CROSS}gcc $CF $(cat $R/*.rename) -iquote $R/stage -c $R/ros_registry.c -o $R/ros_registry.o >> $LOG 2>&1 || { echo "$CELL REGISTRY_FAIL"; tail -5 $LOG; exit 1; }
( cd $R && md5sum *.o > objs.md5 )
RB=/root/dima_vsros_k1/rost/$CELL
# Arbiter era: NO_BOARD=1 stops here (host part only); the board part runs as an arbiter job (arb_job_prep.sh).
[ "${NO_BOARD:-0}" = 1 ] && { echo "$CELL HOST_READY"; exit 0; }
timeout 120 ssh k1 "mkdir -p /root/dima_vsros_k1/rost" </dev/null
timeout 120 scp -q $VS/ros/ros2_k1_vs_next.cpp $MB_ROOT/runtime/modelblaster_pool/modelblaster_pool.h k1:/root/dima_vsros_k1/rost/ </dev/null
timeout 900 ssh k1 "cd /root/dima_vsros_k1/rost && if [ ! -f ros2_k1_vs_tuned.o ] || [ ros2_k1_vs_next.cpp -nt ros2_k1_vs_tuned.o ]; then R=/opt/ros/jazzy_prebuilt; nice -n 10 g++ -std=c++17 -O2 -DROS_TUNED_POOL -I. \$(for d in \$R/include/*/; do echo -n \"-I\$d \"; done) -c ros2_k1_vs_next.cpp -o ros2_k1_vs_tuned.o; fi" </dev/null >> $LOG 2>&1 || { echo "$CELL ROS_COMPILE_FAIL"; tail -5 $LOG; exit 1; }
tar -C $R --exclude=stage --exclude='*.c' --exclude='*.rename' -cf - . | timeout 300 ssh k1 "rm -rf $RB && mkdir -p $RB && tar -C $RB -xf -" || { echo "$CELL SCP_FAIL"; exit 1; }
timeout 900 ssh k1 "cd $RB && L=/opt/ros/jazzy_prebuilt/lib; nice -n 10 g++ -no-pie -o ros2t_$CELL ../ros2_k1_vs_tuned.o *.o -L\$L -Wl,--disable-new-dtags,-rpath,\$L -lrclcpp -lrcl -lrcutils -lrmw -lrmw_implementation -lrcpputils -llibstatistics_collector -ltracetools -lrosidl_runtime_c -lrosidl_typesupport_cpp -lrcl_interfaces__rosidl_typesupport_cpp -lbuiltin_interfaces__rosidl_typesupport_cpp -lrosgraph_msgs__rosidl_typesupport_cpp -lstatistics_msgs__rosidl_typesupport_cpp -lrcl_yaml_param_parser -lament_index_cpp -pthread -lm && rm -f *.o && md5sum ros2t_$CELL" </dev/null > $B/rost_md5.txt 2>>$LOG || { echo "$CELL ROS_LINK_FAIL"; tail -15 $LOG; exit 1; }
echo "$CELL TUNED_BUILT nets=$NETS ros=$(cut -c1-12 $B/rost_md5.txt)"
