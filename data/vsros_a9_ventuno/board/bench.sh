#!/bin/bash
# A9 VENTUNO (board, under vq_lock.sh): isolated latency (median of 20 after 5 warm-ups, first held record) + outputs
# of the 8 held-out records + the backend's own byte-exact check, per (model, stage, backend config).
#   bench.sh STAGE CFGS MODEL...     CFGS: comma list of b1,b2,b4,l1,l2,l4 (neon A78C / A55 width), htp, aocl
cd /home/arduino/vq/vsros/a9; mkdir -p out
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd
st=$1; cfgs=$2; shift 2
for m in "$@"; do
  P="models/$m/$st.plan models/$m/$st.wblob models/$m/$st.cblob"; IN=models/$m/held.bin
  for c in ${cfgs//,/ }; do
    T=$m.$st.$c
    case $c in
      b1) cmd="bin/k3ir_arm run $P --backend neon --cpus 0";;   b2) cmd="bin/k3ir_arm run $P --backend neon --cpus 0-1";;
      b4) cmd="bin/k3ir_arm run $P --backend neon --cpus 0-3";; l1) cmd="bin/k3ir_arm run $P --backend neon --cpus 4";;
      l2) cmd="bin/k3ir_arm run $P --backend neon --cpus 4-5";; l4) cmd="bin/k3ir_arm run $P --backend neon --cpus 4-7";;
      htp) cmd="env ADSP_LIBRARY_PATH=/home/arduino/vq/vsros/a9/htp htp/htp run $P";;
      aocl) cmd="aocl/harness_adreno/build/aocl run $P";;
    esac
    timeout 90 $cmd --in $IN --iters 20 --warm 5 --out out/$T.bin > out/$T.log 2>&1; rc=$?
    echo "BENCH $T rc=$rc $(grep -E '^RESULT ' out/$T.log | head -1)"
    grep -E "rror|failed|abort" out/$T.log | head -3 | sed "s/^/  $T /"
    case $c in
      b1|l1) timeout 25 $cmd --in models/$m/calib0.bin --iters 1 --warm 0 --check > out/$T.chk 2>&1; echo "CHECK $T rc=$? $(grep -E '^RESULT' out/$T.chk | head -1)";;
      htp) timeout 25 $cmd --in models/$m/calib0.bin --check > out/$T.chk 2>&1; echo "CHECK $T rc=$? $(grep -cE 'CHECK' out/$T.chk) $(grep -E 'CHECK' out/$T.chk | grep -v ' 0 ' | head -3 | tr '\n' ' ')";;
    esac
  done
done
