#!/bin/bash
# vqmm.sh TAG TABLES [extra walker args] : run the walker in /home/arduino/vq/xpurt/run, QAIRT/Mesa chatter filtered
cd /home/arduino/vq/xpurt/run && mkdir -p out
T=$1; shift; TB=$1; shift
${WALKER:-../mb/harness_k3ir/build/k3ir_vq} mm --platform vq --models ${MODELS:-models_vq.txt} --tables $TB --out out/$T --dump out/${T}d "$@" 2>&1 \
  | grep -v -E '<W>|<E>|MESA|rpcmem|^$' > out/$T.log
echo "rc=${PIPESTATUS[0]}" >> out/$T.log
grep -E 'RESULT|MMSTAT hart=1[6-8]|k3mm|QNNSEG|rc=' out/$T.log
