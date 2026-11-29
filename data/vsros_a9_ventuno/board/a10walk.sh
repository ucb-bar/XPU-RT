#!/bin/bash
# a10walk.sh DIR MODELS TABLES OUT [walker flags]: the A10 walker binary (vsros-a10 91d4a832, handed over), QNN lanes
source /home/arduino/vq/env.sh
cd $1; M=$2; T=$3; O=$4; shift 4
timeout -k 5 ${TMO:-600} /home/arduino/vq/vsros/a10/mb/harness_k3ir/build/k3ir_vq mm --platform vq --models $M --tables $T --out $O \
  --fifo 20 --shed 0 "$@" 2>&1 | grep -v -E '<W>|<E>|MESA|rpcmem|^$' > $O.log
echo "rc=${PIPESTATUS[0]}"; grep -E 'RESULT|k3mm:|WATCHDOG' $O.log | head -40
