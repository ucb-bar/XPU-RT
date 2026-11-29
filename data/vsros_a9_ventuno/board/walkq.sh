#!/bin/bash
# walk.sh DIR MODELS TABLES(comma list) OUT [extra walker flags]: one k3ir_vqa9 mm run (A9 walker: neon B/L, htp H),
# SCHED_FIFO 20, HTP proxy hart 16 on CPU 7, our DSP skel on the library path.
D=/home/arduino/vq/vsros/a9; cd $1; M=$2; T=$3; O=$4; shift 4
env ADSP_LIBRARY_PATH="$D/${HTPDIR:-htp};/home/arduino/vq/qairt-2.45/dsp;/usr/lib/dsp/cdsp;/usr/lib/dsp" timeout 900 $D/${WALKER:-k3ir}/build/k3ir_vqa9 mm --platform vq --backend neon --models $M --tables $T \
  --out $O --proxy-cpu ${PROXY:-16:7} --fifo 20 "$@" > $O.log 2>&1
echo "rc=$?"; grep -E 'RESULT|HTPMODEL|rror|WATCHDOG|refused' $O.log | head -80
