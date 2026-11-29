#!/bin/bash
# A20 EVAL-X3 outputs of further VENTUNO ViPlanner builds (inputs: the q8 study's board set, read only)
D=/home/arduino/vq/vsros/a9/x3; mkdir -p $D; X=/home/arduino/vq/htp_vipl; C=/home/arduino/vq/models/vipl_mul/ctx
case $1 in
  qnn) rm -rf $D/$2; timeout 600 vqrun --ctx $C/vipl_mul_$2.bin --inputs $X/x3/list.txt --outdir $D/$2 --iters 0 --perf burst 2>&1 | grep -E "RESULT|ERR" | tail -2 ;;
  gpu) rm -rf $D/$2; OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd timeout 900 vqrun --backend libQnnGpu.so --ctx $C/vipl_mul_$2.bin --inputs $X/x3/list.txt --outdir $D/$2 --iters 0 2>&1 | grep -E "RESULT|ERR" | tail -2 ;;
  aocl) M=/home/arduino/vq/aocl/models/vipl/f16; cd /home/arduino/vq/vsros/a9; OCL_ICD_VENDORS=/etc/OpenCL/vendors/adrenocl.icd timeout 900 aocl/harness_adreno/build/aocl run $M/pk.plan $M/pk.wblob $M/pk.cblob --in $X/evalx3.bin --iters 1 --warm 0 --out $D/aocl_f16.bin 2>&1 | grep RESULT ;;
esac
