#!/bin/bash
# camp3.sh RUN : W-neon arm (XPU-RT tables with the NEON CPU kind) for every stack
R=$1; cd /home/arduino/vq/xpurt/run
for S in A_d B_d C2_d A_x B_x C2_x; do
  WALKER=/home/arduino/vq/xpurt/mb2/k3ir_vqx MODELS=models_neon.txt bash vqmm.sh wneon_${S}_r$R stk/wneon_$S.txt --shed 1 --backend neon --proxy-cpu 16:7 | grep -E 'RESULT|rc=|k3mm'
done
