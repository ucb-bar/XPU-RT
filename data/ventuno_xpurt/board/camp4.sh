#!/bin/bash
# camp4.sh RUN : W-nint (CP-SAT on the co-run-inflated profile; NEON student on the A78s for 4 of 5 jobs) for C2_x
R=$1; cd /home/arduino/vq/xpurt/run
WALKER=/home/arduino/vq/xpurt/mb2/k3ir_vqx MODELS=models_neon.txt bash vqmm.sh wnint_C2_x_r$R stk/wnint_C2_x.txt --shed 1 --backend neon --proxy-cpu 16:7 | grep -E 'RESULT|rc=|k3mm'
