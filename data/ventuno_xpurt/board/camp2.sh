#!/bin/bash
# camp2.sh STACK RUN : the W-prio arm (XPU-RT table, student on its own high-priority HTP lane)
S=$1; R=$2; cd /home/arduino/vq/xpurt/run
bash vqmm.sh wprio_${S}_r$R stk/wprio_$S.txt --shed 1 | grep -E 'RESULT|rc=|k3mm'
[ "$S" = B_d ] && bash vqmm.sh wmc_${S}_r$R stk/wmc_$S.txt --shed 1 | grep -E 'RESULT|rc=|k3mm'
[ "$S" = C2_x ] && bash vqmm.sh wpoll0_${S}_r$R stk/wper_$S.txt --shed 1 --qnn-poll-us 0 | grep -E 'RESULT|rc=|k3mm'
[ "$S" = A_d ] && bash vqmm.sh wpoll0_${S}_r$R stk/wper_$S.txt --shed 1 --qnn-poll-us 0 | grep -E 'RESULT|rc=|k3mm'
