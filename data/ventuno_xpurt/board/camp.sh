#!/bin/bash
# camp.sh STACK RUN : the four arms of one stack, one run each (order rotated by RUN)
S=$1; R=$2; cd /home/arduino/vq/xpurt/run
arms=(wper wiso c1eq c1prio); n=${#arms[@]}
for k in $(seq 0 $((n-1))); do
  a=${arms[$(( (k + R) % n ))]}
  case $a in
    wper) bash vqmm.sh ${a}_${S}_r$R stk/wper_$S.txt --shed 1 ;;
    wiso) bash vqmm.sh ${a}_${S}_r$R stk/wiso_$S.txt --shed 1 ;;
    c1eq) MODELS=models_eq.txt bash vqmm.sh ${a}_${S}_r$R stk/c1_$S.txt --shed 0 ;;
    c1prio) bash vqmm.sh ${a}_${S}_r$R stk/c1_$S.txt --shed 0 ;;
  esac | grep -E 'RESULT|rc=|k3mm'
done
