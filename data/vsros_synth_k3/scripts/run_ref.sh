#!/bin/bash
# run_ref.sh : standalone k3ir references (one job per model, --out) on X100 0-3 and A100 8-11, same builds / flags
cd /root/dima_k3_vsros_synth; O=out/ref; mkdir -p $O
while read -r node per ni dl cpus be dd rest; do
  [ -z "$node" ] || [ "${node:0:1}" = "#" ] && continue
  [ -e $O/$node.X.out ] && continue
  for k in X A; do
    if [ $k = X ]; then c=0-3; b=x100; else c=8-11; b=a100; fi
    a=$(echo "$rest" | sed 's/--iters 1//')
    timeout -s KILL 100 ./k3ir_mm $a --cpus $c --backend $b --iters 1 --warm 1 --out $O/$node.$k.out > $O/$node.$k.log 2>&1
    echo "$node $k rc=$? $(grep -h RESULT $O/$node.$k.log)"
  done
done < <(cat cfg/legged_nav.ros cfg/legged_vla.ros | awk '!seen[$1]++')
