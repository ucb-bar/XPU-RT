#!/bin/bash
cd /home/arduino/vq/xpurt/run
../mb/harness_k3ir/build/k3ir_vq mm --platform vq --models models_vq.txt --tables t0/iso_loco_H.txt --out out/fifo --fifo 10 2>&1 | grep -E 'FIFO|RESULT'
echo "ulimit -r $(ulimit -r) -e $(ulimit -e) rt_runtime_us $(cat /proc/sys/kernel/sched_rt_runtime_us) preempt $(uname -v | grep -o PREEMPT[_A-Z]*)"
