#!/bin/bash
# wait for bench A driver, then run bench B
export PATH=/usr/local/bin:/usr/bin:/bin
while kill -0 3312550 2>/dev/null; do sleep 10; done
cd /scratch2/dima/vsros_sweep/a7_riscv
venv/bin/python scripts/bench_drive.py --jobs results/jobs_k3_b.txt --res results/bench_k3.jsonl >> logs/bench_k3_b.out 2>&1
