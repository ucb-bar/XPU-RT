#!/bin/bash
# wait for the 17 K1 arbiter latency jobs, re-run the K1 A17 selection on their latencies, report changes
cd /scratch2/dima/vsros_sweep/a7_riscv
for j in $(grep -o "[0-9a-f]\{6\}" arb/k1lat_jobs.txt); do while :; do /scratch2/sam/arbiter/bin/arbiter wait $j > /dev/null 2>&1; [ $? -ne 75 ] && break; done; done
venv/bin/python scripts/k1lat_collect.py
BENCH=results/bench_k1_arb.jsonl SELOUT=results/a17_k1_selection_arb.json TABOUT=results/a17_k1_vendor_arb.csv venv/bin/python scripts/a17_table.py K1 > /dev/null 2>&1
python3 - <<'P'
import json
a=json.load(open('results/a17_k1_selection.json')); b=json.load(open('results/a17_k1_selection_arb.json'))
for m in a:
    x=(a[m] or {}); y=(b[m] or {})
    flag = "CHANGED" if (x.get('precision'),x.get('runtime'))!=(y.get('precision'),y.get('runtime')) else "same"
    print(m, flag, (x.get('precision'),x.get('runtime'),x.get('median_ms')), '->', (y.get('precision'),y.get('runtime'),y.get('median_ms')))
P
echo K1LAT_CHECK_DONE
