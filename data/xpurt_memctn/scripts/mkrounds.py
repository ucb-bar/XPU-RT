#!/usr/bin/env python3
"""board/up/rounds: W-mc / W-int shed FIFO walker runs and c1 reruns (PLAN.md), 3 repetitions."""
import os, re
UP = "/scratch2/dima/xpurt_memctn/board/up"
KU = "/scratch2/dima/k3_mmkopt/board/up"
os.makedirs(f"{UP}/rounds", exist_ok=True)
for r in (1, 2, 3):
    for sr in ("Ad", "Bd", "C2d", "Ar", "Br", "C2r"):
        for arm in ("mc", "int"):
            n = f"w_{sr}_f{arm}1_{r}"
            open(f"{UP}/rounds/{n}.sh", "w").write(f"""#!/bin/bash
# {n}: walker run (xpurt_memctn PLAN.md)
cd /root/dima_k3_memctn
rm -f out/{n}.*
/root/dima_k3_watch/k3_rt_run.sh 150 k3_memctn -- ./k3ir_mm mm --models models.txt --tables tabs/w_{arm}_{sr}.txt --out out/{n} --shed 1 --fifo 20  > logs/{n}.out 2>&1
echo "{n} rc=$?"
grep -E "^RESULT|WATCHDOG|rror|signal|refused|MMMODEL|CPU time|Killed" logs/{n}.out | head -20
""")
        src = f"{KU}/rounds/r_{sr}_c1_{r}.sh"
        if os.path.exists(src):
            s = open(src).read().replace("/root/dima_k3_mmkopt", "/root/dima_k3_memctn")
            open(f"{UP}/rounds/r_{sr}_c1_{r}.sh", "w").write(s)
print(len(os.listdir(f"{UP}/rounds")))
