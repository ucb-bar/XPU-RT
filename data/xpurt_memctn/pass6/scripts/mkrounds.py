#!/usr/bin/env python3
"""up/rounds for the pass-6 memctn rerun: W-mc (new tables), W-int (new tables), W-mc old tables (w_mcold_*), shed
FIFO through k3_rt_run.sh; c1 hand partition (k3_mmkopt r_<SR>_c1 scripts, stacks A and B). Board dir /root/dima_k3_memctn6."""
import os
UP = "/scratch2/dima/k3_kernopt6/memctn/up"
KU = "/scratch2/dima/k3_mmkopt/board/up"
for r in (1, 2, 3):
    for sr in ("Ad", "Bd", "C2d", "Ar", "Br", "C2r"):
        for arm, tab in (("mc", "w_mc"), ("int", "w_int"), ("mcold", "w_mcold")):
            n = f"w_{sr}_f{arm}1_{r}"
            open(f"{UP}/rounds/{n}.sh", "w").write(f"""#!/bin/bash
# {n}: walker run (pass-6 rerun of xpurt_memctn PLAN.md, k3ir_r6)
cd /root/dima_k3_memctn6
rm -f out/{n}.*
/root/dima_k3_watch/k3_rt_run.sh 150 k3_memctn6 -- ./k3ir_mm mm --models models.txt --tables tabs/{tab}_{sr}.txt --out out/{n} --shed 1 --fifo 20  > logs/{n}.out 2>&1
echo "{n} rc=$?"
grep -E "^RESULT|WATCHDOG|rror|signal|refused|MMMODEL|CPU time|Killed" logs/{n}.out | head -20
""")
        src = f"{KU}/rounds/r_{sr}_c1_{r}.sh"
        if os.path.exists(src):
            s = open(src).read().replace("/root/dima_k3_mmkopt", "/root/dima_k3_memctn6")
            open(f"{UP}/rounds/r_{sr}_c1_{r}.sh", "w").write(s)
print(len(os.listdir(f"{UP}/rounds")))
