#!/usr/bin/env python3
"""Re-timed (memctn model, mcm_params.json unchanged) per-node missed-or-dropped % and p99, nominal and at the tail
allowance, for: W-mc new (work/sched/mc2rt), W-int new (work/sched/int), W-mc old tables (xpurt_memctn mc2rt) and
W-int old (k3_mmkopt int), all on the pass-6 profiles; plus the study's own declared predictions (old profiles)."""
import json, sys
sys.path.insert(0, "/scratch2/dima/xpurt_memctn/XPU-RT/scripts")
import memctn_retime as R
M = "/scratch2/dima/k3_kernopt6/memctn"; K = "/scratch2/dima/k3_mmkopt/work"; X = "/scratch2/dima/xpurt_memctn"
P = f"{X}/work/mcm_params.json"; NEW = f"{M}/work/profile_iso.json"; OLD = f"{K}/profile_iso.json"
out = {}
for sr in ["Ad", "Bd", "C2d", "Ar", "Br", "C2r"]:
    for arm, sched, prof in (("mc_new", f"{M}/work/sched/mc2rt_{sr}.json", NEW), ("int_new", f"{M}/work/sched/int_{sr}.json", NEW),
                             ("mcold_newprof", f"{X}/work/sched/mc2rt_{sr}.json", NEW), ("intold_newprof", f"{K}/sched/int_{sr}.json", NEW),
                             ("mcold_oldprof", f"{X}/work/sched/mc2rt_{sr}.json", OLD)):
        for tail in (0, 1):
            s, *_ = R.run(sched, f"{K}/specs/g_{sr}.json", P, prof, tail=bool(tail))
            out[f"{arm}_{'tail' if tail else 'nom'}_{sr}"] = s
            print(sr, arm, "tail" if tail else "nom ", " ".join(f"{n}={v['miss_or_drop_pct']}%/p99 {v['resp_p99']}" for n, v in s.items()), flush=True)
json.dump(out, open(f"{M}/work/pred6.json", "w"), indent=1)
