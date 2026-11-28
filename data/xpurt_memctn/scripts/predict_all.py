#!/usr/bin/env python3
"""Predicted (memctn re-timing) per-node missed-or-dropped % and p99 for schedules of the six specs, next to the
board medians of the k3_mmkopt arms where they exist.

  predict_all.py TAG[,TAG...] [--params P] [--board]   TAG = iso | int (k3_mmkopt work/sched) or an own tag
"""
import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, "/scratch2/dima/xpurt_memctn/XPU-RT/scripts")
import memctn_retime as R  # noqa: E402

K = "/scratch2/dima/k3_mmkopt/work"
W = "/scratch2/dima/xpurt_memctn/work"
SR = ["Ad", "Bd", "C2d", "Ar", "Br", "C2r"]


def board(sr, arm):
    out = {}
    for f in sorted(glob.glob(f"{K}/res/w_{sr}_{arm}_[0-9].json")):
        r = json.load(open(f))["nodes"]
        for n, v in r.items():
            out.setdefault(n, []).append((v["miss_or_drop_pct"], v.get("resp_ms_p99")))
    return {n: (statistics.median(a for a, _ in L), statistics.median(b for _, b in L if b is not None)
                if any(b is not None for _, b in L) else None) for n, L in out.items()}


def sched_path(tag, sr):
    if tag in ("iso", "int"):
        return f"{K}/sched/{tag}_{sr}.json"
    return f"{W}/sched/{tag}_{sr}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags")
    ap.add_argument("--params", default=f"{W}/mcm_params.json")
    ap.add_argument("--board", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--tail", action="store_true")
    A = ap.parse_args()
    allr = {}
    for sr in SR:
        for tag in A.tags.split(","):
            p = sched_path(tag, sr)
            if not os.path.exists(p):
                continue
            summ, *_ = R.run(p, f"{K}/specs/g_{sr}.json", A.params, f"{K}/profile_iso.json", tail=A.tail)
            allr[f"{tag}_{sr}"] = summ
            line = " ".join(f"{n}={v['miss_or_drop_pct']}%/p99 {v['resp_p99']}" for n, v in summ.items())
            print(f"{sr:4s} {tag:8s} pred  {line}")
            if A.board and tag in ("iso", "int"):
                b = board(sr, f"f{tag}1")
                print(f"{sr:4s} {tag:8s} board " + " ".join(f"{n}={v[0]}%/p99 {v[1]}" for n, v in sorted(b.items())))
    if A.json:
        json.dump(allr, open(A.json, "w"), indent=1)


if __name__ == "__main__":
    main()
