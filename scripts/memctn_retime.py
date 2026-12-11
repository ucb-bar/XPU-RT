#!/usr/bin/env python3
"""Re-time a scheduled JSON under the memctn contention model (walker semantics; memctn_sched.retime).

  memctn_retime.py SCHED.json SPEC.json PARAMS.json PROFILE.json [--epochs 4] [--shed 1] [--out RETIMED.json]
                   [--json SUMMARY.json]

PROFILE.json: isolated group profiles {"profile": {model: {kind: {width: [ms per group]}}}} (k3ir mm --profile).
Prints per node: predicted missed-or-dropped % of jobs (epochs >= 1), response p50 / p99 of completed jobs.
--out writes the schedule with every dispatch's start_time / duration replaced by the re-timed steady-state
values (epoch 1; the walker's shed test and per-hart order then use contention-aware durations).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "xpu-rt"))
from memctn import MemModel  # noqa: E402
from memctn_sched import retime, machine_cpu, machine_kind, node_of_job, model_of_net  # noqa: E402


def load(sched, spec, params, profile, edges=False):
    S = json.load(open(spec))
    M = MemModel.from_json(params)
    prof = json.load(open(profile))["profile"]
    nodes = M.P.get("nodes", {})
    D = json.load(open(sched))["dispatches"]
    keys = sorted(D, key=lambda k: (D[k]["start_time"], k))
    idx = {k: i for i, k in enumerate(keys)}
    ops = []
    for k in keys:
        v = D[k]
        job = v["job_name"]
        net = node_of_job(job, list(S["networks"]))
        kinst = int(job[len(net):] or 0)
        g = int(k.rsplit("_dispatch_", 1)[1])
        mach = M.P.get("machines")
        cpus = tuple(sorted(machine_cpu(m, mach) for m in v["hardware_target"].split("+")))
        kind = machine_kind(v["hardware_target"].split("+")[0], mach)
        model = model_of_net(nodes, net)
        T = float(prof[model][kind][str(len(cpus))][g])
        nw = S["networks"][net]
        rel = kinst * float(nw["period"])
        ops.append(dict(key=k, net=net, model=model, kind=kind, inst=kinst, g=g, cpus=cpus, T=T, dem=M.demand(model, g, kind, cpus, T),
                        # walker: no data edges between nodes (a consumer reads the latest output); chain only
                        preds=[idx[p] for p in v.get("dependencies", []) if p in idx and (edges or D[p]["job_name"] == job)],
                        root=not any(p in idx and D[p]["job_name"] == job for p in v.get("dependencies", [])),
                        start=float(v["start_time"]), dur=float(v["duration"]), rel=rel,
                        dl=rel + float(nw.get("window_duration", nw["period"]))))
    return S, M, D, keys, ops


def run(sched, spec, params, profile, epochs=4, shed=True, tail=False, edges=False):
    S, M, D, keys, ops = load(sched, spec, params, profile, edges)
    H = float(S["hyperperiod_ms"])
    Tw = np.array([o["T"] * (M.tail(o["model"], o["kind"]) if tail else 1.0) for o in ops])
    res = retime(M, [o["cpus"] for o in ops], Tw, [o["dem"] for o in ops],
                 [o["preds"] for o in ops], [o["start"] if o["root"] else None for o in ops],
                 np.array([o["start"] for o in ops]), [o["net"] for o in ops], [o["inst"] for o in ops],
                 np.array([o["dl"] for o in ops]), H=H, epochs=epochs, planned=np.array([o["dur"] for o in ops]),
                 shed=shed)
    summ = {}
    for net in sorted({o["net"] for o in ops}):
        jobs = bad = 0
        resp = []
        for e in range(1, epochs):
            for k in sorted({o["inst"] for o in ops if o["net"] == net}):
                ii = [i for i, o in enumerate(ops) if o["net"] == net and o["inst"] == k]
                jobs += 1
                drop = bool(res["dropped"][e, ii].any())
                end = float(np.nanmax(res["end"][e, ii]))
                rel = ops[ii[0]]["rel"] + e * H
                if drop or end > ops[ii[0]]["dl"] + e * H + 1e-6:
                    bad += 1
                if not drop:
                    resp.append(end - rel)
        summ[net] = dict(jobs=jobs, miss_or_drop_pct=round(100.0 * bad / jobs, 1),
                         resp_p50=round(float(np.percentile(resp, 50)), 1) if resp else None,
                         resp_p99=round(float(np.percentile(resp, 99)), 1) if resp else None)
    return summ, res, D, keys, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sched"); ap.add_argument("spec"); ap.add_argument("params"); ap.add_argument("profile")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--shed", type=int, default=1)
    ap.add_argument("--tail", type=int, default=0, help="1: every dispatch at its tail allowance")
    ap.add_argument("--edges", type=int, default=0, help="1: keep the schedule's dependencies between jobs (chain "
                    "edges the walker table enforces as same-instance predecessors; a job's first group is gated "
                    "at its table start and waits for them)")
    ap.add_argument("--out"); ap.add_argument("--json")
    A = ap.parse_args()
    summ, res, D, keys, ops = run(A.sched, A.spec, A.params, A.profile, A.epochs, bool(A.shed), bool(A.tail),
                                  bool(A.edges))
    print(json.dumps(summ))
    if A.json:
        json.dump(summ, open(A.json, "w"), indent=1)
    if A.out:
        sch = json.load(open(A.sched))
        e = 1
        for i, k in enumerate(keys):
            s, en = res["start"][e, i], res["end"][e, i]
            if np.isfinite(s) and np.isfinite(en) and not res["dropped"][e, i]:
                d = sch["dispatches"][k]
                d["duration_isolated"] = ops[i]["T"]
                d["duration"] = round(float(en - s), 6)
        sch.setdefault("metadata", {})["memctn_retimed"] = {"params": os.path.abspath(A.params), "epoch": e,
                                                           "predicted": summ}
        json.dump(sch, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
