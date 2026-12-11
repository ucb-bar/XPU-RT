#!/usr/bin/env python3
"""vq-concurrent measurement B: NPU perception chain + GPU sampling MPC (walker gmpc kind) + CPU student (fp16 NEON,
separate walker process), isolated vs concurrent.

Tables (tabs/b/):
  npu.table              R0 perception (YOLO, DA-V2 + CLIPSeg -> ViPlanner) on the NPU lane, XPU-RT gap-fit list, no student
  npus.table             the same with the DiffuseLoco student on the NPU (50 Hz)
  mpc_<cfg>.table        the MPC alone on the GPU lane (hart 18), released every period
  npu_mpc_<cfg>.table    npu.table + the MPC lane (one process, one clock)
  student_cpu.table      the fp16 NEON student at 50 Hz on the 4 A78C (vq-neon16 walker, 2500 epochs = 50 s)
Models: tabs/b/<cfg>.models = R0ns.models + the gmpc line; tabs/b/R0.models (student on the NPU, MPC on NEON elsewhere).
"""
import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # gen_conc / analyze_conc
import gen_conc as gc  # noqa: E402
xt = gc.xt
W = gc.W
CFG = {  # name: (N, H, Nd, nsub, hnode, period_ms)  (vq-gpu-mpc REPORT operating points, joint limits on, flat)
    "light": (512, 16, 2, 2, 4, 20.0),
    "middle": (1024, 16, 2, 2, 4, 20.0),
    "heavy": (2048, 25, 4, 2, 5, 100.0),
    "light10": (512, 16, 2, 2, 4, 100.0),   # the light point released at 10 Hz (idle gap > the kgsl idle timer)
}
H, EPOCHS, WARM = 1000.0, 21, 1


def npu_entries(student):
    P = json.load(open(f"{W}/tabs/prof_all.json"))
    GR = json.load(open(f"{W}/tabs/groups.json"))
    ng = gc.node_groups("R0", P, GR)
    J = gc.make_jobs(H, [], student, ng)
    S = gc.sim_xpurt(J, H)
    last, ents = {}, []
    for eid, (i, g, st, d) in enumerate(S):
        last[i] = eid
    for eid, (i, g, st, d) in enumerate(S):
        j = J[i]
        u0, u1, _ = j["groups"][g]
        if g:
            preds = [([e for e, (ii, gg, _, _) in enumerate(S) if ii == i and gg == g - 1][0], 0)]
        else:
            preds = [(last[p], 0) for p in j["preds"]] + gc.inst_edges(J, i, last, None)
        ents.append(xt.Entry(id=eid, node=j["node"], inst=j["inst"], group=g, job=i, u0=u0, u1=u1, start=st, dur=d,
                             rem=sum(x[2] for x in j["groups"][g:]), rel=j["rel"], dl=j["dl"], root=(g == 0), cpus=[16], preds=preds))
    return ents, gc.node_list(J, H), len(J)


def mpc_entries(cfg, eid0, job0, dur):
    per = CFG[cfg][5]
    n = int(round(H / per))
    ents = []
    for k in range(n):
        ents.append(xt.Entry(id=eid0 + k, node="mpc", inst=k, group=0, job=job0 + k, u0=0, u1=1, start=k * per, dur=dur, rem=dur,
                             rel=k * per, dl=(k + 1) * per, root=True, cpus=[18],
                             preds=[(eid0 + k - 1, 0)] if k else [(eid0 + n - 1, 1)]))
    return ents, ("mpc", "mpc", per, per), n


def main():
    os.makedirs(f"{W}/tabs/b", exist_ok=True)
    for st in (False, True):
        ents, nodes, nj = npu_entries(st)
        xt.write_table(f"{W}/tabs/b/npu{'s' if st else ''}.table", H, EPOCHS, WARM, 0.0, nodes, nj, ents,
                       comment=f"vq-concurrent B: R0 perception{' + student' if st else ''} on the NPU (XPU-RT gap-fit list)")
    dur = {"light": 8.0, "middle": 15.0, "heavy": 90.0, "light10": 8.0}
    for cfg, (N, Hh, nd, ns, hn, per) in CFG.items():
        base = open(f"{W}/tabs/R0ns.models").read()
        line = f"model mpc@G gmpc {N} {Hh} {nd} {ns} 0 1 {hn}\n"
        open(f"{W}/tabs/b/{cfg}.models", "w").write(base + f"# vq-concurrent B: GPU sampling MPC ({cfg})\n" + line)
        open(f"{W}/tabs/b/{cfg}_only.models", "w").write(f"# vq-concurrent B: GPU sampling MPC ({cfg}) alone\n" + line)
        e, nd_, n = mpc_entries(cfg, 0, 0, dur[cfg])
        xt.write_table(f"{W}/tabs/b/mpc_{cfg}.table", H, EPOCHS, WARM, 0.0, [nd_], n, e, comment=f"vq-concurrent B: MPC {cfg} alone")
        ents, nodes, nj = npu_entries(False)
        e, nd_, n = mpc_entries(cfg, len(ents), nj, dur[cfg])
        xt.write_table(f"{W}/tabs/b/npu_mpc_{cfg}.table", H, EPOCHS, WARM, 0.0, nodes + [nd_], nj + n, ents + e,
                       comment=f"vq-concurrent B: R0 perception (NPU lane) + MPC {cfg} (GPU lane)")
    # the fp16 NEON student (vq-neon16 walker, model locoh), 50 Hz on B4, 50 s
    e = [xt.Entry(id=0, node="locoh", inst=0, group=0, job=0, u0=0, u1=931, start=0.0, dur=7.3, rem=7.3, rel=0.0, dl=20.0,
                  root=True, cpus=[0, 1, 2, 3], preds=[(0, 1)])]
    xt.write_table(f"{W}/tabs/b/student_cpu.table", 20.0, 2500, 25, 0.0, [("locoh", "locoh", 20.0, 20.0)], 1, e,
                   comment="vq-concurrent B: fp16 NEON student at 50 Hz on B4 [0-3], 50 s")
    print(sorted(os.listdir(f"{W}/tabs/b")))


if __name__ == "__main__":
    main()
