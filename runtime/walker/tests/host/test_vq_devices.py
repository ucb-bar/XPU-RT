#!/usr/bin/env python3
"""Host tests of the VENTUNO device additions of the plan-interpreter executor (vq-devices), on the htp mock build
(make host_htpmock: the htp kind's API on the interpreter's reference kernels, tests/host/htp_mock):

  1. hddpm: `model loco@H hddpm` gives the same action bytes as `model loco ddpm` on the CPU (same plan, same glue),
     whole job and cut into entries at op boundaries inside steps and at step boundaries;
  2. early wakeup: every time-gated root release on an H lane calls htp_wait_release once (HTPBUSY ewake_sent), and
     the walker never calls it for CPU entries or with --htp-ewake 0, and every root still starts at or after its gate;
  3. one NPU: hrun / hddpm models on two H lanes released together never run a range at the same time (MOCKOVERLAP 0);
  4. env lines: `env K=V` before a model line is visible at that model's htp_load, `env K=` unsets it.

  test_vq_devices.py WALKER_HTPMOCK MODELS_DIR WORKDIR      (MODELS_DIR: dlm/int8/pk.*, dlm/{win_5,sched_5,temb}.bin,
                                                           dronet_int8_nhwc.*, mlp_int8_nhwc.*: work/models of the K3 tests)
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import xw_table as xt  # noqa: E402

FAILS = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


def run(walker, models, tables, out, extra=()):
    cmd = [walker, "mm", "--platform", "vq", "--models", models, "--tables", ",".join(tables), "--out", out,
           "--dump", out, "--units", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    open(out + ".log", "w").write(p.stdout + p.stderr)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
    return p.returncode, p.stdout


def units(log, model):
    return sum(1 for ln in log.splitlines() if ln.startswith(f"UNIT {model} "))


def ent(i, node, cut, hart, job=0, inst=0, group=0, start=0.0, root=None, preds=()):
    return xt.Entry(id=i, node=node, inst=inst, group=group, job=job, u0=cut[0], u1=cut[1], start=start, dur=0.1,
                    rem=0.1, rel=0.0, dl=1e3, root=int(group == 0) if root is None else root, cpus=[hart],
                    preds=list(preds))


def chain(node, cuts, hart, job, eid0, start=0.0, prev=None):
    out = []
    for g, c in enumerate(cuts):
        pr = [(eid0 + g - 1, 0)] if g else ([prev] if prev else [])
        out.append(ent(eid0 + g, node, c, hart, job=job, group=g, start=start, preds=pr))
    return out


def main():
    walker, M, W = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
    os.makedirs(W, exist_ok=True)
    mf = f"{W}/vq.models"
    open(mf, "w").write(
        f"model loco ddpm 1 1 {M}/dlm/int8/pk {M}/dlm/win_5.bin {M}/dlm/sched_5.bin {M}/dlm/temb.bin\n"
        f"env XW_MOCK_TAG=student\n"
        f"model loco@H hddpm {M}/dlm/int8/pk {M}/dlm/win_5.bin {M}/dlm/sched_5.bin {M}/dlm/temb.bin\n"
        f"env XW_MOCK_TAG=\n"
        f"model dronet@H hrun {M}/dronet_int8_nhwc {M}/dronet_int8_nhwc.in.bin\n"
        f"model mlp@H hrun {M}/mlp_int8_nhwc {M}/mlp_int8_nhwc.in.bin\n")
    # unit count: from a one-shot run of the whole job
    nodes = [("a", "loco", 0.0, 1e3), ("b", "loco", 0.0, 1e3)]
    t0 = f"{W}/t_probe.txt"
    xt.write_table(t0, 0.0, 1, 0, 0.0, nodes, 2, [ent(0, "a", (0, 1), 0, job=0), ent(1, "b", (0, 1), 16, job=1)])
    rc, log = run(walker, mf, [t0], f"{W}/probe")
    check(rc == 0, "probe run")
    nu_c, nu_h = units(log, "loco"), units(log, "loco@H")
    check(nu_c == nu_h and nu_c > 10, f"hddpm unit program has the ddpm shape ({nu_h} vs {nu_c} units)")
    nu = nu_h
    m = re.search(r"HTPMODEL loco@H hddpm ops=(\d+) steps=(\d+)", log)
    nops, steps = int(m.group(1)), int(m.group(2))
    check(nu == 1 + steps * (nops + 2), f"units = 1 + steps x (ops + 2) ({nu})")
    check("MOCKLOAD loco@H tag=student" in log and "MOCKLOAD dronet@H tag=-" in log, "env lines set / unset per model")

    # 1. hddpm vs ddpm, whole and cut (mid-step op cuts and step boundaries)
    per = nops + 2
    cuts_sets = {
        "whole": [(0, nu)],
        "steps": [(0, 1 + per)] + [(1 + per * s, 1 + per * (s + 1)) for s in range(1, steps)],
        "midop": [(0, 1 + per + 3), (1 + per + 3, 1 + 2 * per + nops // 2), (1 + 2 * per + nops // 2, nu - 5), (nu - 5, nu)],
    }
    ref = None
    for name, cuts in cuts_sets.items():
        t = f"{W}/t_{name}.txt"
        ents = [ent(0, "a", (0, nu), 0, job=0)] + chain("b", cuts, 16, 1, 1)
        xt.write_table(t, 0.0, 1, 0, 0.0, nodes, 2, ents)
        rc, log = run(walker, mf, [t], f"{W}/o_{name}")
        a, b = open(f"{W}/o_{name}.loco.out", "rb").read(), open(f"{W}/o_{name}.loco@H.out", "rb").read()
        check(rc == 0 and len(a) > 0 and a == b, f"hddpm == ddpm bytes, cuts '{name}' ({len(cuts)} entries)")
        ref = ref or b
        check(b == ref, f"hddpm '{name}' == hddpm whole")
        check("overlap=0" in log, f"no NPU overlap ({name})")

    # 2. early wakeup at gated H-lane releases: 4 epochs x (2 roots on H + 1 CPU root), hyper 400 ms (the reference
    #    kernels run the student in ~0.25 s on the host)
    log_probe = open(f"{W}/probe.log").read()
    nu_d, nu_m = units(log_probe, "dronet@H"), units(log_probe, "mlp@H")
    nodes2 = [("p", "mlp", 400.0, 400.0), ("q", "dronet", 400.0, 400.0), ("c", "loco", 400.0, 400.0)]
    ents = [ent(0, "p", (0, nu_m), 16, job=0, start=1.0, preds=[(0, 1)]),
            ent(1, "q", (0, nu_d), 16, job=1, start=50.0, preds=[(1, 1)]),
            ent(2, "c", (0, nu), 0, job=2, start=2.0, preds=[(2, 1)])]
    t = f"{W}/t_gated.txt"
    xt.write_table(t, 400.0, 4, 1, 0.0, nodes2, 3, ents)
    rc, log = run(walker, mf, [t], f"{W}/o_gated")
    m = re.search(r"HTPBUSY .*ewake_sent=(\d+) ewake_late=(\d+)", log)
    check(rc == 0 and m and int(m.group(1)) == 8 and int(m.group(2)) == 0,
          f"early wakeup once per gated H-lane root release (sent/late = {m.group(1) if m else '?'}/{m.group(2) if m else '?'}, want 8/0)")
    w = re.search(r"wait_release=(\d+)", log)
    check(w and int(w.group(1)) == 8, "htp_wait_release calls = H-lane root releases (CPU entries never call it)")
    rc, log = run(walker, mf, [t], f"{W}/o_gated0", ["--htp-ewake", "0"])
    w = re.search(r"wait_release=(\d+)", log)
    check(rc == 0 and w and int(w.group(1)) == 0, "--htp-ewake 0: no early wakeup")
    # gate lags: every root released at or after its gate
    T = xt.read_table(t)
    rows = xt.trace_rows(f"{W}/o_gated.0.csv")
    lags = xt.gate_lags(T, rows)
    check(lags and min(lags) >= 0, f"root entries start at or after their gate (min lag {min(lags) if lags else '?'} ns)")

    # 3. two H lanes released together: hddpm on lane 16, dronet@H + mlp@H on lanes 17 / 19, 8 epochs
    nodes3 = [("p", "loco", 10.0, 10.0), ("q", "dronet", 10.0, 10.0), ("r", "mlp", 10.0, 10.0)]
    ents = [ent(0, "p", (0, nu), 16, job=0, preds=[(0, 1)]), ent(1, "q", (0, nu_d), 17, job=1, preds=[(1, 1)]),
            ent(2, "r", (0, nu_m), 19, job=2, preds=[(2, 1)])]
    t = f"{W}/t_lanes.txt"
    xt.write_table(t, 10.0, 8, 1, 0.0, nodes3, 3, ents)
    rc, log = run(walker, mf, [t], f"{W}/o_lanes")
    m = re.search(r"MOCKHTP ranges=(\d+) overlap=(\d+)", log)
    check(rc == 0 and m and int(m.group(1)) > 0 and int(m.group(2)) == 0,
          f"three H lanes, one NPU: no overlapping ranges ({m.group(0) if m else '?'})")
    check(open(f"{W}/o_lanes.loco@H.out", "rb").read() == ref, "hddpm output unchanged with concurrent lanes")
    b = re.search(r"HTPBUSY window_ms=([\d.]+) dsp_ms=([\d.]+) dsp_frac=([\d.]+)", log)
    check(b and 0 < float(b.group(3)) <= 1.0, f"HTPBUSY busy fraction in (0, 1] ({b.group(0) if b else '?'})")
    print("FAILS:", ", ".join(FAILS) if FAILS else "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
