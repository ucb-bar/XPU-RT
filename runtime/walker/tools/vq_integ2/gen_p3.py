#!/usr/bin/env python3
"""vq-integ2 c03: in-walker split profiles. One split model per models file (ng from GMPC_SPLIT_NG, proxy from
GMPC_SPLIT_PROXY), single-node tables on the A78C x4 team: back to back (ng sweep, proxy vs inline) and released at the
mode rate (v4m1 100 ms, v4m2 / v4m3 20 ms; N512 D4 20 ms) with the 3 ms team prewake."""
import os, sys
W = "/scratch2/dima/vq_integ2"
sys.path.insert(0, f"{W}/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402
os.makedirs(f"{W}/tabs/p3", exist_ok=True)
B4 = [0, 1, 2, 3]
for name, mode in (("v4m1", "v4m1"), ("v4m2", "v4m2"), ("v4m3", "v4m3"), ("n512", "m3v3"), ("n1k", "m3")):
    open(f"{W}/tabs/p3_{name}.models", "w").write(f"model {name}@S gmpc {mode} 1\n")


def tab(tname, node, model, H, epochs, warm=3):
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=1, start=0.0, dur=0.1, rem=0.1, rel=0.0,
                 dl=H if H else 1e3, root=True, cpus=B4, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/p3/{tname}.txt", H, epochs, warm, 0.0, [(node, model, H, H if H else 0.0)], 1, [e],
                   comment=f"vq-integ2 split profile {tname}")


for name, H, nb, nr in (("v4m1", 100.0, 150, 40), ("v4m2", 20.0, 150, 150), ("v4m3", 20.0, 150, 150), ("n512", 20.0, 100, 150), ("n1k", 40.0, 60, 60)):
    tab(f"{name}_b2b", "mpc", f"{name}@S", 0.0, nb, 0)
    tab(f"{name}_p", "mpc", f"{name}@S", H, nr)
print("ok")
