#!/usr/bin/env python3
"""vq-integ2 gates: one-shot walker tables (n jobs back to back) whose --dump outputs are compared byte for byte with the
standalone gmpc_bench on the dumped input: GPU forms (flag wait, GMPC_FLAG_VERIFY=1) vs bench --wait 0 (clFinish) and
--wait 3; CPU forms vs bench --backend cpu; split forms (NAME@S, fixed ng) vs bench --backend split with the same
GMPC_SPLIT_NG. v3 forms (m2, m3 rough) with default parameters as the vq-integ b04 gate; v4 forms with the v4 GMPC_P."""
import os
import sys
W = "/scratch2/dima/vq_integ2"
sys.path.insert(0, f"{W}/XPU-RT/runtime/walker/tools")
import xw_table as xt  # noqa: E402
os.makedirs(f"{W}/tabs/g2", exist_ok=True)


def seq(name, node, model, harts, n):
    e = xt.Entry(id=0, node=node, inst=0, group=0, job=0, u0=0, u1=1, start=0.0, dur=0.1, rem=0.1, rel=0.0, dl=1e3,
                 root=True, cpus=harts, preds=[(0, 1)])
    xt.write_table(f"{W}/tabs/g2/{name}.txt", 0.0, n, 0, 0.0, [(node, model, 0.0, 0.0)], 1, [e], comment=f"vq-integ2 gate {name}")
    return name


open(f"{W}/tabs/g2_v3.models", "w").write("model mpc@G gmpc m2\nmodel mpc gmpc m2\nmodel mpcr@G gmpc m3 1\nmodel mpcr gmpc m3 1\n")
open(f"{W}/tabs/g2_v4.models", "w").write("# vq-integ2 gates, v4 device config (GMPC_P)\n"
                                         "model v4@G gmpc v4m3 1\nmodel v4 gmpc v4m3 1\nmodel v4@S gmpc v4m3 1\n"
                                         "model n512@G gmpc m3v3 1\nmodel n512@S gmpc m3v3 1\nmodel n1k@G gmpc m3 1\nmodel n1k@S gmpc m3 1\n")
B4 = [0, 1, 2, 3]
T = [seq("m2_gpu", "mpc", "mpc", [18], 3), seq("m2_cpu", "mpc", "mpc", B4, 3),
     seq("m3_gpu", "mpcr", "mpcr", [18], 2), seq("m3_cpu", "mpcr", "mpcr", B4, 2),
     seq("v4_gpu", "v4", "v4", [18], 305), seq("v4_cpu", "v4", "v4", B4, 3),
     seq("n512_gpu", "n512", "n512", [18], 305), seq("n1k_gpu", "n1k", "n1k", [18], 155),
     seq("v4_split", "v4s", "v4@S", B4, 300), seq("n512_split", "n512s", "n512@S", B4, 200), seq("n1k_split", "n1ks", "n1k@S", B4, 100)]
print(" ".join(T))
