#!/usr/bin/env python3
"""Compulsory DRAM bytes per op group (roofline accounting of k3_kernopt3/scripts/roofline.py, per unit).

  group_bytes.py -> work/group_bytes.json  {model: {"X": [MB per group], "A": [...]}}

Bytes per op as roofline.op_cost (int8 GEMMs: A + W + out; other ops: every non-constant input and output once);
fused im2col + quantize (impl 4 on the im2col) counts the im2col input and the quantize outputs. Glue units: 0.
The kind matters only through the fused-op choice (implX / implA).
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/scratch2/dima/k3_kernopt3/scripts")
import roofline as rf  # noqa: E402

UP = "/scratch2/dima/k3_mmkopt/board/up"
PLANS = {"loco": ["dlm/int8/pk"], "vipl": ["vipl/mixed_nhwc/pk"], "clip": ["clip/mixed/pk"], "da2": ["da2/mixed/pk"],
         "svla": ["svla/mixall/vision", "svla/mixall/prefix", "svla/mixall/step"]}


def load(p):
    w = np.fromfile(f"{UP}/{p}.plan", np.int64)
    nt, no, ni, nout = [int(x) for x in w[1:5]]
    q = 7
    T = w[q:q + 5 * nt].reshape(nt, 5)
    q += 5 * nt + ni + nout
    OPW = 3 + 8 + 4 + 6 + 40 + 4
    return T, w[q:q + OPW * no].reshape(no, OPW)


def main():
    units = json.load(open("/scratch2/dima/k3_mmkopt/work/units.json"))
    groups = json.load(open("/scratch2/dima/k3_mmkopt/work/groups.json"))
    out = {}
    macs_out = {}
    wr_out = {}
    for m, plans in PLANS.items():
        P = [load(p) for p in plans]
        U = units[m]["units"]
        out[m] = {}
        for kind in "XA":
            ub = []
            um = []
            uw = []
            for i, u in enumerate(U):
                if u["type"] != "op":
                    ub.append(0.0); um.append(0.0); uw.append(0.0)
                    continue
                T, ops = P[u["graph"]]
                r = ops[u["op"]]
                im = u["impl" + kind]
                k = u["kind"]
                _macs, b, _vec, _sh = rf.op_cost(k, r, T)
                um.append(_macs / 1e9)
                wbytes = sum(rf.tbytes(T, t) for t in list(r[11:11 + r[2]]))      # outputs written once
                if k == "im2col" and im == 4 and i + 1 < len(U):
                    q = ops[u["op"] + 1]
                    b = rf.tbytes(T, int(r[3])) + sum(rf.tbytes(T, int(t)) for t in q[11:11 + q[2]])
                    wbytes = sum(rf.tbytes(T, int(t)) for t in q[11:11 + q[2]])
                if k == "quantize_rows_s8" and i > 0 and U[i - 1]["kind"] == "im2col" and U[i - 1]["impl" + kind] == 4:
                    b = 0
                    wbytes = 0
                ub.append(b / 1e6)
                uw.append(min(wbytes, b) / 1e6)
            out[m][kind] = [round(sum(ub[a:b]), 3) for a, b in groups[m]["groups"]]
            if kind == "X":
                wr_out[m] = [round(sum(uw[a:b]), 3) for a, b in groups[m]["groups"]]
                macs_out[m] = [round(sum(um[a:b]), 4) for a, b in groups[m]["groups"]]
        print(m, out[m])
    json.dump(out, open("/scratch2/dima/xpurt_memctn/work/group_bytes.json", "w"), indent=1)
    json.dump(macs_out, open("/scratch2/dima/xpurt_memctn/work/group_gmacs.json", "w"), indent=1)
    print("GMAC per group", macs_out)
    json.dump(wr_out, open("/scratch2/dima/xpurt_memctn/work/group_wbytes.json", "w"), indent=1)
    print("write MB per group", wr_out)


if __name__ == "__main__":
    main()
