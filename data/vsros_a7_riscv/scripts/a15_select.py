#!/usr/bin/env python3
"""A15 redo of A7's accuracy check and fastest-passing selection (same rule: status ok, no NaN, rel_l2_mean over the 8
held-out bank inputs <= max(2 x our int8 build's rel-L2, 0.02); fastest isolated median; runtimes cpu / ep default).
mlp_control / _sd: fp32 only (A13a). Also evaluates the alternative base (A9 k3ir int8_nhwc rel-L2) for the report.
  a15_select.py <bench.jsonl> <thresholds.json> <old selection.json> <out prefix>"""
import csv, json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]; th = json.load(open(sys.argv[2])); old = json.load(open(sys.argv[3]))
out = sys.argv[4]
last = {}
for r in rows: last[(r["model"], r["variant"], r["rt"])] = r
RTN = {"cpu": "ORT CPU EP (MLAS)", "ep": "SpaceMIT EP (no options)"}
def pick(base_key):
    sel, cands = {}, []
    for (m, v, rt), r in sorted(last.items()):
        t = th[m]; b = t.get(base_key)
        thr = max(2 * b, 0.02) if b is not None else (None if t.get("fp32_only") else 0.02)
        ok = r["status"] == "ok" and not r.get("nan") and (thr is None or r.get("rel_l2_mean", 9) <= thr)
        if t.get("fp32_only") and v != "fp32": ok = False
        c = dict(network=m, runtime=rt, precision=v, status=r["status"][:90], median_ms=r.get("median_ms"), rel_l2=r.get("rel_l2_mean"),
                 max_abs=r.get("max_abs_max"), base=b, threshold=thr, correct=ok)
        cands.append(c)
        if ok and (m not in sel or c["median_ms"] < sel[m]["median_ms"]): sel[m] = c
    return sel, cands
sel, cands = pick("mb_rel_l2"); sel9, _ = pick("a9_k3ir_int8_nhwc")
with open(out + "_candidates.csv", "w") as f:
    w = csv.DictWriter(f, list(cands[0].keys())); w.writeheader(); w.writerows(cands)
with open(out + "_selection.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["board", "network", "old_runtime", "old_precision", "old_latency_ms", "old_rel_l2_randn", "new_runtime", "new_precision",
                "new_latency_ms", "new_rel_l2_bank", "threshold_base", "threshold", "base_source", "changed", "sel_under_a9_k3ir_base"])
    for m in sorted(th):
        o = old.get(m, {}); n = sel.get(m); s9 = sel9.get(m)
        ch = not n or not o or (n["runtime"], n["precision"]) != (o.get("runtime"), o.get("precision"))
        w.writerow(["K3", m, RTN.get(o.get("runtime"), "-"), o.get("precision", "-"), f"{o.get('median_ms', 0):.4f}", f"{o.get('rel_l2', 0):.5f}",
                    RTN[n["runtime"]] if n else "-", n["precision"] if n else "DROPPED", f"{n['median_ms']:.4f}" if n else "",
                    f"{n['rel_l2']:.5f}" if n else "", "" if th[m].get("mb_rel_l2") is None else f"{th[m]['mb_rel_l2']:.5f}",
                    "" if not n or n["threshold"] is None else f"{n['threshold']:.5f}", th[m]["mb_src"], ch,
                    f"{s9['runtime']} {s9['precision']}" if s9 else "DROPPED"])
json.dump({m: dict(runtime=c["runtime"], precision=c["precision"], median_ms=c["median_ms"], rel_l2=c["rel_l2"]) for m, c in sel.items()},
          open(out + "_selection.json", "w"), indent=1)
print(open(out + "_selection.csv").read())
