#!/usr/bin/env python3
"""PREDECLARE A7 selection: per board and network, the fastest correct build.

  select.py <bench.jsonl> <onnx dir> <out prefix> [--board K3] [--rts cpu,ep_vendor]

correct: status ok, no NaN/Inf, rel_l2_mean (over the 8 held-out inputs) <= max(2 x ModelBlaster int8 rel_l2_mean, 0.02).
Fastest: median_ms (isolated, 20 runs after 5 warm-ups). --rts restricts the runtime configurations eligible for
selection (default: all measured); the full candidate table is written regardless.
Writes <out>_candidates.csv (every build) and <out>_selection.csv / .json (network -> runtime, precision, latency,
rel-L2, ModelBlaster rel-L2, fallback nodes).
"""
import argparse, csv, json
ap = argparse.ArgumentParser()
ap.add_argument("bench"); ap.add_argument("onnx"); ap.add_argument("out"); ap.add_argument("--board", default="K3")
ap.add_argument("--rts", default=None)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.bench)]
last = {}
for r in rows: last[(r["model"], r["variant"], r["rt"])] = r
RTN = {"cpu": "ORT CPU EP (MLAS)", "ep": "SpaceMIT EP (no options)", "ep_vendor": "SpaceMIT EP (vendor K3 config)"}
cands, sel = [], {}
for (m, v, rt), r in sorted(last.items()):
    meta = json.load(open(f"{a.onnx}/{m}.meta.json"))
    mb = meta["mb_int8_rel_l2_mean"]; thr = max(2 * mb, 0.02)
    ok = r["status"] == "ok" and not r.get("nan") and r.get("rel_l2_mean", 9) <= thr
    fb = sorted(set(sum([v2 for k2, v2 in (r.get("node_providers") or {}).items() if k2 == "CPUExecutionProvider"], []))) \
        if rt.startswith("ep") else []
    c = dict(board=a.board, network=m, runtime=rt, precision=v, status=r["status"][:80], median_ms=r.get("median_ms"),
             rel_l2=r.get("rel_l2_mean"), max_abs=r.get("max_abs_max"), mb_int8_rel_l2=mb, threshold=thr, correct=ok,
             cpu_fallback_ops=";".join(fb))
    cands.append(c)
    if ok and (a.rts is None or rt in a.rts.split(",")):
        if m not in sel or c["median_ms"] < sel[m]["median_ms"]: sel[m] = c
nets = sorted({c["network"] for c in cands})
with open(a.out + "_candidates.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(cands[0].keys())); w.writeheader(); w.writerows(cands)
with open(a.out + "_selection.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["board", "network", "runtime", "precision", "latency_ms", "rel_l2", "max_abs", "mb_int8_rel_l2", "threshold",
                "cpu_fallback_ops", "note"])
    for m in nets:
        if m in sel:
            c = sel[m]
            w.writerow([a.board, m, RTN.get(c["runtime"], c["runtime"]), c["precision"], f"{c['median_ms']:.4f}", f"{c['rel_l2']:.5f}",
                        f"{c['max_abs']:.5f}", f"{c['mb_int8_rel_l2']:.5f}", f"{c['threshold']:.5f}", c["cpu_fallback_ops"], ""])
        else:
            w.writerow([a.board, m, "-", "-", "", "", "", "", "", "", "no correct build: dropped"])
json.dump(sel, open(a.out + "_selection.json", "w"), indent=1)
for m in nets:
    c = sel.get(m)
    print(m, (c["runtime"], c["precision"], round(c["median_ms"], 4), round(c["rel_l2"], 5), round(c["mb_int8_rel_l2"], 5)) if c else "DROPPED")
