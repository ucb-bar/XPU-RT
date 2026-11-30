"""report.py : analyse every stack run in res/ (camp.sh outputs) -> results/board_table.md + results/runs.json"""
import glob, json, os, re, statistics, sys, collections
sys.path.insert(0, "/scratch2/dima/ventuno_xpurt/modelblaster/harness_k3ir")
import mm_tools as mt, vq_tools as vt
X = "/scratch/dima/ventuno/xpurt"
runs = collections.defaultdict(list)
for log in sorted(glob.glob(f"{X}/res/*_r[0-9].log")):
    tag = os.path.basename(log)[:-4]
    m = re.match(r"(wper|wiso|wmc|wprio|wpoll0|wneon|wnint|c1eq|c1prio)_(\w+?_[dx])_r(\d)$", tag)
    if not m or not os.path.exists(f"{X}/res/{tag}.0.csv"): continue
    arm, st, r = m.groups()
    tab = f"{X}/board/stk/{'c1' if arm.startswith('c1') else arm}_{st}.txt"
    a = mt.analyze(f"{X}/res/{tag}.0.csv", tab)
    cpu = {int(l.split()[1].split("=")[1]): float(l.split("cpu_ms=")[1]) for l in open(log) if l.startswith("MMSTAT")}
    a["proxy_cpu_ms"] = cpu
    runs[(st, arm)].append(a)
order = ["A_d", "B_d", "C2_d", "A_x", "B_x", "C2_x"]
arms = ["wper", "wiso", "wmc", "wprio", "wpoll0", "wneon", "wnint", "c1eq", "c1prio"]
out = ["| stack | arm | node | missed or dropped % (runs) | dropped % | p50 ms | p99 ms | predicted p50 / max ms |", "|---|---|---|---|---|---|---|---|"]
summary = {}
for st in order:
    pred = {a: vt.predict(f"{X}/board/stk/{a}_{st}.txt") for a in ("wper", "wiso", "wmc", "wprio", "wpoll0", "wneon", "wnint") if os.path.exists(f"{X}/board/stk/{a}_{st}.txt")}
    for arm in arms:
        L = runs.get((st, arm))
        if not L: continue
        nodes = list(L[0]["nodes"])
        for n in nodes:
            md = [x["nodes"][n]["miss_or_drop_pct"] for x in L]
            dr = [x["nodes"][n]["drop_pct"] for x in L]
            p50 = statistics.median(x["nodes"][n].get("resp_ms_p50", float("nan")) for x in L)
            p99 = statistics.median(x["nodes"][n].get("resp_ms_p99", float("nan")) for x in L)
            pr = pred.get(arm, {}).get(n)
            ps = f"{pr['pred_resp_ms_p50']} / {pr['pred_resp_ms_max']}" if pr else "-"
            out.append(f"| {st} | {arm} | {n} | {statistics.median(md)} ({', '.join(str(v) for v in md)}) | {statistics.median(dr)} | {p50:.2f} | {p99:.2f} | {ps} |")
            summary[f"{st}/{arm}/{n}"] = {"miss_or_drop": md, "p50": p50, "p99": p99, "pred": pr}
os.makedirs(f"{X}/results", exist_ok=True)
open(f"{X}/results/board_table.md", "w").write("\n".join(out) + "\n")
json.dump({"summary": summary, "runs": {f"{k[0]}/{k[1]}": v for k, v in runs.items()}}, open(f"{X}/results/runs.json", "w"), indent=1)
print("\n".join(out))

# prediction error of the table arms: measured p50 vs planned p50, measured p99 vs planned max
err = ["| arm | stack | node | pred p50 | meas p50 | err % | pred max | meas p99 | err % |", "|---|---|---|---|---|---|---|---|---|"]
agg = collections.defaultdict(list)
for k, v in summary.items():
    st, arm, n = k.split("/")
    if v["pred"] is None or arm.startswith("c1"): continue
    e50 = 100.0 * (v["p50"] - v["pred"]["pred_resp_ms_p50"]) / v["pred"]["pred_resp_ms_p50"]
    e99 = 100.0 * (v["p99"] - v["pred"]["pred_resp_ms_max"]) / v["pred"]["pred_resp_ms_max"]
    agg[arm].append((abs(e50), abs(e99)))
    err.append(f"| {arm} | {st} | {n} | {v['pred']['pred_resp_ms_p50']} | {v['p50']:.2f} | {e50:+.1f} | {v['pred']['pred_resp_ms_max']} | {v['p99']:.2f} | {e99:+.1f} |")
for arm, L in agg.items():
    a = sorted(x[0] for x in L); b = sorted(x[1] for x in L)
    err.append(f"| {arm} | all | median abs | | | {a[len(a)//2]:.1f} | | | {b[len(b)//2]:.1f} |")
open(f"{X}/results/pred_error.md", "w").write("\n".join(err) + "\n")
print("\n".join(err))
