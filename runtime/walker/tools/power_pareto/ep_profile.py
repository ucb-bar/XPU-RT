#!/usr/bin/env python3
"""power-pareto: aggregate the energy-profiling harness runs (results/ep/<tag>.json) into the profile the planner reads
(results/energy_profile.json):
  nodes:  per harness variant: energy per job / in-use static (linear and saturating fits, CIs), job time p50 / p99,
          device set (power_budget.placement_key) and the run it came from;
  energy: PROFILE "_energy" block for the case-study walker nodes {node: {kind letter: {width: {energy_mJ, static_W,
          static_duty0}}}} (xw_vq_devices.py gen -> hardware.power_profile), in the chosen fit FORM (sat | lin).
  ep_profile.py [--form sat|lin] [--tags ep_a,ep_b,...]   (default: the latest run of every family)"""
import glob, json, os, re, sys

W = "/scratch2/dima/power_pareto"
SETKEY = {"H": ("htp", 1), "G": ("gpu", 1), "S": ("cpu_p+gpu", 5)}
# harness variant -> (case-study walker node, kind letter, width) for the planner's "_energy" block
CASE = {"stu_dg5": ("stu", "H", 1), "da2_R2": ("da2", "H", 1), "da2m_R3": ("da2m", "H", 1), "da2s_R5": ("da2s", "H", 1),
        "clips160": ("clips", "H", 1), "vipl": ("vipl", "H", 1), "supf_s": ("sup", "H", 1), "q0": ("q", "H", 1),
        "qh": ("qh", "H", 1), "mpc_S": ("mpc", "S", 5), "mpc_G": ("mpc", "G", 1), "mpc_B4": ("mpc", "B", 4),
        "map_L4": ("map", "L", 1), "map_B2": ("map", "B", 1), "map_G": ("map", "G", 1), "vad_L4": ("vad", "L", 1),
        "vad_B0": ("vad", "B", 1), "asrc_B4": ("asrc", "B", 4), "asrc_B2": ("asrc", "B", 2), "asrc_B1": ("asrc", "B", 1)}


def setkey(kind, width):
    if kind in SETKEY:
        return SETKEY[kind]
    if kind.startswith("H+"):
        return ("cpu_p" if kind[2] == "B" else "cpu_e") + "+htp", width
    return ("cpu_p" if kind == "B" else "cpu_e"), width


def latest(tags=None):
    runs = {}
    for f in sorted(glob.glob(f"{W}/results/ep/ep_*.json"), key=os.path.getmtime):
        d = json.load(open(f))
        if tags and d["tag"] not in tags:
            continue
        runs[d["family"]] = d
    return runs


def entry(x, form):
    if form == "chosen":
        return dict(x["chosen"])
    if form == "sat":
        q = x["sat"]
        return {"energy_mJ": q["energy_mJ"], "static_W": max(0.0, q["static_W"]), "static_duty0": q["duty0"]}
    return {"energy_mJ": x["energy_mJ"], "static_W": max(0.0, x["static_W"]), "static_duty0": 0.0}


def main():
    form = sys.argv[sys.argv.index("--form") + 1] if "--form" in sys.argv else "chosen"
    tags = sys.argv[sys.argv.index("--tags") + 1].split(",") if "--tags" in sys.argv else None
    runs = latest(tags)
    nodes, energy = {}, {}
    for fam, d in sorted(runs.items(), key=lambda kv: (kv[0] in ("asrn1", "asrc1", "q0slow"), kv[0])):
        if fam in ("asrn1", "asrc1", "q0slow"):              # isolated-event / low-rate checks: used below, and as the
            fb = {v: x for v, x in d["variants"].items() if "error" not in x and "note" not in x}   # fit where the main run has none
            if not fb:
                continue
            todo = {v: x for v, x in fb.items() if fam != "q0slow" and (v not in nodes or "error" in nodes[v])}
            if not todo:
                continue
            d = dict(d, variants=todo)
        for v, x in d["variants"].items():
            if "note" in x:
                x = dict(x, error=x["note"])
            if "error" in x:
                nodes[v] = {"error": x["error"], "run": d["tag"]}
                continue
            k, w = setkey(x["kind"], x["width"])
            nodes[v] = {"desc": x["desc"], "kind": x["kind"], "width": x["width"], "set": k, "machines": w, "run": d["tag"],
                        "lin": {"energy_mJ": x["energy_mJ"], "energy_ci_mJ": x["energy_ci_mJ"], "static_W": x["static_W"],
                                "static_ci_W": x["static_ci_W"], "fit_rms_W": x["fit_rms_W"]},
                        "sat": x["sat"], "prop": x["prop"], "form": x["form"], "chosen": x["chosen"], "bic": x["bic"], "E_low_mJ": x["E_low_mJ"], "E_b2b_mJ": x["E_b2b_mJ"],
                        "short_job_extra_mJ": x["short_job_extra_mJ"], "n_blocks": x["n_blocks"], "dropped": x["dropped_blocks"],
                        "window_s": x["window_s"], "min_window_s_5pct": x["min_window_s_5pct"],
                        "min_window_s_20mJ": x["min_window_s_20mJ"], "job_ms_p50": x["job_ms"]["p50"], "job_ms_p99": x["job_ms"]["p99"], "group_ms_p50": x.get("group_ms_p50"),
                        "levels": [{k_: l[k_] for k_ in ("rate_hz", "duty", "delta_W", "delta_ci_W", "E_per_job_mJ", "chained")} for l in x["levels"]]}
            if v in CASE:
                n, kl, ww = CASE[v]
                energy.setdefault(n, {}).setdefault(kl, {})[str(ww)] = dict(entry(x, form), src=f"{d['tag']} {v} ({form})")
    # event work (the ASR forms run once per command): the isolated-event energy (one command per 2.4 / 4.8 s block,
    # families asrn1 / asrc1: the lowest-rate level of each variant), which is below the back-to-back energy (the CPU
    # / DDR clocks ramp less for one command)
    for fam in ("asrn1", "asrc1", "asrn", "asrc"):
        d = runs.get(fam)
        if not d:
            continue
        for v, x in d["variants"].items():
            if v not in nodes or "error" in nodes[v] or nodes[v].get("event_mJ") is not None:
                continue
            lv = [l for l in (x.get("levels") or []) if not l["chained"]]
            if lv:
                l = min(lv, key=lambda l: l["rate_hz"])
                if l["E_per_job_mJ"] is not None and l["E_per_job_mJ"] > 0:
                    nodes[v]["event_mJ"] = l["E_per_job_mJ"]
                    nodes[v]["event_ci_mJ"] = [round(1e3 * c / l["rate_hz"], 1) for c in l["delta_ci_W"]]
                    nodes[v]["event_src"] = f"{d['tag']} {l['table']}"
    out = {"form": form, "nodes": nodes, "energy": energy,
           "note": "power-pareto energy-profiling harness (VENTUNO Q, wn3 walker stack, burst NPU votes): energy per job above "
                   "the OFF reference, in-use static S reached at device duty static_duty0 (sat) or constant (lin)"}
    json.dump(out, open(f"{W}/results/energy_profile.json", "w"), indent=1)
    L = ["| node (placement) | device set | job p50 ms | E lin mJ [95 % CI] | S lin W | E sat mJ [95 % CI] | S sat W | duty0 | fit rms lin / sat W | E/job at the lowest rate mJ | E/job back to back mJ | blocks kept (dropped) | window s | min window for +-5 % s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, x in nodes.items():
        if "error" in x:
            L.append(f"| {v} | - | - | {x['error']} |  |  |  |  |  |  |  |  |  |  |"); continue
        l, s = x["lin"], x["sat"]
        L.append(f"| {v} ({x['desc']}) | {x['set']} x{x['machines']} | {x['job_ms_p50']:.3f} | {l['energy_mJ']:.2f} [{l['energy_ci_mJ'][0]:.2f}, {l['energy_ci_mJ'][1]:.2f}] | "
                 f"{l['static_W']:+.3f} | {s['energy_mJ']:.2f} [{s['energy_ci_mJ'][0]:.2f}, {s['energy_ci_mJ'][1]:.2f}] | {s['static_W']:+.3f} | {s['duty0']:.3f} | "
                 f"{l['fit_rms_W']:.3f} / {s['fit_rms_W']:.3f} | {x['E_low_mJ']} | {x['E_b2b_mJ']} | {x['n_blocks']} ({x['dropped']}) | {x['window_s']} | {x['min_window_s_5pct']} |")
    open(f"{W}/results/energy_profile.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
