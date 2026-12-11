#!/usr/bin/env python3
"""power-pareto: board power above idle of a walker table from the energy-profiling harness profile (per node and
placement), and the equivalent for a rate list (the fitted model's 23 calibration configs).

  P = sum over table nodes of (instances / H) x E[variant]  +  sum over device sets of static(set)
  static(set) = max over the set's profiled variants of S x min(1, u_set / duty0)   (form "sat"; "lin": S constant)
  agg "sum": the device sets' statics add; "max": one shared static (the largest set's: uncore / DDR shared by all)
  u_set = planned busy time of the set's entries / H
The variant of a node follows its model and placement (entry cpus: 16 NPU, 18 GPU, @S split, 0-3 A78C, 4-7 A55); a
STACK map picks plan versions (case-study vs hard-smoke / power-budget plans: student dg5 vs ft3, support supf_s vs sups2).
  import pp_power; pp_power.table_power(path_or_T, stack="case", form="sat")"""
import json, os, sys
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
import xw_table as xt

W = "/scratch2/dima/power_pareto"
STACKS = {"case": {"stu": "stu_dg5", "sup": "supf_s"}, "pb": {"stu": "stu_ft3", "sup": "sups2"},
          "hs": {"stu": "stu_ft3", "sup": "sups2", "supb": "supb"}}
NPUV = {"da2": "da2_R2", "da2m": "da2m_R3", "da2s": "da2s_R5", "clips": "clips160", "clip": "clip352", "vipl": "vipl",
        "q0": "q0", "qh": "qh", "gnd": "clips160"}


def load_profile():
    return json.load(open(f"{W}/results/energy_profile.json"))["nodes"]


def variant(node, model, cpus, stack, tabdesc=""):
    base = model.split("@")[0]
    if model.endswith("@S"):
        return "mpc_S"
    if base in ("v4m3",) or node in ("mpc", "mpcg"):
        return "mpc_G" if cpus == [18] else ("mpc_B4" if len(cpus) == 4 else "mpc_S")
    if node in ("stu",):
        return STACKS[stack]["stu"]
    if node == "sup":
        return STACKS[stack].get("sup")
    if node == "map":
        return "map_G" if cpus == [18] else ("map_L4" if cpus[0] >= 4 else "map_B2")
    if node in ("vad", "ref"):
        return "vad_L4" if cpus[0] >= 4 else "vad_B0"
    if node == "q":
        return "q0"
    if node == "qh":
        return "qh"
    if node == "gnd":
        return "clips160"
    if model == "asrc" or (node == "asr" and model == "asr" and stack != "case"):
        w = len(cpus)
        return f"asrc_B{w}" if cpus[0] < 4 else None
    if node == "asr" and model == "asr":           # case stack: the NPU-encoder form (mel / decode entries)
        return None                                # handled per instance (decode placement)
    if node == "wenc":
        return "WENC"
    return NPUV.get(base) or NPUV.get(node)


def pick(x, form):
    """the fit of a profiled variant in FORM: chosen (BIC per node) | prop (E only) | lin (E + constant S) | sat"""
    if form == "chosen":
        return x["chosen"]
    if form == "prop":
        return {"energy_mJ": x["prop"]["energy_mJ"], "static_W": 0.0, "static_duty0": 0.0}
    if form == "lin":
        return {"energy_mJ": x["lin"]["energy_mJ"], "static_W": x["lin"]["static_W"], "static_duty0": 0.0}
    return {"energy_mJ": x["sat"]["energy_mJ"], "static_W": x["sat"]["static_W"], "static_duty0": x["sat"]["duty0"]}


def setkey(v, P):
    x = P.get(v)
    return x and x.get("set")


def table_power(T, stack="case", form="chosen", P=None, detail=False, agg="sum", event=True):
    P = P or load_profile()
    T = xt.read_table(T) if isinstance(T, str) else T
    H = T["hyper_ms"]
    inst = {}
    busy = {}
    missing = set()
    for e in T["ents"]:
        n = T["nodes"][e["node"]]
        key = (n["name"], e["inst"])
        I = inst.setdefault(key, {"model": n["model"], "cpus": e["cpus"], "groups": []})
        I["groups"].append(e)
    E_W, comp = 0.0, {}
    sets = {}
    for (nn, k), I in inst.items():
        v = variant(nn, I["model"], I["cpus"], stack)
        if nn == "asr" and I["model"] == "asr" and stack == "case":       # NPU-encoder form: decode placement
            dec = [g for g in I["groups"] if g["u0"] == 1]
            c = dec[0]["cpus"] if dec else I["cpus"]
            v = "asrn_B4" if c == [0, 1, 2, 3] else ("asrn_B1" if len(c) == 1 and c[0] < 4 else ("asrn_L2" if len(c) == 2 and c[0] >= 4 else "asrn_L1"))
        if v == "WENC":
            continue                                          # inside the asrn variant's energy
        x = P.get(v) if v else None
        if not x or "error" in x:
            missing.add((nn, I["model"], tuple(I["cpus"]), v))
            continue
        f = pick(x, form)
        e = f["energy_mJ"]
        if v.startswith(("asrn", "asrc")) and x.get("event_mJ") is not None and event:
            e = x["event_mJ"]                                 # one command: the isolated-event energy
        E_W += e / H
        comp[nn] = comp.get(nn, 0.0) + e / H
        s = x["set"].split("+")[-1] if x["set"].endswith("htp") else x["set"]
        S_, d0 = f["static_W"], f["static_duty0"]
        sets.setdefault(s, []).append((max(0.0, S_), d0))
        for g in I["groups"]:
            gs = "htp" if g["cpus"] == [16] else s
            busy[gs] = busy.get(gs, 0.0) + g["dur"]
    st = {}
    for s, cand in sets.items():
        u = min(1.0, busy.get(s, 0.0) / H)
        st[s] = max(S_ * (min(1.0, u / d0) if d0 > 0 else 1.0) for S_, d0 in cand)
    tot = E_W + (sum(st.values()) if agg == "sum" else max(st.values(), default=0.0))
    if detail:
        return {"P_W": round(tot, 4), "jobs_W": {k: round(v, 4) for k, v in comp.items()}, "static_W": {k: round(v, 4) for k, v in st.items()},
                "duty": {k: round(v / H, 4) for k, v in busy.items()}, "missing": sorted(map(str, missing))}
    return round(tot, 4)


def rates_power(rates, stack, form="chosen", P=None, agg="sum"):
    """rate list {key: Hz} (fit_model.py configs) -> modelled W above idle"""
    P = P or load_profile()
    KEY = {"stu": STACKS[stack]["stu"], "da2": "da2_R2", "da2m": "da2m_R3", "da2s": "da2s_R5", "clip352": "clip352", "clip": "clip352",
           "clip160": "clips160", "clips": "clips160", "vipl": "vipl", "supS": "sups2", "sup": STACKS[stack]["sup"], "supB": "supb",
           "supb": "supb", "mpcS": "mpc_S", "mpcG": "mpc_G", "asr": "asrc_B4", "q0": "q0", "qh": "qh", "map": "map_L4", "vad": "vad_L4"}
    E, sets, busy, miss = 0.0, {}, {}, []
    for k, r in rates.items():
        v = KEY.get(k)
        x = P.get(v) if v else None
        if not x or "error" in x:
            miss.append(k)
            continue
        f = pick(x, form)
        E += r * f["energy_mJ"] / 1e3
        s = x["set"]
        sets.setdefault(s, []).append((max(0.0, f["static_W"]), f["static_duty0"]))
        busy[s] = busy.get(s, 0.0) + r * (x["job_ms_p50"] or 0.0) / 1e3
    st = {s: max(S_ * (min(1.0, min(1.0, busy[s]) / d0) if d0 > 0 else 1.0) for S_, d0 in c) for s, c in sets.items()}
    return E + (sum(st.values()) if agg == "sum" else max(st.values(), default=0.0)), st, miss
