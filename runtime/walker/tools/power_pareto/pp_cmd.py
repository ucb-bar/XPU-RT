#!/usr/bin/env python3
"""power-pareto: same-fidelity variants of the voice-command composite (+C) on a case-study mode table: ASR form and
placement x parser spreading (the NPU busy cap of each 100 ms window the parser chain may fill: 0.91 = the default race to
the goal; lower = the chain spread over more frames), the rest as case-tables' gen_plan_case.command().

  ASR forms: asrn_B4 / asrn_B1 (A78C 3) / asrn_L2 (A55 4-5) / asrn_L1 (A55 4): NPU encoder + mel / decode on the team;
             asrc_B4 / asrc_B2 / asrc_B1: whisper.cpp on the A78C team (CPU form)
  job times: the energy-profiling harness (results/energy_profile.json: asrn group times, asrc job p50) when measured.
Per variant: goal latency (end-of-utterance -> grounding end, planned), table length H, NPU peak window, profiled power of
the command table (pp_power) and the command's extra energy over the base mode (P_cmd x H - P_base x H).
  pp_cmd.py BASE_CFG [--caps 0.91,0.8,0.7,0.6] -> results/cmd_<BASE>.json, tabs/cmd/<BASE>__<form>__cap<c>.table"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = "/scratch2/dima/power_pareto/XPU-RT"
sys.path.insert(0, f"{X}/runtime/walker/tools/case_tables")
sys.path.insert(0, f"{X}/runtime/walker/tools")
import gen_plan_case as GP  # noqa: E402
import asr_forms  # noqa: E402
import compound as K  # noqa: E402
import xw_table as xt  # noqa: E402
import pp_power as PP  # noqa: E402

V = "/scratch2/dima/power_pareto"
CT = "/scratch2/dima/case_study/tables/solve"
FORMS = ["asrn_B4", "asrn_B1", "asrn_L2", "asrn_L1", "asrc_B4", "asrc_B2", "asrc_B1"]
EST = {"asrn_B4": (8.0, 85.0), "asrn_B1": (8.0, 235.0), "asrn_L2": (12.0, 470.0), "asrn_L1": (16.0, 860.0),
       "asrc_B4": 528.6, "asrc_B2": 900.0, "asrc_B1": 1700.0}
CPUS = {"asrn_B4": [0, 1, 2, 3], "asrn_B1": [3], "asrn_L2": [4, 5], "asrn_L1": [4], "asrc_B4": [0, 1, 2, 3], "asrc_B2": [0, 1],
        "asrc_B1": [0]}


def harness():
    p = f"{V}/results/energy_profile.json"
    return json.load(open(p))["nodes"] if os.path.exists(p) else {}


def times(form, H):
    """(mel ms, decode ms) of an NPU-encoder form, or the whole-job ms of a CPU form, measured if the harness has it"""
    x = H.get(form) or {}
    if form.startswith("asrc"):
        return x.get("job_ms_p50") or EST[form]
    g = x.get("group_ms_p50") or {}
    mel = g.get("asr:0-1"); dec = g.get("asr:1-2")
    return (mel or EST[form][0], dec or EST[form][1])


def build(base, form, cap, out):
    H = harness()
    T = xt.read_table(f"{CT}/{base}/cpsat.table")
    saved = (asr_forms.choose, K._build, K.ASR_P50, K.B4)
    try:
        if form.startswith("asrn"):
            mel, dec = times(form, H)
            AP = dict(GP.AP_FREE, mel_ms=mel, dec_ms=dec, dec_p90_ms=dec, mel_cpus=CPUS[form], dec_cpus=CPUS[form], margin_ms=0.0,
                      mpc_b3_over_b4=1.0)
            asr_forms.choose = lambda con, feas, peak, cap_: ("npu", "power-pareto: forced") if feas else ("cpu", "npu infeasible")
            K._build = GP._build_forms(AP)
        else:
            K.ASR_P50 = times(form, H)
            K.B4 = CPUS[form]
            asr_forms.choose = lambda *a: ("cpu", "power-pareto: forced")
            K._build = GP._build_forms(dict(GP.AP_FREE, mpc_b3_over_b4=1.0, margin_ms=0.0))
        GP.INFO.clear()
        i = K.command_table(out, [], T, "clips", cap=cap, comment=f"power-pareto command composite on {base}: {form}, parser NPU cap {cap}")
        if i is None:
            return None
        i.update(GP.INFO)
        if form.startswith("asrc"):
            i["asr_planned_end_ms"] = round(K.ASR_P50, 2)
    finally:
        asr_forms.choose, K._build, K.ASR_P50, K.B4 = saved
        GP.ORIG_BUILD = GP.ORIG_BUILD
    i["goal_ms"] = i["grounding_planned_end_ms"]
    return i


def main():
    base = sys.argv[1]
    caps = [float(x) for x in sys.argv[sys.argv.index("--caps") + 1].split(",")] if "--caps" in sys.argv else [0.91, 0.8, 0.7, 0.6]
    os.makedirs(f"{V}/tabs/cmd", exist_ok=True)
    P = PP.load_profile() if os.path.exists(f"{V}/results/energy_profile.json") else None
    Pb = PP.table_power(f"{CT}/{base}/cpsat.table", "case", "chosen", P, detail=True) if P else None
    Hb = xt.read_table(f"{CT}/{base}/cpsat.table")["hyper_ms"]
    rows = []
    for f in FORMS:
        for c in caps:
            out = f"{V}/tabs/cmd/{base}__{f}__cap{c:g}.table"
            i = build(base, f, c, out)
            if i is None:
                rows.append(dict(form=f, cap=c, feasible=False)); continue
            r = dict(form=f, cap=c, feasible=True, goal_ms=i["goal_ms"], H_ms=i["H_ms"], asr_end_ms=i.get("asr_planned_end_ms"),
                     npu_frame_max=i["metrics"]["util"].get("NPU", {}).get("frame_max"), fitted_P_W=i["P_W"],
                     a78c_overlap_ms=GP.a78c_overlap(out), table=out)
            if P:
                d = PP.table_power(out, "case", "chosen", P, detail=True)
                r.update(P_W=d["P_W"], missing=d["missing"], E_cmd_J=round((d["P_W"] - Pb["P_W"]) * i["H_ms"] / 1e3, 3))
            rows.append(r)
            print(f, c, r.get("goal_ms"), r.get("P_W"), r.get("E_cmd_J"), flush=True)
    json.dump({"base": base, "base_P_W": Pb and Pb["P_W"], "base_H_ms": Hb, "rows": rows}, open(f"{V}/results/cmd_{base}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
