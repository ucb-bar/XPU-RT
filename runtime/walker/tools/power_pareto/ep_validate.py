#!/usr/bin/env python3
"""power-pareto: validate the profiled per-node power (energy-profiling harness) against the fitted C773 model.
  (1) the fitted model's 23 configs (hard-smoke, xpurt-cap-shed, power-budget calibration: one table alone each): measured
      W above idle vs the profiled prediction from their job rates, per fit form (chosen / prop / lin / sat), and vs the
      fitted model's own in-sample (and leave-one-out) residuals;
  (2) scenario runs, per mode phase (INA232 phase means, results/peak_power.json): power-budget scenarios r_* (tables of
      /scratch2/dima/power_budget/tabs) and the case-study sets s_* (tables of case_study/tables/stage/tabs), measured vs
      the profiled table prediction and the fitted model's table prediction (loco_compound compound.table_power).
  ep_validate.py -> results/validation.{json,md}"""
import json, os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools")
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/loco_compound")
import pp_power as PP
import xw_table as xt

W = "/scratch2/dima/power_pareto"
PB = "/scratch2/dima/power_budget"
CT = "/scratch2/dima/case_study/tables"
FORMS = ("chosen", "prop", "lin", "sat")
AGGS = ("sum", "max")


def rms(a):
    return (sum(x * x for x in a) / len(a)) ** 0.5 if a else None


def fitted_table_power(path):
    import compound as K
    return K.table_power(xt.read_table(path))[0]


def main():
    P = PP.load_profile()
    out = {"configs": [], "phases": []}
    # (1) the 23 configs
    fit = json.load(open(f"{PB}/results/power_model_fit.json"))
    rates = {r["run"]: (r["rate"], "hs") for r in json.load(open(f"{PB}/results/fit_runs_npu.json"))}
    rates.update({c["run"]: (c["rate"], "pb") for c in json.load(open(f"{PB}/results/cal_runs.json"))})
    for r in fit["rows"]:
        rt, st = rates[r["run"]]
        row = dict(run=r["run"], src=r["src"], meas=r["P_meas"], fitted=r["P_model"], fitted_loo=r["P_meas"] - r["loo_resid"])
        for f in FORMS:
            p, sts, miss = PP.rates_power(rt, st, f, P)
            row[f] = round(p, 3)
            row[f"{f}_missing"] = miss
        row["chosen_max"] = round(PP.rates_power(rt, st, "chosen", P, agg="max")[0], 3)
        out["configs"].append(row)
    # (2) scenario phases
    peaks = json.load(open(f"{W}/results/peak_power.json"))
    for ph in peaks:
        if ph["src"] == "power-budget":
            arm = ph["run"][2:].rsplit("_", 1)[0] if ph["run"].endswith(("_a", "_b")) else ph["run"][2:]
            path = f"{PB}/tabs/{arm}/{ph['table']}.table"
            stack = "pb"
        else:
            st = ph["run"].rsplit("_r", 1)[0]
            path = f"{CT}/stage/tabs/{st}/{ph['table']}.table"
            stack = "case"
        if not os.path.exists(path):
            continue
        row = dict(src=ph["src"], run=ph["run"], table=ph["table"], meas=round(ph["mean"], 3), dur_s=ph["dur_s"])
        try:
            row["fitted"] = fitted_table_power(path)
        except Exception as e:   # noqa: BLE001
            row["fitted"] = None
        for f in FORMS:
            d = PP.table_power(path, stack, f, P, detail=True)
            row[f] = d["P_W"]
            if f == "chosen":
                row["missing"] = d["missing"]
        row["chosen_max"] = PP.table_power(path, stack, "chosen", P, agg="max")
        out["phases"].append(row)
    json.dump(out, open(f"{W}/results/validation.json", "w"), indent=1)
    L = ["## (1) The fitted model's 23 configs (one table alone each): residual = measured - model, W above idle", "",
         "| model | rms W | max abs W | mean W |", "|---|---|---|---|"]
    C = out["configs"]
    for k in ("fitted", "fitted_loo") + FORMS + ("chosen_max",):
        res = [c["meas"] - c[k] for c in C if c.get(k) is not None]
        L.append(f"| {k} | {rms(res):.3f} | {max(abs(x) for x in res):.3f} | {statistics.mean(res):+.3f} |")
    L += ["", "| config | source | measured | fitted (in-sample) | fitted leave-one-out | profiled chosen | prop | lin | sat | not profiled |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in C:
        L.append(f"| {c['run']} | {c['src']} | {c['meas']:.2f} | {c['fitted']:.2f} | {c['fitted_loo']:.2f} | {c['chosen']:.2f} | {c['prop']:.2f} | "
                 f"{c['lin']:.2f} | {c['sat']:.2f} | {','.join(c['chosen_missing'])} |")
    L += ["", "## (2) Scenario phases (INA232 phase mean above the run's idle reading)", "",
          "| source | phases | model | rms W | max abs W | mean W |", "|---|---|---|---|---|---|"]
    for src in ("power-budget", "case-tables"):
        R = [p for p in out["phases"] if p["src"] == src]
        for k in ("fitted",) + FORMS + ("chosen_max",):
            res = [p["meas"] - p[k] for p in R if p.get(k) is not None]
            if res:
                L.append(f"| {src} | {len(res)} | {k} | {rms(res):.3f} | {max(abs(x) for x in res):.3f} | {statistics.mean(res):+.3f} |")
    L += ["", "| source | run | table | measured | fitted | profiled chosen | prop | lin | sat | not profiled |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in out["phases"]:
        L.append(f"| {p['src']} | {p['run']} | {p['table']} | {p['meas']:.2f} | {p['fitted'] if p['fitted'] is None else round(p['fitted'], 2)} | "
                 f"{p['chosen']:.2f} | {p['prop']:.2f} | {p['lin']:.2f} | {p['sat']:.2f} | {'; '.join(p['missing'])[:80]} |")
    open(f"{W}/results/validation.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
