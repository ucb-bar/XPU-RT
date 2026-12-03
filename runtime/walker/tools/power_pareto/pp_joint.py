#!/usr/bin/env python3
"""power-pareto: from the joint fidelity x placement grid (results/pareto_joint.json), per mode and power budget B (W above
idle, profiled model, no guard): which fidelity the planner can keep
  ladder  default placement (MPC split, map / VAD on the A55s), walk the XPU-RT ladder: first entry with P <= B
  place   the request's fidelity (ladder entry 0, else the first entry that plans) with any placement: P <= B?
  both    first ladder entry with any placement P <= B (the placement with the lowest navigation latency among those)
Fidelity = ladder position (0 = the 2.0 m/s request; the ladder is the planner's own degradation order: support rate,
then R2 -> R3, then the navigation rate, R5 last); the rung's navigation success proxy (tradeoff_analysis rungs.md:
R2 / R3 0.881, R5 0.619 at 10 Hz) is given beside it. Output results/joint_summary.json (+ .md): per mode the budget
thresholds where 'ladder' and 'both' differ, and the latency paid by re-placing."""
import json, sys
sys.path.insert(0, "/scratch2/dima/power_pareto/XPU-RT/runtime/walker/tools/case_tables")
import gen_plan_case as GP

W = "/scratch2/dima/power_pareto"
NAVS = {"R2": 0.881, "R3": 0.881, "R5": 0.619}


def main():
    PK = "P_fitted_W" if "--model" not in sys.argv or sys.argv[sys.argv.index("--model") + 1] == "fitted" else "P_W"
    J = []
    for r in json.load(open(f"{W}/results/pareto_joint.json")):
        if r.get("plans") and r.get(PK) is not None:
            J.append(dict(r, P_W=r[PK]))
    out, L = [], ["| mode | budget W | ladder only: entry (P W, nav ms) | re-place allowed: entry (placement, P W, nav ms, MPC ms) | gain |",
                  "|---|---|---|---|---|"]
    for m in "EVGX":
        lad = [GP.cfg(m, e) for e in GP.ladder(GP.request(2.0, m))]
        R = [r for r in J if r["cfg"] in lad]
        for r in R:
            r["idx"] = lad.index(r["cfg"])
        dflt = {r["idx"]: r for r in R if r["placement"].get("mpc", "S") == "S"}
        Ps = sorted({round(r["P_W"], 2) for r in R})
        lo, hi = min(Ps) - 0.2, max(Ps) + 0.2
        b = lo
        prev = None
        while b <= hi + 1e-9:
            a = min((i for i, r in dflt.items() if r["P_W"] <= b), default=None)
            cand = [r for r in R if r["P_W"] <= b]
            bi = min((r["idx"] for r in cand), default=None)
            best = min((r for r in cand if r["idx"] == bi), key=lambda r: (r["nav_ms"], r.get("mpc_ms") or 0), default=None) if bi is not None else None
            s = {"mode": m, "budget_W": round(b, 2), "ladder": a, "both": bi,
                 "ladder_cfg": dflt[a]["cfg"] if a is not None else None, "ladder_P": dflt[a]["P_W"] if a is not None else None,
                 "ladder_nav": dflt[a]["nav_ms"] if a is not None else None,
                 "both_cfg": best and best["cfg"], "both_mpc": best and best["placement"].get("mpc"), "both_P": best and best["P_W"],
                 "both_nav": best and best["nav_ms"], "both_mpc_ms": best and best.get("mpc_ms"),
                 "place": 0 if (bi == 0) else None}
            key = (a, bi, s["both_mpc"])
            if key != prev:
                out.append(s)
                gain = "" if a == bi else (f"keeps entry {bi} instead of {a}" if a is not None and bi is not None else
                                           ("plans at all" if a is None and bi is not None else ""))
                la = "-" if a is None else f"{a} {dflt[a]['cfg']} ({dflt[a]['P_W']:.2f}, {dflt[a]['nav_ms']:.1f})"
                bo = "-" if bi is None else f"{bi} {best['cfg']} (mpc {s['both_mpc']}, {best['P_W']:.2f}, {best['nav_ms']:.1f}, {best.get('mpc_ms')})"
                L.append(f"| {m} | {b:.2f} | {la} | {bo} | {gain} |")
                prev = key
            b += 0.05
    sfx = "" if PK == "P_fitted_W" else "_profiled"
    json.dump(out, open(f"{W}/results/joint_summary{sfx}.json", "w"), indent=1)
    open(f"{W}/results/joint_summary{sfx}.md", "w").write(f"Power model: {PK} (A78C x4 MPC form only in the profiled model)\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
