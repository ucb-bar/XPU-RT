#!/usr/bin/env python3
"""xpurt-cap-shed (Q566, 2026-12-02): the hard-smoke VENTUNO Q workload (gen_hard.py) planned under the per-device
utilisation cap, for the board confirmation of the new defaults (cap in the planner, shedding on in the walker).

Mode (gen_hard.py): navigation chain (DA-V2 252x448 + CLIPSeg -> ViPlanner) at rung R0 (CLIPSeg 352) or R2 (CLIPSeg
160) and 10 / 15 / 20 Hz; support net DINOv2-S (S) or DINOv2-B (B) at 0 / 5 / 10 Hz; the DiffuseLoco student at 50 Hz
(fixed). One NPU; XPU-RT list schedule (gap fitting), hyperperiod 200 ms.
Fidelity ladder of the mode (highest fidelity first, as the run-time shed priority): support rate is degraded first
(10 -> 5 Hz -> off), then the navigation rung (R2 -> R3; from an explicit R0: R0 -> R2 -> R3; support back at its
requested rate), then the navigation rate (20 -> 15 -> 10 Hz), and only then R5 (Q580, util_cap.vq_nav_ladder; default
rung R2); the student is never degraded. The first configuration whose modelled NPU utilisation is within the
cap (xpu-rt/util_cap.py: 0.91) and whose list schedule ends within the hyperperiod is the plan.

  gen_cap.py OUT CFG [CFG ...] [--cap 0.91|off]
     -> OUT/x_<CFG>.table (the chosen plan; byte-identical to gen_hard's table when CFG is within the cap),
        OUT/<CFG>.models (models of the chosen rung / support with the mode's shed classes), OUT/<CFG>.util_cap.json,
        OUT/planned.json (all configs)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "xpu-rt"))
import gen_hard as gh  # noqa: E402
import util_cap  # noqa: E402

def cfg_name(r, f, s):
    return f"{r}_{f}_{'none' if not s or not s[1] else s[0] + str(s[1])}"


def norm(cfg):
    """a request without a rung (e.g. 20_S10) takes the default rung R2 (Q580)"""
    return cfg if cfg[0] == "R" else f"{util_cap.VQ_DEFAULT_RUNG}_{cfg}"


def ladder(cfg):
    """the configurations to try, highest fidelity first: util_cap.vq_nav_ladder (Q580: support rate, then the rung
    R2 -> R3 (R0 -> R2 -> R3 from an explicit R0), then the navigation rate, R5 last)"""
    r0, f0, s0 = gh.parse(norm(cfg))
    kind = s0[0] if s0 else "S"
    out = []
    for r, f, sr in util_cap.vq_nav_ladder(r0, f0, s0[1] if s0 else 0):
        c = cfg_name(r, f, (kind, sr) if sr else None)
        if c not in out:
            out.append(c)
    return out


def shed_lines(cfg):
    """the mode table's priorities as walker shed classes: student 0 (protected), navigation 1, support 2"""
    L = ["# Q566 shed classes (gen_cap.py): the mode table's priorities", "shed stu 0", "shed da2 1", "shed clip 1",
         "shed vipl 1"]
    if gh.parse(cfg)[2]:
        L.append("shed sup 2")
    return "\n".join(L) + "\n"


def plan(cfg, ng, cap):
    tried = []
    for c in ladder(cfg):
        J = gh.make_jobs(c, ng, 1)
        U = round(gh.util(c, ng), 6)
        mk = max(s + d for _, _, s, d in gh.sim_xpurt(J, gh.H))
        ok = (cap is None or U <= cap + util_cap.EPS) and mk <= gh.H
        tried.append({"cfg": c, "U_npu": U, "planned_end_ms": round(mk, 3), "within": ok})
        if ok or cap is None:
            return c, J, tried
    return None, None, tried


def main():
    out, args = sys.argv[1], sys.argv[2:]
    cap = util_cap.DEFAULT_CAPS["htp"]
    if "--cap" in args:
        i = args.index("--cap")
        cap = None if args[i + 1] == "off" else float(args[i + 1])
        args = args[:i] + args[i + 2:]
    os.makedirs(out, exist_ok=True)
    ng = gh.load_profiles()
    meta = json.load(open(f"{out}/planned.json")) if os.path.exists(f"{out}/planned.json") else {}
    for cfg in [norm(a) for a in args]:
        c, J, tried = plan(cfg, ng, cap)
        rec = {"requested": cfg, "cap_htp": cap, "cap_note": util_cap.CAP_NOTES["htp"], "tried": tried,
               "status": "infeasible" if c is None else ("within_cap" if c == cfg else "degraded"), "plan": c}
        if c is not None:
            r, _, s = gh.parse(c)
            comment = f"hard-smoke {c}: XPU-RT list schedule (gap fitting), one NPU lane"   # gen_hard's comment
            if c != cfg:
                comment += f"\nutil cap htp {cap}: requested {cfg} (U {tried[0]['U_npu']:.3f}) degraded to {c} (U {tried[-1]['U_npu']:.3f})"
            mk = gh.table_xpurt(f"{out}/x_{cfg}.table", J, 60, 2, comment)
            open(f"{out}/{cfg}.models", "w").write(gh.models_text(r, s[0] if s else None) + shed_lines(c))
            rec.update({"U_npu": tried[-1]["U_npu"], "planned_end_ms": round(mk, 3), "models": f"{out}/{cfg}.models",
                        "table": f"{out}/x_{cfg}.table"})
        util_cap.write_json(f"{out}/{cfg}.util_cap.json", rec)
        meta[cfg] = rec
        print(cfg, "->", rec["status"], c, [(t["cfg"], t["U_npu"]) for t in tried])
    json.dump(meta, open(f"{out}/planned.json", "w"), indent=1)


if __name__ == "__main__":
    main()
