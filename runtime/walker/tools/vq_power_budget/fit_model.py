#!/usr/bin/env python3
"""vq-power-budget: least-squares fit of the VENTUNO Q board power model (xpu-rt/power_budget.py)

  P_above_idle = sum_j E_j r_j (measured burst energies: student, DA-V2 rungs, CLIPSeg, support net)
               + E_vipl r_vipl + S_htp [NPU used]                       (fitted: ViPlanner energy, NPU static)
               + P_svc [map + VAD on the A55s]                          (fitted: services, A55 static + jobs)
               + E_mpcS r_mpcS + E_mpcG r_mpcG                          (fitted: MPC per plan, split / GPU form)
               + E_asr r_asr + E_q0 (r_q0 + 0.721 r_qh)                 (fitted: ASR run, parser group; head by its time)
Data: hard-smoke + xpurt-cap-shed walker runs (NPU only; runs with shedding or a saturated NPU, busy >= 0.9, excluded),
and the power-budget calibration runs (one mode table alone each, results/cal_runs.json from parse_cal.py).
  fit_model.py -> results/power_model_fit.json, results/power_model_fit.md"""
import json, glob, sys, os
import numpy as np
W = "/scratch2/dima/power_budget"
E = dict(stu=5.1, da2=163.78, da2m=105.81, da2s=54.51, clip=278.85, clips=61.32, sup=70.0, supb=228.0)
QH = 11.745 / 16.287
PAR = ["E_vipl", "S_htp", "P_svc", "E_mpcS", "E_mpcG", "E_asr", "E_q0"]
FIXED = {"P_svc": 0.0}   # first fit: -0.135 W (map 10 Hz + VAD 40 Hz on the A55s below the sensor resolution): held at 0
shed = {'r_x_R0_15_S10_shed', 'r_x_R0_15_S5_shed', 'r_x_R0_20_none_shed', 'r2_over_R0_15_S10', 'r2_over_R0_15_S5',
        'r2_over_R0_20_none', 'r_over_R0_15_S10', 'r_over_R0_15_S5', 'r_over_R0_20_none'}
rows = []
for r in json.load(open(f"{W}/results/fit_runs_npu.json")):
    if r['run'] in shed or r['busy'] >= 0.90:
        continue
    rate = {('supb' if k == 'supB' else 'sup' if k == 'supS' else 'clip' if k == 'clip352' else 'clips' if k == 'clip160' else k): v
            for k, v in r['rate'].items()}
    rows.append(dict(run=r['run'], src='hard-smoke' if r['src'] == 'hs' else 'cap-shed', P=r['P'], idle=r['idle'], rate=rate, svc=0))
cal = json.load(open(f"{W}/results/cal_runs.json")) if os.path.exists(f"{W}/results/cal_runs.json") else []
for c in cal:
    rows.append(dict(run=c['run'], src='power-budget cal', P=c['P'], idle=c['idle'], rate=c['rate'], svc=1))


def design(r):
    rt = r['rate']
    known = sum(rt.get(k, 0.0) * E[k] / 1e3 for k in E)
    npu = any(rt.get(k, 0) for k in ('stu', 'da2', 'da2m', 'da2s', 'clip', 'clips', 'sup', 'supb', 'vipl', 'q0', 'qh'))
    x = [rt.get('vipl', 0) / 1e3, 1.0 if npu else 0.0, float(r['svc']), rt.get('mpcS', 0) / 1e3, rt.get('mpcG', 0) / 1e3,
         rt.get('asr', 0) / 1e3, (rt.get('q0', 0) + QH * rt.get('qh', 0)) / 1e3]
    return known, x


A, y, K = [], [], []
for r in rows:
    k, x = design(r); A.append(x); y.append(r['P'] - k); K.append(k)
A, y = np.array(A), np.array(y)
use = [j for j in range(len(PAR)) if np.any(A[:, j]) and PAR[j] not in FIXED]
c, *_ = np.linalg.lstsq(A[:, use], y, rcond=None)
theta = {p: FIXED.get(p, 0.0) for p in PAR}
for j, v in zip(use, c):
    theta[PAR[j]] = float(v)
pred = np.array(K) + A @ np.array([theta[p] for p in PAR])
res = np.array([r['P'] for r in rows]) - pred
# rows that alone determine a parameter (zero residual by construction) are flagged
single = {}
for j in use:
    nz = [i for i in range(len(rows)) if A[i, j]]
    if len(nz) == 1:
        single[rows[nz[0]]['run']] = PAR[j]
# leave-one-out residuals (refit without the row; a parameter only that row informs is left at its full-fit value)
loo = []
for i in range(len(rows)):
    m = np.ones(len(rows), bool); m[i] = False
    u2 = [j for j in use if np.any(A[m][:, j])]
    c2, *_ = np.linalg.lstsq(A[m][:, u2], y[m], rcond=None)
    th = np.array([theta[p] for p in PAR]); th[u2] = c2
    loo.append(float(rows[i]['P'] - (K[i] + A[i] @ th)))
out = {"theta": theta, "units": {"E_*": "mJ per job", "S_htp": "W", "P_svc": "W"}, "measured_energy_mJ": E, "qh_over_q0": QH,
       "rows": [dict(run=r['run'], src=r['src'], P_meas=r['P'], P_model=round(float(p), 3), resid=round(float(e), 3),
                     loo_resid=round(l, 3), idle_W=round(r['idle'], 3), determines=single.get(r['run'])) for r, p, e, l in zip(rows, pred, res, loo)],
       "rms": float(np.sqrt((res ** 2).mean())), "max_abs": float(abs(res).max()),
       "loo_rms": float(np.sqrt((np.array(loo) ** 2).mean())), "loo_max_abs": float(abs(np.array(loo)).max()),
       "n_rows": len(rows), "n_params": len(use)}
json.dump(out, open(f"{W}/results/power_model_fit.json", "w"), indent=1)
L = ["| config | source | measured W above idle | model W | residual W | leave-one-out residual W | idle W |", "|---|---|---|---|---|---|---|"]
for r in out["rows"]:
    L.append(f"| {r['run']} | {r['src']} | {r['P_meas']:.2f} | {r['P_model']:.2f} | {r['resid']:+.2f} | {r['loo_resid']:+.2f} | {r['idle_W']:.2f} |"
             + (f" (alone sets {r['determines']}: residual 0 by construction)" if r['determines'] else ""))
L.append(f"\nFit: {', '.join(f'{k} = {v:.3g}' for k, v in theta.items())}; rms {out['rms']:.3f} W, max {out['max_abs']:.3f} W; "
         f"leave-one-out rms {out['loo_rms']:.3f} W, max {out['loo_max_abs']:.3f} W ({len(rows)} configs, {len(use)} parameters).")
open(f"{W}/results/power_model_fit.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
