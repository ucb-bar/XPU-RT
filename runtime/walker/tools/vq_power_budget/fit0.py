import json, glob, numpy as np
E = dict(stu=5.1, da2=163.78, clip352=278.85, clip160=61.32, vipl=None, supS=70.0, supB=228.0)
runs = []
def rung_of(name, src):
    # which clip model ran under node 'clip'
    if src == 'hs':
        return 'clip160' if '_R2_' in name else 'clip352'
    # cap-shed: degraded plans (cap) run clip160 except R0_10_S10
    if name.startswith('r2_cap') or name.startswith('r_cap'):
        return 'clip352' if 'R0_10_S10' in name else 'clip160'
    return 'clip352'
for f in sorted(glob.glob('/scratch2/dima/hard_smoke/board/results/runs/r_x_*.json')) + sorted(glob.glob('/scratch2/dima/xpurt_cap_shed_board/results/runs/*.json')):
    d = json.load(open(f)); src = 'hs' if 'hard_smoke' in f else 'cs'
    w = (d['window_ns'][1] - d['window_ns'][0]) / 1e9
    nodes = d['nodes']
    sup = 'supB' if ('_B' in d['table']) else 'supS'
    cnt = {}
    for k, v in nodes.items():
        n = v.get('n'); 
        if n is None: n = 0
        key = {'clip': rung_of(d['run'], src), 'sup': sup}.get(k, k)
        cnt[key] = n / w
    runs.append(dict(run=d['run'], src=src, P=d['power_above_idle_W'], idle=d['power_W'] - d['power_above_idle_W'], busy=d['npu_dsp_frac'], rate=cnt))
for r in runs:
    X = sum(r['rate'].get(k, 0) * E[k] / 1e3 for k in E if E[k])
    r['X'] = X
    print(f"{r['run']:24s} busy {r['busy']:.3f} P {r['P']:.2f} idle {r['idle']:.2f} sumE*r {X:.2f} diff {r['P']-X:+.2f} vipl_r {r['rate'].get('vipl',0):.1f}")
json.dump(runs, open('/scratch2/dima/power_budget/results/fit_runs_npu.json', 'w'), indent=1)
