#!/usr/bin/env python3
"""vq-power-budget: command-event extra energy over the local R5 5 Hz baseline (Q574 follow-up).
For each event table: measured extra energy = integral of (P - baseline) from the event start to its end + TAIL, baseline =
mean of the preceding E phase without its first 0.5 s; modelled extra = (P_event - P_E) x H_event (gen_scenario model)."""
import csv, json, re, sys
sys.path.insert(0, '/scratch2/dima/power_budget/XPU-RT/runtime/walker/tools/vq_power_budget'); sys.path.insert(0, '/scratch2/dima/power_budget/XPU-RT/runtime/walker/tools')
import gen_scenario as g
W = '/scratch2/dima/power_budget'
TAG = sys.argv[1] if len(sys.argv) > 1 else 'cev1'
TAIL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
d = f'{W}/xfer/{TAG}/out/run'
log = open(f'{d}/{TAG}.log').read()
eps = [(int(m[1]), int(m[2]), int(m[3])) for m in re.finditer(r'MODEEP (\d+) mode=(\d+) base_ns=(\d+)', log)]
end = int(re.search(r'RESULT modes .* end_ns=(\d+)', log)[1])
S = [(int(r['t_ns']), int(r['power_uW']) / 1e6) for r in csv.DictReader(open(f'{d}/{TAG}.psamp.csv'))]
names = ['E', 'F0', 'F4', 'F8', 'A', 'P0', 'P4']
PE = g.table_power(f'{W}/tabs/cev/E.table')[0]
ph = []
for g_, m, b in eps:
    if ph and ph[-1][0] == m:
        continue
    ph.append([m, b])
for i, p in enumerate(ph):
    p.append(ph[i + 1][1] if i + 1 < len(ph) else end)
def mean(a, b):
    v = [x for t, x in S if a <= t < b]; return sum(v) / len(v)
def integ(a, b, base):
    v = [(t, x) for t, x in S if a <= t < b]
    return sum((x - base) * 0.02 for t, x in v)
rows = []
for i, (m, a, b) in enumerate(ph):
    if names[m] == 'E' or i == 0:
        continue
    pm, pa, pb = ph[i - 1]
    base = mean(pa + 0.5e9, pb)
    meas = integ(a, b + TAIL * 1e9, base)
    k = names[m]
    PC, comp, H = g.table_power(f'{W}/tabs/cev/{k}.table')
    rows.append(dict(ev=k, t=(a - ph[0][1]) / 1e9, H_s=H / 1e3, base_W=round(base, 3), meas_J=round(meas, 3), model_J=round((PC - PE) * H / 1e3, 3)))
for r in rows:
    print(r)
agg = {}
for r in rows:
    agg.setdefault(r['ev'], []).append(r['meas_J'])
out = {k: dict(meas_J=[round(x, 3) for x in v], mean=round(sum(v) / len(v), 3), model_J=[r['model_J'] for r in rows if r['ev'] == k][0]) for k, v in agg.items()}
print(json.dumps(out, indent=1))
json.dump({'rows': rows, 'agg': out, 'tail_s': TAIL}, open(f'{W}/results/cev_{TAG}.json', 'w'), indent=1)
