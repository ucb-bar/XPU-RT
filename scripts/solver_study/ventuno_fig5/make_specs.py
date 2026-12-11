"""Build the 90 VENTUNO workload-arm specs of the solver Pareto sweep (see README.md, step 1).

From Dima's VENTUNO A12 specs (read-only) for 9 families: 5 core configurations, each with the one NPU lane (htp) of
the A12 setup, x 2 machine-combination modes (singletons, shard). gen_root is rewritten to the local copy of the A12
profile tree (data/gen). This is the script that produced data/data/toplevel/ventuno_{singletons,shard}/ on 2026-12-03.

    python3 make_specs.py [--src /scratch2/dima/vsros_sweep/a9_ventuno/specs]
"""
import argparse, copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = ['3net', 'bimodal', 'control_mix', 'depth_contended', 'legged_nav', 'perception_heavy', 'saturation',
        'scale_ladder', 'tight_loop_hot']          # the K3 sweep's 10 minus legged_vla (no SmolVLA profile in A12)
CFG = {'full': {'cpu_p': 3, 'cpu_e': 4, 'htp': 1},  # 3 A78C (CPU 7 hosts the NPU proxy) + 4 A55
       'quad': {'cpu_p': 2, 'cpu_e': 2, 'htp': 1},
       'hetero': {'cpu_p': 1, 'cpu_e': 1, 'htp': 1},
       'ppair': {'cpu_p': 2, 'cpu_e': 0, 'htp': 1},  # A78C pair
       'epair': {'cpu_p': 0, 'cpu_e': 2, 'htp': 1}}  # A55 pair

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='/scratch2/dima/vsros_sweep/a9_ventuno/specs')
a = ap.parse_args()
out_root = os.path.join(HERE, 'data', 'data', 'toplevel')
n = 0
for arm, mode in [('ventuno_singletons', 'singletons'), ('ventuno_shard', 'shard')]:
    os.makedirs(os.path.join(out_root, arm), exist_ok=True)
    for f in FAMS:
        base = json.load(open(os.path.join(a.src, f + '.json')))
        for c, m in CFG.items():
            d = copy.deepcopy(base)
            d['hardware']['machines'] = dict(m)
            d['hardware']['profile']['gen_root'] = 'gen'
            d['scheduler']['machine_combination_mode'] = mode
            d['_comment'] = (d.get('_comment', '') + f' | ventuno_fig5 (2026-12-03): from {a.src}/{f}.json; '
                             f'machines={c} {m}; mode={mode}; gen_root=gen (copy of gen_a12)').strip(' |')
            json.dump(d, open(os.path.join(out_root, arm, f'networks_{f}_{c}.json'), 'w'), indent=1)
            n += 1
print('specs', n)
