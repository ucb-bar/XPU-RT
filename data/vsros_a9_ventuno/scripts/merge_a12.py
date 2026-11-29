#!/usr/bin/env python3
"""A12: merge the periodic-form walker profiles -> profile/profile_a12.json (all kinds incl. B4 on CPUs 0-3 for the
A6 tuned rule) and profile/profile_a12_xpurt.json (the solver's kinds: B 1-3 on CPUs 0,1,3, L 1/2/4, H 1; no B4)."""
import glob, json
A = "/scratch2/dima/vsros_sweep/a9_ventuno"
P = {}
for f in sorted(glob.glob(f"{A}/profile/periodic/b*/profile.json")):
    for n, k in json.load(open(f)).items():
        for kk, vv in k.items():
            P.setdefault(n, {}).setdefault(kk, {}).update(vv)
json.dump(P, open(f"{A}/profile/profile_a12.json", "w"), indent=1)
X = {n: {k: {w: t for w, t in d.items() if not (k == "B" and w == "4")} for k, d in v.items()} for n, v in P.items()}
json.dump(X, open(f"{A}/profile/profile_a12_xpurt.json", "w"), indent=1)
for n, v in P.items():
    print(n, {k: {w: round(sum(t), 3) for w, t in d.items()} for k, d in v.items()})
