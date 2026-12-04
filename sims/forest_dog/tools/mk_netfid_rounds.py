#!/usr/bin/env python3
"""netfid amendment 10: arm files for the adaptive walk rounds, from mk_netfid_k1t.py's arm definitions.
  mk_netfid_rounds.py SCHED_DIR OUTDIR     -> OUTDIR/netfid_R1.json (1.0 m/s), OUTDIR/netfid_R2.json (second speeds)
Cells per round: K1h / K1a / K1d / K1g / K1e / K1f `_rw`, K1h / K1a `_rwv`, and the `_nf` twins of K1d / K1e / K1g / K1h
(K1a / K1f pair with Stage B geoplan / k1f)."""
import json, os, subprocess, sys, tempfile

sched, out = sys.argv[1], sys.argv[2]      # flags: --no-exec (planned walk only), --no-v (E cells only; amendment 11a)
here = os.path.dirname(os.path.abspath(__file__))
SECOND = {"h": 2.0, "a": 1.5, "d": 1.5, "g": 1.5, "f": 2.0, "e": 1.5}
ORDER = "hadgef"
EXEC = "--no-exec" not in sys.argv      # amendment 11: board-executed walk (walk_exec) primary, planned walk secondary
CELLS = ([(r, "rwx") for r in ORDER] if EXEC else []) + [(r, "rw") for r in ORDER] + ((([(r, "rwxv") for r in "ha"] if EXEC else []) + [(r, "rwv") for r in "ha"]) if "--no-v" not in sys.argv else []) + [(r, "nf") for r in "hdge"]
tmp = tempfile.mkdtemp()
allarms = {}
for spd in ("1.0", "1.5", "2.0"):
    f = os.path.join(tmp, f"a{spd}.json")
    subprocess.run([sys.executable, os.path.join(here, "mk_netfid_k1t.py"), f, sched, "--rungs", ",".join(ORDER), "--prefix", "t9c_klr",
                    "--timings", "nf,rw,rwv" + (",rwx,rwxv" if EXEC else ""), "--speeds", spd], check=True, stdout=subprocess.DEVNULL)
    for a in json.load(open(f)): allarms[a["name"]] = a
for rnd, spd_of in (("R1", lambda r: 1.0), ("R2", lambda r: SECOND[r])):
    arms = [allarms[f"k1{r}_{tm}_v{spd_of(r)}"] for r, tm in CELLS]
    json.dump(arms, open(os.path.join(out, f"netfid_{rnd}.json"), "w"), indent=1)
    print(rnd, len(arms), [a["name"] for a in arms])
