#!/usr/bin/env python3
"""case-tables: the board-run sets of the planned tables (plan.json of gen_plan_case.py) and their job files.

A set = one arm at one or more design speeds with identical tables: per mode E, V, G, X its table and its command composite
(+C). One walker run per job: per mode, the mode table for 6 s, the command composite once (end-of-utterance detection = the
composite's start), the mode table for 6 s more (12 s per mode table), proactive switching settings (latch 6 ms, prewarm
3 ms), walker defaults on --platform vq (shedding + deferral on, event work never shed; Q566 / Q576), --power 1 + INA232
time series. Three runs per set (PREDECLARE.md section 4: 3 runs x 12 s per mode table).
  mk_runs.py sets              -> tables/sets.json, stage/tabs/<set>/ (tables, list.txt, seq.json)
  mk_runs.py write SET RUN     -> jobs/<set>_r<RUN>.{sh,batch} via mkjob_case.sh (no submit)"""
import json, os, shutil, subprocess, sys

V = "/scratch2/dima/case_study/tables"
HERE = os.path.dirname(os.path.abspath(__file__))
SPEEDS = ("1.0", "1.5", "2.0", "2.5")
MODES = "EVGX"
WALKER = "/home/arduino/dima_whisper_npu/bin/xw_interp_vqa9_wn3"
SEG_S = 6.0


def tbl(c):
    return f"{V}/solve/{c}/cpsat.table"


def ctbl(c):
    return f"{V}/tabs/cmd/C_{c}.table"


def hyper(p):
    for ln in open(p):
        if ln.startswith("hyper_ms"):
            return float(ln.split()[1])


def sets():
    P = json.load(open(f"{V}/plan.json"))
    S = {}
    for v in SPEEDS:
        arms = {"pro": {m: (P["pro"][v][m]["cfg"], P["pro"][v][m]["C"]["cfg"]) for m in MODES},
                "static": {m: (P["static"][v]["modes"][m]["cfg"], P["static"][v]["modes"][m]["cfg"]) for m in MODES},
                "slow": {m: (P["slow"][v][m]["cfg"], P["slow"][v][m + "C"]["cfg"]) for m in MODES}}
        for arm, M in arms.items():
            key = json.dumps([M[m] for m in MODES])
            S.setdefault(key, {"members": [], "modes": M})["members"].append(f"{arm}_v{v}")
    out = {}
    for k, s in S.items():
        name = "s_" + s["members"][0].replace(".", "")
        d = f"{V}/stage/tabs/{name}"
        os.makedirs(d, exist_ok=True)
        files, idx, seq, ph = [], {}, [], []
        for m in MODES:
            b, c = s["modes"][m]
            for kind, src in ((m, tbl(b)), (m + "C", ctbl(c))):
                if src not in idx:
                    idx[src] = len(files)
                    files.append((f"{kind}_{os.path.basename(os.path.dirname(src)) if kind == m else os.path.basename(src)[2:-6]}.table", src))
        for m in MODES:
            b, c = s["modes"][m]
            n = int(round(SEG_S * 1000.0 / hyper(tbl(b))))
            seq += [f"{idx[tbl(b)]}:{n}", f"{idx[ctbl(c)]}:1", f"{idx[tbl(b)]}:{n}"]
            ph += [(m, b), (m + "C", c), (m, b)]
        for fn, src in files:
            shutil.copy(src, f"{d}/{fn}")
        tabs = [fn for fn, _ in files]
        open(f"{d}/list.txt", "w").write(" ".join(tabs) + "\n")
        info = {"members": s["members"], "modes": s["modes"], "tables": tabs, "sources": [src for _, src in files],
                "seq": ",".join(seq), "epochs": sum(int(x.split(":")[1]) for x in seq), "phases": ph}
        json.dump(info, open(f"{d}/seq.json", "w"), indent=1)
        out[name] = info
    json.dump(out, open(f"{V}/sets.json", "w"), indent=1)
    subprocess.run(["chmod", "-R", "a+rX", f"{V}/stage"])
    for k, s in out.items():
        print(k, s["members"], s["epochs"], len(s["tables"]))


def write(name, run):
    S_ = json.load(open(f"{V}/sets.json"))
    s = S_[name] if name in S_ else json.load(open(f"{V}/stage/tabs/{name}/seq.json"))   # episode replays: mk_episode.py
    tag = f"{name}_r{run}"
    tb = ",".join(f"stage/tabs/{name}/{t}" for t in s["tables"])
    gets = " ".join([f"out/run/{tag}.log", f"out/run/{tag}.psamp.csv", f"out/run/{tag}.psamp.log"] +
                    [f"out/run/{tag}.{i}.csv" for i in range(len(s["tables"]))])
    batch = f"""# case-tables {tag}: board run of set {name} ({' '.join(s['members'])}): seq {s['seq']} ({s['epochs']} epochs),
# proactive switching (latch 6 ms, prewarm 3 ms), walker defaults on --platform vq (shedding + deferral, events never shed),
# board power (--power 1) + INA232 time series (psamp on A55 5, nice 10). Plans in place; outputs only under $D/out/run.
set -u
cd $D; mkdir -p out/run; rm -f out/run/{tag}.*; export ADSP_LIBRARY_PATH="$G/htp;$ADSP_LIBRARY_PATH"
export GMPC_P="17=0.10,18=0.27,63=1,64=40,65=0.02,66=1.0,31=-0.7,32=0.7,33=-0.3,34=2.4,35=-2.75,36=-0.95"
md5sum {WALKER}
echo THERM0 $(for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case $t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo $t=$(cat $z/temp);; esac; done)
taskset -c 5 nice -n 10 python3 $D/stage/bin/psamp.py out/run/{tag}.psamp.csv 200 20 out/run/{tag}.stop > out/run/{tag}.psamp.log 2>&1 & PS=$!
timeout 400 {WALKER} mm --platform vq --backend neon --models stage/tabs/case.models --tables {tb} --mode-epochs {s['epochs']} --mode-warm 0 --mode0 0 --mode-seq {s['seq']} --mode-latch-us 6000 --mode-prewarm-us 3000 --out out/run/{tag} --proxy-cpu 16:7,18:6 --fifo 20 --power 1 > out/run/{tag}.log 2>&1; echo {tag} rc=$?
touch out/run/{tag}.stop; wait $PS; cat out/run/{tag}.psamp.log
echo THERM1 $(for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type); case $t in nsp*|gpuss*|cpu-0-0-0*|ddr*) echo $t=$(cat $z/temp);; esac; done)
grep -E '^RESULT|^SHED .*shed_jobs=[1-9]|^DEFER .*=[1-9]|^EVENT|POWER|HTPBUSY|GMPCSTAT|MODEPREWARM|WATCHDOG|rror|fail' out/run/{tag}.log | cut -c1-240 | head -60
rm -f out/run/{tag}.*.out
echo END $(date -Is)
"""
    env = dict(os.environ, PUT=f"stage/tabs/{name} stage/tabs/case.models stage/bin", GET=gets)
    r = subprocess.run(["bash", f"{HERE}/mkjob_case.sh", tag], input=batch, text=True, env=env, capture_output=True)
    print(r.stdout.strip(), r.stderr.strip())


if __name__ == "__main__":
    if sys.argv[1] == "sets":
        sets()
    elif sys.argv[1] == "write":
        write(sys.argv[2], sys.argv[3])
