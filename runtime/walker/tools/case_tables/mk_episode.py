#!/usr/bin/env python3
"""case-tables: board replay of one simulated case-study episode (PREDECLARE.md section 4: "board replay of each arm's mode
sequence, one median-time episode per arm x speed, mode times from its 10 Hz case log, through the walker").

  mk_episode.py RESULT.json ENV NAME   -> tables/stage/tabs/NAME/ (tables, list.txt, seq.json); then
  mk_runs.py write NAME 1              -> the arbiter job (write and submit in separate commands: sub_case.sh NAME_r1)
  analyze_case.py RUNDIR NAME_r1 NAME  -> per-phase misses / sheds / failed events / power (+ NAME_r1_records.json)

The episode's board-mode sequence (case log column 7: E, V, G, X, +C while the command runs; 10 Hz) is run-length encoded;
each base-mode segment runs that mode's table of the arm's board-run set (sets.json; rea and orc replay the pro tables,
A2 item 5) for round(duration / hyperperiod) epochs (200 ms tables; segments shorter than half an epoch are dropped and
their time carried into the next segment). The command composite of the mode at the end-of-utterance runs once (one
epoch, its own hyperperiod 1.6-2.0 s) at the first +C tick; its length is taken from the following segments. Walker
settings as the board-run sets (proactive switching latch 6 ms / prewarm 3 ms, shedding + deferral on). Not modelled:
YOLO (as the tables), a mode change inside the command (the composite of the first +C mode runs to its end)."""
import json, os, re, shutil, subprocess, sys

V = os.environ.get("CASE_TABLES_V", "/scratch2/dima/case_study/tables")
SETOF = {"pro": "s_pro_v{v}", "rea": "s_pro_v{v}", "orc": "s_pro_v{v}", "static": "s_static_v10", "slow": "s_slow_v{v}"}
SLOW_V = {"10": "10", "15": "15", "20": "15", "25": "15"}
PRO_V = {"10": "10", "15": "15", "20": "20", "25": "20"}


def hyper(p):
    for ln in open(p):
        if ln.startswith("hyper_ms"):
            return float(ln.split()[1])


def main():
    res, env, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tag = os.path.basename(res)[:-5]
    m = re.match(r"(?:[A-Z]+-)?([a-z]+)(?:_[a-z0-9]+)?_v([\d.]+)_s(\d+)", tag)
    arm, v = m.group(1), m.group(2).replace(".", "")
    st = SETOF[arm].format(v=(SLOW_V if arm == "slow" else PRO_V)[v])
    S = json.load(open(f"{V}/sets.json"))[st]
    d = json.load(open(res))
    r = [x for x in d["results"] if x["env"] == env][0] if "env" in d["results"][0] else d["results"][env]
    log = r["case"]["log"]
    src_dir = f"{V}/stage/tabs/{st}"
    # table file per mode key (E / EC ...) from the set's staged files
    tf = {}
    for fn in S["tables"]:
        tf[fn.split("_", 1)[0]] = fn
    for k in "EVGX":                                   # static: E / G tables stand for V / X (one table everywhere)
        if k not in tf:
            tf[k] = tf["E" if k == "V" else "G"]
        if k + "C" not in tf:
            tf[k + "C"] = tf[("E" if k == "V" else "G") + "C"]
    # run-length segments of the 10 Hz board mode
    segs = []
    for row in log:
        mk = row[7]
        if segs and segs[-1][0] == mk:
            segs[-1][2] = row[0] + 0.1
        else:
            segs.append([mk, row[0], row[0] + 0.1])
    files, idx = [], {}
    def ti(fn):
        if fn not in idx:
            idx[fn] = len(files); files.append(fn)
        return idx[fn]
    seq, ph, carry, owe, cmd_done = [], [], 0.0, 0.0, False
    for mk, a, b in segs:
        dur = b - a + carry; carry = 0.0
        base = mk.rstrip("C")
        if mk.endswith("C") and not cmd_done:
            fn = tf[mk]; h = hyper(f"{src_dir}/{fn}") / 1e3
            seq.append(f"{ti(fn)}:1"); ph.append((mk, fn[:-6])); cmd_done = True
            owe = h - dur
            if owe <= 0:
                carry, owe = -owe, 0.0
            continue
        if owe > 0:                                    # the composite is still running
            take = min(owe, dur); owe -= take; dur -= take
            if dur <= 0:
                continue
        fn = tf[base]; h = hyper(f"{src_dir}/{fn}") / 1e3
        n = int(round(dur / h))
        if n == 0:
            carry = dur; continue
        carry = dur - n * h
        if seq and seq[-1].split(":")[0] == str(ti(fn)) and ph[-1][0] == base:
            k0, n0 = seq[-1].split(":"); seq[-1] = f"{k0}:{int(n0) + n}"
        else:
            seq.append(f"{ti(fn)}:{n}"); ph.append((base, fn[:-6]))
    out = f"{V}/stage/tabs/{name}"
    os.makedirs(out, exist_ok=True)
    for fn in files:
        shutil.copy(f"{src_dir}/{fn}", f"{out}/{fn}")
    open(f"{out}/list.txt", "w").write(" ".join(files) + "\n")
    info = {"members": [f"{tag} env {env} (episode replay of {st})"], "episode": dict(result=res, env=env, tag=tag, set=st,
            level=r.get("level"), outcome=r.get("outcome"), t=r.get("t"), x=r.get("x"), board_mode_s=r.get("board_mode_s")),
            "tables": files, "sources": [f"{src_dir}/{fn}" for fn in files], "seq": ",".join(seq),
            "epochs": sum(int(x.split(":")[1]) for x in seq), "phases": ph, "segments": segs}
    json.dump(info, open(f"{out}/seq.json", "w"), indent=1)
    subprocess.run(["chmod", "-R", "a+rX", out])
    sim_s = segs[-1][2] if segs else 0
    board_s = sum(int(x.split(":")[1]) * hyper(f"{out}/{files[int(x.split(':')[0])]}") / 1e3 for x in seq)
    print(name, st, "segments", len(segs), "seq items", len(seq), "epochs", info["epochs"], f"sim {sim_s:.1f} s board {board_s:.1f} s")


if __name__ == "__main__":
    main()
