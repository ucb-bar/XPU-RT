#!/usr/bin/env python3
"""vq-concurrent: metrics of walker runs (measurement A / B).

  analyze_conc.py RUN TABLE [RUN TABLE ...]     -> prints one summary line per run, writes results/<RUN>.json

Per job (epochs >= warm): release = t0 + epoch * H + REL, end = last group's end, response = end - release, miss =
response > DL - REL. SmolVLA (svla): per chunk instance (event order). Path age (ViPlanner): at time t, t - release of
the frame whose path is the newest finished one; reported as time mean and max over the measured window.
Student (loco): release jitter = first group start - release.
"""
import os
STUDY_ROOT = os.environ.get("XPURT_STUDY_ROOT", os.path.expanduser("~/xpurt_studies"))  # study work folders, outside the repo
import csv
import json
import re
import statistics as st
import sys

W = f"{STUDY_ROOT}/vq_concurrent"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "runtime", "walker", "tools"))
import xw_table as xt  # noqa: E402


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def analyze(run, table, outdir=f"{W}/out/runs", window_ns=None, save=True):
    T = xt.read_table(table)
    H = T["hyper_ms"]
    warm = T["warm"]
    ents = {e["id"]: e for e in T["ents"]}
    nodes = [n["name"] for n in T["nodes"]]
    rows = list(csv.DictReader(open(f"{outdir}/{run}.0.csv")))
    t0 = int(rows[0]["t0_ns"])
    jobs = {}
    bad = 0
    for r in rows:
        ep = int(r["epoch"])
        e = ents[int(r["entry"])]
        if int(r["status"]) != 0:
            bad += 1
        k = (ep, e["job"])
        j = jobs.setdefault(k, {"node": nodes[e["node"]], "inst": e["inst"], "ep": ep, "rel": e["rel"], "dl": e["dl"],
                                "start": 1e30, "end": 0, "n": 0})
        s, en = (int(r["start_ns"]) - t0) / 1e6, (int(r["end_ns"]) - t0) / 1e6
        j["start"] = min(j["start"], s)
        j["end"] = max(j["end"], en)
        j["n"] += 1
    ngroups = {}
    for e in T["ents"]:
        ngroups[e["job"]] = ngroups.get(e["job"], 0) + 1
    R = {"run": run, "table": os.path.basename(table), "H_ms": H, "status_nonzero": bad}
    per = {}
    for (ep, jid), j in jobs.items():
        if ep < warm:
            continue
        if j["n"] < ngroups[jid]:
            per.setdefault(j["node"], {"incomplete": 0}).setdefault("incomplete", 0)
            per[j["node"]]["incomplete"] += 1
            continue
        relabs = ep * H + j["rel"]
        if window_ns and not (window_ns[0] <= t0 + relabs * 1e6 <= window_ns[1]):
            continue
        resp = j["end"] - relabs
        d = per.setdefault(j["node"], {"incomplete": 0})
        d.setdefault("resp", []).append(resp)
        d.setdefault("lag", []).append(j["start"] - relabs)
        d.setdefault("miss", 0)
        d["miss"] += resp > (j["dl"] - j["rel"]) + 1e-6
        if j["node"] == "svla":
            d.setdefault("by_inst", {}).setdefault(j["inst"], []).append(resp)
        if j["node"] == "vipl":
            d.setdefault("frames", []).append((relabs, j["end"]))
    for n, d in per.items():
        if "resp" not in d:
            continue
        v = d.pop("resp")
        lag = d.pop("lag")
        d.update({"n": len(v), "resp_p50": round(pct(v, 0.5), 3), "resp_p90": round(pct(v, 0.9), 3), "resp_std": round(st.pstdev(v), 3), "resp_p99": round(pct(v, 0.99), 3), "resp_max": round(max(v), 3),
                  "resp_mean": round(st.mean(v), 3), "lag_p50": round(pct(lag, 0.5), 3), "lag_max": round(max(lag), 3)})
        if "by_inst" in d:
            d["by_inst"] = {str(k): {"n": len(x), "p50": round(pct(x, 0.5), 2), "max": round(max(x), 2), "min": round(min(x), 2)}
                            for k, x in sorted(d["by_inst"].items())}
        if "frames" in d:
            fr = sorted(d.pop("frames"))
            ages, mx, area, span = [], 0.0, 0.0, 0.0
            for (r0, e0), (r1, e1) in zip(fr, fr[1:]):
                # newest path between e0 and e1 is frame 0's (release r0): age grows from e0 - r0 to e1 - r0
                a0, a1 = e0 - r0, e1 - r0
                mx = max(mx, a1)
                area += (a0 + a1) / 2 * (e1 - e0)
                span += e1 - e0
            d["path_age_mean"] = round(area / span, 2) if span else None
            d["path_age_max"] = round(mx, 2)
    R["nodes"] = per
    log = f"{outdir}/{run}.log"
    if os.path.exists(log):
        txt = open(log).read()
        m = re.search(r"HTPBUSY window_ms=([\d.]+) dsp_ms=([\d.]+) dsp_frac=([\d.]+) held_ms=([\d.]+) held_frac=([\d.]+)", txt)
        if m:
            R["npu_dsp_frac"], R["npu_held_frac"] = float(m.group(3)), float(m.group(5))
        m = re.search(r"POWER idle_W=([\d.]+) window_W=([\d.]+) above_idle_W=([-\d.]+)", txt)
        if m:
            R["power_W"], R["power_above_idle_W"] = float(m.group(2)), float(m.group(3))
        m = re.search(r"GMPCSTAT \S+ plans=(\d+) dev_med=([\d.]+) dev_p90=([\d.]+) dev_max=([\d.]+) pre_med=([\d.]+) pre_p90=([\d.]+)", txt)
        if m:
            R["gmpc_dev_med"], R["gmpc_dev_p90"], R["gmpc_pre_med"] = float(m.group(2)), float(m.group(3)), float(m.group(5))
    R["t0_ns"] = t0
    R["window_ns"] = [t0 + warm * H * 1e6, t0 + T["epochs"] * H * 1e6]
    if save:
        os.makedirs(f"{W}/results/runs", exist_ok=True)
        json.dump(R, open(f"{W}/results/runs/{run}.json", "w"), indent=1)
    return R


def gmpc_trace(path, window_ns=None, period=None):
    """gmpc_bench --trace: per plan release / start / end (CLOCK_MONOTONIC ns), wall / dev / pre ms"""
    lat, wall, dev = [], [], []
    for ln in open(path):
        if ln.startswith("#"):
            if "period=" in ln and period is None:
                period = float(ln.split("period=")[1].split()[0])
            continue
        k, rel, stt, en, w, dv, pre, enq = ln.split()
        rel, en = float(rel), float(en)
        if window_ns and not (window_ns[0] <= rel <= window_ns[1]):
            continue
        lat.append((en - rel) / 1e6); wall.append(float(w)); dev.append(float(dv))
    if not lat:
        return {"n": 0}
    return {"n": len(lat), "resp_p50": round(pct(lat, 0.5), 3), "resp_p90": round(pct(lat, 0.9), 3), "resp_p99": round(pct(lat, 0.99), 3),
            "resp_max": round(max(lat), 3), "resp_std": round(st.pstdev(lat), 3), "wall_p50": round(pct(wall, 0.5), 3),
            "miss": sum(x > period for x in lat) if period else None, "period": period}


def clk_summary(path, window_ns=None):
    """5 Hz sampler: cpu0 cpu2 cpu4 (kHz) gpuclk (Hz) devfreq... temps (mC); window in CLOCK_MONOTONIC is not known to the
    sampler (wall clock), so the whole file is summarised"""
    rows = []
    hdr = None
    for ln in open(path):
        if ln.startswith("#"):
            hdr = ln[1:].split()
            continue
        rows.append(ln.split())
    if not rows:
        return {}
    def col(i):
        v = [float(r[i]) for r in rows if len(r) > i and r[i] not in ("-",)]
        return v
    out = {"n": len(rows)}
    for i, name in ((1, "cpu0_kHz"), (2, "cpu2_kHz"), (3, "cpu4_kHz"), (4, "gpu_Hz")):
        v = col(i)
        if v:
            out[name] = {"min": min(v), "med": pct(v, 0.5), "max": max(v)}
    nt = 5
    for k in range(nt):
        v = col(len(rows[0]) - nt + k)
        if v:
            out[f"temp{k}_C"] = [round(v[0] / 1000, 1), round(max(v) / 1000, 1), round(v[-1] / 1000, 1)]
    return out


def line(R):
    p = R["nodes"]
    s = [R["run"]]
    for n in ("svla", "yolo", "loco", "da2", "clip", "vipl", "mpc"):
        if n in p and "n" in p[n]:
            d = p[n]
            x = f"{n} p50 {d['resp_p50']:.1f} max {d['resp_max']:.1f} miss {d['miss']}/{d['n']}"
            if n == "svla" and "by_inst" in d:
                x += " [" + " ".join(f"{k}:{v['p50']:.0f}/{v['max']:.0f}" for k, v in d["by_inst"].items()) + "]"
            if n == "vipl":
                x += f" age {d['path_age_mean']}/{d['path_age_max']}"
            s.append(x)
    s.append(f"npu {R.get('npu_dsp_frac', 0):.3f}")
    return " | ".join(s)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        print(line(analyze(a[i], a[i + 1])))


def wake_summary(log):
    """j_wake.sh logs -> {gpu: [(period, wall_med, p90, max, dev_med, pre_med, warm)], npu: [(net, period, p50, p99)]}"""
    import re as _re
    out = {"gpu": [], "npu": []}
    cur = None
    for ln in open(log):
        if ln.startswith("GMPC model="):
            kv = dict(x.split("=", 1) for x in ln.split()[1:] if "=" in x)
            out["gpu"].append({"period": float(kv["period"]), "wall_med": float(kv["wall_med"]), "wall_p90": float(kv["wall_p90"]),
                               "wall_max": float(kv["wall_max"]), "dev_med": float(kv["dev_med"]), "pre_med": float(kv["pre_med"]),
                               "enq_med": float(kv["enq_med"]), "tail_med": float(kv["tail_med"])})
        elif ln.startswith("== "):
            w = ln.split()
            cur = (w[1], float(w[3]))
        elif ln.startswith("RESULT_PERIODIC") and "action_p50" in ln and cur:
            kv = dict(x.split("=") for x in ln.split()[1:])
            out["npu"].append({"net": cur[0], "period": cur[1], "p50": float(kv["action_p50"]), "p99": float(kv["action_p99"]),
                               "max": float(kv["action_max"])})
        elif ln.startswith("RESULT ddpm") and cur and cur[1] == 0:
            kv = dict(x.split("=") for x in ln.split()[2:])
            out["npu"].append({"net": cur[0], "period": 0.0, "p50": float(kv["action_ms"]), "p99": float(kv["action_p99"])})
        elif ln.startswith("RESULT wall_ms_median") and cur:
            kv = dict(x.split("=") for x in ln.split()[1:])
            out["npu"].append({"net": cur[0], "period": cur[1], "p50": float(kv["wall_ms_median"]), "p99": float(kv["p99"]),
                               "max": float(kv["max"])})
    return out
