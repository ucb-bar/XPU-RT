#!/usr/bin/env python3
"""One-time memory-contention characterization of a board, for the memctn model (xpu-rt/memctn.py).

    memctn_characterize.py --spec WORKLOAD.json [--host k3] [--force] [--allow-busy]

Run once per hardware config, before profiling. Everything board specific is discovered or measured:

1. Topology: the board's /sys/devices/system/cpu/cpu*/cache (which CPUs share each L2, sizes of L1D / L2).
   The spec's `hardware.machines` names the core kinds; `hardware.memory.cpus` ({kind: [cpu, ...]}) maps them
   to CPUs (default: consecutive CPUs in `machines` order, as ModelBlaster's walker pins them).
2. Sweeps (tools/memcontend, under the board locks): per core kind, victims that stream from DRAM, from the
   shared L2 and from L1, alone and next to 1..N aggressors that read / write / copy DRAM-sized buffers on the
   same L2, another L2 of the same kind and the other kind, aggressors that stream L2-resident buffers on the
   same L2, and threads that only poll shared flags. Every aggressor reports the bandwidth it achieved, which is
   the pressure it exerted.
3. Fit of memctn's global parameters to the sweeps (robust least squares): the load curve knee `kappa`; per
   victim kind the unit sensitivity `mu_unit` (slowdown of a fully memory-bound op per unit phi(load)), the
   couplings `rho_l2` (same L2), `rho` (same kind, other L2) and `cross` (other kind), the L2 bandwidth term
   `lam_l2`; per source kind the write weight `pi_w`. Plus solo bandwidths per kind (DRAM read / write, L2, L1)
   that memctn_traffic.py turns traffic into time with.

Output: gen/hw_models/<target>/memctn_hw.json, keyed by a hash of topology + machines; a matching file is
reused. scripts/memctn_aot_params.py combines it with a workload's profiles into a memctn parameter file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools/memcontend/memcontend.c"
LOCK_SH = ROOT / "scripts/k3_walker_feedback/k3_board_lock.sh"
KIB, MIB = 1024, 1024 * 1024
AGG_DRAM = 64 * MIB
AGG_L2 = 256 * KIB


def sh(cmd: str, **kw) -> str:
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, **kw)
    if p.returncode:
        sys.exit(f"command failed ({p.returncode}):\n{p.stderr[-3000:]}\nstdout tail:\n{p.stdout[-1500:]}")
    return p.stdout


def ssh(host: str, cmd: str, timeout: int = 60) -> str:
    return sh(f"ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(cmd)}", timeout=timeout)


# ------------------------------------------------------------------ topology
def _size(s: str) -> int:
    return int(s.rstrip("KMG")) * {"K": KIB, "M": MIB, "G": 1024 * MIB}.get(s[-1], 1)


def discover(host: str) -> dict:
    out = ssh(host, "for c in /sys/devices/system/cpu/cpu[0-9]*; do n=${c##*cpu}; for i in $c/cache/index*; do "
                    "echo \"$n $(cat $i/level) $(cat $i/type) $(cat $i/size) $(cat $i/shared_cpu_list)\"; "
                    "done; done")
    l1d, l2 = {}, {}
    for line in out.strip().splitlines():
        cpu, level, typ, size, shared = line.split()
        if level == "1" and typ in ("Data", "Unified"):
            l1d[int(cpu)] = _size(size)
        elif level == "2":
            cpus = []
            for part in shared.split(","):
                a, _, b = part.partition("-")
                cpus += list(range(int(a), int(b or a) + 1))
            l2[tuple(cpus)] = _size(size)
    return {"l1d": l1d, "l2": l2}


def kind_cpus(hw: dict) -> dict[str, list[int]]:
    explicit = hw.get("memory", {}).get("cpus")
    if explicit:
        return {k.upper(): list(v) for k, v in explicit.items()}
    out, base = {}, 0
    for kind, n in hw["machines"].items():
        out[kind.upper()] = list(range(base, base + int(n)))
        base += int(n)
    return out


def build_topology(hw: dict, disc: dict) -> dict:
    kc = kind_cpus(hw)
    cpu_kind = {c: k for k, cs in kc.items() for c in cs}
    domains, cpu_cluster = [], {}
    for cpus, size in sorted(disc["l2"].items()):
        ks = {cpu_kind.get(c) for c in cpus} - {None}
        if len(ks) != 1:
            continue
        cid = len(domains)
        domains.append({"cluster": cid, "kind": ks.pop(), "cpus": list(cpus), "l2_bytes": size})
        for c in cpus:
            cpu_cluster[c] = cid
    kinds = {k: {"cpus": cs, "l1d_bytes": disc["l1d"].get(cs[0], 0),
                 "l2_bytes": next(d["l2_bytes"] for d in domains if d["kind"] == k)} for k, cs in kc.items()}
    return {"kinds": kinds, "domains": domains, "cpu_cluster": {str(c): v for c, v in sorted(cpu_cluster.items())},
            "machines": {k: [cs[0], k] for k, cs in kc.items()}}


def topo_hash(topo: dict, target: str) -> str:
    return hashlib.sha256(json.dumps([target, topo], sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- scenarios
def scenarios(topo: dict) -> list[dict]:
    out = []
    all_cpus = sorted(c for k in topo["kinds"].values() for c in k["cpus"])
    for kind, K in topo["kinds"].items():
        dom = next(d for d in topo["domains"] if d["kind"] == kind)
        v = dom["cpus"][0]
        sib = [c for c in dom["cpus"] if c != v]
        oth_l2 = [c for d in topo["domains"] if d["kind"] == kind and d is not dom for c in d["cpus"]]
        oth_kind = [c for c in all_cpus if c not in K["cpus"]]
        others = [c for c in all_cpus if c != v]
        l2 = dom["l2_bytes"]
        victims = [("dram", max(16 * MIB, 4 * max(d["l2_bytes"] for d in topo["domains"])), "read"),
                   ("dram", max(16 * MIB, 4 * max(d["l2_bytes"] for d in topo["domains"])), "copy"),
                   ("l2", l2 // 2, "read"),
                   ("l1", max(8 * KIB, K["l1d_bytes"] // 4), "read")]

        def add(cls, aggs, amode="read", aws=AGG_DRAM, polls=(), victim=None, compute=False):
            for (vname, ws, vmode) in ([victim] if victim else victims):
                out.append(dict(kind=kind, cls=cls, n=len(aggs) or len(polls), v=v, vname=vname, ws=ws,
                                vmode=vmode, a=list(aggs), A=aws, amode=amode, p=list(polls), c=compute))
        add("solo", [])
        for n in range(1, len(sib) + 1):
            add("same_l2", sib[:n])
        add("same_l2", sib, amode="write")
        add("same_l2", sib, amode="copy")
        for n in range(1, len(sib) + 1):
            add("same_l2_l2res", sib[:n], aws=AGG_L2)
        for n in sorted({1, 2, len(oth_l2)}):
            if 0 < n <= len(oth_l2):
                add("same_kind_other_l2", oth_l2[:n])
        if oth_l2:
            add("same_kind_other_l2", oth_l2, amode="write")
        for n in sorted({1, 2, len(oth_kind) // 2, len(oth_kind)}):
            if 0 < n <= len(oth_kind):
                add("other_kind", oth_kind[:n])
        if oth_kind:
            add("other_kind", oth_kind[:len(oth_kind) // 2], amode="write")
            add("other_kind", oth_kind, amode="write")
        add("all", others)
        add("pollers", [], polls=others)
        add("solo_repeat", [])
        add("solo", [], victim=("dram", 16 * MIB, "write"))
        add("compute_solo", [], victim=("compute", 32 * KIB, "read"), compute=True)
        add("compute_all", others, victim=("compute", 32 * KIB, "read"), compute=True)
    return out


def suite_line(s: dict) -> str:
    """One scenario for `memcontend -S`: WS VMODE ACPUS AWS AMODE PCPUS COMPUTE."""
    return " ".join([str(s["ws"]), s["vmode"], ",".join(map(str, s["a"])) or "-", str(s["A"] if s["a"] else 0),
                     s["amode"], ",".join(map(str, s["p"])) or "-", "1" if s["c"] else "0"])


def suites(scen: list[dict], rounds: int = 2) -> dict[int, list[dict]]:
    """Per victim CPU, every scenario `rounds` times; each victim config's solo run is repeated before every
    group of its scenarios, so the baseline (median of the solos) shares the victim's pages and time window."""
    by_v: dict[int, list[dict]] = {}
    for s in scen:
        by_v.setdefault(s["v"], []).append(s)
    out = {}
    for v, ss in by_v.items():
        seq = []
        for _r in range(rounds):
            for vkey in dict.fromkeys((x["vname"], x["ws"], x["vmode"]) for x in ss):
                group = [x for x in ss if (x["vname"], x["ws"], x["vmode"]) == vkey]
                solos = [x for x in group if x["cls"] == "solo"] or [None]
                for i, x in enumerate(x for x in group if x["cls"] not in ("solo", "solo_repeat")):
                    if i % 6 == 0 and solos[0]:
                        seq.append(solos[0])
                    seq.append(x)
                if solos[0]:
                    seq.append(solos[0])
        out[v] = seq
    return out


# --------------------------------------------------------------------- fit
def classify(topo: dict, v: int, a: int) -> str:
    cc = topo["cpu_cluster"]
    if cc.get(str(v)) == cc.get(str(a)):
        return "same_l2"
    kv = next(k for k, K in topo["kinds"].items() if v in K["cpus"])
    ka = next(k for k, K in topo["kinds"].items() if a in K["cpus"])
    return "same_kind_other_l2" if kv == ka else "other_kind"


def fit(topo: dict, rows: list[dict], curve: str = "linearized", max_aggressors: int = 4) -> dict:
    """memctn globals from the sweeps. A victim of kind k streaming from DRAM (or from L2) is fully memory bound
    (m = 1), so its slowdown is s - 1 = mu_unit[k] * phi(L) (mu_unit_l2[k] for a victim streaming from L2), L = sum over aggressors of coupling(class) * pressure,
    pressure = achieved read GB/s + pi_w[source kind] * achieved write GB/s (DRAM-sized aggressor buffers), or
    lam_l2[k] * achieved GB/s for L2-resident aggressors on the same L2 (memctn's q term)."""
    import numpy as np
    from scipy.optimize import least_squares
    kinds = list(topo["kinds"])
    import statistics
    solos: dict = {}
    for r in rows:
        if r["cls"] in ("solo", "solo_repeat"):
            solos.setdefault((r["kind"], r["vname"], r["vmode"]), []).append(r["ns_per_byte"])
    solo = {k: statistics.median(v) for k, v in solos.items()}
    obs = []
    for r in rows:
        if r["cls"] in ("solo", "solo_repeat", "pollers") or r["cls"].startswith("compute") or r["vname"] == "l1":
            continue
        if curve == "linear" and len(r["a"]) > max_aggressors:
            continue        # saturated sweeps: outside the linear operating range (kept in "raw")
        base = solo.get((r["kind"], r["vname"], r["vmode"]))
        if not base:
            continue
        s = r["ns_per_byte"] / base
        bw = r["aggr_bytes_per_ns_mean"]          # GB/s per aggressor
        terms = []
        for a in r["a"]:
            cls = classify(topo, r["v"], a)
            ka = next(k for k, K in topo["kinds"].items() if a in K["cpus"])
            if r["cls"] == "same_l2_l2res":
                terms.append(("l2q", ka, bw))
            else:
                rd = bw if r["amode"] == "read" else (bw / 2 if r["amode"] == "copy" else 0.0)
                wr = bw if r["amode"] == "write" else (bw / 2 if r["amode"] == "copy" else 0.0)
                terms.append((cls, ka, rd, wr))
        obs.append((r["kind"], r["vname"], s, terms))
    names = ["log_kappa"] + [f"{p}_{k}" for k in kinds for p in ("mu", "mu_l2", "rho_l2", "rho", "cross",
                                                                   "lam_l2")] + [f"pi_w_{k}" for k in kinds]
    idx = {n: i for i, n in enumerate(names)}
    LINEAR_KAPPA = 1e6
    x0 = np.array([math.log(100.0)] + [v for _k in kinds for v in (0.05, 0.05, 1.0, 0.3, 1.0, 0.3)] +
                  [0.5] * len(kinds))
    lo = np.array([math.log(5.0)] + [0.0] * (len(names) - 1))
    hi = np.array([math.log(2000.0)] + [np.inf] * (len(names) - 1))

    def phi(L, kappa):
        knee = 0.8 * kappa
        if L < knee:
            return L / (1 - L / kappa)
        return knee / 0.2 + (L - knee) / 0.04

    def resid(x):
        kappa = math.exp(x[0])
        out = []
        for kind, _vn, s, terms in obs:
            L = 0.0
            for t in terms:
                if t[0] == "l2q":
                    L += x[idx[f"lam_l2_{kind}"]] * t[2]
                else:
                    cls, ka, rd, wr = t
                    c = {"same_l2": x[idx[f"rho_l2_{kind}"]], "same_kind_other_l2": x[idx[f"rho_{kind}"]],
                         "other_kind": x[idx[f"cross_{kind}"]]}[cls]
                    L += c * (rd + x[idx[f"pi_w_{ka}"]] * wr)
            mu = x[idx[f"mu_l2_{kind}"] if _vn == "l2" else idx[f"mu_{kind}"]]
            pred = 1.0 + mu * phi(L, kappa)
            out.append(math.log(pred) - math.log(max(s, 1e-3)))
        return np.array(out)

    # mu and the couplings are only identified up to a common factor per victim kind: fix cross = 1 by a
    # tight bound unless there is no other kind.
    for k in kinds:
        if len(kinds) > 1:
            lo[idx[f"cross_{k}"]], hi[idx[f"cross_{k}"]], x0[idx[f"cross_{k}"]] = 1.0, 1.0 + 1e-9, 1.0
    if curve == "linear":
        # Linear load curve: the knee the sweeps identify sits at DRAM saturation, which real kernels next to
        # each other do not reach; fitted with a knee, the curve over-predicts real co-runs (validated on K3
        # walker runs of dronet / yolov8_nano next to memcontend aggressors: MAE 0.56 with the knee, 0.16
        # linear). memctn's own trace fits ran kappa to its bound for the same reason.
        lo[0], hi[0], x0[0] = math.log(LINEAR_KAPPA), math.log(LINEAR_KAPPA) + 1e-9, math.log(LINEAR_KAPPA)
    res = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.1)
    x = res.x
    r = resid(x)
    # "linearized" (default): fitted with the knee, so saturated sweeps are absorbed by the curvature and the
    # couplings keep their low-load slopes; memctn then gets the curve's initial slope (kappa -> inf), because
    # real kernels run far below the knee. Validated on K3 walker runs of dronet / yolov8_nano next to
    # memcontend aggressors (scripts/memctn_validate.py): per-op MAE 0.16 vs 0.56 with the knee kept and 0.35
    # for a linear fit. "knee" keeps the fitted kappa; "linear" fits a linear curve to <= max_aggressors.
    P = {"kappa": LINEAR_KAPPA if curve == "linearized" else math.exp(x[0]), "kappa_fitted": math.exp(x[0]),
         "curve": curve, "fit_max_aggressors": max_aggressors if curve == "linear" else None,
         "mu_unit": {k: x[idx[f"mu_{k}"]] for k in kinds},
         "mu_unit_l2": {k: x[idx[f"mu_l2_{k}"]] for k in kinds},
         "rho_l2": {k: x[idx[f"rho_l2_{k}"]] for k in kinds},
         "rho": {k: x[idx[f"rho_{k}"]] for k in kinds},
         "cross": {k: x[idx[f"cross_{k}"]] for k in kinds},
         "lam_l2": {k: x[idx[f"lam_l2_{k}"]] for k in kinds},
         "pi_w": {k: x[idx[f"pi_w_{k}"]] for k in kinds}}
    pred_s = [math.exp(math.log(max(o[2], 1e-3)) + e) for o, e in zip(obs, r)]
    rel = [abs(p / o[2] - 1) for p, o in zip(pred_s, obs)]
    P["fit"] = {"n": len(obs), "median_rel_err": float(np.median(rel)), "p90_rel_err": float(np.percentile(rel, 90)),
                "solo_spread": {f"{k[0]}.{k[1]}.{k[2]}": round(max(v) / min(v) - 1, 4) for k, v in solos.items()}}
    # solo bandwidths (GB/s) per kind: what memctn_traffic.py converts traffic into time with
    bw = {}
    for k in kinds:
        g = lambda vn, vm: 1.0 / solo[(k, vn, vm)] if (k, vn, vm) in solo else None  # noqa: E731
        bw[k] = {"dram_read": g("dram", "read"), "dram_write": g("dram", "write"), "dram_copy": g("dram", "copy"),
                 "l2_read": g("l2", "read"), "l1_read": g("l1", "read")}
    P["bw_gbps"] = bw
    poll, comp = {}, {}
    for k in kinds:
        for vn in ("dram", "l2", "l1"):
            p = next((r for r in rows if r["kind"] == k and r["cls"] == "pollers" and r["vname"] == vn
                      and r["vmode"] == "read"), None)
            if p and (k, vn, "read") in solo:
                poll[f"{k}.{vn}"] = round(p["ns_per_byte"] / solo[(k, vn, "read")] - 1, 4)
        cs = next(r for r in rows if r["kind"] == k and r["cls"] == "compute_solo")["median_ns"]
        ca = next(r for r in rows if r["kind"] == k and r["cls"] == "compute_all")["median_ns"]
        comp[k] = round(ca / cs - 1, 4)
    P["controls"] = {"pollers_excess": poll, "compute_victim_excess_all_cores": comp}
    return P


def board_busy(host: str) -> list[str]:
    out = ssh(host, "ps -eo pcpu,user,args --sort=-pcpu | head -6")
    busy = []
    for line in out.strip().splitlines()[1:]:
        pc, _, rest = line.strip().partition(" ")
        if float(pc) > 30 and "ps -eo" not in rest and "sshd" not in rest:
            busy.append(line.strip()[:160])
    return busy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, type=Path, help="workload spec with a `hardware` block")
    ap.add_argument("--host", default=os.environ.get("MODELBLASTER_K3_HOST", "k3"))
    ap.add_argument("--out", type=Path, help="default gen/hw_models/<target>/memctn_hw.json")
    ap.add_argument("--ms", type=int, default=200, help="victim measurement time per run")
    ap.add_argument("--force", action="store_true", help="re-measure even if a matching model exists")
    ap.add_argument("--refit", type=Path, help="re-fit from the raw rows of an existing output (no board)")
    ap.add_argument("--curve", choices=["linearized", "knee", "linear"], default="linearized",
                    help="load curve phi: fitted with a knee and used at its initial slope (default; validated "
                         "on real kernels), the fitted knee as is, or a linear fit")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--cc", default=None, help="cross gcc (default: $CROSS gcc)")
    a = ap.parse_args()

    hw = json.loads(a.spec.read_text())["hardware"]
    target = hw.get("profile", {}).get("target", "board")
    out = a.out or ROOT / "gen/hw_models" / target / "memctn_hw.json"
    if a.refit:
        doc = json.loads(a.refit.read_text())
        doc["params"] = fit(doc["topology"], doc["raw"], a.curve)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps(doc["params"], indent=1)[:3000])
        return
    topo = build_topology(hw, discover(a.host))
    h = topo_hash(topo, target)
    if out.exists() and not a.force and json.loads(out.read_text()).get("hw_hash") == h:
        print(f"{out}: model for this hardware config already exists (hash {h}); --force to re-measure")
        return
    print("topology: " + "; ".join(f"L2 cluster {d['cluster']} ({d['kind']}) cpus {d['cpus']} "
                                   f"{d['l2_bytes'] // KIB} KiB" for d in topo["domains"]))
    busy = board_busy(a.host)
    if busy and not a.allow_busy:
        sys.exit("board is busy, not measuring (--allow-busy to override):\n  " + "\n  ".join(busy))
    cc = a.cc or (os.environ["CROSS"] + "gcc" if os.environ.get("CROSS") else
                  sh(f"{ROOT}/scripts/setup_spacemit_toolchain.sh --path").strip() + "gcc")
    binary_local = Path(os.environ.get("TMPDIR", "/tmp")) / f"memcontend.{os.getpid()}"
    sh(f"{shlex.quote(cc)} -O3 -march=rv64gcv -pthread -static -o {binary_local} {SRC}")
    remote_bin = f"/tmp/memcontend.{os.getpid()}"
    scen = scenarios(topo)
    plan = suites(scen)
    nrun = sum(len(v) for v in plan.values())
    print(f"{nrun} runs of {a.ms} ms on {a.host} ({len(plan)} victim CPUs), under the board locks")
    t0 = time.time()
    runs = "\n".join(f"{remote_bin} -S -v {v} -t {a.ms} <<'EOL'\n" + "\n".join(suite_line(x) for x in seq) +
                      "\nEOL" for v, seq in plan.items())
    lines = sh(f"""set -eo pipefail
source {LOCK_SH}
export MODELBLASTER_K3_HOST={shlex.quote(a.host)}
until k3_lock_acquire >&2; do sleep 30; done
sleep 15   # login-session services (started by the ssh logins) settle
scp -q {binary_local} {a.host}:{remote_bin}
ssh -o BatchMode=yes {a.host} 'bash -s' <<'EOS'
{runs}
EOS
ssh -o BatchMode=yes {a.host} rm -f {remote_bin}
""", timeout=3600).strip().splitlines()
    binary_local.unlink(missing_ok=True)
    lines = [ln for ln in lines if ln.startswith("{")]
    order = [x for seq in plan.values() for x in seq]
    if len(lines) != len(order):
        sys.exit(f"expected {len(order)} results, got {len(lines)}")
    rows = [{**json.loads(line), **{k: x[k] for k in ("kind", "cls", "n", "vname", "v", "a")}}
            for x, line in zip(order, lines)]
    doc = {"schema": "xpurt_memctn_hw/v1", "target": target, "host": a.host, "hw_hash": h,
           "measured": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
           "board_busy_at_start": busy, "topology": topo, "params": fit(topo, rows, a.curve), "raw": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out}")
    print(json.dumps(doc["params"], indent=1)[:3000])


if __name__ == "__main__":
    main()
