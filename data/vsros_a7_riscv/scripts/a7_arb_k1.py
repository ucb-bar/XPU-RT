#!/usr/bin/env python3
"""A7 vendor arm paired with the A9 K3 XPU-RT primary through Sam's arbiter: per cell 5 blocks, one board run per job,
arm order alternating by block (odd: vendor first), jobs submitted back to back (tightly interleaved, same campaign).
A failed run is retried once under a new name. Outputs: a7_riscv/arb/out/<name>/ (+ DONE on rc 0).
  a7_arb.py --cells 3net,... [--blocks 1-5]"""
import argparse, json, os, re, subprocess
A = "/scratch2/dima/vsros_sweep/a7_riscv"; ARB = "/scratch2/sam/arbiter/bin/arbiter"; JOB = f"{A}/arb/jobs/k1run1.sh"
os.environ["ARBITER_AGENT"] = "claude-a7-vendor-k1"
def submit(cmd, title):
    r = subprocess.run([ARB, "submit", "k1", "--title", title, "-t", "900", "--json", "--"] + cmd, capture_output=True, text=True, cwd=A)
    try: return json.loads(r.stdout)["id"]
    except Exception:
        m = re.search(r"queued (\w+)", r.stdout)
        if not m: raise SystemExit(f"submit failed: {r.stdout} {r.stderr}")
        return m.group(1)
def wait(j):
    while True:
        r = subprocess.run([ARB, "wait", j], capture_output=True, text=True)
        if r.returncode != 75: return r.stdout
CELL = {"3net": "k1a24_3net_full", "control_mix": "k1a24_control_mix_full", "saturation": "k1a26_saturation_full",
        "perception_heavy": "k1a26_perception_heavy_full", "bimodal": "k1a26_bimodal_full", "depth_contended": "k1a26_depth_contended_full",
        "tight_loop_hot": "k1a8_tight_loop_hot_full", "scale_ladder": "k1a8_scale_ladder_full"}
ap = argparse.ArgumentParser(); ap.add_argument("--cells", required=True); ap.add_argument("--blocks", default="1-5"); ap.add_argument("--tag", default="a7k1"); a = ap.parse_args()
b0, b1 = (int(x) for x in a.blocks.split("-"))
for c in a.cells.split(","):
    for b in range(b0, b1 + 1):
        for kind in (("vendor", "xpurt") if b % 2 else ("xpurt", "vendor")):
            n0 = f"{a.tag}_{c}_{kind}_b{b}"
            for k in range(1, 4):
                n = n0 if k == 1 else f"{n0}_r{k}"
                if os.path.exists(f"{A}/arb/done/{n}"): break
                if os.path.isdir(f"{A}/arb/out/{n}") and k == 1: continue
                out = wait(submit(["bash", JOB, kind, c, n, CELL[c]], f"a7 {n}"))
                ok = f"JOBRC {n} rc=0" in out
                if ok: open(f"{A}/arb/done/{n}", "w").close(); print(n, "ok", flush=True); break
                print(n, "FAILED", out[-300:].replace("\n", " "), flush=True)
print("A7ARB_DONE", a.cells, flush=True)
