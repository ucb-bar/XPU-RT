#!/usr/bin/env python3
"""PREDECLARE A7 on a board: accuracy + isolated latency of one candidate build.

  a7bench.py <model> <variant> <rt> --dir <onnx dir> [--out res.jsonl]

rt: cpu        ONNX Runtime, CPUExecutionProvider only (MLAS), intra_op_num_threads unset (ORT default)
    ep         SpaceMIT EP, no provider options (EP defaults), CPU EP fallback appended (spacemit_ort's own behaviour)
    ep_vendor  SpaceMIT EP with SpacemiT's published K3 (or K1) config: SPACEMIT_EP_INTRA_THREAD_NUM 8 (4),
               SPACEMIT_EP_INTER_THREAD_NUM 1, SPACEMIT_EP_INTRA_THREAD_AFFINITY 8;..;15 (0;1;2;3)
The calling thread sets no affinity. Accuracy: outputs on the 8 held-out inputs vs the fp32 PyTorch reference
(<m>.data.npz). Latency: median of 20 session.run on the calibration input after 5 warm-ups (wall, perf_counter).
Placement: one extra profiled session, one run, provider per node (fallback nodes counted).
"""
import argparse, glob, json, os, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("variant"); ap.add_argument("rt"); ap.add_argument("--dir", required=True)
ap.add_argument("--out"); ap.add_argument("--board", default="k3"); ap.add_argument("--noprof", action="store_true")
a = ap.parse_args()
import onnxruntime as ort
if a.rt.startswith("ep"):
    import spacemit_ort  # noqa: F401
VEND = {"k3": {"SPACEMIT_EP_INTRA_THREAD_NUM": "8", "SPACEMIT_EP_INTER_THREAD_NUM": "1",
               "SPACEMIT_EP_INTRA_THREAD_AFFINITY": "8;9;10;11;12;13;14;15"},
        "k1": {"SPACEMIT_EP_INTRA_THREAD_NUM": "4", "SPACEMIT_EP_INTER_THREAD_NUM": "1",
               "SPACEMIT_EP_INTRA_THREAD_AFFINITY": "0;1;2;3"}}
tids = lambda: sorted(int(os.path.basename(p)) for p in glob.glob("/proc/self/task/*"))


def session(prof=None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if prof:
        so.enable_profiling = True; so.profile_file_prefix = prof
    if a.rt == "cpu":
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    o = {} if a.rt == "ep" else dict(VEND[a.board])
    return ort.InferenceSession(path, so, providers=["SpaceMITExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[o, {}])


path = f"{a.dir}/{a.model}.{a.variant}.onnx"
z = np.load(f"{a.dir}/{a.model}.data.npz")
r = dict(model=a.model, variant=a.variant, rt=a.rt, board=a.board, ort=ort.__version__, ts=time.strftime("%FT%T"))
try:
    before = set(tids())
    t0 = time.perf_counter(); s = session(); r["load_s"] = time.perf_counter() - t0
    r["providers"] = s.get_providers()
    errs = []; nan = False
    for i in range(z["held"].shape[0]):
        y = np.concatenate([o.astype(np.float64).reshape(-1) for o in s.run(None, {"input": z["held"][i].astype(np.float32)})])
        ref = z["refs"][i].astype(np.float64).reshape(-1)
        nan |= not np.isfinite(y).all()
        errs.append((float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)), float(np.abs(y - ref).max())))
    r["rel_l2"] = [e[0] for e in errs]; r["max_abs"] = [e[1] for e in errs]
    r["rel_l2_mean"] = float(np.mean(r["rel_l2"])); r["max_abs_max"] = float(np.max(r["max_abs"])); r["nan"] = bool(nan)
    feed = {"input": z["calib"].astype(np.float32)}
    for _ in range(5): s.run(None, feed)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter(); s.run(None, feed); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    r.update(median_ms=float(np.median(ts)), p10_ms=float(np.percentile(ts, 10)), p90_ms=float(np.percentile(ts, 90)))
    thr = []
    for t in tids():
        try:
            st = open(f"/proc/self/task/{t}/status").read()
            thr.append(dict(tid=t, comm=open(f"/proc/self/task/{t}/comm").read().strip(),
                            allowed=st.split("Cpus_allowed_list:")[1].split()[0], new=t not in before,
                            cpu=int(open(f"/proc/self/task/{t}/stat").read().rsplit(")", 1)[1].split()[36])))
        except Exception:
            pass
    r["threads"] = thr; r["n_threads"] = len(thr)
    del s
    if not a.noprof:
        os.makedirs("/tmp/a7prof", exist_ok=True)
        sp = session(prof=f"/tmp/a7prof/{a.model}_{a.variant}_{a.rt}_{os.getpid()}")
        sp.run(None, feed); pf = sp.end_profiling(); ev = json.load(open(pf)); os.remove(pf)
        prov = {}
        for e in ev:
            if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
                ar = e.get("args", {}); k = ar.get("provider", "?")
                prov.setdefault(k, set()).add(ar.get("op_name", "?"))
        r["node_providers"] = {k: sorted(v) for k, v in prov.items()}
    r["status"] = "ok"
except Exception as e:
    r["status"] = f"FAILED {type(e).__name__}: {str(e)[:400]}"
print("A7RES " + json.dumps(r))
if a.out:
    open(a.out, "a").write(json.dumps(r) + "\n")
