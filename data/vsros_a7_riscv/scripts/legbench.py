#!/usr/bin/env python3
"""A7 legged candidate bench on the K3 (vendor ORT 1.24.2+spacemit.a1; rt cpu | ep, as the families bench).

  legbench.py <net> <variant> <rt> acc|time --dir <legged dir> [--out res.jsonl]

acc : runs the accuracy set (as legged_metrics.py expects) and writes <dir>/vout/<net>.<variant>.<rt>.bin
time: the node's job on its deployed input, median of 20 after 5 warm-ups (wall, perf_counter):
      clip / da2 / vipl one inference; dlm one action = 5 DDPM steps on window 0 (k3ir ddpm_job);
      svla one chunk = vision + prefix + 5 Euler steps on observation 0 (k3ir chunk_job).
No affinity set; ORT session options untouched (intra_op_num_threads unset); SpaceMIT EP with no options."""
import argparse, glob, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("net"); ap.add_argument("variant"); ap.add_argument("rt"); ap.add_argument("mode")
ap.add_argument("--dir", required=True); ap.add_argument("--out")
a = ap.parse_args()
import onnxruntime as ort
if a.rt == "ep":
    import spacemit_ort  # noqa: F401
D = a.dir; DD = f"{D}/data"; OD = f"{D}/onnx"
MODEL = a.net                     # viplx = ViPlanner export with the decoder Expand's target shape written out
a.net = "vipl" if a.net == "viplx" else a.net
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legged_ref as L

# per-graph mix for SmolVLA (rt "mix"): variant "mixA" = vision fp16 / EP, prefix fp32 / CPU EP (the EP's prefix output
# is wrong, C349), step fp16 / EP
MIX = {"mixA": {"svla_vision": ("fp16", "ep"), "svla_prefix": ("fp32", "cpu"), "svla_step": ("fp16", "ep")}}
if a.rt == "mix":
    import spacemit_ort  # noqa: F401

def sess(name):
    so = ort.SessionOptions(); so.log_severity_level = 3
    v, rt = MIX[a.variant][name] if a.rt == "mix" else (a.variant, a.rt)
    p = f"{OD}/{name}.{v}.onnx"
    if rt == "cpu":
        return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    return ort.InferenceSession(p, so, providers=["SpaceMITExecutionProvider", "CPUExecutionProvider"], provider_options=[{}, {}])

r = dict(net=MODEL, variant=a.variant, rt=a.rt, mode=a.mode, ort=ort.__version__, ts=time.strftime("%FT%T"))
try:
    t0 = time.perf_counter()
    if a.net in ("clip", "da2", "vipl", "dlm"):
        s = sess(MODEL); names = [i.name for i in s.get_inputs()]
        run = lambda *xs: [o for o in s.run(None, {n: x.astype(np.float32) for n, x in zip(names, xs)})]
    else:
        sv, sp, ss = sess("svla_vision"), sess("svla_prefix"), sess("svla_step")
        temb = np.fromfile(f"{OD}/svla_temb.bin", np.float32).reshape(5, 1, -1)
        def chunk(pix, lang, st, x):
            img = sv.run(None, {"pixels": pix})[0]
            kv = sp.run(None, {"img_emb": img, "lang_emb": lang, "state": st})[0]
            x = x.copy()
            for k in range(5):
                v = ss.run(None, {"kv": kv, "x_t": x, "time_emb": temb[k]})[0]
                x = (x + np.float32(-0.2) * v).astype(np.float32)
            return x
    r["load_s"] = time.perf_counter() - t0
    if a.net == "dlm":
        win = np.fromfile(f"{DD}/dlm.win_5.bin", np.float32); sch = np.fromfile(f"{DD}/dlm.sched_5.bin", np.float64)
        te = np.fromfile(f"{DD}/dlm.temb.bin", np.float32)
        step = lambda x, t, c: run(x, t, c)[0]
    if a.mode == "acc":
        os.makedirs(f"{D}/vout", exist_ok=True)
        if a.net in ("clip", "da2"):
            X = np.load(f"{DD}/{a.net}.acc_in.npy"); y = np.concatenate([run(X[i:i + 1])[0].ravel() for i in range(len(X))])
        elif a.net == "vipl":
            z = np.load(f"{DD}/vipl.acc_in.npz")
            y = np.concatenate([np.concatenate([o.ravel() for o in run(z["depth"][i:i + 1], z["sem"][i:i + 1], z["goal"][i:i + 1])])
                                for i in range(len(z["goal"]))])
        elif a.net == "dlm":
            y = L.dlm_actions(step, win, sch, te).ravel()
        else:
            z = np.load(f"{DD}/svla.acc_in.npz")
            y = np.concatenate([chunk(z["pixels"][i:i + 1], z["lang"][i:i + 1], z["state"][i:i + 1], z["noise"][i:i + 1]).ravel()
                                for i in range(len(z["state"]))])
        y.astype(np.float32).tofile(f"{D}/vout/{MODEL}.{a.variant}.{a.rt}.bin")
        r["nan"] = bool(not np.isfinite(y).all())
    else:
        if a.net in ("clip", "da2"):
            x = np.load(f"{DD}/{a.net}.acc_in.npy")[0:1]; job = lambda: run(x)
        elif a.net == "vipl":
            raw = np.fromfile(f"{DD}/vipl.mb_in.bin", np.float32)[:230400 + 691200 + 3]
            d, sm, g = raw[:230400].reshape(1, 1, 360, 640), raw[230400:921600].reshape(1, 3, 360, 640), raw[921600:].reshape(1, 3)
            job = lambda: run(d, sm, g)
        elif a.net == "dlm":
            w0 = win[: 360 + 192 + 5 * 192]; job = lambda: L.dlm_actions(step, w0, sch, te)
        else:
            z = np.load(f"{DD}/svla.acc_in.npz"); o0 = [z[k][0:1] for k in ("pixels", "lang", "state", "noise")]
            job = lambda: chunk(*o0)
        for _ in range(5): job()
        ts = []
        for _ in range(20):
            t = time.perf_counter(); job(); ts.append(time.perf_counter() - t)
        ts = np.array(ts) * 1e3
        r.update(median_ms=float(np.median(ts)), p10_ms=float(np.percentile(ts, 10)), p90_ms=float(np.percentile(ts, 90)))
    r["status"] = "ok"
except Exception as e:
    r["status"] = f"FAILED {type(e).__name__}: {str(e)[:400]}"
print("LEGRES " + json.dumps(r), flush=True)
if a.out:
    open(a.out, "a").write(json.dumps(r) + "\n")
