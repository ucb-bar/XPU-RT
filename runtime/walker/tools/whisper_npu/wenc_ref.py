"""whisper-npu: fp32 reference of the Whisper tiny.en encoder (ModelBlaster models/whisper_tiny_enc.py, conv stem, the
transformers weights) on whisper.cpp's own encoder input windows (speech_bench encin: in_<k>.bin = [80][2 T] float32).
  python wenc_ref.py ref WIN_DIR OUT_DIR T            -> OUT_DIR/out_<k>.bin ([T][384] float32, fp32 torch)
  python wenc_ref.py cmp REF_DIR DEV_DIR T [JSON]     -> per clip max |d|, rel-L2, cosine of DEV out_<k> vs REF out_<k>
Env: HF_HOME (openai/whisper-tiny.en cache), MB (ModelBlaster tree with models/whisper_tiny_enc.py: vq-newcomp 4123e56c).
VENTUNO numerics bar for fp16: rel-L2 <= 1e-3 or cosine >= 0.9999 (gate_pass)."""
import glob, json, os, sys
import numpy as np
cmd = sys.argv[1]
if cmd == "ref":
    wd, od, T = sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.environ["MB_WENC_T"] = str(T); os.environ.setdefault("MB_WENC_CONV", "conv")
    sys.path.insert(0, os.environ["MB"])
    import torch
    torch.set_num_threads(8)
    from models import whisper_tiny_enc as W
    m = W.build(T)
    os.makedirs(od, exist_ok=True)
    ks = sorted(int(os.path.basename(f)[3:-4]) for f in glob.glob(f"{wd}/in_*.bin"))
    with torch.no_grad():
        for k in ks:
            x = torch.from_numpy(np.fromfile(f"{wd}/in_{k}.bin", np.float32).reshape(1, 80, 2 * T))
            m(x).numpy().astype(np.float32).tofile(f"{od}/out_{k}.bin")
    print("ref", len(ks), "windows T =", T, "conv =", os.environ["MB_WENC_CONV"])
elif cmd == "cmp":
    rd, dd, T = sys.argv[2], sys.argv[3], int(sys.argv[4])
    r = {}
    for f in sorted(glob.glob(f"{rd}/out_*.bin"), key=lambda p: int(os.path.basename(p)[4:-4])):
        k = int(os.path.basename(f)[4:-4]); g = f"{dd}/out_{k}.bin"
        if not os.path.exists(g):
            continue
        b = np.fromfile(f, np.float32).astype(np.float64); a = np.fromfile(g, np.float32).astype(np.float64)
        assert a.size == b.size == T * 384, (k, a.size, b.size)
        r[k] = dict(max_abs=float(np.abs(a - b).max()), rel_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                    cos=float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), finite=bool(np.isfinite(a).all()))
    rl = np.array([v["rel_l2"] for v in r.values()]); cs = np.array([v["cos"] for v in r.values()])
    s = dict(n=len(r), rel_l2_median=float(np.median(rl)), rel_l2_max=float(rl.max()), cos_min=float(cs.min()),
             max_abs_max=float(max(v["max_abs"] for v in r.values())), all_finite=all(v["finite"] for v in r.values()),
             pass_rel_l2_1e3=int((rl <= 1e-3).sum()), pass_cos_9999=int((cs >= 0.9999).sum()),
             gate_pass=bool(all((v["rel_l2"] <= 1e-3 or v["cos"] >= 0.9999) and v["finite"] for v in r.values())))
    print(json.dumps(s))
    if len(sys.argv) > 5:
        json.dump({"summary": s, "per_clip": r}, open(sys.argv[5], "w"), indent=1)
