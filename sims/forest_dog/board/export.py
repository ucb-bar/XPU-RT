"""Export the four smoke3 perception/planning networks, exactly as sims/forest_dog/harness builds them, to ONNX for the
VENTUNO Q, plus QNN raw calibration / eval inputs and fp32 references taken from smoke3's own camera frames.

  clip  CLIPSeg rd64-refined, prompt set p3 baked in: pixel_values (1,3,352,352) -> logits (1,5,352,352)
  da2   Depth-Anything-V2-Metric-Outdoor-Small at 252x448 (harness default dhw): img (1,3,252,448) -> depth (1,252,448)
  vipl  ViPlanner DualAutoEncoder: depth (1,1,360,640), sem (1,3,360,640), goal (1,3) -> keypoints (1,5,3), fear (1,1).
        The depth mask (non-finite or beyond max depth -> 0) runs on the host (vip_board.BoardVIP): the HTP has no
        quantized IsInf. Every Expand becomes a Mul by ones (fix_expand.py): quantized, the decoder's goal
        Expand + Concat otherwise comes out blind to the goal.
  yolo  YOLOv8n at the predictor's letterboxed 192x320: img (1,3,192,320) -> boxes (1,64,1260) DFL logits,
        scores (1,80,1260) class logits (decode + NMS stay on the host, ultralytics' own code)

Calibration: 40 frames of the vipC_stu episode. Eval: 24 frames of the vipCY_stu episode (a different trajectory).
Both come from the videos of a GPU run of the README command ($VQ_REF_RUN, run with --video_envs 0,1).
usage: $ISAAC_PY board/export.py   (env.example.sh sourced) -> $VQ_DATA/models/{clip,da2,vipl,yolo}, frames.npz"""
import os, sys, pickle, json, subprocess
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import vip_perc as VP, vip_model as VM, vip_sem as VS

O = os.path.join(os.environ["VQ_DATA"], "models")
REF = os.environ["VQ_REF_RUN"]
V = f"{REF}/video"
torch.set_grad_enabled(False)

fz = f"{O}/frames.npz"
if not os.path.exists(fz):
    def pick(p, n):
        fr = pickle.load(open(p, "rb"))["frames"]
        idx = np.linspace(10, len(fr) - 10, n).astype(int)
        return np.stack([fr[i][1] for i in idx]), np.array([fr[i][0] for i in idx])
    cal, tc = pick(f"{V}/vid_s10001_vipC_stu_r0.pkl", 40)
    ev, te = pick(f"{V}/vid_s10001_vipCY_stu_r0.pkl", 24)
    os.makedirs(O, exist_ok=True); np.savez(fz, cal=cal, ev=ev, tc=tc, te=te)
z = np.load(fz); CAL, EV = z["cal"], z["ev"]
print("frames", CAL.shape, EV.shape, flush=True)

# median per-frame depth scale the GPU run applied (vipC arm) - for the planner's calibration depth only
r0 = json.loads(open(f"{REF}/out.jsonl").readline())
DSC = float(np.median(r0["vip"]["dscale"])); print("dscale median", DSC)


def raw(d, **arrs):
    os.makedirs(d, exist_ok=True)
    for k, a in arrs.items(): np.ascontiguousarray(a, np.float32).tofile(f"{d}/{k}.raw")
    return " ".join(f"{k}:={d}/{k}.raw" for k in arrs)


def lists(name, fn_in):
    """fn_in(frame uint8 HxWx3) -> dict of input arrays; writes cal_list / eval_list; returns eval inputs"""
    D = f"{O}/{name}"; ev_in = []
    for tag, F_ in (("cal", CAL), ("eval", EV)):
        L = []
        for i, f in enumerate(F_):
            a = fn_in(f); L.append(raw(f"{D}/in/{tag}{i:02d}", **a))
            if tag == "eval": ev_in.append(a)
        open(f"{D}/{tag}_list.txt", "w").write("\n".join(L) + "\n")
    return ev_in


def export(name, mod, ins, inames, onames):
    os.makedirs(f"{O}/{name}", exist_ok=True)
    torch.onnx.export(mod, tuple(torch.from_numpy(x) for x in ins), f"{O}/{name}/{name}.onnx", input_names=inames,
                      output_names=onames, opset_version=17, dynamo=False)


def t(f):  # uint8 HWC -> (1,H,W,3) torch
    return torch.from_numpy(f)[None]


# ---------------- CLIPSeg p3
cs = VP.ClipSegMulti("cpu", "p3")
class Clip(torch.nn.Module):
    def __init__(s, c):
        super().__init__(); s.m = c.m; s.register_buffer("cond", c.cond)
    def forward(s, x):
        vo = s.m.clip.vision_model(pixel_values=x, output_hidden_states=True)
        acts = [vo.hidden_states[i + 1].repeat_interleave(s.cond.shape[0], 0) for i in s.m.extract_layers]
        return s.m.decoder(acts, s.cond).logits.view(1, s.cond.shape[0], 352, 352)
def clip_in(f):
    x = F.interpolate(VP._f(t(f)), size=(352, 352), mode="bicubic", align_corners=False).clamp(0, 1)
    return {"pixel_values": ((x - cs.mean) / cs.std).numpy()}
cm = Clip(cs).eval()
ev = lists("clip", clip_in)
export("clip", cm, [ev[0]["pixel_values"]], ["pixel_values"], ["logits"])
ref = np.stack([cm(torch.from_numpy(e["pixel_values"])).numpy() for e in ev])
chk = np.stack([cs.logits(t(f)).numpy() for f in EV[:2]])
print("clip wrapper vs harness max abs", float(np.abs(ref[:2] - chk).max()), flush=True)
np.save(f"{O}/clip/ref.npy", ref)
SEM_REF = [cs(t(f))[0].numpy() for f in np.concatenate([CAL, EV])]      # class maps for the planner inputs

# ---------------- DA2 252x448 (fp32 on the host for references; the GPU run used fp16)
dv = VP.DAV2("cpu", hw=(252, 448), half=False)
class Dep(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(pixel_values=x).predicted_depth
def da2_in(f):
    x = F.interpolate(VP._f(t(f)), size=(252, 448), mode="bicubic", align_corners=False).clamp(0, 1)
    return {"img": ((x - dv.mean) / dv.std).numpy()}
dm = Dep(dv.m).eval()
ev = lists("da2", da2_in)
export("da2", dm, [ev[0]["img"]], ["img"], ["depth"])
np.save(f"{O}/da2/ref.npy", np.stack([dm(torch.from_numpy(e["img"])).numpy() for e in ev]))
DEP_REF = [dv(t(f))[0].numpy() * DSC for f in np.concatenate([CAL, EV])]
print("da2 done", flush=True)

# ---------------- ViPlanner
vp = VM.VIP(os.environ["VIP_MODEL"], "cpu")
PAL = VS.PALETTE.astype(np.float32)
goals = np.array([[8.0, 0.0, 0.0], [6.0, 2.0, 0.0], [7.0, -3.0, 0.0], [5.0, 0.5, 0.0]], np.float32)
# calibration depths span the per-frame depth scales the harness applies (dscale), not only the median one, so the
# quantized ranges cover near and far scenes; eval depths keep the median scale
CAL_SC = [0.085, 0.095, 0.105, 0.12, 0.15, 0.2, 0.28]
VI = []
for i in range(len(CAL) + len(EV)):
    sc = CAL_SC[i % len(CAL_SC)] / DSC if i < len(CAL) else 1.0
    VI.append({"depth": (DEP_REF[i] * sc)[None, None].astype(np.float32), "sem": PAL[SEM_REF[i]].transpose(2, 0, 1)[None],
               "goal": goals[i % 4][None]})
D = f"{O}/vipl"; os.makedirs(D, exist_ok=True)
for tag, rng in (("cal", range(len(CAL))), ("eval", range(len(CAL), len(CAL) + len(EV)))):
    open(f"{D}/{tag}_list.txt", "w").write("\n".join(raw(f"{D}/in/{tag}{j:02d}", **VI[i]) for j, i in enumerate(rng)) + "\n")
ev = VI[len(CAL):]
class AE(torch.nn.Module):   # vp.net without its depth mask (applied on the host)
    def __init__(s, ae): super().__init__(); s.ae = ae
    def forward(s, depth, sem, goal): return s.ae(depth, sem / 255.0, goal)
torch.onnx.export(AE(vp.net.ae).eval(), tuple(torch.from_numpy(ev[0][k]) for k in ("depth", "sem", "goal")),
                  f"{D}/vipl_expand.onnx", input_names=["depth", "sem", "goal"], output_names=["keypoints", "fear"],
                  opset_version=17, dynamo=False)
subprocess.run([sys.executable, f"{HERE}/fix_expand.py", f"{D}/vipl_expand.onnx", f"{D}/vipl.onnx"], check=True)
R = [vp.net(*(torch.from_numpy(e[k]) for k in ("depth", "sem", "goal"))) for e in ev]
np.save(f"{O}/vipl/ref_kp.npy", np.stack([r[0].numpy() for r in R])); np.save(f"{O}/vipl/ref_fear.npy", np.stack([r[1].numpy() for r in R]))
print("vipl done", flush=True)

# ---------------- YOLOv8n @320 (letterboxed 192x320 for 360x640 frames)
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
ym = YOLO(os.environ["YOLO_WEIGHTS"]); dm_ = ym.model.float().eval().fuse()
head = dm_.model[-1]
class Y(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        s.m.model[-1].training = True
        p = s.m(x)
        return p["boxes"], p["scores"]
def yolo_in(f):
    im = LetterBox((320, 320), auto=True, stride=32)(image=np.ascontiguousarray(f[..., ::-1]))   # BGR in, as predict
    return {"images": np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0}
ev = lists("yolo", yolo_in)
print("yolo letterbox", ev[0]["images"].shape)
yw = Y(dm_).eval()
export("yolo", yw, [ev[0]["images"]], ["images"], ["boxes", "scores"])
np.save(f"{O}/yolo/ref_boxes.npy", np.stack([yw(torch.from_numpy(e["images"]))[0].numpy() for e in ev]))
np.save(f"{O}/yolo/ref_scores.npy", np.stack([yw(torch.from_numpy(e["images"]))[1].numpy() for e in ev]))
print("all exported", flush=True)
