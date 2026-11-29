"""A17: batched int8 golden execution of a ModelBlaster codegen dronet IR (graph.json + weights.npz) on an input set.
Conv / batchnorm / add / relu / view from RoSE int8_fast (bit-identical to extract_graph's golden simulator, RoSE
verify_fast_sim.py); maxpool2d_s8, linear_s8 and sigmoid_s8 re-stated from extract_graph's simulator (same integer
arithmetic). Input quantisation = extract_graph._quantize_per_tensor_sym (torch.round, clamp +-127). Checked bit-exact
against a8_recal acc/<m>.new.npz mb_int8 on the 8 A8 held-out frames before use.
  walk_dronet.py <ir_dir> <x.npy [N,1,3,s,s]> <out.npy> [<a8 acc npz to check>]"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/scratch/dima/rose-infra/RoSE/experiments/fastdepth_int8/scripts")
import int8_fast as F
from modelblaster.pipeline.extract_graph import _requantize_int
ir_dir, xp, outp = sys.argv[1:4]
ir = json.load(open(f"{ir_dir}/graph.json")); W = dict(np.load(f"{ir_dir}/weights.npz")); T = ir["tensors"]
X = np.load(xp)
s_in = float(T[ir["input"]["tensor"]]["quant"]["scale"])
outs = ir["output"]["tensors"]; oscale = [float(T[t]["quant"]["scale"]) for t in outs]
def run(x):
    q = torch.round(torch.from_numpy(x) / s_in).clamp(-127, 127).to(torch.int8).numpy()
    act = {ir["input"]["tensor"]: q}; N = q.shape[0]
    for op in ir["ops"]:
        k, o = op["op"], op["outputs"][0]; a0 = act[op["inputs"][0]]; sh = op.get("shape", {}); qq = op.get("quant", {})
        if k == "maxpool2d_s8":
            t = a0.reshape(N, sh["C"], sh["IH"], sh["IW"])
            assert not sh.get("PH", 0) and not sh.get("PW", 0) and sh.get("DH", 1) == 1 and sh.get("DW", 1) == 1
            v = np.full((N, sh["C"], sh["OH"], sh["OW"]), -128, np.int8)
            for i in range(sh["KH"]):
                for j in range(sh["KW"]):
                    v = np.maximum(v, t[:, :, i:i + sh["SH"] * sh["OH"]:sh["SH"], j:j + sh["SW"] * sh["OW"]:sh["SW"]])
            act[o] = v
        elif k == "linear_s8":
            x2 = a0.reshape(N * sh["M"], sh["K"]).astype(np.int64)
            w2 = W[op["weight"]].reshape(sh["N"], sh["K"]).astype(np.int64)
            acc = ((x2 + qq["input_offset"]) @ (w2 + qq["filter_offset"]).T + W[op["bias"]].astype(np.int64)).astype(np.int32)
            v = _requantize_int(acc, qq["output_multiplier"], qq["output_shift"]) + qq["output_offset"]
            act[o] = np.clip(v, qq["activation_min"], qq["activation_max"]).astype(np.int8)
        elif k == "sigmoid_s8":
            fv = a0.astype(np.float32) * np.float32(qq["scale_in"])
            sig = 1.0 / (1.0 + np.exp(-fv.astype(np.float32)))
            v = np.round(sig.astype(np.float32) / np.float32(qq["scale_out"])).astype(np.int32)
            act[o] = np.clip(v, qq["activation_min"], qq["activation_max"]).astype(np.int8)
        else:
            sub = dict(ir); sub["ops"] = [op]; sub["input"] = {"tensor": op["inputs"][0]}; sub["output"] = {"tensors": [o]}
            if k == "add_s8":
                r = F.run_ir.__wrapped__ if hasattr(F.run_ir, "__wrapped__") else None
                a = act[op["inputs"][0]].astype(np.float32) * np.float32(qq["scale_a"])
                b = act[op["inputs"][1]].astype(np.float32) * np.float32(qq["scale_b"])
                v = np.round((a + b) / np.float32(qq["scale_out"])).astype(np.int32)
                act[o] = np.clip(v, qq["activation_min"], qq["activation_max"]).astype(np.int8)
            else:
                act[o] = F.run_ir(sub, W, a0.reshape(N, -1) if k == "view" else a0)
    return np.concatenate([act[t].reshape(N, -1).astype(np.float64) * s for t, s in zip(outs, oscale)], axis=1)
Y = np.concatenate([run(X[i:i + 25].reshape(-1, *X.shape[2:])) for i in range(0, len(X), 25)])
np.save(outp, Y.astype(np.float32))
if len(sys.argv) > 4:
    a = np.load(sys.argv[4]); print("check vs a8 golden (8 held-out): max abs", float(np.abs(Y[:8] - a["mb_int8"]).max()))
print(ir_dir, Y.shape)
