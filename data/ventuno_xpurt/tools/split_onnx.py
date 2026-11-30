"""split_onnx.py MODEL.onnx OUTDIR NAME ANCHOR1 [ANCHOR2 ...]
Cut a topologically sorted ONNX graph after the nodes whose first output is ANCHORk; write OUTDIR/NAME_s{k}.onnx and
OUTDIR/NAME_segs.json (per segment: inputs / outputs with shapes and dtypes). Boundary tensors are every tensor a later
segment (or the graph output) consumes; Constant-node outputs are never boundaries (re-traced into the consumer)."""
import json, os, sys
import onnx
from onnx import utils, shape_inference

src, out, name, anchors = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
g = m.graph
inits = {i.name for i in g.initializer}
const_out = {o for n in g.node if n.op_type == "Constant" for o in n.output}
idx = {n.output[0]: i for i, n in enumerate(g.node)}
cuts = [idx[a] for a in anchors] + [len(g.node) - 1]
seg_of = {}
lo = 0
segs = []
for k, c in enumerate(cuts):
    for i in range(lo, c + 1):
        for o in g.node[i].output:
            seg_of[o] = k
    segs.append((lo, c))
    lo = c + 1
gin = [i.name for i in g.input if i.name not in inits]
for i in gin: seg_of[i] = -1
gout = [o.name for o in g.output]
consumers = {}
for i, n in enumerate(g.node):
    k = next(kk for kk, (a, b) in enumerate(segs) if a <= i <= b)
    for t in n.input:
        if t: consumers.setdefault(t, set()).add(k)
# value infos for dtypes / shapes
try:
    mi = shape_inference.infer_shapes(m)
except Exception:
    mi = m
vi = {v.name: v for v in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output)}
def desc(t):
    v = vi.get(t)
    if v is None: return {"name": t}
    tt = v.type.tensor_type
    return {"name": t, "dtype": onnx.TensorProto.DataType.Name(tt.elem_type), "shape": [d.dim_value for d in tt.shape.dim]}
meta = []
for k, (a, b) in enumerate(segs):
    ins, outs = [], []
    for t, ks in consumers.items():
        if k in ks and t not in inits and t not in const_out and seg_of.get(t, None) is not None and seg_of[t] < k:
            ins.append(t)
    for t, s in seg_of.items():
        if s != k or t in const_out: continue
        if t in gout or any(kk > k for kk in consumers.get(t, ())):
            outs.append(t)
    ins.sort(key=lambda t: (seg_of[t], t)); outs.sort()
    p = os.path.join(out, f"{name}_s{k}.onnx")
    utils.extract_model(src, p, ins, outs, check_model=False)
    meta.append({"seg": k, "onnx": p, "nodes": [a, b], "inputs": [desc(t) for t in ins], "outputs": [desc(t) for t in outs]})
    print(k, b - a + 1, "nodes; in", [(d["name"], d.get("dtype"), d.get("shape")) for d in meta[-1]["inputs"]],
          "out", [(d["name"], d.get("dtype")) for d in meta[-1]["outputs"]])
json.dump(meta, open(os.path.join(out, f"{name}_segs.json"), "w"), indent=1)

# static boundary shapes: run the full model once (zeros) with every boundary tensor as an extra output
import numpy as np, onnxruntime as ort
bnames = sorted({d["name"] for s in meta for d in s["inputs"] + s["outputs"]} - set(gin) - set(gout))
m2 = onnx.load(src)
have = {o.name for o in m2.graph.output}
for t in bnames:
    if t not in have: m2.graph.output.append(onnx.helper.make_empty_tensor_value_info(t))
tmp = os.path.join(out, f".{name}_probe.onnx"); onnx.save(m2, tmp)
sess = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
feed = {}
for i in sess.get_inputs():
    feed[i.name] = np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
res = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
os.remove(tmp)
for s in meta:
    sm = onnx.load(s["onnx"])
    for vi_ in sm.graph.input:
        if vi_.name in res:
            dims = vi_.type.tensor_type.shape.dim
            shp = res[vi_.name].shape
            del dims[:]
            for d in shp: dims.add().dim_value = int(d)
    onnx.save(sm, s["onnx"])
    for d in s["inputs"] + s["outputs"]:
        if d["name"] in res: d["shape"] = list(res[d["name"]].shape)
json.dump(meta, open(os.path.join(out, f"{name}_segs.json"), "w"), indent=1)
print("shapes", {t: res[t].shape for t in bnames})
