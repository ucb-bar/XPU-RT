"""fix_expand.py IN.onnx OUT.onnx: every Expand(x, shape) -> Mul(x, ones(out_shape)) (static shapes, exact). QAIRT's quantized
decoder goal Expand + Concat comes out goal-blind otherwise."""
import sys, numpy as np, onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
m = onnx.load(sys.argv[1]); feeds = {}
for i in m.graph.input:   # zero feeds (batch 1, static shapes) to read each Expand's real output shape
    feeds[i.name] = np.zeros([d.dim_value for d in i.type.tensor_type.shape.dim], np.float32)
probe = onnx.load(sys.argv[1]); outs = [n.output[0] for n in probe.graph.node if n.op_type == "Expand"]
for o in outs: probe.graph.output.append(helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
r = ort.InferenceSession(probe.SerializeToString()).run(outs, feeds); sh = {o: list(a.shape) for o, a in zip(outs, r)}
print(sh)
n_fix = 0
for i, n in enumerate(list(m.graph.node)):
    if n.op_type != "Expand": continue
    o = n.output[0]; s = sh[o]; assert all(d > 0 for d in s), (o, s)
    c = numpy_helper.from_array(np.ones(s, np.float32), name=o + "_ones"); m.graph.initializer.append(c)
    new = helper.make_node("Mul", [n.input[0], c.name], [o], name=n.name + "_mul")
    m.graph.node.remove(n); m.graph.node.insert(i, new); n_fix += 1
onnx.checker.check_model(m); onnx.save(m, sys.argv[2]); print("Expand replaced:", n_fix)
