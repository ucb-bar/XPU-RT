"""A17: our int8 IR (codegen extract_graph IR) on an input set through a11_yolo's mbwalk IR walker -> outputs .npy.
  walk_ir.py <ir_dir> <in.npy> <out.npy> [<check a8 acc npz>]"""
import sys
sys.path.insert(0, "/scratch2/dima/vsros_sweep/a11_yolo/scripts")
import numpy as np, mbwalk
ir = mbwalk.IR(sys.argv[1]); W = mbwalk.Walker(ir, fp16_ops=[], fp32_weights=None)
X = np.load(sys.argv[2], mmap_mode="r")
Y = np.stack([np.asarray(W.outputs(W.walk(np.asarray(x)))).reshape(-1) for x in X]).astype(np.float32)
np.save(sys.argv[3], Y)
if len(sys.argv) > 4:
    a = np.load(sys.argv[4]); print("check vs a8 golden first 8: max abs", float(np.abs(Y[:8] - a["mb_int8"]).max()))
print(sys.argv[1], Y.shape)
