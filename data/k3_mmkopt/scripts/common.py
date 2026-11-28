"""k3_mmrt study helpers: model unit counts from plan headers, node -> model map."""
import struct
import sys
sys.path.insert(0, "/scratch2/dima/k3_mmkopt/modelblaster/harness_k3ir")
UP = "/scratch2/dima/k3_mmkopt/board/up"
NODES = {"loco": "loco", "viplanner": "vipl", "clipseg": "clip", "da2_depth_2hz": "da2", "da2_depth": "da2",
         "smolvla": "svla"}
MODELS = ["loco", "vipl", "clip", "da2", "svla"]


def nops(p):
    return struct.unpack("<7q", open(f"{UP}/{p}.plan", "rb").read(56))[2]


def nunits(m):
    if m == "loco":
        return 1 + 5 * (nops("dlm/int8/pk") + 2)
    if m == "svla":
        return 1 + nops("svla/mixall/vision") + 1 + nops("svla/mixall/prefix") + 1 + 5 * (nops("svla/mixall/step") + 2)
    return 1 + nops({"vipl": "vipl/mixed_nhwc/pk", "clip": "clip/mixed/pk", "da2": "da2/mixed/pk"}[m])
