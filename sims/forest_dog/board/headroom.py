"""headroom.py ENC_JSON OUT_JSON FACTOR [BITWIDTH]: activation encodings dumped by qairt-quantizer --dump_encoding_json
-> quantization-override file with every activation range widened by FACTOR about zero (min*F, max*F), so
inputs outside the 8 calibration frames do not clip. Params left to the quantizer."""
import json, os, re, sys
MIX = os.environ.get("MIX16")   # regex: activations matching it get 16 bit and factor MIXF (mixed precision)
MIXF = float(os.environ.get("MIXF", "1.5"))
e = json.load(open(sys.argv[1])); f = float(sys.argv[3])
bw = int(sys.argv[4]) if len(sys.argv) > 4 else None
a = e["activation_encodings"]; out = {}
items = a.items() if isinstance(a, dict) else [(x["name"], x) for x in a]
for k, v in items:
    v = v[0] if isinstance(v, list) else v
    if "min" not in v or "max" not in v: continue
    if not (abs(float(v["min"])) < 1e30 and abs(float(v["max"])) < 1e30): continue   # -inf masks: leave to the quantizer
    b = bw or int(v["bitwidth"]); ff = f
    if MIX and re.search(MIX, k): b, ff = 16, MIXF
    lo, hi = float(v["min"]) * ff, float(v["max"]) * ff
    if b == 16 and os.environ.get("SYM16") == "1":   # HTP: 16-bit MatMul operands must be symmetric
        a = max(abs(lo), abs(hi)); out[k] = [{"bitwidth": b, "min": -a, "max": a, "dtype": "int", "is_symmetric": "True"}]
    else:
        out[k] = [{"bitwidth": b, "min": lo, "max": hi, "dtype": "int", "is_symmetric": "False"}]
json.dump({"activation_encodings": out, "param_encodings": {}}, open(sys.argv[2], "w"), indent=1)
print(f"{len(out)} activation overrides, factor {f}, bitwidth {bw or 'as dumped'}")
