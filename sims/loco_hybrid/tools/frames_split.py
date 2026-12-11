"""frames_split.py REC.frames OUTPREFIX: a gmpc_k3_server.py --record file (every gmpc_serve call: u32 op, u32 n, payload,
i32 status, u32 m, reply) -> the XPU-RT walker's gmpc ih form inputs and the replies to check it against:
  OUTPREFIX.open.bin  py_open2's arguments of the first OPEN (i32 N H hnode nd nsub map_n threads, f32 f[16])
  OUTPREFIX.reqs.bin  the PLAN payloads of that handle without the handle (gm_ih_plan records), in order
  OUTPREFIX.ref.bin   their replies' nodes (hnode+1) x 12 | u0 12 (f32), as the walker's --dump NAME.all
  OUTPREFIX.ms.txt    the replies' board ms (gmpc_serve's own py_plan wall time), one per line"""
import struct, sys

OPEN, PLAN = 2, 3
rec, out = sys.argv[1], sys.argv[2]
b = open(rec, "rb").read()
o, opened, reqs, refs, ms, h0, K = 0, None, [], [], [], None, None
while o < len(b):
    op, n = struct.unpack_from("<2I", b, o); o += 8
    pay = b[o:o + n]; o += n
    st, m = struct.unpack_from("<iI", b, o); o += 8
    rep = b[o:o + m]; o += m
    if op == OPEN and opened is None:
        opened, h0 = pay, struct.unpack("<I", rep)[0]
        K = (struct.unpack_from("<7i", pay)[2] + 1) * 12
    elif op == PLAN and opened is not None and struct.unpack_from("<I", pay)[0] == h0:
        assert st == 0, st
        reqs.append(pay[4:]); refs.append(rep[:4 * (K + 12)]); ms.append(struct.unpack_from("<d", rep, 4 * (K + 16))[0])
assert opened is not None and reqs, "no OPEN / PLAN in " + rec
open(out + ".open.bin", "wb").write(opened)
open(out + ".reqs.bin", "wb").write(b"".join(reqs))
open(out + ".ref.bin", "wb").write(b"".join(refs))
open(out + ".ms.txt", "w").write("\n".join(f"{x:.3f}" for x in ms) + "\n")
a7 = struct.unpack_from("<7i", opened)
print(f"{rec}: N {a7[0]} H {a7[1]} hnode {a7[2]} nd {a7[3]} nsub {a7[4]} map_n {a7[5]}; {len(reqs)} plans of {len(reqs[0])} bytes")
