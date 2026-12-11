"""frames_replay.py wire REC.frames OUT.wire: the recorded calls (gmpc_k3_server.py --record) as gmpc_serve's request
stream (u32 'GSR1', seq, op, n, payload each; handles as recorded, so the replay must start on a fresh gmpc_serve), for
`gmpc_serve < OUT.wire > REPLY.wire` on the board.
frames_replay.py ref REPLY.wire PREFIX: the PLAN replies' nodes | u0 -> PREFIX.ref.bin (the walker's NAME.all layout) and
their board ms -> PREFIX.ms.txt; K from the recorded PREFIX.open.bin."""
import struct, sys

if sys.argv[1] == "wire":
    b, out, o, seq = open(sys.argv[2], "rb").read(), [], 0, 0
    while o < len(b):
        op, n = struct.unpack_from("<2I", b, o); o += 8
        pay = b[o:o + n]; o += n
        st, m = struct.unpack_from("<iI", b, o); o += 8 + m
        seq += 1
        out.append(struct.pack("<4I", 0x31525347, seq, op, n) + pay)
    open(sys.argv[3], "wb").write(b"".join(out))
    print(f"{seq} requests -> {sys.argv[3]}")
else:
    b, pre = open(sys.argv[2], "rb").read(), sys.argv[3]
    K = (struct.unpack_from("<7i", open(pre + ".open.bin", "rb").read())[2] + 1) * 12
    o, refs, ms = 0, [], []
    while o < len(b):
        mg, seq, op, st, n = struct.unpack_from("<3IiI", b, o); o += 20
        rep = b[o:o + n]; o += n
        assert mg == 0x31415347 and st == 0, (hex(mg), st)
        if op == 3:
            refs.append(rep[:4 * (K + 12)]); ms.append(struct.unpack_from("<d", rep, 4 * (K + 16))[0])
    open(pre + ".ref.bin", "wb").write(b"".join(refs))
    open(pre + ".ms.txt", "w").write("\n".join(f"{x:.3f}" for x in ms) + "\n")
    print(f"{len(refs)} plan replies -> {pre}.ref.bin")
