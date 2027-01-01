#!/usr/bin/env python3
"""What the llama program writes at load, from traces of a synthetic Llama
file (tools/trace/synth_gguf.py), which cmp.py's launches do not show:

 - perm pairs: layer 4's attn_q and attn_k hold data, and attn_output and
   attn_v the same rows already in the kernels' order, so the four device
   copies must be equal two by two;
 - the RoPE table: cos and sin of position / (theta ^ (2i / 128) x
   rope_freqs[i]), computed here (binary64, rounded to binary32), in both
   engines. Short tables only (--max-seq 64): at large angles the last bits
   of two binary64 libraries can round to other floats.

usage: check_upload.py MODEL MAX_SEQ DENSE_TRACE OPS_TRACE
"""
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../tools/trace"))
import synth_gguf  # noqa: E402


def copies(trace):
    """(bytes, hash) of each DMA copy of a trace (trace_nvrm.asm's records)"""
    b, p, out = open(trace, "rb").read(), 0, []
    while p < len(b):
        if b[p:p + 1] == b"L":
            p += 1040
            continue
        x, n, h = struct.unpack_from("<QQQ", b, p + 8)
        if b[p:p + 1] == b"D":
            out.append((n, h))
        p += 32 + (4 * x if b[p:p + 1] == b"S" else 0)
    return out


def fnv(b):
    h = 0xcbf29ce484222325
    for (x,) in struct.iter_unpack("<Q", b):
        h = (h ^ x) * 0x100000001b3 & 0xffffffffffffffff
    return h


def main():
    model, n, dense, ops = sys.argv[1], int(sys.argv[2]), copies(sys.argv[3]), copies(sys.argv[4])
    c, hd = synth_gguf.MODELS[model][1], 128
    rows = [c["heads"] * hd, c["kv_heads"] * hd]
    # q, k, v, o of a layer whose v is Q4_K too: sizes a, b, b, a
    quads = [ops[i:i + 4] for i in range(len(ops) - 3)
             if ops[i][0] == ops[i + 3][0] and ops[i + 1][0] == ops[i + 2][0]
             and ops[i][0] * rows[1] == ops[i + 1][0] * rows[0] and ops[i][0] > 1 << 20]
    zero = max((q[0] for q in quads), key=[q[0] for q in quads].count)
    data = [q for q in quads if q[0] != zero or q[3] != zero]
    if len(data) != 1 or data[0][0] != data[0][3] or data[0][1] != data[0][2] or data[0][0] == zero:
        sys.exit("check_upload: %s: the q and k rows on the device are not in halves" % model)

    f = synth_gguf.rope_factors(c, hd) if "rope_factor" in c else [1.0] * (hd // 2)
    f = struct.unpack("<%df" % len(f), struct.pack("<%df" % len(f), *f))
    inv = [500000.0 ** (-2 * i / hd) / f[i] for i in range(hd // 2)]
    cos, sin = (struct.pack("<%df" % (n * hd // 2), *(t(p * v) for p in range(n) for v in inv))
                for t in (math.cos, math.sin))
    for name, got, want in (("asm-llm-gpu", dense[-1:], [cos + sin]), ("asm-llm-ops", ops[-2:], [cos, sin])):
        if got != [(len(w), fnv(w)) for w in want]:
            sys.exit("check_upload: %s: %s's RoPE table differs" % (model, name))
    print("%s: q and k rows in halves, the RoPE table as computed (%d positions%s)"
          % (model, n, ", rope_freqs.weight" if "rope_factor" in c else ""))


if __name__ == "__main__":
    main()
