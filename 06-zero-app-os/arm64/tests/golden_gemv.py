#!/usr/bin/env python3
"""Golden values for the q8_0 GEMV primitives (06-zero-app-os/arm64, milestones 4m/4n).

Reproduces the .rodata test buffers + expected f32 results verified on qemu
cortex-a72.  All weight/activation scales are exact powers of 2, so the f32
accumulation is bit-exact (rule 2: golden via program, no mental math).

  4m  dot_q8_0_q8_0(W=t_dot_w, x=t_dot_x, nb32=2)             -> 206.0
  4n  dot_q8_0_q8_0_x2(W0=row0, W1=row1, x=t_dot_x, nb32=2)   -> (206.0, 332.0)
  4n  matvec_q8_0_slice(t_mv_w, t_dot_x, out, 0,4,2, add_res=0, nta=0)
                                                                   -> out=[206,332,128,143]

Run:  cd 06-zero-app-os/arm64 && python3 tests/golden_gemv.py
"""
import numpy as np, struct

def f32(v): return np.float32(v)
def bits(v): return "0x%08X" % struct.unpack("<I", struct.pack("<f", f32(v)))[0]
def f16le(v): return list(struct.pack("<e", np.float16(v)))

# x = t_dot_x (ActQ8_0, 2 blocks): blk0 int8=1 xs=1.0 ; blk1 int8=2 xs=2.0
Xb = [[1]*32, [2]*32]
xs = [1.0, 2.0]

def dot_row(wblk, ws):
    tot = f32(0.0)
    for b in range(2):
        d = sum(wblk[b][j] * Xb[b][j] for j in range(32))
        tot = f32(tot + f32(f32(d) * f32(ws[b]) * f32(xs[b])))
    return tot

# 4m t_dot_w: blk0 ws=1.0 (j%4)+1 ; blk1 ws=0.5 (j%3)+1
t_dot_w = [[(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]]
g4m = dot_row(t_dot_w, [1.0, 0.5])
print("4m dot_q8_0_q8_0(t_dot_w, t_dot_x) = %s %s" % (float(g4m), bits(g4m)))
assert bits(g4m) == "0x434E0000", bits(g4m)

# 4n t_mv_w: 4 BlockQ8_0 rows (row0 == t_dot_w); row_stride = nb32*34 = 68
ROWS = [
    ([1.0, 0.5],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([1.0, 1.0],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([2.0, 0.5],  [1] * 32, [1] * 32),
    ([1.0, 0.25], [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
]
goldens = [dot_row([w0, w1], ws) for ws, w0, w1 in ROWS]
EXP  = [206.0, 332.0, 128.0, 143.0]
EXPB = ["0x434E0000", "0x43A60000", "0x43000000", "0x430F0000"]
for g, e, eb in zip(goldens, EXP, EXPB):
    assert float(g) == e and bits(g) == eb, (float(g), e, bits(g), eb)
print("4n matvec out = [%s]" % ", ".join("%s(%s)" % (float(g), bits(g)) for g in goldens))
print("4n dot_x2(row0,row1) = (%s, %s)  == single dot per row" % (bits(goldens[0]), bits(goldens[1])))

# emit t_mv_w .rodata bytes (matches kernel.S)
def w_bytes(ws, w0, w1):
    out = []
    for b, w in enumerate([w0, w1]):
        out += f16le(ws[b]) + [w[j] & 0xFF for j in range(32)]
    return out
flat = []
for ws, w0, w1 in ROWS:
    flat += w_bytes(ws, w0, w1)
assert len(flat) == 272 and flat[0:2] == [0, 60]
print("GOLDEN_OK  t_mv_w (%d bytes, row0==t_dot_w):" % len(flat))
for i in range(0, len(flat), 16):
    print("    .byte " + ",".join(str(v) for v in flat[i:i+16]))
