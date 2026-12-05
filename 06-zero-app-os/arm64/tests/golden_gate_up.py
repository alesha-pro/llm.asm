#!/usr/bin/env python3
"""Golden for decode_gate_up_worker (milestone 4q): SwiGLU MLP gate/up.

8-row t_gu_w = t_mv_w's 4 rows repeated twice (dots [206,332,128,143] x2).
w_gate = w_up = t_gu_w, so gate_r = up_r = d_r and HB[r] = silu(d_r)*d_r.
For d_r > ~104, exp(-d_r) underflows f32 to 0 -> fast_expf masks it to 0 ->
silu(d)=d*1/(1+0)=d exactly -> HB[r] = d_r^2 (exact f32, integers < 2^24).
numpy f32 reproduces both the silu formula and the saturation (rule 2).

Run:  cd 06-zero-app-os/arm64 && python3 tests/golden_gate_up.py
"""
import numpy as np, struct
def f32(v): return np.float32(v)
def bits(v): return "0x%08X" % struct.unpack("<I", struct.pack("<f", f32(v)))[0]
def f16le(v): return list(struct.pack("<e", np.float16(v)))

Xb = [[1]*32, [2]*32]; xs = [1.0, 2.0]
def dot_row(wblk, ws):
    tot = f32(0.0)
    for b in range(2):
        d = sum(wblk[b][j] * Xb[b][j] for j in range(32))
        tot = f32(tot + f32(f32(d) * f32(ws[b]) * f32(xs[b])))
    return tot

ROWS = [
    ([1.0, 0.5],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([1.0, 1.0],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([2.0, 0.5],  [1] * 32, [1] * 32),
    ([1.0, 0.25], [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
]
GHOST = ROWS + ROWS   # 8 rows: t_mv_w repeated (FFN_DIM=8)
d = [dot_row([w0, w1], ws) for ws, w0, w1 in GHOST]
print("dots d_r =", [float(x) for x in d])

def silu_f32(x):
    x = f32(x)
    e = f32(np.exp(f32(-abs(x))))          # fast_expf masks low inputs to 0
    num = e if x < 0 else f32(1.0)
    return f32(f32(x * num) / f32(f32(1.0) + e))

hb = [f32(f32(silu_f32(d[i])) * d[i]) for i in range(8)]
sq = [f32(f32(d[i]) * d[i]) for i in range(8)]
for i in range(8):
    assert float(hb[i]) == float(sq[i]), (i, float(hb[i]), float(sq[i]))   # saturation: silu(d)=d
    assert d[i] > f32(104.0), (i, float(d[i]))                              # all underflow exp
print("HB[r] = silu(d)*d = d^2 (saturation) for all 8 rows:")
for i in range(8):
    print("  HB[%d] = %s  %s" % (i, float(hb[i]), bits(hb[i])))

def w_bytes(ws, w0, w1):
    out = []
    for b, w in enumerate([w0, w1]):
        out += f16le(ws[b]) + [w[j] & 0xFF for j in range(32)]
    return out
flat = []
for ws, w0, w1 in GHOST:
    flat += w_bytes(ws, w0, w1)
assert len(flat) == 8 * 68, len(flat)
assert flat[0:2] == [0, 60] and flat[68:70] == flat[0:2]   # row4 == row0
print("GOLDEN_OK  t_gu_w (%d bytes = 8 rows x 68, rows4-7 == rows0-3)" % len(flat))
for i in range(0, len(flat), 16):
    print("    .byte " + ",".join(str(v) for v in flat[i:i+16]))
