#!/usr/bin/env python3
"""Golden for dequant_8blocks_q8_0_avx2 + dequant_emb_row (milestone 4r).

dequant_8blocks_q8_0_avx2(src, dst): 8 BlockQ8_0 blocks (34B each = f16 scale
+ 32 int8) -> 256 f32 (out[b*32+j] = f32(int8[b*32+j] * f32(scale_b))).
Data = t_gu_w's first 8 blocks (= rows 0-3 of the 8-row gate/up matrix, 2
blocks/row).  All scales are exact powers of 2 and int8 small, so every
product is exact f32 (rule 2: golden via program).

dequant_emb_row(st, token=0, dst, dim=256): Q8_0 path, nb256=dim>>8=1 ->
ONE dequant_8blocks(t_gu_w, dst) call, so its out == dequant_8blocks golden.

Run:  cd 06-zero-app-os/arm64 && python3 tests/golden_dequant.py
"""
import numpy as np, struct
def f32(v): return np.float32(v)
def bits(v): return "0x%08X" % struct.unpack("<I", struct.pack("<f", f32(v)))[0]

# t_gu_w rows 0-3 (from golden_gate_up.py): (scales, int8 blk0, int8 blk1)
ROWS = [
    ([1.0, 0.5],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([1.0, 1.0],  [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
    ([2.0, 0.5],  [1] * 32, [1] * 32),
    ([1.0, 0.25], [(j % 4) + 1 for j in range(32)], [(j % 3) + 1 for j in range(32)]),
]
# 8 blocks (rows 0-3, 2 blocks each) -> 256 f32
out = []
for ws, w0, w1 in ROWS:
    for b, w in enumerate([w0, w1]):
        s = f32(ws[b])
        for j in range(32):
            out.append(f32(f32(w[j]) * s))
assert len(out) == 256

# spot checks: block starts (out[b*32]) + a few interior values
SPOT = {0: 1.0, 1: 2.0, 31: 4.0,        # block0 scale1.0 (j%4)+1
        32: 0.5, 33: 1.0, 34: 1.5,      # block1 scale0.5 (j%3)+1
        64: 1.0, 96: 1.0,               # block2 (row1 blk0) scale1.0
        128: 2.0, 160: 0.5,             # block4 (row2 blk0) scale2.0*1, block5 0.5*1
        192: 1.0, 224: 0.25, 225: 0.5}  # block6 scale1.0, block7 (row3 blk1) scale0.25
for idx, exp in SPOT.items():
    got = out[idx]
    assert float(got) == exp, (idx, float(got), exp)
    print("out[%3d] = %-8s %s" % (idx, float(got), bits(got)))
print("GOLDEN_OK  dequant_8blocks(t_gu_w[:8 blocks]) = 256 f32, all exact")
print("  block scales: [1.0,0.5, 1.0,1.0, 2.0,0.5, 1.0,0.25]")
print("  out[0..3] = [%s]" % ", ".join(str(float(out[i])) for i in range(4)))
print("  out[253..255] = [%s]" % ", ".join(str(float(out[i])) for i in range(253, 256)))
