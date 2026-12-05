#!/usr/bin/env python3
"""
neon_golden.py — goldens for 06-zero-app-os/arm64 kernel.S milestone 4h
NEON inference-kernel numerical golden test.

kernel.S (after the m4f full-user-mode test + the timer-IRQ storm) exercises
the shared/arm64 math.o + matmul.o NEON kernels (ARMv8.0 baseline / Cortex-A72,
the Pi4 target) on self-contained synthesized vectors, comparing against the
constants hardcoded there.  Regenerate after any kernel/constant change:

    cd arm64 && python3 tests/neon_golden.py

All float goldens are IEEE-754 binary32 (numpy float32), matching the NEON f32
ops the kernels use: dot accumulates in f32; rmsnorm uses fsqrt + fdiv (both
correctly-rounded); quantize uses frintn (round-half-to-even) + clamp.
"""
import numpy as np, struct, math

def f32(v): return np.float32(v)
def bits(v): return "0x%08X" % struct.unpack("<I", struct.pack("<f", f32(v)))[0]

# --- T1: dot_f32_avx2(a, b, 8) --------------------------------------------
# Integer vectors; every partial product/sum < 2^24, so the f32 result is
# exact and independent of NEON's pairwise reduction order.
a = [1, 2, 3, 4, 5, 6, 7, 9]
b = [2, 3, 5, 7, 11, 13, 17, 19]
dot = sum(x * y for x, y in zip(a, b))
print("T1 dot_f32_avx2    = %d  (%s)   <- kernel.S 0x43ED0000" % (dot, bits(dot)))

# --- T2: rmsnorm_avx2(out, x, w, 16, eps=3.0) -----------------------------
# x = 16 x 1.0, w = 1..16  ->  mean(x^2)=1, +eps=4, fsqrt=2, inv_rms=0.5,
# out[i] = 0.5 * w[i].  f32-exact AND discriminates the eps term: dropping
# eps would give out[0]=1.0 (0x3F800000) instead of 0.5.
x = [1.0] * 16
w = [float(i + 1) for i in range(16)]
eps = 3.0
mean = sum(xi * xi for xi in x) / len(x)
inv = 1.0 / math.sqrt(mean + eps)
out = [x[i] * inv * w[i] for i in range(16)]
print("T2 rmsnorm out[0]  = %s  (%s)  <- 0x3F000000" % (out[0], bits(out[0])))
print("T2 rmsnorm out[15] = %s  (%s) <- 0x41000000" % (out[15], bits(out[15])))
print("   (eps dropped would be out[0]=1.0/0x3F800000, out[15]=16.0)")

# --- T3: quantize_x_q8_0(x, 32) -------------------------------------------
# max|x| = 8 -> scale = f32(8 * 1/127), inv = f32(127/8) = 15.875,
# q[i] = clamp(frintn(x[i]*inv), -127, 127).  kernel.S checks q8_xs[0]
# (scale) and q8_xq[0..3] packed little-endian.
C127 = f32(127.0)
C1PN127 = f32(0.007874015748031496)          # mm_c: 1/127
xq = [8, -4, 2, 1, 3, -5, 6, -7, 4, -3, 2, -1, 5, -6, 7, -8] + [1] * 16
maxabs = max(abs(v) for v in xq)
scale = f32(f32(maxabs) * C1PN127)
invq = f32(C127 / f32(maxabs))
def q(v): return max(-127, min(127, int(np.rint(float(f32(f32(v) * invq))))))
qs = [q(v) for v in xq]
packed = (qs[0] & 0xFF) | ((qs[1] & 0xFF) << 8) | ((qs[2] & 0xFF) << 16) | ((qs[3] & 0xFF) << 24)
print("T3 quant scale     = %s  (%s)  <- 0x3D810204" % (float(scale), bits(scale)))
print("T3 quant q[0..3]   = %s  packed LE 0x%08X  <- 0x1020C07F" % (qs[:4], packed))

# --- T4: matmul_q8_0_range(W, x-ignored, out, 32, 0, 2) ------------------
# The int8 linear-layer GEMV (completes the m4h kernel-layer verification).
# x max=127 -> quantize gives xs=f32(127*1/127)=1.0 exactly, xq=x.  W rows
# [1]*32 / [2]*32 with f32 scale 1.0.  Per block the kernel does f=ws*xs,
# scvtf(dot), acc+=dot_f*f; K=32 is one block so out[r]=f32(dot)*(ws*xs).
x4 = [127, 64, 32, 16, 8, 4, 2, 1] + [0] * 24
W4 = [[1] * 32, [2] * 32]
ws4 = [f32(1.0), f32(1.0)]
mx4 = max(abs(v) for v in x4)                       # 127
xs4 = f32(f32(mx4) * C1PN127)                       # f32(127 * 1/127) = 1.0
inv4 = f32(C127 / f32(mx4))                         # 127/127 = 1.0
xq4 = [max(-127, min(127, int(np.rint(float(f32(f32(v) * inv4)))))) for v in x4]
assert xq4 == x4, "max=127 -> xq must equal x"
for r in range(2):
    int_dot = sum(xq4[i] * W4[r][i] for i in range(32))
    out = f32(f32(int_dot) * f32(ws4[r] * xs4))
    print("T4 matmul out[%d]   = %s  (%s)   <- kernel.S" % (r, float(out), bits(out)))
