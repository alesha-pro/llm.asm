#!/usr/bin/env python3
"""Reproduce the stage-1 rotsum goldens baked into kernel.S (offline, independent path).

    python3 stage1_golden.py <asmbin>
Expected for qwen3-0.6b-q8_0.asmbin v2:
    h0=0x93ab4931 normed=0xef01e12a
"""
import struct, sys, math
import numpy as np

f = open(sys.argv[1], "rb")
hdr = f.read(128)
ui = struct.unpack("<16I", hdr[:64])
u64 = struct.unpack("<8Q", hdr[64:128])
dim = ui[2]; eps = struct.unpack("<f", struct.pack("<I", ui[10]))[0]
off_embed, off_final = u64[1], u64[4]

f.seek(off_embed)
row = np.frombuffer(f.read(dim + (dim >> 4)), dtype=np.uint8)   # v2: fp16 scales
q = row[:dim].view(np.int8).astype(np.int32)
sc16 = row[dim:].view(np.float16).astype(np.float32)
h0 = np.empty(dim, dtype=np.float32)
for b in range(dim // 32):
    h0[b*32:(b+1)*32] = (q[b*32:(b+1)*32].astype(np.float32) * sc16[b].astype(np.float32)).astype(np.float32)

f.seek(off_final)
w = np.frombuffer(f.read(dim*4), dtype=np.float32).copy()

Vf = np.zeros((4,4), dtype=np.float32)   # 4 vec accumulators, fmla via f64 intermediates
for it in range(dim // 16):
    blk = h0[it*16:(it+1)*16].astype(np.float64)
    for k in range(4):
        Vf[k] = (Vf[k] + blk[k*4:(k+1)*4]*blk[k*4:(k+1)*4]).astype(np.float32)
W0 = (Vf[0]+Vf[1]).astype(np.float32); W1 = (Vf[2]+Vf[3]).astype(np.float32)
Q = (W0+W1).astype(np.float32)
tot = np.float32(np.float32(Q[0]+Q[1]) + np.float32(Q[2]+Q[3]))
mean = np.float32(tot / np.float32(1024.0))
root = np.float32(math.sqrt(float(np.float32(mean + eps))))
inv = np.float32(np.float32(1.0) / root)
out = ((h0 * inv) * w).astype(np.float32)

def _quant(normed):
    nb = len(normed) // 32
    xb = normed.reshape(nb, 32)
    amax = np.max(np.abs(xb), axis=1)
    xs = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
    xq = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int8)
    return xq, xs

def _mm_rows(xq, xs, wbase, nrows, K, f, rs):
    nb = K // 32
    out = np.empty(nrows, dtype=np.float32)
    for r in range(nrows):
        f.seek(wbase + r * rs)
        blk = f.read(rs)
        w = np.frombuffer(blk[:K], dtype=np.int8).astype(np.int32).reshape(nb, 32)
        ws16 = np.frombuffer(blk[K:], dtype=np.float16).astype(np.float32)
        dots = (w * xq.astype(np.int32)).sum(axis=1, dtype=np.int32)
        acc = np.float32(0.0)
        for b in range(nb):
            # kernel: sf = fmul(ws, xs) rounds once; fmla acc += dot*sf rounds once more
            sf = np.float32(np.float64(ws16[b]) * np.float64(xs[b]))
            acc = np.float32(np.float64(acc) + float(dots[b]) * float(sf))
        out[r] = acc
    return out

def stage2(normed, f, u64, nrows=16):
    xq, xs = _quant(normed)
    wq = u64[2] + 9216
    rs = len(normed) + (len(normed) >> 4)
    return _mm_rows(xq, xs, wq, nrows, len(normed), f, rs)

def stage4(normed, f, u64):
    """Full layer-0 gate/up projections (MLP input), same x as stage3."""
    xq, xs = _quant(normed)
    K = len(normed)
    rs = K + (K >> 4)
    # intra-layer layout verified arithmetically: the 4 norm vectors (9216 B) then
    # wq(2048x1088) wk(1024x1088) wv(1024x1088) wo(1024x2176) — all 64-aligned sums:
    # gate = 6693888, up = 10036224, down = 13378560; total = stride 16720896 EXACT.
    g = _mm_rows(xq, xs, u64[2] + 6693888, 3072, K, f, rs)
    u = _mm_rows(xq, xs, u64[2] + 10036224, 3072, K, f, rs)
    return g, u

# ---- bit-exact replication of fast_expf_avx2 (shared/arm64/math.S) ------------------
# pure elementwise f32 chains; fmls = fused (f64 intermediate, single f32 round).
_MC = dict(
    EXP_HI=np.float32(88.3762626647949), EXP_LO=np.float32(-87.3365447504000),
    LOG2E=np.float32(1.4426950408889634), LN2_HI=np.float32(0.693359375),
    LN2_LO=np.float32(-0.000212194440), C2=np.float32(0.5), C3=np.float32(0.1666666716337204),
    C4=np.float32(0.0416666679084301), C5=np.float32(0.008333333767950535),
    C6=np.float32(0.0013888889225199819), ONE=np.float32(1.0))
def _f32(x): return np.asarray(x, dtype=np.float32)
def _fma(a, b, c):  # a*b + c, single rounding (fmls semantics)
    return _f32(_f32(c).astype(np.float64) + a.astype(np.float64) * b.astype(np.float64))
def _fast_expf(x):
    ge = _f32(np.where(x >= _MC["EXP_LO"], 0xFFFFFFFF, 0)).view(np.uint32).astype(bool)
    t = _f32(np.maximum(x, _MC["EXP_LO"]))
    t = _f32(np.minimum(t, _MC["EXP_HI"]))
    y = _f32(t * _MC["LOG2E"])
    n = _f32(np.rint(y.astype(np.float64)).astype(np.float32))   # frintn: RNE
    k = n.astype(np.int32)
    r = _f32(t.astype(np.float64) - n.astype(np.float64) * _MC["LN2_HI"].astype(np.float64))
    r = _f32(r.astype(np.float64) - n.astype(np.float64) * _MC["LN2_LO"].astype(np.float64))
    p = _f32(_MC["C6"] * r + _MC["C5"])
    p = _f32(p * r + _MC["C4"])
    p = _f32(p * r + _MC["C3"])
    p = _f32(p * r + _MC["C2"])
    p = _f32(p * r + _MC["ONE"])
    # NOTE the asm's final fadd is v3,v3,v4 and v4 STILL HOLDS F_ONE (register
    # reuse — I_127 is only broadcast AFTER this): p = p·r + 1.0, not +r.
    p = _f32(p * r + _MC["ONE"])
    sc = ((k + 127) << 23).astype(np.uint32).view(np.float32)
    res = _f32(p * sc)
    return _f32(np.where(ge, res, np.float32(0.0)))   # final AND with pre-clip mask
def _silu_mul(gate, up):
    x = gate
    e = _fast_expf(-np.abs(x).astype(np.float64).astype(np.float32))
    num = _f32(np.where(x < 0, e, np.float32(1.0)))
    den = _f32(e + np.float32(1.0))
    y = _f32(x * num) / den                  # fdiv f32
    return _f32(y * up)

def stage5(normed, s3, f, u64):
    """Causal attention at pos 0: single-key softmax = 1.0 -> att is a pure
    gather of v by gqa head map (kv = head // 2); then o_proj (K=2048 rows of
    wo, intra-layer 4465664, row stride 2176) and the residual add."""
    q_all, k_all, v = s3
    att = np.empty(2048, dtype=np.float32)
    for h in range(16):
        att[h*128:(h+1)*128] = v[(h//2)*128:(h//2+1)*128]
    xq, xs = _quant(att)
    o_out = _mm_rows(xq, xs, u64[2] + 4465664, 1024, 2048, f, 2048 + 128)
    resid = None   # corrected in stage6 below (true residual is over h0, not normed)
    return o_out, resid

def stage3(normed, f, u64):
    """Full layer-0 q/k/v projections (2048 + 1024 + 1024 rows)."""
    xq, xs = _quant(normed)
    K = len(normed)
    rs = K + (K >> 4)
    wq = u64[2] + 9216
    q = _mm_rows(xq, xs, wq, 2048, K, f, rs)
    k = _mm_rows(xq, xs, wq + 2048 * rs, 1024, K, f, rs)
    v = _mm_rows(xq, xs, wq + 2048 * rs + 1024 * rs, 1024, K, f, rs)
    return q, k, v

def _rmsnorm(x, w, eps, dim):
    Vf = np.zeros((4, 4), dtype=np.float32)
    for it in range(dim // 16):
        blk = x[it*16:(it+1)*16].astype(np.float64)
        for kk in range(4):
            Vf[kk] = (Vf[kk] + blk[kk*4:(kk+1)*4] * blk[kk*4:(kk+1)*4]).astype(np.float32)
    W0 = (Vf[0] + Vf[1]).astype(np.float32); W1 = (Vf[2] + Vf[3]).astype(np.float32)
    Q = (W0 + W1).astype(np.float32)
    tot = np.float32(np.float32(Q[0]+Q[1]) + np.float32(Q[2]+Q[3]))
    s = np.float32(np.float32(tot / np.float32(float(dim))) + eps)
    inv = np.float32(np.float32(1.0) / np.float32(math.sqrt(float(s))))
    return ((x * inv) * w).astype(np.float32)

def rot(a, arr):
    for b in arr.tolist():
        a = (a + b) & 0xFFFFFFFF
        a = ((a << 3) | (a >> 29)) & 0xFFFFFFFF
    return a

qkv = stage2(out, f, u64, nrows=16)
s3 = stage3(out, f, u64)
g, u = stage4(out, f, u64)
o_out, _ = stage5(out, s3, f, u64)
h1 = (h0 + o_out).astype(np.float32)                      # true residual over h0
f2 = open("/home/sui/llm-a64/qwen3-0.6b-q8_0.asmbin", "rb")
f2.seek(u64[2] + 5120)                                    # post-attention norm (4th norm: 4096+512+512)
w_post = np.frombuffer(f2.read(dim*4), dtype=np.float32).copy(); f2.close()
h1n = _rmsnorm(h1, w_post, eps, dim)
K = dim; rs = K + (K >> 4)
f3 = open("/home/sui/llm-a64/qwen3-0.6b-q8_0.asmbin", "rb")
xq2, xs2 = _quant(h1n)
g2 = _mm_rows(xq2, xs2, u64[2] + 6693888, 3072, K, f3, rs)
u2 = _mm_rows(xq2, xs2, u64[2] + 10036224, 3072, K, f3, rs)
sl = _silu_mul(g2, u2)                                    # silu_mul writes gate in place
xq3, xs3 = _quant(sl)
down = _mm_rows(xq3, xs3, u64[2] + 13378560, 1024, 3072, f3, 3072 + 192)
h2 = (h1 + down).astype(np.float32)
f3.close()
print("h1=0x%08x h1n=0x%08x sl=0x%08x down=0x%08x h2=0x%08x" % (
    rot(0, h1.view(np.uint8)), rot(0, h1n.view(np.uint8)), rot(0, sl.view(np.uint8)),
    rot(0, down.view(np.uint8)), rot(0, h2.view(np.uint8))))
print("h0=0x%08x normed=0x%08x qkv=0x%08x" % (rot(0, h0.view(np.uint8)), rot(0, out.view(np.uint8)), rot(0, qkv.view(np.uint8))))
print("qfull=0x%08x kfull=0x%08x vfull=0x%08x" % tuple(rot(0, a.view(np.uint8)) for a in s3))
print("gate=0x%08x up=0x%08x" % (rot(0, g.view(np.uint8)), rot(0, u.view(np.uint8))))

