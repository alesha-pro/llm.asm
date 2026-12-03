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
    resid = (normed + o_out).astype(np.float32)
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

def rot(a, arr):
    for b in arr.tolist():
        a = (a + b) & 0xFFFFFFFF
        a = ((a << 3) | (a >> 29)) & 0xFFFFFFFF
    return a

qkv = stage2(out, f, u64, nrows=16)
s3 = stage3(out, f, u64)
g, u = stage4(out, f, u64)
o_out, resid = stage5(out, s3, f, u64)
print("h0=0x%08x normed=0x%08x qkv=0x%08x" % (rot(0, h0.view(np.uint8)), rot(0, out.view(np.uint8)), rot(0, qkv.view(np.uint8))))
print("qfull=0x%08x kfull=0x%08x vfull=0x%08x" % tuple(rot(0, a.view(np.uint8)) for a in s3))
print("gate=0x%08x up=0x%08x" % (rot(0, g.view(np.uint8)), rot(0, u.view(np.uint8))))
print("o_out=0x%08x resid=0x%08x" % (rot(0, o_out.view(np.uint8)), rot(0, resid.view(np.uint8))))
