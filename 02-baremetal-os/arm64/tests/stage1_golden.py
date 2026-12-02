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

def stage2(normed, f, u64):
    """Quantize stage-1 output (kernel semantics: xs=amax/127 via *(1/127),
    inv=127/amax, RNE, clamp), matmul layer-0 q_proj rows 0..15."""
    nb = len(normed) // 32
    xb = normed.reshape(nb, 32)
    amax = np.max(np.abs(xb), axis=1)
    xs = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
    xq = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int8)
    off_layers, layer_stride = u64[2], u64[3]
    f.seek(off_layers + 9216)                     # layer0 wq (4 norm vectors first)
    rs = len(normed) + (len(normed) >> 4)          # K + K/16 bytes (v2 fp16 scales)
    out = np.empty(16, dtype=np.float32)
    for r in range(16):
        blk = f.read(rs)
        w = np.frombuffer(blk[:len(normed)], dtype=np.int8).astype(np.int32).reshape(nb, 32)
        ws16 = np.frombuffer(blk[len(normed):], dtype=np.float16).astype(np.float32)
        dots = (w * xq.astype(np.int32)).sum(axis=1, dtype=np.int32)
        acc = np.float32(0.0)
        for b in range(nb):
            # kernel: sf = fmul(ws, xs) rounds once; fmla acc += dot*sf rounds once more
            sf = np.float32(np.float64(ws16[b]) * np.float64(xs[b]))
            acc = np.float32(np.float64(acc) + float(dots[b]) * float(sf))
        out[r] = acc
    return out

def rot(a, arr):
    for b in arr.tolist():
        a = (a + b) & 0xFFFFFFFF
        a = ((a << 3) | (a >> 29)) & 0xFFFFFFFF
    return a

qkv = stage2(out, f, u64)
print("h0=0x%08x normed=0x%08x qkv=0x%08x" % (rot(0, h0.view(np.uint8)), rot(0, out.view(np.uint8)), rot(0, qkv.view(np.uint8))))
