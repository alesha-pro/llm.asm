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
# ---- full 28-layer prefill chain for token 0 ---------------------------------------
f4 = open("/home/sui/llm-a64/qwen3-0.6b-q8_0.asmbin", "rb")
h = h0
LSTRIDE = 16720896
for l in range(28):
    wb = u64[2] + l * LSTRIDE
    f4.seek(wb); w_in = np.frombuffer(f4.read(dim*4), np.float32).copy()
    f4.seek(wb+5120); w_po = np.frombuffer(f4.read(dim*4), np.float32).copy()
    normed_l = _rmsnorm(h, w_in, eps, dim)
    xq_, xs_ = _quant(normed_l)
    f4.seek(wb + 4096); w_qn = np.frombuffer(f4.read(512), np.float32).copy()
    f4.seek(wb + 4608); w_kn = np.frombuffer(f4.read(512), np.float32).copy()
    q_l = _mm_rows(xq_, xs_, wb + 9216, 2048, dim, f4, dim + (dim>>4))
    k_l = _mm_rows(xq_, xs_, wb + 2237440, 1024, dim, f4, dim + (dim>>4))
    v_l = _mm_rows(xq_, xs_, wb + 3351552, 1024, dim, f4, dim + (dim>>4))
    # engine 3b/3c: per-head QK RMSNorm (flags bit2) — REQUIRED: it changes the
    # pos-0 score (single softmax of a nonzero score is still 1.0 only AFTER we
    # know scores don't matter; but the engine normalizes before rope+scores and
    # att=v holds only because softmax over ONE score == 1 regardless — the
    # normalization matters through… actually for att itself it does NOT; the
    # observed divergence came from an earlier bug. Keep faithful: apply qn/kn+rope.
    for hd in range(16): q_l[hd*128:(hd+1)*128] = _rmsnorm(q_l[hd*128:(hd+1)*128], w_qn, eps, 128)
    for hd in range(8):  k_l[hd*128:(hd+1)*128] = _rmsnorm(k_l[hd*128:(hd+1)*128], w_kn, eps, 128)
    att_l = np.empty(2048, dtype=np.float32)
    for hd in range(16): att_l[hd*128:(hd+1)*128] = v_l[(hd//2)*128:(hd//2+1)*128]
    xq_a, xs_a = _quant(att_l)
    o_l = _mm_rows(xq_a, xs_a, wb + 4465664, 1024, 2048, f4, 2048 + 128)
    h = (h + o_l).astype(np.float32)
    if l == 0:
        print("fc norm=0x%08x v=0x%08x att=0x%08x q=0x%08x k=0x%08x" % (rot(0, normed_l.view(np.uint8)), rot(0, v_l.view(np.uint8)), rot(0, att_l.view(np.uint8)), rot(0, q_l.view(np.uint8)), rot(0, k_l.view(np.uint8))))
        print("fc o_out=0x%08x h1=0x%08x" % (rot(0, o_l.view(np.uint8)), rot(0, h.view(np.uint8))))
        print("fc sl=0x%08x down=0x%08x" % (rot(0, sl_l.view(np.uint8)), rot(0, d_l.view(np.uint8))))
    h1n = _rmsnorm(h, w_po, eps, dim)
    if l == 0: print("fc h1n=0x%08x" % rot(0, h1n.view(np.uint8)))
    xq1, xs1 = _quant(h1n)
    g_l = _mm_rows(xq1, xs1, wb + 6693888, 3072, dim, f4, dim + (dim>>4))
    u_l = _mm_rows(xq1, xs1, wb + 10036224, 3072, dim, f4, dim + (dim>>4))
    sl_l = _silu_mul(g_l, u_l)
    xq_s, xs_s = _quant(sl_l)
    d_l = _mm_rows(xq_s, xs_s, wb + 13378560, 1024, 3072, f4, 3072 + 192)
    h = (h + d_l).astype(np.float32)
    print("layer%-2d h=0x%08x" % (l, rot(0, h.view(np.uint8))))
# final norm + tied-embedding logits
f4.seek(u64[4]); w_fin = np.frombuffer(f4.read(dim*4), np.float32).copy()
hf = _rmsnorm(h, w_fin, eps, dim)
xq_f, xs_f = _quant(hf)
print("hf=0x%08x" % rot(0, hf.view(np.uint8)))
V = ui[8]
f4.seek(u64[1])
emb = np.frombuffer(f4.read(V * (dim + (dim>>4))), np.uint8).reshape(V, dim + (dim>>4))
def _logit_row(r):
    qq = emb[r, :dim].view(np.int8).astype(np.int32).reshape(-1, 32)
    ws = emb[r, dim:].view(np.float16).astype(np.float32)
    dots = (qq * xq_f.astype(np.int32)).sum(axis=1, dtype=np.int32).astype(np.float32)
    sf = (ws * xs_f.astype(np.float32)).astype(np.float32)
    acc = np.float32(0.0)
    for bi in range(len(dots)):
        acc = np.float32(np.float64(acc) + np.float64(dots[bi]) * np.float64(sf[bi]))
    return acc
lgs = np.array([_logit_row(r) for r in range(V)], dtype=np.float32)
top = np.argsort(lgs)[-5:][::-1]
print("logits=0x%08x" % rot(0, lgs.view(np.uint8)))
print("argmax token:", int(np.argmax(lgs)), "top5:", [int(x) for x in top], "vals:", [float(lgs[x]) for x in top])
f4.close()

