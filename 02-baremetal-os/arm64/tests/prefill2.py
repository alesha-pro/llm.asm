#!/usr/bin/env python3
"""Reproduce the stage-1 rotsum goldens baked into kernel.S (offline, independent path).

    python3 stage1_golden.py <asmbin>
Expected for qwen3-0.6b-q8_0.asmbin v2:
    h0=0x93ab4931 normed=0xef01e12a
"""
import struct, sys, math
import numpy as np
_MC = dict(
    EXP_HI=np.float32(88.3762626647949), EXP_LO=np.float32(-87.3365447504000),
    LOG2E=np.float32(1.4426950408889634), LN2_HI=np.float32(0.693359375),
    LN2_LO=np.float32(-0.000212194440), C2=np.float32(0.5), C3=np.float32(0.1666666716337204),
    C4=np.float32(0.0416666679084301), C5=np.float32(0.008333333767950535),
    C6=np.float32(0.0013888889225199819), ONE=np.float32(1.0))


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


import struct, sys
theta = struct.unpack("<f", hdr[44:48])[0] if False else __import__("struct").unpack("<f", bytes(hdr[44:48]))[0]
hidden = ui[3]
emb_stride = dim + (dim >> 4)
LSTRIDE = 16720896


# ---- multi-token prefill reference (stage 8 goldens) -------------------------------
# Same bit semantics as the kernel; adds: KV cache, real rope at pos>0, general
# GQA attention (scores/softmax), matching the kernel implementations:
#   scores     : dot_f32_avx2 replica (2x4-lane accum, tree reduce) then ONE fmul scale
#   rope       : fmul then fmls/fmla (fused) per lane
#   softmax    : scalar max; exp via fast_expf replica (scalar path); sum in input
#                order; inv = 1.0f/sum by DIVISION; per-element fmul
#   att        : per head, acc=0; per position: acc = fma(prob, v_row, acc) elementwise
import math
NHEADS, NKV, HD = ui[5], ui[6], ui[7]
INV_SQRT = np.float32(1.0) / np.float32(math.sqrt(HD))   # engine: fmul by precomputed 1/sqrt(hd)? CHECK vs kernel: kernel uses FMUL with this constant

def _dot_f32(a, bb):
    n = len(a); assert n % 8 == 0
    V0 = np.zeros(4, np.float32); V1 = np.zeros(4, np.float32)
    for it in range(n // 8):
        for j in range(4):
            V0[j] = _fma(np.float32(a[it*8+j]), np.float32(bb[it*8+j]), V0[j])
            V1[j] = _fma(np.float32(a[it*8+4+j]), np.float32(bb[it*8+4+j]), V1[j])
    w = V0 + V1   # fadd v0,v0,v1
    return np.float32(np.float32(np.float32(w[0]) + np.float32(w[1])) + np.float32(np.float32(w[2]) + np.float32(w[3])))

# rope: v4 = fmul then fmls → v4 = fl(lo*ci) then fma(-hi, s, t) i.e. t - hi*s fused
def _fma(a, b, c):
    import struct
    r = math.fma(float(np.float32(a)), float(np.float32(b)), float(np.float32(c)))
    return np.float32(r)

def rope_apply(vec, cos, sin):
    h, d = vec.shape; half = d // 2
    out = vec.copy().astype(np.float32)
    for hh in range(h):
        for i in range(half):
            lo = np.float32(vec[hh, i]); hi = np.float32(vec[hh, i + half])
            c = np.float32(cos[i]); s = np.float32(sin[i])
            out[hh, i]        = _fma(hi, -s, np.float32(lo * c))   # fmul then fmls
            out[hh, i + half] = _fma(lo,  s, np.float32(hi * c))   # fmul then fmla
    return out

def softmax2(sc):
    n = len(sc); mx = np.float32(sc[0])
    for i in range(1, n): mx = np.float32(max(float(mx), float(sc[i])))
    tot = np.float32(0.0)
    for i in range(n):
        e = _fast_expf_scalar(np.float32(sc[i]) - mx); sc[i] = e; tot = np.float32(tot + e)
    inv = np.float32(1.0) / tot        # fdiv f32
    for i in range(n): sc[i] = np.float32(sc[i] * inv)
    return sc

def _fast_expf_scalar(v):
    return _fast_expf(np.array([v], np.float32))[0]


import json as _json
MCD = _json.loads('''{"ONE":1,"HALF":0.5,"SQRT2":1.4142135623730951,"LN2":0.6931471805599453,"LOG2E":1.4426950408889634,"ELN2_HI":0.6931471805599453,"ELN2_LO":0,"INV_PIO2":0.6366197723675814,"PIO2_HI":1.5707963267341256,"PIO2_LO":6.077100506506192e-11,"SIN_S1":-0.16666666666666666,"SIN_S2":0.008333333333333333,"SIN_S3":-0.0001984126984126984,"SIN_S4":0.00000275573192239859,"SIN_S5":-2.505210838544e-8,"COS_C1":-0.5,"COS_C2":0.041666666666666664,"COS_C3":-0.001388888888888889,"COS_C4":0.0000248015873015873,"COS_C5":-2.7557319223986e-7}''')
def _fsc_d(x):
    """fast_sincos_f64 replica — bit-exact vs shared/arm64/math.S (frintn RNE,
    two fused Cody-Waite steps, Horner with fmadd, quadrant fixups)."""
    import math as _m
    n = round(x * MCD["INV_PIO2"])                      # frintn (banker's)
    r = _m.fma(n, -MCD["PIO2_HI"], x)                   # fnmsub 1
    r = _m.fma(n, -MCD["PIO2_LO"], r)                   # fnmsub 2
    r2 = r * r
    ps = MCD["SIN_S5"]
    for c in ("SIN_S4","SIN_S3","SIN_S2","SIN_S1","ONE"):
        ps = _m.fma(ps, r2, MCD[c])
    sinr = ps * r
    pc = MCD["COS_C5"]
    for c in ("COS_C4","COS_C3","COS_C2","COS_C1","ONE"):
        pc = _m.fma(pc, r2, MCD[c])
    cosr = pc
    q = int(n) & 3
    if q == 0: return sinr, cosr
    if q == 1: return cosr, -sinr
    if q == 2: return -sinr, -cosr
    return -cosr, sinr

def inv_freq():
    # kernel k_invf is a FLOAT64 table (init_rope_freqs stores f64; compute_rope_cs
    # reads it with ldr d / lsl #3). The f32-rounding hypothesis was checked and
    # rejected against the kernel's own table; keep full f64.
    invf = np.empty(HD // 2, np.float64)
    for j in range(HD // 2):
        invf[j] = theta ** (-(2.0 * j) / HD)
    return invf
INVF = inv_freq()
def rope_cs(pos):
    cosv = np.empty(HD // 2, np.float32); sinv = np.empty(HD // 2, np.float32)
    for j in range(HD // 2):
        ang = float(INVF[j]) * float(pos)               # kernel: scvtf d(pos) fmul d(inv) — BOTH f64, no
        s64, c64 = _fsc_d(ang)                          # f32 rounding of the angle (pos>0 differs by 1 ulp
                                                      # in ~35% of table entries otherwise)
        cosv[j] = np.float32(c64); sinv[j] = np.float32(s64)
    return cosv, sinv

TOKS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 872]
T = len(TOKS)
kcache = {l: np.zeros((T, NKV * HD), np.float32) for l in range(28)}
vcache = {l: np.zeros((T, NKV * HD), np.float32) for l in range(28)}
CS = [rope_cs(p) for p in range(T)]
for t, tok in enumerate(TOKS):
    f.seek(u64[1] + tok * emb_stride)
    row = np.frombuffer(f.read(dim + (dim >> 4)), np.uint8)
    q8 = row[:dim].view(np.int8).astype(np.int32); sc = row[dim:].view(np.float16).astype(np.float32)
    h = ((q8.astype(np.float32).reshape(-1, 32) * sc[:, None]).astype(np.float32).reshape(dim)).copy()
    if t == 0 and rot(0, h.view(np.uint8)) != 0x93ab4931: print("h0 got 0x%08x  head" % rot(0, h.view(np.uint8)), h[:4], np.__version__); raise SystemExit("embed mismatch")
    for l in range(28):
        wb = u64[2] + l * LSTRIDE
        f.seek(wb); w_in = np.frombuffer(f.read(dim*4), np.float32).copy()
        f.seek(wb+5120); w_po = np.frombuffer(f.read(dim*4), np.float32).copy()
        f.seek(wb + 4096); w_qn = np.frombuffer(f.read(512), np.float32).copy()
        f.seek(wb + 4608); w_kn = np.frombuffer(f.read(512), np.float32).copy()
        normed = _rmsnorm(h, w_in, eps, dim)
        xq_, xs_ = _quant(normed)
        q_l = _mm_rows(xq_, xs_, wb + 9216, NHEADS*HD, dim, f, dim + (dim>>4)).reshape(NHEADS, HD)
        k_l = _mm_rows(xq_, xs_, wb + 2237440, NKV*HD, dim, f, dim + (dim>>4)).reshape(NKV, HD)
        v_l = _mm_rows(xq_, xs_, wb + 3351552, NKV*HD, dim, f, dim + (dim>>4)).reshape(NKV, HD)
        for hh in range(NHEADS):
            q_l[hh] = _rmsnorm(q_l[hh], w_qn, eps, HD)
        for hh in range(NKV):
            k_l[hh] = _rmsnorm(k_l[hh], w_kn, eps, HD)
        if t > 0:
            c_, s_ = CS[t]
            q_l = rope_apply(q_l, c_, s_); k_l = rope_apply(k_l, c_, s_)
        kcache[l][t] = k_l.reshape(-1); vcache[l][t] = v_l.reshape(-1)
        # GQA scores/softmax/att
        att = np.empty(NHEADS * HD, np.float32)
        for hh in range(NHEADS):
            kv = hh // (NHEADS // NKV)
            sc_ = np.empty(t + 1, np.float32)
            for p in range(t + 1):
                kr = kcache[l][p].reshape(NKV, HD)[kv]
                sc_[p] = np.float32(_dot_f32(q_l[hh], kr) * INV_SQRT)
            pr = softmax2(sc_)
            acc = np.zeros(HD, np.float32)
            for p in range(t + 1):
                vr = vcache[l][p].reshape(NKV, HD)[kv]
                acc = np.array([_fma(pr[p], vr[j], acc[j]) for j in range(HD)], np.float32)
            att[hh*HD:(hh+1)*HD] = acc
        if t == 1 and l == 0:
            print("p1l0 vfull=0x%08x qfull=0x%08x kfull=0x%08x att=0x%08x" % tuple(
                rot(0, x.view(np.uint8)) for x in (v_l.reshape(-1), q_l.reshape(-1), k_l.reshape(-1), att)))
        oq_, os_ = _quant(att)
        o_l = _mm_rows(oq_, os_, wb + 4465664, dim, NHEADS*HD, f, NHEADS*HD + (NHEADS*HD>>4))
        h = h + o_l
        h1n = _rmsnorm(h, w_po, eps, dim)
        gq_, gs_ = _quant(h1n)
        g = _mm_rows(gq_, gs_, wb + 6693888, hidden, dim, f, dim + (dim>>4))
        u = _mm_rows(gq_, gs_, wb + 10036224, hidden, dim, f, dim + (dim>>4))
        sl = _silu_mul(g, u)
        dq_, ds_ = _quant(sl)
        dl = _mm_rows(dq_, ds_, wb + 13378560, dim, hidden, f, hidden + (hidden>>4))
        h = h + dl
        print("layer %d tok %d h=0x%08x" % (l, t, rot(0, h.view(np.uint8))))
    if t == 1:
        f.seek(u64[4]); w_fin = np.frombuffer(f.read(dim*4), np.float32).copy()
        hf = _rmsnorm(h, w_fin, eps, dim)
        print("tok1 hf=0x%08x" % rot(0, hf.view(np.uint8)))
        V = ui[8]
        f.seek(off_embed)
        emb = np.frombuffer(f.read(V * (dim + (dim >> 4))), np.uint8).reshape(V, dim + (dim >> 4))
        hq_, hs_ = _quant(hf)
        def _logit_row(r):
            qq = emb[r, :dim].view(np.int8).astype(np.int32).reshape(-1, 32)
            ws = emb[r, dim:].view(np.float16).astype(np.float32)
            dots = (qq * hq_.astype(np.int32)).sum(axis=1, dtype=np.int32).astype(np.float32)
            sf = (ws * hs_.astype(np.float32)).astype(np.float32)
            acc = np.float32(0.0)
            for bi in range(len(dots)):
                acc = np.float32(np.float64(acc) + np.float64(dots[bi]) * np.float64(sf[bi]))
            return acc
        lg = np.array([_logit_row(r) for r in range(0, 64)], np.float32)
        best = int(np.argmax(lg)); 
        print("tok1 first64 argmax-in-row:", best, "val", lg[best])
        print("tok1 logits64=0x%08x" % rot(0, lg.view(np.uint8)))
        break
