#!/usr/bin/env python3
"""golden_forward.py - transformer_forward e2e golden (milestone 6, round 88).

Synthetic MiniCPM5-shaped model, runtime-filled weights (kernel.S m6 fills the
same tensors with the same formula):
    DIM=2048  N_LAYERS=1  FFN_DIM=256  N_HEADS=16  N_KV_HEADS=2  HEAD_DIM=128
    VOCAB=64  RMS_EPS=1e-5  ROPE_THETA=10000  token=7  pos=0  compute_logits=1
Geometry is forced by the ARM64 attention core: flash_attn_8heads_range wants
8 q-heads x head_dim=128 per kv-head group and decode_attn_splitk_worker's
single-thread path does kvh=0,1 -> 16 q heads / 2 kv heads / hd 128 / dim 2048.

Bit-exact f32 semantics reproduced from the ARM64 code:
  * NEON FMLA/FMLS = FUSED (single rounding) - verified on QEMU cortex-a72
    with the discriminating triple a=b=0x3E000008 c=0x3F000000 (build/fmla_micro:
    fused 0x3F040001 vs unfused 0x3F040000).  fma32() = f32(math.fma(a,b,c))
    with a per-call Fraction exactness assertion (f64 intermediate exact =>
    the f64->f32 round is the only f32 rounding = hardware FPMulAdd).
  * fmul+fadd sequences (fast_expf poly, dot block scale, GEMV acc) are NOT
    fused - two roundings, replicated op by op.
  * rmsnorm reduction: 4 lane accumulators (fmla, 16-elem iteration), then
    v1+=v2, v3+=v4, v1+=v3 (plain fadd), faddp fold, s[0]+s[1]; mean=fdiv,
    var=+eps, fsqrt, inv=1.0/var; out=(x*inv)*w (two fmuls).
  * dot_f32_avx2: 2 accumulators over 8-elem groups (fmla), fold as rmsnorm.
  * quantize_row_q8_0: amax=fmax chain (exact), scale=amax*C1PN127 (fmul),
    inv=127/amax (fdiv, 0 if amax<=0), q=clamp(frintn RNE, -127, 127);
    ActQ8_0 block = 32 int8 + f32 scale @[32], 64B stride.
  * dot_q8_0_q8_0: per block bs=h2f(ws)*xs (fmul), acc += f32(intdot)*bs
    (scvtf exact <2^24, fmul, fadd), sequential per block.
  * KV cache: f32->f16 RNE (fcvt h,s == struct '<e', m4y golden) -> f32 exact.
  * fast_expf: mc_f polynomial; frintn RNE; fmls range reduction (fused);
    poly via fmul+fadd pairs (NOT fused); exponent via (n+127)<<23 bit trick;
    mask x < -87.33654475 -> 0.
  * T=1 attention: softmax(score-score)=expf(0)=1 exactly -> out=V per head
    (modeled generally anyway: saxpy + normalize o/l).
  * rope pos=0: cos=1, sin=+-0 -> identity (modeled generally, fma lo'/hi').
  * lmhead argmax: strictly-greater wins, lowest index on tie.

Weight fill (shared formula, kernel fw_fill_q8/fw_fill_norm mirror it):
  Q8_0 block b, elem j: q = int8wrap((b*131 + j*17 + 7) & 0xFF).  The q
  pattern is 256-block periodic, so rows 4 apart would be IDENTICAL (16-way
  lm_head argmax tie, margin 0).  Broken by the per-block scale: scale =
  f16 table[(b>>8)&15] with table[k] = 0x2400|(k<<6) = 2^-6*(1+k/16) —
  h2f-exact (normal f16, <=4-bit fraction), row-distinct, period > vocab.
  F32 norm: w[j] = tab[(j>>shift)&3], tab=[1.0,1.25,1.5,1.75]; attn_norm
  shift=0, ffn_norm shift=2, final shift=1.

Outputs: forward_model_hdr.bin (344B header+tdescs for kernel.S .incbin) and
the golden best_token + top-3 margin + checkpoints.
"""
import numpy as np
import struct
import math
import sys
from fractions import Fraction

f32 = np.float32
CHECK_EXACT = True          # Fraction-assert every fma32 (f64 intermediate exact)

def bits(v):
    return struct.unpack("<I", struct.pack("<f", f32(v)))[0]

def unbits(h):
    return struct.unpack("<f", struct.pack("<I", h & 0xFFFFFFFF))[0]

def fma32(a, b, c):
    """Hardware FMLA/FMLS: single-rounded a*b+c (FPMulAdd)."""
    r64 = math.fma(float(a), float(b), float(c))
    if CHECK_EXACT:
        ex = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
        if Fraction(r64) != ex:
            # f64 intermediate inexact: f64->f32 could double-round.  Round the
            # exact fraction to f32 directly (RNE) instead.
            r64 = round_fraction_to_f32(ex)
    return f32(r64)

def round_fraction_to_f32(fr):
    """Exact Fraction -> nearest float32, ties-to-even (slow path)."""
    if fr == 0:
        return f32(0.0)
    sign = -1.0 if fr < 0 else 1.0
    fr = abs(fr)
    # scale into [1,2): e = floor(log2(fr))
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    v = fr * Fraction(2) ** (-e)
    while v >= 2:
        e += 1; v = fr * Fraction(2) ** (-e)
    while v < 1:
        e -= 1; v = fr * Fraction(2) ** (-e)
    # v in [1,2): 23-bit mantissa, RNE
    scaled = v * (1 << 23)
    fl = scaled.numerator // scaled.denominator
    rem = scaled - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    if fl == (1 << 24):
        fl >>= 1; e += 1
    return f32(sign * fl * 2.0 ** (e - 23))

def h2f(h):
    """Bit-exact port of matmul.S h2f (f16 bits -> f32)."""
    sign = (h >> 15) & 1
    mag = h & 0x7FFF
    exp = h & 0x7C00
    mant = mag & ~exp
    if exp == 0:
        if mant == 0:
            return unbits((sign << 31))
        return f32(float(mant) * unbits(bits(5.9604644775390625e-08)))  # C_2PN24
    if exp == 0x7C00:
        return unbits(((mant << 13) | (exp << 13)) | (sign << 31))
    return unbits((((exp << 13) | (mant << 13)) + (112 << 23)) | (sign << 31))

def f16_rt(v):
    """f32 -> f16 (RNE, fcvt h,s) -> f32 (exact)."""
    h = struct.unpack("<H", struct.pack("<e", float(v)))[0]
    return h2f(h)

def sum_f32_seq(x):
    """Sequential f32 sum from +0.0 — exact mirror of kernel sum_f32."""
    acc = f32(0.0)
    for v in x:
        acc = f32(acc + v)
    return acc

# ---------------------------------------------------------------- constants
C_127    = f32(127.0)
C_1PN127 = f32(0.007874015748031496)      # mm_c .float (fl(1/127))
F_ONE    = f32(1.0)
F_EXP_HI = f32(88.3762626647949)
F_EXP_LO = f32(-87.3365447504000)
F_LOG2E  = f32(1.4426950408889634)
F_LN2_HI = f32(0.693359375)
F_LN2_LO = f32(-0.000212194440)
F_C2 = f32(0.5)
F_C3 = f32(0.1666666716337204)
F_C4 = f32(0.0416666679084301)
F_C5 = f32(0.008333333767950535)
F_C6 = f32(0.0013888889225199819)
NEG_INF_SENTINEL = unbits(0xF149F2CA)     # -1e30 slot/sentinel init

# ---------------------------------------------------------------- model
DIM, N_LAYERS, FFN = 2048, 1, 256
N_HEADS, N_KV, HD = 16, 2, 128
VOCAB = 64
EPS = f32(0.00001)                        # HDR_RMS_EPS (.float 0.00001)
THETA = 10000.0
NB32 = DIM >> 5                           # 64
KV_DIM = N_KV * HD                        # 256
TOK, POS = 7, 0
# Per-block Q8_0 scale: f16 table[k] = 0x2400|(k<<6) = 2^-6*(1+k/16), k=0..15.
# h2f-exact (normal f16); breaks the 256-block q-periodicity row tie.
SCALE_TAB = [0x2400 | (k << 6) for k in range(16)]

def block_scale(b):
    """f32 scale of Q8_0 block b (h2f of table[(b>>8)&15], exact)."""
    return h2f(SCALE_TAB[(b >> 8) & 15])
NORM_TAB = [f32(1.0), f32(1.25), f32(1.5), f32(1.75)]

# tensor layout (offsets from model_base); tdescs at 0x98, weights at 0x158
def q8_nbytes(rows, nb32):
    return rows * nb32 * 34

LAYOUT = [
    # (name, kind, rows, nb32)   kind: 'q8' or 'f32'
    ("token_embd", "q8",  VOCAB, NB32),          # tdesc 0
    ("final_norm", "f32", DIM,   0),             # tdesc 1
    ("lm_head",    "q8",  VOCAB, NB32),          # tdesc 2
    ("attn_norm",  "f32", DIM,   0),             # layer0 +0
    ("wq",         "q8",  DIM,   NB32),          # +1
    ("wk",         "q8",  KV_DIM, NB32),         # +2
    ("wv",         "q8",  KV_DIM, NB32),         # +3
    ("wo",         "q8",  DIM,   NB32),          # +4
    ("ffn_norm",   "f32", DIM,   0),             # +5
    ("gate",       "q8",  FFN,   NB32),          # +6
    ("up",         "q8",  FFN,   NB32),          # +7
    ("down",       "q8",  DIM,   FFN >> 5),      # +8
]

def build_layout():
    off = 0x158
    descs = []
    for name, kind, rows, nb32 in LAYOUT:
        nbytes = q8_nbytes(rows, nb32) if kind == "q8" else rows * 4
        descs.append((name, kind, rows, nb32, off, nbytes))
        off += nbytes
    return descs, off

DESCS, MODEL_END = build_layout()
TD_ES = 3 + N_LAYERS * 9                   # 12 tdescs
assert MODEL_END == 0xB72158, hex(MODEL_END)

def fill_q8(nblocks):
    """Mirror kernel fw_fill_q8: q = int8wrap((b*131 + j*17 + 7) & 0xFF),
    per-block scale = f16 table[(b>>8)&15].  Returns (q int8, scales f32)."""
    b = np.arange(nblocks, dtype=np.int64)[:, None]
    j = np.arange(32, dtype=np.int64)[None, :]
    v = (b * 131 + j * 17 + 7) & 0xFF
    v = np.where(v > 127, v - 256, v)
    q = v.astype(np.int8).reshape(-1)
    scales = np.array([block_scale(int(bb)) for bb in range(nblocks)], dtype=f32)
    return q, scales

def fill_norm(n, shift):
    idx = (np.arange(n, dtype=np.int64) >> shift) & 3
    return np.array([NORM_TAB[i] for i in idx], dtype=f32)

def get_tensor(descs, name):
    d = next(x for x in descs if x[0] == name)
    name_, kind, rows, nb32, off, nbytes = d
    if kind == "q8":
        return fill_q8(rows * nb32)
    shift = {"attn_norm": 0, "ffn_norm": 2, "final_norm": 1}[name]
    return fill_norm(rows, shift)

# ---------------------------------------------------------------- kernels
def rmsnorm_out(x, w, eps):
    """rmsnorm_avx2: out[j] = (x[j]*inv_rms)*w[j], exact reduction tree."""
    n = len(x)
    iters = n // 16
    v = [np.zeros(4, dtype=f32) for _ in range(4)]
    for i in range(iters):
        base = 16 * i
        for k in range(4):
            for l in range(4):
                xv = x[base + 4 * k + l]
                v[k][l] = fma32(xv, xv, v[k][l])
    a = [f32(v[0][l] + v[1][l]) for l in range(4)]
    b = [f32(v[2][l] + v[3][l]) for l in range(4)]
    a = [f32(a[l] + b[l]) for l in range(4)]
    p01 = f32(a[0] + a[1])                  # faddp low
    p23 = f32(a[2] + a[3])                  # faddp high (v1.s[1])
    total = f32(p01 + p23)                  # fadd s1, s1, s2
    mean = f32(total / f32(n))              # fdiv
    var = f32(mean + eps)                   # fadd
    inv = f32(f32(1.0) / np.sqrt(var))      # fsqrt + fdiv
    out = np.empty(n, dtype=f32)
    for j in range(n):
        out[j] = f32(f32(x[j] * inv) * w[j])   # fmul, fmul
    return out

def quantize_row(x):
    """quantize_row_q8_0 -> list of (int8[32], scale f32), 64B-block stride."""
    n = len(x)
    out = []
    for b in range(n // 32):
        blk = x[b * 32:(b + 1) * 32]
        amax = f32(0.0)
        for v in blk:
            av = f32(abs(float(v)))
            amax = f32(max(float(amax), float(av)))   # fmax chain (exact)
        scale = f32(amax * C_1PN127)                  # fmul
        if float(amax) > 0.0:
            inv = f32(C_127 / amax)                   # fdiv
        else:
            inv = f32(0.0)
        q = []
        for v in blk:
            t = f32(v * inv)                          # fmul
            r = np.rint(t)                            # frintn (RNE)
            i = int(r)                                # fcvtzs (exact)
            i = 127 if i > 127 else (-127 if i < -127 else i)
            q.append(i)
        out.append((np.array(q, dtype=np.int8), scale))
    return out

def gemv_row(wq_q, wq_s, xs_blocks, nb32):
    """dot_q8_0_q8_0: acc += f32(intdot) * (h2f(ws)*xs), sequential.
    wq_q/wq_s: this row's int8 q + per-block f32 scales (BlockQ8_0)."""
    acc = f32(0.0)
    for b in range(nb32):
        qw = wq_q[b * 32:(b + 1) * 32].astype(np.int64)
        qx, xs = xs_blocks[b]
        intdot = int(np.sum(qw * qx.astype(np.int64)))   # exact int32
        bs = f32(wq_s[b] * xs)                           # fmul (h2f exact)
        acc = f32(acc + f32(float(intdot)) * bs)         # scvtf, fmul, fadd
    return acc

def gemv_rows(wq_q, wq_s, rows, xs_blocks, nb32, out=None, add_res=None,
              x_old=None):
    res = out if out is not None else np.empty(rows, dtype=f32)
    for r in range(rows):
        q0 = r * nb32 * 32
        d = gemv_row(wq_q[q0:q0 + nb32 * 32], wq_s[r * nb32:(r + 1) * nb32],
                     xs_blocks, nb32)
        if add_res:
            res[r] = f32(d + x_old[r])                   # fadd (dot + old)
        else:
            res[r] = d
    return res

def fast_expf(x):
    """fast_expf_avx2 scalar path (mc_f polynomial)."""
    xf = f32(x)
    mask = xf >= F_EXP_LO
    xc = f32(min(max(float(xf), float(F_EXP_LO)), float(F_EXP_HI)))  # fmax,fmin
    xl = f32(xc * F_LOG2E)                               # fmul
    nf = np.rint(xl)                                     # frintn
    n = int(nf)                                          # fcvtzs
    negn = f32(-float(nf))
    r = fma32(negn, F_LN2_HI, xc)                        # fmls (fused)
    r = fma32(negn, F_LN2_LO, r)                         # fmls (fused)
    poly = F_C6
    for c in (F_C5, F_C4, F_C3, F_C2, F_ONE, F_ONE):     # fmul+fadd pairs
        poly = f32(f32(poly * r) + c)
    two_n = unbits(((n + 127) & 0xFFFFFFFF) << 23)       # exponent bit trick
    res = f32(poly * two_n)                              # fmul
    if not mask:
        res = f32(0.0)                                   # and-mask -> 0
    return res

def silu_mul(g, u):
    """silu_mul_avx2: g = (g*num/(1+e))*u, e=expf(-|g|), num=g<0?e:1."""
    gf = f32(g)
    e = fast_expf(f32(-abs(float(gf))))
    num = e if float(gf) < 0.0 else F_ONE
    a = f32(gf * num)                                    # fmul
    b = f32(F_ONE + e)                                   # fadd 1+e
    c = f32(a / b)                                       # fdiv
    return f32(c * u)                                    # fmul

def dot_f32(a, b):
    """dot_f32_avx2(a, b, n): 2 accumulators over 8-elem groups, exact fold."""
    n = len(a)
    v0 = np.zeros(4, dtype=f32)
    v1 = np.zeros(4, dtype=f32)
    for i in range(0, n, 8):
        for l in range(4):
            v0[l] = fma32(a[i + l], b[i + l], v0[l])
            v1[l] = fma32(a[i + 4 + l], b[i + 4 + l], v1[l])
    p = [f32(v0[l] + v1[l]) for l in range(4)]
    p01 = f32(p[0] + p[1])
    p23 = f32(p[2] + p[3])
    return f32(p01 + p23)

def rope(y, nheads, hd, cos_tab, sin_tab):
    """rope_apply_avx2 in place; cos/sin tables per position (hd f32 each)."""
    half = hd // 2
    out = y.copy()
    for h in range(nheads):
        base = h * hd
        for i in range(half):
            lo, hi = y[base + i], y[base + half + i]
            c, s = cos_tab[i], sin_tab[i]
            lo2 = fma32(f32(-float(hi)), s, f32(lo * c))     # fmul, fmls
            hi2 = fma32(lo, s, f32(hi * c))                  # fmul, fmla
            out[base + i] = lo2
            out[base + half + i] = hi2
    return out

# ---------------------------------------------------------------- forward
def forward(descs):
    sums = {}
    T = {name: get_tensor(descs, name) for name, *_ in descs}
    emb_q, emb_s = T["token_embd"]
    # prologue: dequant_emb_row (Q8_0: out = scvtf(q)*scale, per-block scale)
    x = np.empty(DIM, dtype=f32)
    row0 = TOK * NB32
    for cb in range(NB32):
        sc = emb_s[row0 + cb]
        for j in range(32):
            qv = int(emb_q[(row0 + cb) * 32 + j])
            x[cb * 32 + j] = f32(f32(float(qv)) * sc)      # scvtf, fmul
    ck_emb = float(np.sum(x.astype(np.float64)))
    ck_emb_bits = bits(sum_f32_seq(x))

    inv_sqrt_hd = f32(f32(1.0) / np.sqrt(f32(float(HD))))    # scvtf,fsqrt,fdiv
    # rope tables for POS (pos=0 -> cos=1, sin=+-0; interleaved fill layout)
    half = HD // 2
    cos_tab = np.empty(HD, dtype=f32)
    sin_tab = np.empty(HD, dtype=f32)
    for i in range(half):
        ang = POS * (THETA ** (-2.0 * i / HD))
        c, s = math.cos(ang), math.sin(ang)
        cos_tab[2 * i] = cos_tab[2 * i + 1] = f32(c)
        sin_tab[2 * i] = f32(-s)
        sin_tab[2 * i + 1] = f32(s)

    for l in range(N_LAYERS):
        use_nta = 1 if l >= 7 else 0                        # (unused numerically)
        td = {name: descs[3 + l * 9 + k][0]
              for k, name in enumerate(
                  ["attn_norm", "wq", "wk", "wv", "wo", "ffn_norm",
                   "gate", "up", "down"])}
        # 1. attn rmsnorm + quant
        xb = rmsnorm_out(x, T["attn_norm"], EPS)
        qx = quantize_row(xb)
        # 2. fused QKV GEMV
        q = gemv_rows(*T["wq"], DIM, qx, NB32)
        k = gemv_rows(*T["wk"], KV_DIM, qx, NB32)
        v = gemv_rows(*T["wv"], KV_DIM, qx, NB32)
        # 3/4. RoPE Q (16 heads) + K (2 heads), KV cache f16 store
        q = rope(q, N_HEADS, HD, cos_tab, sin_tab)
        k = rope(k, N_KV, HD, cos_tab, sin_tab)
        sums["q"] = bits(sum_f32_seq(q))
        sums["k"] = bits(sum_f32_seq(k))
        sums["v"] = bits(sum_f32_seq(v))
        kc = np.empty(KV_DIM, dtype=f32)
        vc = np.empty(KV_DIM, dtype=f32)
        for kvh in range(N_KV):
            for d in range(HD):
                kc[kvh * HD + d] = f16_rt(k[kvh * HD + d])
                vc[kvh * HD + d] = f16_rt(v[kvh * HD + d])
        # 5. attention, T = POS+1 = 1 (single-thread: kvh 0,1 full range)
        xb_attn = np.empty(DIM, dtype=f32)
        for kvh in range(N_KV):
            kf = kc[kvh * HD:(kvh + 1) * HD]
            for h in range(8):
                qh = q[kvh * 8 * HD + h * HD: kvh * 8 * HD + (h + 1) * HD]
                score = f32(dot_f32(qh, kf) * inv_sqrt_hd)
                m = f32(max(float(NEG_INF_SENTINEL), float(score)))
                w = fast_expf(f32(score - m))               # expf(0) = 1.0
                lsum = f32(f32(0.0) + w)                    # tsum -> l
                inv_l = f32(F_ONE / lsum)
                for d in range(HD):
                    o = fma32(w, vc[kvh * HD + d], f32(0.0))  # saxpy
                    xb_attn[(kvh * 8 + h) * HD + d] = f32(o * inv_l)
        # 6. Wo GEMV + residual
        qxb = quantize_row(xb_attn)
        x = gemv_rows(*T["wo"], DIM, qxb, NB32, add_res=True, x_old=x)
        ck_layer_attn = float(np.sum(x.astype(np.float64)))
        # 7. ffn rmsnorm + quant
        xb2 = rmsnorm_out(x, T["ffn_norm"], EPS)
        sums["xb2"] = bits(sum_f32_seq(xb2))
        qxb2 = quantize_row(xb2)
        # 8. gate/up + SwiGLU
        g = gemv_rows(*T["gate"], FFN, qxb2, NB32)
        u = gemv_rows(*T["up"], FFN, qxb2, NB32)
        hb = np.array([silu_mul(g[i], u[i]) for i in range(FFN)], dtype=f32)
        sums["hb"] = bits(sum_f32_seq(hb))
        # 9. down GEMV + residual (nb32 = FFN>>5)
        qhb = quantize_row(hb)
        x = gemv_rows(*T["down"], DIM, qhb, FFN >> 5, add_res=True, x_old=x)
        ck_layer = float(np.sum(x.astype(np.float64)))
        ck_layer_bits = bits(sum_f32_seq(x))

    # compute_lmhead_best
    xb3 = rmsnorm_out(x, T["final_norm"], EPS)
    qxb3 = quantize_row(xb3)
    logits = gemv_rows(*T["lm_head"], VOCAB, qxb3, NB32)
    best_v = NEG_INF_SENTINEL
    best_i = 0
    for r in range(VOCAB):
        if float(logits[r]) > float(best_v):               # strictly greater
            best_v = logits[r]
            best_i = r
    return best_i, logits, ck_emb, ck_layer_attn, ck_layer, ck_emb_bits, ck_layer_bits, sums

def main():
    descs, model_end = build_layout()
    # header + tdescs binary (kernel.S .incbin) — 0x158 B only; the weights
    # are runtime-filled by kernel.S fw_fill_q8/fw_fill_norm (same formula).
    hdr = bytearray(0x158)
    struct.pack_into("<Q", hdr, 0x00, 0x31304D355050415A)   # magic
    struct.pack_into("<i", hdr, 0x08, DIM)
    struct.pack_into("<i", hdr, 0x0C, N_LAYERS)
    struct.pack_into("<i", hdr, 0x10, FFN)
    struct.pack_into("<i", hdr, 0x14, N_HEADS)
    struct.pack_into("<i", hdr, 0x18, N_KV)
    struct.pack_into("<i", hdr, 0x1C, HD)
    struct.pack_into("<i", hdr, 0x20, VOCAB)
    struct.pack_into("<i", hdr, 0x24, TD_ES)
    struct.pack_into("<f", hdr, 0x28, float(EPS))
    struct.pack_into("<f", hdr, 0x2C, THETA)
    for off in (0x50, 0x58, 0x60, 0x68, 0x70):             # tdesc..merge_ht
        struct.pack_into("<Q", hdr, off, 0x98)
    struct.pack_into("<Q", hdr, 0x80, 0x98)
    for idx, (name, kind, rows, nb32, toff, nbytes) in enumerate(descs):
        base = 0x98 + idx * 16
        struct.pack_into("<Q", hdr, base, toff)
        struct.pack_into("<I", hdr, base + 8, 3 if kind == "q8" else 0)
        struct.pack_into("<I", hdr, base + 12, nbytes)
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "forward_model_hdr.bin")
    with open(out, "wb") as f:
        f.write(bytes(hdr))

    best_i, logits, ck_emb, ck_attn, ck_layer, \
        ck_emb_bits, ck_layer_bits, sums = forward(descs)

    # arena usage check (mirror zapp_llm_init allocations)
    MAX_SEQ, PREFILL_B, MAX_THREADS = 3584, 96, 32
    allocs = [
        N_LAYERS * MAX_SEQ * KV_DIM * 2,   # K_CACHE
        N_LAYERS * MAX_SEQ * KV_DIM * 2,   # V_CACHE
        HD * MAX_SEQ * 4, HD * MAX_SEQ * 4,  # ROPE cos/sin
        DIM * 4, DIM * 4, DIM * 4, DIM * 4,  # X XB XB2 Q
        KV_DIM * 4, KV_DIM * 4,            # K V
        FFN * 4,                           # HB
        64, 64, 64,                        # HB2 ATT LOGITS
        PREFILL_B * DIM * 4, PREFILL_B * DIM * 4,  # BX BX2... BX BXB
        64,                                # BXB2
        PREFILL_B * DIM * 4,               # BQ
        PREFILL_B * KV_DIM * 4, PREFILL_B * KV_DIM * 4,  # BK BV
        PREFILL_B * FFN * 4,               # BHB
        64,                                # BHB2
        PREFILL_B * DIM * 4,               # X_PACK
        ((FFN >> 8) + 1) * 320,            # Q8_BUF
        ((FFN >> 5) + 1) * 64,             # Q8_0_BUF
        MAX_THREADS * 4160,                # ATTN_SCRATCH
    ]
    used = sum((a + 63) & ~63 for a in allocs)
    ARENA = 16 * 1024 * 1024
    assert used <= ARENA, "arena %d > %d" % (used, ARENA)

    order = np.argsort(logits)[::-1]
    print("golden_forward: model dim=%d layers=%d ffn=%d heads=%d/%d hd=%d vocab=%d"
          % (DIM, N_LAYERS, FFN, N_HEADS, N_KV, HD, VOCAB))
    print("model region: header+tdescs 0x158B + weights %dB (end 0x%X)"
          % (model_end - 0x158, model_end))
    print("arena used ~%d B (limit %d)" % (used, ARENA))
    print("checkpoints: sum(x_emb)=%.6f sum(x_attn_res)=%.6f sum(x_layer)=%.6f"
          % (ck_emb, ck_attn, ck_layer))
    print("f32-seq-sum bits (kernel sum_f32 mirror):")
    print("  sum(x_emb)   = %d  (0x%08X)" % (ck_emb_bits & 0xFFFFFFFF, ck_emb_bits))
    print("  sum(x_final) = %d  (0x%08X)" % (ck_layer_bits & 0xFFFFFFFF, ck_layer_bits))
    for key, lbl in (("q", "q_post_rope"), ("k", "k_post_rope"), ("v", "v"),
                     ("xb2", "xb_ffn_rmsnorm"), ("hb", "hb_swiglu")):
        print("  sum(%-16s) = %d  (0x%08X)" % (lbl, sums[key] & 0xFFFFFFFF, sums[key]))
    print("top-3 logits: " + ", ".join(
        "tok%d=%.6f" % (int(i), float(logits[i])) for i in order[:3]))
    print("margin top1-top2 = %.6f" % (float(logits[order[0]])
                                       - float(logits[order[1]])))
    print("GOLDEN_BEST_TOKEN = %d  (ST_BEST_TOKEN @ state+0x110)" % best_i)
    print("golden logits[%d] bits = 0x%08X (decimal %.6f)"
          % (best_i, bits(logits[best_i]) & 0xFFFFFFFF, float(logits[best_i])))
    print("hdr bin: %s (%d B)" % (out, len(hdr)))
    return 0

if __name__ == "__main__":
    sys.exit(main())