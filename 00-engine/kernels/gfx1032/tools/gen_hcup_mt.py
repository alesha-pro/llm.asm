#!/usr/bin/env python3
"""gen_hcup_mt.py - write hcup_mt_kernel.s: hcup for up to 8 tokens (NT=8, 128 VGPRs = 2 waves/SIMD!).

One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded once
per stream s=0..3 and multiplied into 8 tokens; XN is loaded only by lane 0 at the end!
kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
         +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok (1..8)
"""
o = []
e = o.append
NT = 8
# VGPR map (128 VGPRs = 2 waves/SIMD):
#   v0..v7:   lane/offsets
#   v8..v71:  H (8 tokens x 8 floats = 64 VGPRs)
#   v72..v103: ACC (4 streams x 8 tokens = 32 VGPRs)
#   v104..v109: Q (1 stream x 6 bytes = 6 VGPRs, reused across s=0..3)
#   v110..v115: TQ, TH, TW, TS0, TS1, TX
e("// kd: name=hcup_mt karg=56 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX")
e("// doc: One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded")
e("// doc: once per stream s=0..3 and multiplied across up to 8 tokens:")
e("// doc:   h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)")
e("// doc:   out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})")
e("// doc: kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,")
e("// doc:          +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok (1..8)")
H, ACC, Q = 8, 72, 104
TQ, TH, TW, TS0, TS1, TX = 110, 111, 112, 113, 114, 115

def h(t, m):
    return H + 8 * t + m

def acc(s, t):
    return ACC + 8 * s + t

e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
e("  s_load_dwordx2 s[16:17], s[0:1], 0x30")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s18, v1")
e("  v_and_b32 v1, 31, v0")
e("  v_lshlrev_b32 v2, 2, v1")
e("  s_lshl_b32 s19, s2, 3")
e("  s_add_u32 s19, s19, s18")            # i
e("  s_lshl_b32 s21, s19, 2")             # i * 4
e("  s_waitcnt lgkmcnt(0)")
e("  s_sub_u32 s22, s17, 1")              # ntok - 1
# li_t in s[26..41], out_t in s[42..57] (keep s[8:9]=xn and s15=xn_str for lane 0 at the end!)
for t in range(NT):
    e(f"  s_min_u32 s20, s22, {t}")
    e("  s_mul_i32 s23, s20, s14")
    e(f"  s_add_u32 s{26 + 2 * t}, s6, s23")
    e(f"  s_addc_u32 s{27 + 2 * t}, s7, 0")
    e(f"  s_mul_i32 s23, s16, {t}")
    e(f"  s_add_u32 s{42 + 2 * t}, s10, s23")
    e(f"  s_addc_u32 s{43 + 2 * t}, s11, 0")
for t in range(NT):
    for m in range(8):
        e(f"  global_load_dword v{h(t, m)}, v2, s[{26 + 2 * t}:{27 + 2 * t}] offset:{128 * m}")
# Preload all 4 streams' scales & d into s[60..91] (4 x 8 SGPRs, same as before!)
for s in range(4):
    sb = 60 + 8 * s + 6                   # temp ptr in s[66:67], s[74:75], s[82:83], s[90:91]
    e("  s_mul_i32 s23, s19, 224")
    e(f"  s_add_u32 s23, s23, {s * 2048 * 224}")
    e(f"  s_add_u32 s{sb}, s4, s23")
    e(f"  s_addc_u32 s{sb + 1}, s5, 0")
    e(f"  s_load_dwordx4 s[{60 + 8 * s}:{63 + 8 * s}], s[{sb}:{sb + 1}], 0xc0")
    e(f"  s_load_dword s{64 + 8 * s}, s[{sb}:{sb + 1}], 0xd0")
e("  v_cmp_le_u32 s92, 16, v1")
e("  s_mov_b32 s93, 0xbfb8aa3b")
e("  s_waitcnt vmcnt(0) lgkmcnt(0)")
for t in range(NT):
    for m in range(8):
        v = h(t, m)
        e(f"  v_mul_f32 v{v}, s12, v{v}")
        e(f"  v_mul_f32 v{TQ}, s93, v{v}")
        e(f"  v_exp_f32 v{TQ}, v{TQ}")
        e(f"  v_add_f32 v{TQ}, 1.0, v{TQ}")
        e(f"  v_rcp_f32 v{TQ}, v{TQ}")
        e(f"  v_mul_f32 v{v}, v{v}, v{TQ}")

OFF = [0, 32, 128, 64, 96, 160]
for s in range(4):
    sb = 60 + 8 * s + 6
    for k, off in enumerate(OFF):
        e(f"  global_load_ubyte v{Q + k}, v1, s[{sb}:{sb + 1}] offset:{off}")
    for t in range(NT):
        e(f"  v_mov_b32 v{acc(s, t)}, 0")
    e("  s_waitcnt vmcnt(0)")
    for n in range(2):
        va, vb, vh = (Q + 3 * n + k for k in range(3))
        for mm in range(4):
            src = va if mm % 2 == 0 else vb
            lo = 0 if mm < 2 else 4
            e(f"  v_bfe_u32 v{TQ}, v{src}, {lo}, 4")
            e(f"  v_bfe_u32 v{TH}, v{vh}, {2 * mm}, 2")
            e(f"  v_lshl_or_b32 v{TQ}, v{TH}, 4, v{TQ}")
            e(f"  v_subrev_nc_u32 v{TQ}, 32, v{TQ}")
            e(f"  v_cvt_f32_i32 v{TQ}, v{TQ}")
            k0 = n * 8 + 2 * mm
            for kk, vd in ((k0, TS0), (k0 + 1, TS1)):
                sd = 60 + 8 * s + kk // 4
                e(f"  s_bfe_i32 s23, s{sd}, {((kk % 4) * 8) | (8 << 16)}")
                e(f"  v_cvt_f32_i32 v{vd}, s23")
            e(f"  v_cndmask_b32_e64 v{TS0}, v{TS0}, v{TS1}, s92")
            e(f"  v_mul_f32 v{TW}, v{TQ}, v{TS0}")
            for t in range(NT):
                e(f"  v_fmac_f32 v{acc(s, t)}, v{TW}, v{h(t, 4 * n + mm)}")

# Reduce 32 ACC regs using v8..v39 (H is dead now!)
for k in (16, 8, 4, 2, 1):
    for i in range(32):
        e(f"  ds_swizzle_b32 v{H + i}, v{ACC + i} offset:swizzle(SWAP,{k})")
    e("  s_waitcnt lgkmcnt(0)")
    for i in range(32):
        e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{H + i}")

e("  s_mov_b32 exec_lo, 1")
# Load XN for all 8 tokens x 4 streams into v8..v39 (lane 0 only!)
for t in range(NT):
    e(f"  s_min_u32 s20, s22, {t}")
    e("  s_mul_i32 s23, s20, s15")
    e("  s_add_u32 s24, s8, s23")
    e("  s_addc_u32 s25, s9, 0")
    for s in range(4):
        e(f"  v_mov_b32 v{TX}, {s * 8192}")
        e(f"  v_add_nc_u32 v{TX}, s21, v{TX}")
        e(f"  global_load_dword v{H + 4 * t + s}, v{TX}, s[24:25]")
for s in range(4):
    e(f"  v_cvt_f32_f16 v{TQ}, s{64 + 8 * s}")
    for t in range(NT):
        a = acc(s, t)
        e(f"  v_mul_f32 v{a}, v{a}, v{TQ}")
        e(f"  v_mul_f32 v{a}, s93, v{a}")
        e(f"  v_exp_f32 v{a}, v{a}")
        e(f"  v_add_f32 v{a}, 1.0, v{a}")
        e(f"  v_rcp_f32 v{a}, v{a}")
e("  s_waitcnt vmcnt(0)")
e(f"  v_mov_b32 v{TX}, s21")
for t in range(NT):
    e(f"  s_cmp_le_u32 s17, {t}")
    e("  s_cbranch_scc1 .Ldone")
    e(f"  v_mul_f32 v{TW}, v{H + 4 * t}, v{acc(0, t)}")
    for s in range(1, 4):
        e(f"  v_fmac_f32 v{TW}, v{H + 4 * t + s}, v{acc(s, t)}")
    e(f"  v_mul_f32 v{TW}, s13, v{TW}")
    e(f"  global_store_dword v{TX}, v{TW}, s[{42 + 2 * t}:{43 + 2 * t}]")
e(".Ldone:")
e("  s_endpgm")
print("\n".join(o))
