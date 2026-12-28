#!/usr/bin/env python3
"""gen_gemv_q8_dp4a.py - Q8_0 per-32 VRAM quantizer + NT=8 128-VGPR DP4A Q8_0 & Q5_K GEMVs for RDNA2.

  tools/gen_gemv_q8_dp4a.py quant  > q8_32_quant_kernel.s        (32 VGPRs, WG=64, K%512==0)
  tools/gen_gemv_q8_dp4a.py q8     > gemv_q8_dp4a_mt_kernel.s    (128 VGPRs, NT=8, K%1024==0)
  tools/gen_gemv_q8_dp4a.py q8_512 > gemv_q8_512_dp4a_mt_kernel.s(128 VGPRs, NT=8, K=512 HALFK)
  tools/gen_gemv_q8_dp4a.py q5k    > gemv_q5k_dp4a_mt_kernel.s   (128 VGPRs, NT=8, K%1024==0)
"""
import sys

kind = sys.argv[1]
assert kind in ("quant", "q8", "q8_512", "q5k")
o = []
e = o.append

if kind == "quant":
    # q8_32_quant: quantize ntok tokens of f32[K] (stride xstr bytes) ->
    #   xq: int8[ntok][K]      (stride K bytes)
    #   xd: f32[ntok][K/32][2] (interleaved (d, sum_32(xq)*d), stride K/4 bytes)
    # grid_x = ntok * 64, WG = 64 (1 WG per token, 512 floats/iter, works for K = 512, 1024, ...)
    # kernarg (32 bytes): +0 x, +8 xq, +16 xd, +24 u32 K, +28 u32 xstr
    e("// doc: VRAM Q8_0 activation quantizer (32-element blocks, interleaved (d, bs) scales).")
    e("// doc: Preconditions: K % 512 == 0, WG=64, grid = ntok * 64. Output strides: xq=K, xd=K/4.")
    e("// doc: kernarg (32 B): +0 x (f32), +8 xq (i8), +16 xd (f32 d, bs pairs), +24 K, +28 xstr.")
    e("// kd: name=q8_32_quant karg=32 lds=0 vgprs=32 rsrc2=RSRC2_KARG_TGIDX")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  v_lshlrev_b32 v2, 5, v0")                  # x offset:  tid * 32 bytes
    e("  v_lshlrev_b32 v3, 3, v0")                  # xq offset: tid * 8 bytes
    e("  v_lshrrev_b32 v4, 2, v0")                  # sub-block: tid / 4 (0..15)
    e("  v_lshlrev_b32 v4, 3, v4")                  # xd offset: sb * 8 bytes (dwordx2)
    e("  s_mov_b32 s20, 0x7fffffff")
    e("  s_mov_b32 s21, 0x0d800000")                # 2^-100
    e("  s_mov_b32 s22, 0x42fe0000")                # 127.0f
    e("  s_mov_b32 s23, 0x3c010204")                # 1.0f / 127.0f
    e("  s_mov_b32 s24, 0xc2fe0000")                # -127.0f
    e("  s_mov_b32 s25, 0xff")
    e("  s_movk_i32 s26, 0x800")                    # x advance:  512 * 4 = 2048
    e("  s_movk_i32 s27, 0x200")                    # xq advance: 512
    e("  s_movk_i32 s28, 0x80")                     # xd advance: 16 * 8 = 128
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_mul_i32 s12, s2, s11")                   # tok * xstr
    e("  s_add_u32 s4, s4, s12")
    e("  s_addc_u32 s5, s5, 0")
    e("  s_mul_i32 s12, s2, s10")                   # tok * K
    e("  s_add_u32 s6, s6, s12")
    e("  s_addc_u32 s7, s7, 0")
    e("  s_lshr_b32 s12, s12, 2")                   # tok * (K / 4)
    e("  s_add_u32 s8, s8, s12")
    e("  s_addc_u32 s9, s9, 0")
    e("  s_lshr_b32 s18, s10, 9")                   # iters = K / 512
    e(".Lloop:")
    e("  global_load_dwordx4 v[8:11], v2, s[4:5]")
    e("  global_load_dwordx4 v[12:15], v2, s[4:5] offset:16")
    e("  s_waitcnt vmcnt(0)")
    e("  v_and_b32 v16, s20, v8")
    for i in range(9, 16):
        e(f"  v_and_b32 v17, s20, v{i}")
        e("  v_max_f32 v16, v16, v17")
    for m in (2, 1):
        e(f"  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_max_f32 v16, v16, v17")
    e("  v_max_f32 v16, v16, s21")
    e("  v_mul_f32 v18, v16, s23")                  # d = amax / 127.0
    e("  v_rcp_f32 v20, v16")
    e("  v_mul_f32 v20, v20, s22")                  # inv_d = 127.0 / amax
    e("  v_mov_b32 v19, 0")                         # sum of 8 q_i
    for i in range(8, 16):
        e(f"  v_mul_f32 v{i}, v{i}, v20")
        e(f"  v_max_f32 v{i}, v{i}, s24")
        e(f"  v_min_f32 v{i}, v{i}, s22")
        e(f"  v_rndne_f32 v{i}, v{i}")
        e(f"  v_cvt_i32_f32 v{i}, v{i}")
        e(f"  v_add_nc_u32 v19, v19, v{i}")
    for grp, dst in ((8, 22), (12, 23)):
        e(f"  v_and_b32 v{dst}, s25, v{grp}")
        for k in range(1, 4):
            e(f"  v_and_b32 v17, s25, v{grp + k}")
            e(f"  v_lshlrev_b32 v17, {8 * k}, v17")
            e(f"  v_or_b32 v{dst}, v{dst}, v17")
    e("  global_store_dwordx2 v3, v[22:23], s[6:7]")
    for m in (2, 1):
        e(f"  ds_swizzle_b32 v17, v19 offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_add_nc_u32 v19, v19, v17")
    e("  v_cvt_f32_i32 v19, v19")
    e("  v_mul_f32 v19, v19, v18")                  # bs = sum_32(xq) * d
    e("  s_mov_b32 s29, exec_lo")
    e("  s_mov_b32 exec_lo, 0x11111111")
    e("  global_store_dwordx2 v4, v[18:19], s[8:9]")
    e("  s_mov_b32 exec_lo, s29")
    e("  v_add_nc_u32 v2, s26, v2")
    e("  v_add_nc_u32 v3, s27, v3")
    e("  v_add_nc_u32 v4, s28, v4")
    e("  s_sub_u32 s18, s18, 1")
    e("  s_cmp_lg_u32 s18, 0")
    e("  s_cbranch_scc1 .Lloop")
    e("  s_endpgm")
elif kind == "q8":
    # gemv_q8_dp4a_mt: Q8_0-SoA GEMV for NT=8 tokens, 2 rows/wave, 128 VGPRs (2 waves/SIMD!), DP4A!
    # xd is interleaved (d, bs) with stride K/4 bytes (8 bytes per sub-block).
    # kernarg (56 bytes): +0 W0, +8 W1, +16 xq, +24 xd, +32 y, +40 K, +44 ntok, +48 ystr
    NT = 8
    XQ = 8       # v8..v71
    XD = 72      # v72..v79
    ACC = 80     # v80..v95
    W = 96       # v96..v113
    T = 114      # v114..v121
    C, TMP = 122, 123
    e("// doc: RDNA2 DP4A (v_dot4_i32_i8) Q8_0 multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).")
    e("// doc: Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xd stride K/4.")
    e("// doc: kernarg (56 B): +0 W0, +8 W1, +16 xq, +24 xd, +32 y, +40 K, +44 ntok, +48 ystr.")
    e("// kd: name=gemv_q8_dp4a_mt karg=56 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("  s_load_dword s31, s[0:1], 0x30")
    e("  v_lshrrev_b32 v1, 5, v0")
    e("  v_readfirstlane_b32 s16, v1")
    e("  v_and_b32 v1, 31, v0")
    e("  s_lshl_b32 s17, s2, 4")
    e("  s_lshl_b32 s16, s16, 1")
    e("  s_add_u32 s16, s17, s16")
    e("  v_lshlrev_b32 v2, 5, v1")                  # xq & W0: lane * 32
    e("  v_lshlrev_b32 v3, 3, v1")                  # xd:      lane * 8 (interleaved d, bs)
    e("  v_lshlrev_b32 v4, 1, v1")                  # W1:      lane * 2
    for i in range(16):
        e(f"  v_mov_b32 v{ACC + i}, 0")
    e("  s_movk_i32 s20, 0x400")                    # xq & W0 adv
    e("  s_movk_i32 s21, 0x100")                    # xd adv (32 * 8)
    e("  s_movk_i32 s22, 0x40")                     # W1 adv
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_lshr_b32 s18, s14, 10")
    e("  s_lshr_b32 s23, s14, 2")                   # xd stride = K / 4
    e("  s_sub_u32 s19, s15, 1")
    for t in range(NT):
        e(f"  s_min_u32 s17, s19, {t}")
        e("  s_mul_i32 s24, s17, s14")
        e(f"  s_add_u32 s{32 + 2 * t}, s8, s24")
        e(f"  s_addc_u32 s{33 + 2 * t}, s9, 0")
        e("  s_mul_i32 s24, s17, s23")
        e(f"  s_add_u32 s{48 + 2 * t}, s10, s24")
        e(f"  s_addc_u32 s{49 + 2 * t}, s11, 0")
        e(f"  s_mul_i32 s24, s31, {t}")
        e(f"  s_add_u32 s{64 + 2 * t}, s12, s24")
        e(f"  s_addc_u32 s{65 + 2 * t}, s13, 0")
    e("  s_mul_i32 s24, s16, s14")
    e("  s_mul_hi_u32 s25, s16, s14")
    e("  s_add_u32 s80, s4, s24")
    e("  s_addc_u32 s81, s5, s25")
    e("  s_add_u32 s82, s80, s14")
    e("  s_addc_u32 s83, s81, 0")
    e("  s_lshr_b32 s26, s14, 4")
    e("  s_mul_i32 s24, s16, s26")
    e("  s_mul_hi_u32 s25, s16, s26")
    e("  s_add_u32 s84, s6, s24")
    e("  s_addc_u32 s85, s7, s25")
    e("  s_add_u32 s86, s84, s26")
    e("  s_addc_u32 s87, s85, 0")

    e(".Lloop:")
    for t in range(NT):
        xb = XQ + 8 * t
        e(f"  global_load_dwordx4 v[{xb}:{xb + 3}], v2, s[{32 + 2 * t}:{33 + 2 * t}]")
        e(f"  global_load_dwordx4 v[{xb + 4}:{xb + 7}], v2, s[{32 + 2 * t}:{33 + 2 * t}] offset:16")
        e(f"  global_load_dword v{XD + t}, v3, s[{48 + 2 * t}:{49 + 2 * t}]")
    for r in range(2):
        wb = W + 9 * r
        e(f"  global_load_dwordx4 v[{wb}:{wb + 3}], v2, s[{80 + 2 * r}:{81 + 2 * r}]")
        e(f"  global_load_dwordx4 v[{wb + 4}:{wb + 7}], v2, s[{80 + 2 * r}:{81 + 2 * r}] offset:16")
        e(f"  global_load_ushort v{wb + 8}, v4, s[{84 + 2 * r}:{85 + 2 * r}]")
    e("  s_waitcnt vmcnt(0)")

    for r in range(2):
        wb = W + 9 * r
        for t in range(NT):
            e(f"  v_mov_b32 v{T + t}, 0")
        for w in range(8):
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{wb + w}, v{XQ + 8 * t + w}, v{T + t}")
        e(f"  v_cvt_f32_f16 v{TMP}, v{wb + 8}")
        for t in range(NT):
            e(f"  v_cvt_f32_i32 v{C}, v{T + t}")
            e(f"  v_mul_f32 v{C}, v{C}, v{XD + t}")
            e(f"  v_fmac_f32 v{ACC + 8 * r + t}, v{TMP}, v{C}")

    e("  v_add_nc_u32 v2, s20, v2")
    e("  v_add_nc_u32 v3, s21, v3")
    e("  v_add_nc_u32 v4, s22, v4")
    e("  s_sub_u32 s18, s18, 1")
    e("  s_cmp_lg_u32 s18, 0")
    e("  s_cbranch_scc1 .Lloop")

    for m in (16, 8, 4, 2, 1):
        for i in range(16):
            e(f"  ds_swizzle_b32 v{XQ + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        for i in range(16):
            e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{XQ + i}")

    e("  s_mov_b32 exec_lo, 1")
    e("  v_mov_b32 v2, 0")
    e("  s_lshl_b32 s17, s16, 2")
    for t in range(NT):
        e(f"  s_cmp_le_u32 s15, {t}")
        e("  s_cbranch_scc1 .Ldone")
        e(f"  v_mov_b32 v8, v{ACC + t}")
        e(f"  v_mov_b32 v9, v{ACC + 8 + t}")
        e(f"  s_add_u32 s24, s{64 + 2 * t}, s17")
        e(f"  s_addc_u32 s25, s{65 + 2 * t}, 0")
        e("  global_store_dwordx2 v2, v[8:9], s[24:25]")
    e(".Ldone:")
    e("  s_endpgm")
elif kind == "q8_512":
    # gemv_q8_512_dp4a_mt: Q8_0-SoA GEMV for K=512 (HALFK), NT=8 tokens, 4 rows/wave (2 per half-wave), 128 VGPRs!
    # WG = 256 (8 waves x 4 rows = 32 rows/WG). grid_x = N * 8 (N % 32 == 0).
    # kernarg (56 bytes): +0 W0, +8 W1, +16 xq (stride 512), +24 xd (stride 128), +32 y, +40 K(512), +44 ntok, +48 ystr
    NT = 8
    XQ = 8       # v8..v71
    XD = 72      # v72..v79
    ACC = 80     # v80..v95 (2 rows per half-wave x 8 tokens)
    W = 96       # v96..v113 (2 rows x 9 VGPRs)
    T = 114      # v114..v121
    C, TMP = 122, 123
    e("// doc: RDNA2 DP4A (v_dot4_i32_i8) Q8_0 HALFK GEMV (K == 512, NT=8, 128 VGPRs, 4 rows/wave).")
    e("// doc: Preconditions: K == 512, N % 32 == 0, ntok in 1..8, xq stride 512, xd stride 128.")
    e("// doc: kernarg (56 B): +0 W0, +8 W1, +16 xq, +24 xd, +32 y, +40 K(512), +44 ntok, +48 ystr.")
    e("// kd: name=gemv_q8_512_dp4a_mt karg=56 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("  s_load_dword s31, s[0:1], 0x30")
    e("  v_lshrrev_b32 v1, 5, v0")
    e("  v_readfirstlane_b32 s16, v1")
    e("  v_and_b32 v1, 15, v0")                      # lane_k (0..15)
    e("  v_bfe_u32 v7, v0, 4, 1")                    # half-wave (0 or 1 -> +2 rows)
    e("  s_lshl_b32 s17, s2, 5")                     # tgidx * 32
    e("  s_lshl_b32 s16, s16, 2")                    # wave * 4
    e("  s_add_u32 s16, s17, s16")                   # first row r = tgidx*32 + wave*4
    e("  v_lshlrev_b32 v2, 5, v1")                   # xq: lane_k * 32
    e("  v_lshlrev_b32 v3, 3, v1")                   # xd: lane_k * 8
    e("  v_lshlrev_b32 v5, 10, v7")                  # hw * 1024 (2 rows * 512)
    e("  v_add_nc_u32 v5, v2, v5")                   # W0: lane_k * 32 + hw * 1024
    e("  v_lshlrev_b32 v4, 1, v1")                   # lane_k * 2
    e("  v_lshlrev_b32 v6, 6, v7")                   # hw * 64 (2 rows * 32 bytes)
    e("  v_add_nc_u32 v4, v4, v6")                   # W1: lane_k * 2 + hw * 64
    for i in range(16):
        e(f"  v_mov_b32 v{ACC + i}, 0")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_sub_u32 s19, s15, 1")
    for t in range(NT):
        e(f"  s_min_u32 s17, s19, {t}")
        e("  s_lshl_b32 s24, s17, 9")                # t * 512
        e(f"  s_add_u32 s{32 + 2 * t}, s8, s24")
        e(f"  s_addc_u32 s{33 + 2 * t}, s9, 0")
        e("  s_lshl_b32 s24, s17, 7")                # t * 128
        e(f"  s_add_u32 s{48 + 2 * t}, s10, s24")
        e(f"  s_addc_u32 s{49 + 2 * t}, s11, 0")
        e(f"  s_mul_i32 s24, s31, {t}")
        e(f"  s_add_u32 s{64 + 2 * t}, s12, s24")
        e(f"  s_addc_u32 s{65 + 2 * t}, s13, 0")
    e("  s_lshl_b32 s24, s16, 9")                    # (r * 512) lo
    e("  s_lshr_b32 s25, s16, 23")                   # (r * 512) hi
    e("  s_add_u32 s80, s4, s24")
    e("  s_addc_u32 s81, s5, s25")
    e("  s_add_u32 s82, s80, 512")
    e("  s_addc_u32 s83, s81, 0")
    e("  s_lshl_b32 s24, s16, 5")                    # (r * 32) lo (W1 row stride)
    e("  s_lshr_b32 s25, s16, 27")                   # (r * 32) hi
    e("  s_add_u32 s84, s6, s24")
    e("  s_addc_u32 s85, s7, s25")
    e("  s_add_u32 s86, s84, 32")
    e("  s_addc_u32 s87, s85, 0")

    for t in range(NT):
        xb = XQ + 8 * t
        e(f"  global_load_dwordx4 v[{xb}:{xb + 3}], v2, s[{32 + 2 * t}:{33 + 2 * t}]")
        e(f"  global_load_dwordx4 v[{xb + 4}:{xb + 7}], v2, s[{32 + 2 * t}:{33 + 2 * t}] offset:16")
        e(f"  global_load_dword v{XD + t}, v3, s[{48 + 2 * t}:{49 + 2 * t}]")
    for r in range(2):
        wb = W + 9 * r
        e(f"  global_load_dwordx4 v[{wb}:{wb + 3}], v5, s[{80 + 2 * r}:{81 + 2 * r}]")
        e(f"  global_load_dwordx4 v[{wb + 4}:{wb + 7}], v5, s[{80 + 2 * r}:{81 + 2 * r}] offset:16")
        e(f"  global_load_ushort v{wb + 8}, v4, s[{84 + 2 * r}:{85 + 2 * r}]")
    e("  s_waitcnt vmcnt(0)")

    for r in range(2):
        wb = W + 9 * r
        for t in range(NT):
            e(f"  v_mov_b32 v{T + t}, 0")
        for w in range(8):
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{wb + w}, v{XQ + 8 * t + w}, v{T + t}")
        e(f"  v_cvt_f32_f16 v{TMP}, v{wb + 8}")
        for t in range(NT):
            e(f"  v_cvt_f32_i32 v{C}, v{T + t}")
            e(f"  v_mul_f32 v{C}, v{C}, v{XD + t}")
            e(f"  v_fmac_f32 v{ACC + 8 * r + t}, v{TMP}, v{C}")

    for m in (8, 4, 2, 1):
        for i in range(16):
            e(f"  ds_swizzle_b32 v{XQ + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        for i in range(16):
            e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{XQ + i}")

    e("  s_mov_b32 exec_lo, 0x10001")
    e("  v_lshlrev_b32 v2, 3, v7")                   # hw * 8 bytes (2 floats)
    e("  s_lshl_b32 s17, s16, 2")
    for t in range(NT):
        e(f"  s_cmp_le_u32 s15, {t}")
        e("  s_cbranch_scc1 .Ldone")
        e(f"  v_mov_b32 v8, v{ACC + t}")
        e(f"  v_mov_b32 v9, v{ACC + 8 + t}")
        e(f"  s_add_u32 s24, s{64 + 2 * t}, s17")
        e(f"  s_addc_u32 s25, s{65 + 2 * t}, 0")
        e("  global_store_dwordx2 v2, v[8:9], s[24:25]")
    e(".Ldone:")
    e("  s_endpgm")
else:
    # gemv_q5k_dp4a_mt: Q5_K GEMV for NT=8 tokens, 2 rows/wave, 128 VGPRs (2 waves/SIMD!), DP4A!
    # kernarg (64 bytes):
    #   +0  u64 W0 (Q)
    #   +8  u64 W1 (QH)
    #   +16 u64 W2 (S)
    #   +24 u64 W3 (D)
    #   +32 u64 xq (int8[ntok][K], stride K)
    #   +40 u64 xd (interleaved (d, bs), stride K/4)
    #   +48 u64 y  (f32[ntok][N], stride ystr)
    #   +56 u32 K_ntok  (K | (ntok << 16))
    #   +60 u32 ystr
    NT = 8
    XQ = 8       # v8..v71:   8 tokens x 8 dwords
    XDBS = 72    # v72..v87:  8 tokens x 2 floats (even = d, odd = bs)
    ACC = 88     # v88..v103: 2 rows x 8 tokens
    W = 104      # v104..v110: 1 row x 7 VGPRs (Q:4, QH:1, S:1, D:1)
    T = 111      # v111..v118: 8 int32 dot4 accumulators
    C, TMP, TS, TA, TB = 119, 120, 121, 122, 123
    e("// doc: RDNA2 DP4A (v_dot4_i32_i8) Q5_K multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).")
    e("// doc: Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xdbs stride K/4.")
    e("// doc: kernarg (64 B): +0 Q, +8 QH, +16 S, +24 D, +32 xq, +40 xdbs, +48 y, +56 K|(ntok<<16), +60 ystr.")
    e("// kd: name=gemv_q5k_dp4a_mt karg=64 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")        # W0, W1, W2, W3
    e("  s_load_dwordx8 s[12:19], s[0:1], 0x20")      # xq, xd, y, K_ntok, ystr
    e("  v_lshrrev_b32 v1, 5, v0")
    e("  v_readfirstlane_b32 s30, v1")
    e("  v_and_b32 v1, 31, v0")
    e("  s_lshl_b32 s26, s2, 4")                      # tgidx * 16
    e("  s_lshl_b32 s30, s30, 1")                     # wave * 2
    e("  s_add_u32 s30, s26, s30")                    # first row r = tgidx*16 + wave*2
    e("  v_lshlrev_b32 v2, 5, v1")                    # xq: lane * 32
    e("  v_lshlrev_b32 v3, 4, v1")                    # Q:  lane * 16
    e("  v_lshlrev_b32 v4, 2, v1")                    # QH: lane * 4
    e("  v_lshlrev_b32 v5, 1, v1")                    # S:  lane * 2
    e("  v_lshrrev_b32 v6, 3, v1")                    # D:  (lane / 8) * 4
    e("  v_lshlrev_b32 v6, 2, v6")
    e("  v_lshlrev_b32 v7, 3, v1")                    # xdbs: lane * 8
    for i in range(16):
        e(f"  v_mov_b32 v{ACC + i}, 0")
    e("  s_mov_b32 s27, 0x0f0f0f0f")
    e("  s_movk_i32 s20, 0x400")                      # xq adv
    e("  s_movk_i32 s21, 0x200")                      # Q adv
    e("  s_movk_i32 s22, 0x80")                       # QH adv
    e("  s_movk_i32 s23, 0x40")                       # S adv
    e("  s_movk_i32 s24, 0x10")                       # D adv
    e("  s_movk_i32 s25, 0x100")                      # xdbs adv
    e("  s_waitcnt lgkmcnt(0)")
    # unpack s18 = K_ntok -> s26 = K, s31 = ntok; s19 = ystr
    e("  s_and_b32 s26, s18, 0xffff")                 # K
    e("  s_lshr_b32 s31, s18, 16")                    # ntok
    e("  s_lshr_b32 s18, s26, 10")                    # iters = K / 1024
    # build row pointers into s[80..95] (frees s[4:11]!)
    for kp, sh, first in ((4, 1, 80), (6, 3, 84), (8, 4, 88), (10, 6, 92)):
        e(f"  s_lshr_b32 s28, s26, {sh}")             # row stride
        e("  s_mul_i32 s2, s30, s28")
        e("  s_mul_hi_u32 s29, s30, s28")
        e(f"  s_add_u32 s{first}, s{kp}, s2")
        e(f"  s_addc_u32 s{first + 1}, s{kp + 1}, s29")
        e(f"  s_add_u32 s{first + 2}, s{first}, s28")
        e(f"  s_addc_u32 s{first + 3}, s{first + 1}, 0")
    e("  s_mov_b32 s29, 0x10101010")                  # Q5_K 5th-bit mask (after s29 scratch)
    # build token pointers: xq_t in s[32..47], xdbs_t in s[48..63], y_t in s[64..79]
    e("  s_lshr_b32 s4, s26, 2")                      # xdbs stride = K / 4
    e("  s_sub_u32 s5, s31, 1")                       # ntok - 1
    for t in range(NT):
        e(f"  s_min_u32 s6, s5, {t}")
        e("  s_mul_i32 s7, s6, s26")                  # t * K
        e(f"  s_add_u32 s{32 + 2 * t}, s12, s7")
        e(f"  s_addc_u32 s{33 + 2 * t}, s13, 0")
        e("  s_mul_i32 s7, s6, s4")                   # t * (K / 4)
        e(f"  s_add_u32 s{48 + 2 * t}, s14, s7")
        e(f"  s_addc_u32 s{49 + 2 * t}, s15, 0")
        e(f"  s_mul_i32 s7, s19, {t}")                # t * ystr
        e(f"  s_add_u32 s{64 + 2 * t}, s16, s7")
        e(f"  s_addc_u32 s{65 + 2 * t}, s17, 0")

    e(".Lloop:")
    for t in range(NT):
        xb = XQ + 8 * t
        e(f"  global_load_dwordx4 v[{xb}:{xb + 3}], v2, s[{32 + 2 * t}:{33 + 2 * t}]")
        e(f"  global_load_dwordx4 v[{xb + 4}:{xb + 7}], v2, s[{32 + 2 * t}:{33 + 2 * t}] offset:16")
        e(f"  global_load_dwordx2 v[{XDBS + 2 * t}:{XDBS + 2 * t + 1}], v7, s[{48 + 2 * t}:{49 + 2 * t}]")
    for r in range(2):
        e(f"  global_load_dwordx4 v[{W}:{W + 3}], v3, s[{80 + 2 * r}:{81 + 2 * r}]")
        e(f"  global_load_dword v{W + 4}, v4, s[{84 + 2 * r}:{85 + 2 * r}]")
        e(f"  global_load_ushort v{W + 5}, v5, s[{88 + 2 * r}:{89 + 2 * r}]")
        e(f"  global_load_dword v{W + 6}, v6, s[{92 + 2 * r}:{93 + 2 * r}]")
        e("  s_waitcnt vmcnt(0)")
        for t in range(NT):
            e(f"  v_mov_b32 v{T + t}, 0")
        for w in range(4):
            e(f"  v_and_b32 v{TMP}, s27, v{W + w}")
            e(f"  v_lshlrev_b32 v{TS}, {4 - w}, v{W + 4}")
            e(f"  v_and_or_b32 v{TMP}, v{TS}, s29, v{TMP}")
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{TMP}, v{XQ + 8 * t + w}, v{T + t}")
            e(f"  v_lshrrev_b32 v{TMP}, 4, v{W + w}")
            e(f"  v_and_b32 v{TMP}, s27, v{TMP}")
            hs = W + 4
            if w:
                e(f"  v_lshrrev_b32 v{TS}, {w}, v{W + 4}")
                hs = TS
            e(f"  v_and_or_b32 v{TMP}, v{hs}, s29, v{TMP}")
            for t in range(NT):
                e(f"  v_dot4_i32_i8 v{T + t}, v{TMP}, v{XQ + 8 * t + 4 + w}, v{T + t}")
        e(f"  v_cvt_f32_f16 v{TA}, v{W + 6}")
        e(f"  v_cvt_f32_ubyte0 v{C}, v{W + 5}")
        e(f"  v_mul_f32 v{TA}, v{TA}, v{C}")
        e(f"  v_lshrrev_b32 v{TB}, 16, v{W + 6}")
        e(f"  v_cvt_f32_f16 v{TB}, v{TB}")
        e(f"  v_cvt_f32_ubyte1 v{C}, v{W + 5}")
        e(f"  v_mul_f32 v{TB}, v{TB}, v{C}")
        for t in range(NT):
            a = ACC + 8 * r + t
            e(f"  v_cvt_f32_i32 v{C}, v{T + t}")
            e(f"  v_mul_f32 v{C}, v{C}, v{XDBS + 2 * t}")
            e(f"  v_fmac_f32 v{a}, v{TA}, v{C}")
            e(f"  v_mul_f32 v{C}, v{TB}, v{XDBS + 2 * t + 1}")
            e(f"  v_sub_f32 v{a}, v{a}, v{C}")

    e("  v_add_nc_u32 v2, s20, v2")
    e("  v_add_nc_u32 v3, s21, v3")
    e("  v_add_nc_u32 v4, s22, v4")
    e("  v_add_nc_u32 v5, s23, v5")
    e("  v_add_nc_u32 v6, s24, v6")
    e("  v_add_nc_u32 v7, s25, v7")
    e("  s_sub_u32 s18, s18, 1")
    e("  s_cmp_lg_u32 s18, 0")
    e("  s_cbranch_scc1 .Lloop")

    for m in (16, 8, 4, 2, 1):
        for i in range(16):
            e(f"  ds_swizzle_b32 v{XQ + i}, v{ACC + i} offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        for i in range(16):
            e(f"  v_add_f32 v{ACC + i}, v{ACC + i}, v{XQ + i}")

    e("  s_mov_b32 exec_lo, 1")
    e("  v_mov_b32 v2, 0")
    e("  s_lshl_b32 s17, s30, 2")                     # r * 4 bytes
    for t in range(NT):
        e(f"  s_cmp_le_u32 s31, {t}")
        e("  s_cbranch_scc1 .Ldone")
        e(f"  v_mov_b32 v8, v{ACC + t}")
        e(f"  v_mov_b32 v9, v{ACC + 8 + t}")
        e(f"  s_add_u32 s24, s{64 + 2 * t}, s17")
        e(f"  s_addc_u32 s25, s{65 + 2 * t}, 0")
        e("  global_store_dwordx2 v2, v[8:9], s[24:25]")
    e(".Ldone:")
    e("  s_endpgm")

print("\n".join(o))
