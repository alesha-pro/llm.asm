#!/usr/bin/env python3
"""gen_attn.py - write attn256s_kernel.s and attncomb_kernel.s: QSA attention split over keys.

attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
f32) relative to its max, then max and sum. Groups past the count exit at once.
attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
gate = qg[h * 512 + 256 + t].
attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
  +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
"""
NS, CH, PB = 17, 128, 1040
LOG2E, NLOG2E = "0x3fb8aa3b", "0xbfb8aa3b"


def swz(e, v, t, op, n=5):
    for k in (16, 8, 4, 2, 1)[:n]:
        e(f"  ds_swizzle_b32 v{t}, v{v} offset:swizzle(SWAP,{k})")
        e("  s_waitcnt lgkmcnt(0)")
        e(f"  {op} v{v}, v{v}, v{t}")


def split():
    o = []
    e = o.append
    e("// kd: name=attn256s karg=64 lds=1664 vgprs=72 rsrc2=RSRC2_KARG_TGIDX")
    for line in __doc__.strip().splitlines()[2:]:
        e("// doc: " + line if line else "// doc:")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("  s_load_dwordx4 s[16:19], s[0:1], 0x30")
    e("  v_lshlrev_b32 v1, 2, v0")             # 4 t
    e("  v_lshrrev_b32 v2, 5, v0")
    e("  v_readfirstlane_b32 s27, v2")          # wave
    e("  v_and_b32 v2, 31, v0")                 # lane
    e("  s_and_b32 s30, s2, 15")                # h
    e("  s_lshr_b32 s31, s2, 4")                # split
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_mov_b32 s28, s18")
    e("  s_mov_b32 s29, s19")
    e("  s_load_dword s19, s[28:29], 0x0")      # count
    e(f"  s_mul_i32 s33, s31, {CH}")             # start
    e("  s_lshr_b32 s20, s30, 3")
    e("  s_mul_i32 s20, s20, s14")
    e("  s_lshl_b32 s20, s20, 9")                # f16 cache rows: 512 bytes
    e("  s_add_u32 s6, s6, s20")
    e("  s_addc_u32 s7, s7, 0")
    e("  s_add_u32 s8, s8, s20")
    e("  s_addc_u32 s9, s9, 0")
    e("  s_lshl_b32 s21, s30, 10")
    e("  s_add_u32 s4, s4, s21")
    e("  s_addc_u32 s5, s5, 0")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_cmp_ge_u32 s33, s19")
    e("  s_cbranch_scc1 .Lend")
    e("  s_sub_u32 s34, s19, s33")
    e(f"  s_min_u32 s34, s34, {CH}")             # n
    e("  global_load_dword v3, v1, s[4:5]")
    e("  s_waitcnt vmcnt(0)")
    e("  ds_write_b32 v1, v3")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_lshlrev_b32 v4, 5, v2")
    e("  v_lshlrev_b32 v9, 4, v2")              # lane's 8 halves of a K row
    e("  v_lshrrev_b32 v70, 1, v1")             # 2 t: V half of this thread
    e("  ds_read_b128 v[20:23], v4")
    e("  ds_read_b128 v[24:27], v4 offset:16")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_lshl_b32 s22, s27, 2")               # first key of this wave
    e(".Lscore:")
    e("  s_cmp_ge_u32 s22, s34")
    e("  s_cbranch_scc1 .Lscored")
    e("  s_add_u32 s23, s22, s33")
    e("  s_lshl_b32 s23, s23, 2")
    e("  s_add_u32 s23, s23, 4")
    e("  s_load_dwordx4 s[40:43], s[28:29], s23")
    e("  s_waitcnt lgkmcnt(0)")
    for u in range(4):
        e(f"  s_add_u32 s24, s22, {u}")
        e("  s_cmp_lt_u32 s24, s34")
        e(f"  s_cselect_b32 s{40 + u}, s{40 + u}, 0")
        e(f"  s_lshl_b32 s{40 + u}, s{40 + u}, 9")
    for u in range(4):
        e(f"  v_add_nc_u32 v5, s{40 + u}, v9")
        e(f"  global_load_dwordx4 v[{32 + 8 * u}:{35 + 8 * u}], v5, s[6:7]")
    e("  s_waitcnt vmcnt(0)")
    for u in range(4):                          # 8 halves -> 8 floats in place
        for i in range(4):
            src, lo = 32 + 8 * u + i, 28 + 8 * u + 2 * i
            e(f"  v_cvt_f32_f16 v{lo}, v{src}")
            e(f"  v_lshrrev_b32 v{lo + 1}, 16, v{src}")
            e(f"  v_cvt_f32_f16 v{lo + 1}, v{lo + 1}")
    for u in range(4):
        d = 60 + u
        e(f"  v_mul_f32 v{d}, v{28 + 8 * u}, v20")
        for i in range(1, 8):
            e(f"  v_fmac_f32 v{d}, v{28 + 8 * u + i}, v{20 + i}")
    for k in (16, 8, 4, 2, 1):
        for u in range(4):
            e(f"  ds_swizzle_b32 v{64 + u}, v{60 + u} offset:swizzle(SWAP,{k})")
        e("  s_waitcnt lgkmcnt(0)")
        for u in range(4):
            e(f"  v_add_f32 v{60 + u}, v{60 + u}, v{64 + u}")
    e("  s_lshl_b32 s23, s22, 2")
    e("  v_mov_b32 v7, s23")
    for u in range(4):
        e(f"  v_mul_f32 v{60 + u}, s15, v{60 + u}")
        e(f"  ds_write_b32 v7, v{60 + u} offset:{1024 + 4 * u}")
    e("  s_add_u32 s22, s22, 32")
    e("  s_branch .Lscore")
    e(".Lscored:")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    # max over n <= 128 scores: thread t < n
    e("  v_mov_b32 v6, 0xff800000")
    e("  v_cmp_gt_u32 vcc_lo, s34, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  ds_read_b32 v6, v1 offset:1024")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_mov_b32 exec_lo, s24")
    swz(e, 6, 7, "v_max_f32")
    e("  v_lshrrev_b32 v10, 5, v0")
    e("  v_lshlrev_b32 v10, 2, v10")            # 4 * wave
    e("  ds_write_b32 v10, v6 offset:1600")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_mov_b32 v11, 0")
    e("  ds_read_b128 v[12:15], v11 offset:1600")
    e("  ds_read_b128 v[16:19], v11 offset:1616")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_max_f32 v12, v12, v13")
    for r in range(14, 20):
        e(f"  v_max_f32 v12, v{r}, v12")       # v12 = max
    e("  v_mov_b32 v6, 0")
    e("  v_cmp_gt_u32 vcc_lo, s34, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  ds_read_b32 v8, v1 offset:1024")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_sub_f32 v8, v8, v12")
    e(f"  v_mul_f32 v8, {LOG2E}, v8")
    e("  v_exp_f32 v8, v8")
    e("  v_mov_b32 v6, v8")
    e("  ds_write_b32 v1, v8 offset:1024")
    e("  s_mov_b32 exec_lo, s24")
    # zero the 8 slots after n for the unrolled PV loop
    e("  v_cmp_gt_u32 vcc_lo, 8, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  s_lshl_b32 s23, s34, 2")
    e("  v_add_nc_u32 v9, s23, v1")
    e("  v_mov_b32 v8, 0")
    e("  ds_write_b32 v9, v8 offset:1024")
    e("  s_mov_b32 exec_lo, s24")
    swz(e, 6, 7, "v_add_f32")
    e("  ds_write_b32 v10, v6 offset:1632")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  ds_read_b128 v[16:19], v11 offset:1632")
    e("  ds_read_b128 v[60:63], v11 offset:1648")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_f32 v13, v16, v17")
    for r in (18, 19, 60, 61, 62, 63):
        e(f"  v_add_f32 v13, v{r}, v13")       # v13 = sum
    # PV: thread = dim
    e("  v_mov_b32 v6, 0")
    e("  s_mov_b32 s22, 0")
    e(".Lpv:")
    e("  s_add_u32 s23, s22, s33")
    e("  s_lshl_b32 s23, s23, 2")
    e("  s_add_u32 s23, s23, 4")
    e("  s_load_dwordx8 s[40:47], s[28:29], s23")
    e("  s_lshl_b32 s25, s22, 2")
    e("  v_mov_b32 v7, s25")
    e("  ds_read_b128 v[50:53], v7 offset:1024")
    e("  ds_read_b128 v[54:57], v7 offset:1040")
    e("  s_waitcnt lgkmcnt(0)")
    for u in range(8):
        e(f"  s_add_u32 s24, s22, {u}")
        e("  s_cmp_lt_u32 s24, s34")
        e(f"  s_cselect_b32 s{40 + u}, s{40 + u}, 0")
        e(f"  s_lshl_b32 s{40 + u}, s{40 + u}, 9")
    for u in range(8):
        e(f"  v_add_nc_u32 v{30 + u}, s{40 + u}, v70")
        e(f"  global_load_ushort v{40 + u}, v{30 + u}, s[8:9]")
    e("  s_waitcnt vmcnt(0)")
    for u in range(8):
        e(f"  v_cvt_f32_f16 v{40 + u}, v{40 + u}")
    for u in range(8):
        e(f"  v_fmac_f32 v6, v{50 + u}, v{40 + u}")
    e("  s_add_u32 s22, s22, 8")
    e("  s_cmp_lt_u32 s22, s34")
    e("  s_cbranch_scc1 .Lpv")
    e(f"  s_mul_i32 s23, s30, {NS * PB}")
    e(f"  s_mul_i32 s25, s31, {PB}")
    e("  s_add_u32 s23, s23, s25")
    e("  s_add_u32 s10, s10, s23")
    e("  s_addc_u32 s11, s11, 0")
    e("  global_store_dword v1, v6, s[10:11]")
    e("  v_cmp_eq_u32 vcc_lo, 0, v0")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e("  v_mov_b32 v14, 0")
    e("  global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024")
    e(".Lend:")
    e("  s_endpgm")
    return o


def comb():
    o = []
    e = o.append
    e("// kd: name=attncomb karg=32 lds=0 vgprs=48 rsrc2=RSRC2_KARG_TGIDX")
    e("// doc: see attn256s_kernel.s (tools/gen_attn.py)")
    e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
    e("  v_lshlrev_b32 v1, 2, v0")
    e("  v_and_b32 v2, 31, v0")                 # lane
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_load_dword s19, s[10:11], 0x0")      # count
    e(f"  s_mul_i32 s20, s2, {NS * PB}")
    e("  s_add_u32 s4, s4, s20")
    e("  s_addc_u32 s5, s5, 0")                 # part of head h
    e("  s_lshl_b32 s21, s2, 10")
    e("  s_add_u32 s6, s6, s21")
    e("  s_addc_u32 s7, s7, 0")                 # out
    e("  s_lshl_b32 s21, s2, 11")
    e("  s_add_u32 s8, s8, s21")
    e("  s_addc_u32 s9, s9, 0")                 # qg
    e("  v_add_nc_u32 v5, 0x400, v1")
    e("  global_load_dword v40, v5, s[8:9]")    # gate
    e("  s_waitcnt lgkmcnt(0)")
    e(f"  s_add_u32 s19, s19, {CH - 1}")
    e("  s_lshr_b32 s19, s19, 7")               # parts
    # lane s < parts: m, l of part s
    e("  v_mov_b32 v10, 0xf149f2ca")            # -1e30
    e("  v_mov_b32 v11, 0")
    e("  v_cmp_gt_u32 vcc_lo, s19, v2")
    e("  s_and_saveexec_b32 s24, vcc_lo")
    e(f"  v_mul_u32_u24 v3, {PB}, v2")
    e("  global_load_dwordx2 v[10:11], v3, s[4:5] offset:1024")
    e("  s_waitcnt vmcnt(0)")
    e("  s_mov_b32 exec_lo, s24")
    e("  v_mov_b32 v12, v10")
    swz(e, 12, 7, "v_max_f32")                  # v12 = M
    e("  v_sub_f32 v13, v10, v12")
    e(f"  v_mul_f32 v13, {LOG2E}, v13")
    e("  v_exp_f32 v13, v13")                   # w of part lane
    e("  v_mul_f32 v14, v13, v11")
    swz(e, 14, 7, "v_add_f32")                  # v14 = L
    e("  v_mov_b32 v3, v1")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s19, {s}")
        e("  s_cbranch_scc1 .Lw")
        e(f"  global_load_dword v{20 + s}, v3, s[4:5]")
        e(f"  v_add_nc_u32 v3, {PB}, v3")
    e(".Lw:")
    e("  s_waitcnt vmcnt(0)")
    e("  v_mov_b32 v6, 0")
    for s in range(NS):
        e(f"  s_cmp_le_u32 s19, {s}")
        e("  s_cbranch_scc1 .Ld")
        e(f"  v_readlane_b32 s30, v13, {s}")
        e(f"  v_fmac_f32 v6, s30, v{20 + s}")
    e(".Ld:")
    e("  v_rcp_f32 v14, v14")
    e("  v_mul_f32 v6, v6, v14")
    e(f"  v_mul_f32 v40, {NLOG2E}, v40")
    e("  v_exp_f32 v40, v40")
    e("  v_add_f32 v40, 1.0, v40")
    e("  v_rcp_f32 v40, v40")
    e("  v_mul_f32 v6, v6, v40")
    e("  global_store_dword v1, v6, s[6:7]")
    e("  s_endpgm")
    return o


open("attn256s_kernel.s", "w").write("\n".join(split()) + "\n")
open("attncomb_kernel.s", "w").write("\n".join(comb()) + "\n")
