#!/usr/bin/env python3
"""gen_qsasel.py - write qsasel_kernel.s: the QSA cell list for one token, nv <= 32768.

One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
Thread t keeps blocks 128 t .. 128 t + 127 in v64..v191 (read once). The threshold T (the
ntop-th largest) comes from a radix select, 8 bits per pass with an LDS histogram; then
per thread counts of > T and == T, two scans give each thread its ties and output slot.
kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
"""
o = []
e = o.append
H, SA, SB, RES = 0, 1024, 2048, 3072
e("// kd: name=qsasel karg=32 lds=3200 vgprs=200 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx4 s[4:7], s[0:1], 0x0")
e("  s_load_dwordx2 s[8:9], s[0:1], 0x10")
e("  s_load_dword s10, s[0:1], 0x18")
e("  v_lshlrev_b32 v5, 2, v0")                 # 4 t
e("  v_mov_b32 v9, 0")
e("  s_waitcnt lgkmcnt(0)")
e("  s_load_dword s11, s[6:7], 0x4")
e("  s_waitcnt lgkmcnt(0)")
e("  s_add_u32 s11, s11, 1")                    # n
e("  s_lshr_b32 s12, s11, 2")                   # nv
e("  s_cmp_gt_u32 s12, s10")
e("  s_cbranch_scc1 .Lsel")
e("  s_mov_b32 s16, 0")
e(".Ldense:")
e("  v_add_nc_u32 v3, s16, v0")
e("  v_cmp_gt_u32 vcc_lo, s11, v3")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_lshlrev_b32 v4, 2, v3")
e("  global_store_dword v4, v3, s[8:9] offset:4")
e("  s_mov_b32 exec_lo, s15")
e("  s_add_u32 s16, s16, 0x100")
e("  s_cmp_lt_u32 s16, s11")
e("  s_cbranch_scc1 .Ldense")
e("  s_mov_b32 s18, s11")
e("  s_branch .Lcount")
e(".Lsel:")
e("  v_lshlrev_b32 v6, 9, v0")                  # 512 t
for i in range(32):
    e(f"  global_load_dwordx4 v[{64 + 4 * i}:{67 + 4 * i}], v6, s[4:5] offset:{16 * i}")
e("  v_lshlrev_b32 v17, 7, v0")                 # first block of the thread
e("  v_sub_nc_u32 v10, s12, v17")
e("  s_movk_i32 s24, 0x80")
e("  v_med3_i32 v10, v10, 0, s24")              # valid blocks of the thread
e("  v_mov_b32 v11, 1")
e("  s_mov_b32 s20, 0")                         # prefix
e("  s_mov_b32 s21, 0")                         # mask
e("  s_mov_b32 s22, s10")                       # k: rank still to find among prefix matches
e("  s_waitcnt vmcnt(0)")


def scan(vin, vout, tag):
    """exclusive scan of vin over the 256 threads -> vout (uses v6, v7, v8)"""
    e(f"  ds_write_b32 v5, {vin} offset:{SA}")
    e(f"  v_mov_b32 v8, {vin}")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    cur, oth = SA, SB
    off = 1
    while off < 256:
        e(f"  v_cmp_le_u32 vcc_lo, {off}, v0")
        e("  s_and_saveexec_b32 s51, vcc_lo")
        e(f"  v_subrev_nc_u32 v6, {4 * off}, v5")
        e(f"  ds_read_b32 v7, v6 offset:{cur}")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_add_nc_u32 v8, v8, v7")
        e("  s_mov_b32 exec_lo, s51")
        e(f"  ds_write_b32 v5, v8 offset:{oth}")
        e("  s_waitcnt lgkmcnt(0)")
        e("  s_barrier")
        cur, oth = oth, cur
        off *= 2
    e(f"  v_sub_nc_u32 {vout}, v8, {vin}")


def loop(tag, body):
    e("  s_mov_b32 s40, 0")
    e(f".L{tag}:")
    e("  s_mov_b32 m0, s40")
    e("  v_movrels_b32 v1, v64")
    e("  v_cmp_lt_u32 vcc_lo, s40, v10")        # j < valid
    body()
    e("  s_add_u32 s40, s40, 1")
    e("  s_cmpk_lt_u32 s40, 0x80")
    e(f"  s_cbranch_scc1 .L{tag}")


for p, sh in enumerate((24, 16, 8, 0)):
    e(f"  ds_write_b32 v5, v9 offset:{H}")       # clear the histogram
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")

    def hist():
        e("  v_and_b32 v2, s21, v1")
        e("  v_cmp_eq_u32 s50, s20, v2")
        e("  s_and_b32 s50, s50, vcc_lo")
        e("  s_and_saveexec_b32 s51, s50")
        e(f"  v_bfe_u32 v2, v1, {sh}, 8")
        e("  v_lshlrev_b32 v2, 2, v2")
        e(f"  ds_add_u32 v2, v11 offset:{H}")
        e("  s_mov_b32 exec_lo, s51")
    loop(f"h{p}", hist)
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_sub_nc_u32 v6, 0x3fc, v5")           # bucket 255 - t: descending
    e(f"  ds_read_b32 v12, v6 offset:{H}")
    e("  s_waitcnt lgkmcnt(0)")
    scan("v12", "v13", f"r{p}")                 # v13 = matches in higher buckets
    e("  v_add_nc_u32 v14, v13, v12")
    e("  v_cmp_le_u32 s50, s22, v14")           # k <= inclusive
    e("  v_cmp_gt_u32 s52, s22, v13")           # k > exclusive
    e("  s_and_b32 s50, s50, s52")
    e("  s_and_saveexec_b32 s51, s50")
    e("  v_sub_nc_u32 v15, 0xff, v0")
    e("  v_sub_nc_u32 v16, s22, v13")
    e(f"  ds_write_b32 v9, v15 offset:{RES}")
    e(f"  ds_write_b32 v9, v16 offset:{RES + 4}")
    e("  s_mov_b32 exec_lo, s51")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e(f"  ds_read_b64 v[15:16], v9 offset:{RES}")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_readfirstlane_b32 s23, v15")
    e("  v_readfirstlane_b32 s22, v16")
    e(f"  s_lshl_b32 s23, s23, {sh}")
    e("  s_or_b32 s20, s20, s23")
    e(f"  s_or_b32 s21, s21, {255 << sh:#x}")
    e("  s_barrier")                             # everyone has read RES before reuse
# s20 = T, s22 = ties to take
e("  v_mov_b32 v12, 0")                          # > T
e("  v_mov_b32 v13, 0")                          # == T


def cnt():
    e("  v_cmp_lt_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cndmask_b32_e64 v2, 0, 1, s50")
    e("  v_add_nc_u32 v12, v12, v2")
    e("  v_cmp_eq_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cndmask_b32_e64 v2, 0, 1, s50")
    e("  v_add_nc_u32 v13, v13, v2")


loop("cnt", cnt)
scan("v13", "v14", "q")                         # ties before the thread
e("  v_sub_nc_u32 v14, s22, v14")
e("  v_max_i32 v14, 0, v14")
e("  v_min_u32 v14, v14, v13")                  # ties this thread takes
e("  v_add_nc_u32 v18, v12, v14")
scan("v18", "v15", "o")                         # first output slot
e("  v_mov_b32 v16, 0")                          # ties taken so far


def emit():
    e("  v_cmp_lt_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cmp_eq_u32 s52, s20, v1")
    e("  v_cmp_lt_u32 s53, v16, v14")
    e("  s_and_b32 s52, s52, s53")
    e("  s_and_b32 s52, s52, vcc_lo")
    e("  s_or_b32 s54, s50, s52")
    e("  s_and_saveexec_b32 s51, s54")
    e("  v_add_nc_u32 v2, s40, v17")
    e("  v_lshlrev_b32 v3, 2, v2")
    e("  v_lshlrev_b32 v4, 4, v15")
    e("  global_store_dword v4, v3, s[8:9] offset:4")
    e("  v_add_nc_u32 v3, 1, v3")
    e("  global_store_dword v4, v3, s[8:9] offset:8")
    e("  v_add_nc_u32 v3, 1, v3")
    e("  global_store_dword v4, v3, s[8:9] offset:12")
    e("  v_add_nc_u32 v3, 1, v3")
    e("  global_store_dword v4, v3, s[8:9] offset:16")
    e("  v_add_nc_u32 v15, 1, v15")
    e("  s_mov_b32 exec_lo, s52")
    e("  v_add_nc_u32 v16, 1, v16")
    e("  s_mov_b32 exec_lo, s51")


loop("emit", emit)
e("  s_and_b32 s19, s11, 3")
e("  s_lshl_b32 s18, s10, 2")
e("  s_lshl_b32 s14, s12, 2")
e("  v_cmp_gt_u32 vcc_lo, s19, v0")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_add_nc_u32 v3, s14, v0")
e("  v_add_nc_u32 v4, s18, v0")
e("  v_lshlrev_b32 v4, 2, v4")
e("  global_store_dword v4, v3, s[8:9] offset:4")
e("  s_mov_b32 exec_lo, s15")
e("  s_add_u32 s18, s18, s19")
e(".Lcount:")
e("  v_cmp_eq_u32 vcc_lo, 0, v0")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_mov_b32 v3, s18")
e("  global_store_dword v9, v3, s[8:9]")
e("  s_mov_b32 exec_lo, s15")
e("  s_endpgm")
open("qsasel_kernel.s", "w").write("\n".join(o) + "\n")
