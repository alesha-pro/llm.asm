// kd: name=qsasel karg=32 lds=33024 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 QSA cell list for one decode token (one group of 256 threads). n = pos + 1,
// doc: nv = n / 4 complete blocks. nv <= ntop: list = 0..pos. Otherwise the ntop blocks with
// doc: the highest scores (ties at the threshold taken in block order), in block order,
// doc: 4 cells each, then the n % 4 cells of the incomplete block. list[0] = count, cells
// doc: follow. nv <= 8192 (scores live in LDS). Scores are >= 0, so their bits order as u32;
// doc: the threshold is found bit by bit (largest T with count(score >= T) >= ntop).
// doc: kernarg +0 scores f32 [max_seq / 4], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dword s10, s[0:1], 0x18
  v_lshlrev_b32 v1, 2, v0
  v_lshrrev_b32 v2, 5, v0
  v_readfirstlane_b32 s13, v2
  v_lshlrev_b32 v8, 2, v2
  v_mov_b32 v9, 0
  s_waitcnt lgkmcnt(0)
  s_load_dword s11, s[6:7], 0x4
  s_waitcnt lgkmcnt(0)
  s_add_u32 s11, s11, 1
  s_lshr_b32 s12, s11, 2
  s_cmp_gt_u32 s12, s10
  s_cbranch_scc1 .Lsel
  s_mov_b32 s16, 0
.Ldense:
  v_add_nc_u32 v3, s16, v0
  v_cmp_gt_u32 vcc_lo, s11, v3
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32 v4, 2, v3
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s16, s16, 0x100
  s_cmp_lt_u32 s16, s11
  s_cbranch_scc1 .Ldense
  s_mov_b32 s18, s11
  s_branch .Lcount
.Lsel:
  s_add_u32 s17, s12, 0x3ff
  s_and_b32 s17, s17, 0xfffffc00
  s_mov_b32 s16, 0
.Lload:
  v_add_nc_u32 v3, s16, v0
  v_mov_b32 v5, 0
  v_cmp_gt_u32 vcc_lo, s12, v3
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32 v4, 2, v3
  global_load_dword v5, v4, s[4:5]
  s_waitcnt vmcnt(0)
  s_mov_b32 exec_lo, s15
  v_lshlrev_b32 v4, 2, v3
  ds_write_b32 v4, v5 offset:256
  s_add_u32 s16, s16, 0x100
  s_cmp_lt_u32 s16, s17
  s_cbranch_scc1 .Lload
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_lshl_b32 s17, s17, 2
  s_mov_b32 s20, 0
  s_brev_b32 s21, 2
.Lbit:
  s_or_b32 s22, s20, s21
  v_mov_b32 v6, 0
  s_mov_b32 s16, 0
.Lc:
  v_lshl_add_u32 v4, v0, 4, s16
  ds_read_b128 v[20:23], v4 offset:256
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, s22, v20
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v21
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v22
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v23
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  s_add_u32 s16, s16, 0x1000
  s_cmp_lt_u32 s16, s17
  s_cbranch_scc1 .Lc
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_write_b32 v8, v6
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v9
  ds_read_b128 v[16:19], v9 offset:16
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_add_nc_u32 v12, v12, v13
  v_add_nc_u32 v12, v12, v14
  v_add_nc_u32 v12, v12, v15
  v_add_nc_u32 v12, v12, v16
  v_add_nc_u32 v12, v12, v17
  v_add_nc_u32 v12, v12, v18
  v_add_nc_u32 v12, v12, v19
  v_readfirstlane_b32 s23, v12

  s_cmp_ge_u32 s23, s10
  s_cselect_b32 s20, s22, s20
  s_lshr_b32 s21, s21, 1
  s_cmp_lg_u32 s21, 0
  s_cbranch_scc1 .Lbit
  s_add_u32 s22, s20, 1
  v_mov_b32 v6, 0
  s_mov_b32 s16, 0
.Lg:
  v_lshl_add_u32 v4, v0, 4, s16
  ds_read_b128 v[20:23], v4 offset:256
  s_waitcnt lgkmcnt(0)
  v_cmp_le_u32 vcc_lo, s22, v20
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v21
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v22
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  v_cmp_le_u32 vcc_lo, s22, v23
  v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
  s_add_u32 s16, s16, 0x1000
  s_cmp_lt_u32 s16, s17
  s_cbranch_scc1 .Lg
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v6, v6, v7
  ds_write_b32 v8, v6
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v9
  ds_read_b128 v[16:19], v9 offset:16
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_add_nc_u32 v12, v12, v13
  v_add_nc_u32 v12, v12, v14
  v_add_nc_u32 v12, v12, v15
  v_add_nc_u32 v12, v12, v16
  v_add_nc_u32 v12, v12, v17
  v_add_nc_u32 v12, v12, v18
  v_add_nc_u32 v12, v12, v19
  v_readfirstlane_b32 s24, v12

  s_sub_u32 s25, s10, s24
  s_mov_b32 s26, 0
  s_mov_b32 s27, 0
  s_mov_b32 s16, 0
.Lcp:
  v_add_nc_u32 v3, s16, v0
  v_lshlrev_b32 v4, 2, v3
  ds_read_b32 v5, v4 offset:256
  s_waitcnt lgkmcnt(0)
  v_cmp_gt_u32_e64 s30, s12, v3
  v_cmp_eq_u32_e64 s31, s20, v5
  s_and_b32 s31, s31, s30
  v_cmp_lt_u32_e64 s33, s20, v5
  s_and_b32 s33, s33, s30
  v_mbcnt_lo_u32_b32 v6, s31, 0
  s_bcnt1_i32_b32 s34, s31
  v_mov_b32 v7, s34
  ds_write_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v9
  ds_read_b128 v[16:19], v9 offset:16
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s36, 0
  s_mov_b32 s37, 0
  v_readfirstlane_b32 s35, v12
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 0
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v13
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 1
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v14
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 2
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v15
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 3
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v16
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 4
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v17
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 5
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v18
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 6
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v19
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 7
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_add_nc_u32 v6, s36, v6
  v_add_nc_u32 v6, s26, v6
  v_cmp_gt_u32_e64 s38, s25, v6
  s_and_b32 s38, s38, s31
  s_or_b32 s38, s38, s33
  s_add_u32 s26, s26, s37
  v_mbcnt_lo_u32_b32 v6, s38, 0
  s_bcnt1_i32_b32 s34, s38
  v_mov_b32 v7, s34
  ds_write_b32 v8, v7
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[12:15], v9
  ds_read_b128 v[16:19], v9 offset:16
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s36, 0
  s_mov_b32 s37, 0
  v_readfirstlane_b32 s35, v12
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 0
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v13
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 1
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v14
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 2
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v15
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 3
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v16
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 4
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v17
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 5
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v18
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 6
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_readfirstlane_b32 s35, v19
  s_add_u32 s37, s37, s35
  s_cmp_gt_u32 s13, 7
  s_cselect_b32 s35, s35, 0
  s_add_u32 s36, s36, s35
  v_add_nc_u32 v6, s36, v6
  v_add_nc_u32 v6, s27, v6
  s_add_u32 s27, s27, s37
  s_and_saveexec_b32 s39, s38
  v_lshlrev_b32 v6, 4, v6
  v_lshlrev_b32 v10, 2, v3
  v_add_nc_u32 v11, 1, v10
  v_add_nc_u32 v12, 2, v10
  v_add_nc_u32 v13, 3, v10
  global_store_dword v6, v10, s[8:9] offset:4
  global_store_dword v6, v11, s[8:9] offset:8
  global_store_dword v6, v12, s[8:9] offset:12
  global_store_dword v6, v13, s[8:9] offset:16
  s_mov_b32 exec_lo, s39
  s_add_u32 s16, s16, 0x100
  s_cmp_lt_u32 s16, s12
  s_cbranch_scc1 .Lcp
  s_and_b32 s19, s11, 3
  s_lshl_b32 s18, s10, 2
  s_lshl_b32 s14, s12, 2
  v_cmp_gt_u32 vcc_lo, s19, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_add_nc_u32 v3, s14, v0
  v_add_nc_u32 v4, s18, v0
  v_lshlrev_b32 v4, 2, v4
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s18, s18, s19
.Lcount:
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_mov_b32 v3, s18
  global_store_dword v9, v3, s[8:9]
  s_mov_b32 exec_lo, s15
  s_endpgm
