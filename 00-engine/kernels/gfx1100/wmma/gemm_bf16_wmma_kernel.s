// kd: name=gemm_bf16_wmma karg=56 lds=10240 vgprs=80 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_wmma.py bf16
// doc:
// doc: RDNA3 64x64 software-pipelined Matrix Core (v_wmma_f32_16x16x16_bf16) BF16 GEMM
// doc: with fused single-dispatch deterministic Split-K reduction.
// doc: Workgroup: 256 threads (8 wave32s) = 64x64 tile, 10240 B LDS, 80 VGPRs.
// doc: Launch: wg=256, lds=10240, grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256.
// doc: Kernarg (56 B): +0 W, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok,
// doc:                 +44 x_stride, +48 y_stride, +52 packed (m_shift | (sk_shift << 8)).
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b64 s[16:17], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s21, v1
  s_lshr_b32 s22, s21, 2
  s_and_b32 s23, s21, 3
  v_and_b32 v1, 15, v0
  v_bfe_u32 v2, v0, 4, 1
  v_lshrrev_b32 v12, 2, v0
  v_and_b32 v13, 3, v0
  v_mov_b32 v56, 0
  v_mov_b32 v57, 0
  v_mov_b32 v58, 0
  v_mov_b32 v59, 0
  v_mov_b32 v60, 0
  v_mov_b32 v61, 0
  v_mov_b32 v62, 0
  v_mov_b32 v63, 0
  v_mov_b32 v64, 0
  v_mov_b32 v65, 0
  v_mov_b32 v66, 0
  v_mov_b32 v67, 0
  v_mov_b32 v68, 0
  v_mov_b32 v69, 0
  v_mov_b32 v70, 0
  v_mov_b32 v71, 0
  s_movk_i32 s38, 80
  v_mul_u32_u24 v6, s38, v12
  v_lshlrev_b32 v14, 4, v13
  v_add_nc_u32 v6, v6, v14
  s_movk_i32 s39, 5120
  v_add_nc_u32 v7, s39, v6
  v_and_b32 v8, 63, v0
  v_lshlrev_b32 v8, 2, v8
  s_lshl_b32 s34, s22, 5
  v_add_nc_u32 v9, s34, v1
  v_mul_u32_u24 v9, s38, v9
  s_lshl_b32 s35, s23, 4
  v_add_nc_u32 v10, s35, v1
  v_lshlrev_b32 v11, 2, v10
  v_mul_u32_u24 v10, s38, v10
  v_add_nc_u32 v10, s39, v10
  s_mov_b32 s30, 0x07060302
  s_mov_b32 s31, 0x7fff
  s_movk_i32 s33, 128
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s56, s17, 8
  s_and_b32 s57, s17, 0xff
  s_lshl_b32 s58, 1, s56
  s_sub_u32 s58, s58, 1
  s_and_b32 s59, s2, s58
  s_lshr_b32 s60, s2, s56
  s_lshl_b32 s18, 1, s57
  s_sub_u32 s18, s18, 1
  s_and_b32 s19, s60, s18
  s_lshl_b32 s19, s19, 6
  s_cmp_lt_u32 s19, s14
  s_cbranch_scc0 .Ldone
  s_lshr_b32 s20, s60, s57
  s_lshl_b32 s20, s20, 6
  s_sub_u32 s27, s13, s20
  s_min_u32 s27, s27, 64
  s_sub_u32 s27, s27, 1
  s_sub_u32 s28, s14, 1
  s_lshr_b32 s54, s12, 5
  s_lshr_b32 s54, s54, s56
  s_mul_i32 s61, s59, s54
  v_add_nc_u32 v14, s19, v12
  v_min_u32 v14, s28, v14
  v_mul_lo_u32 v3, v14, s15
  v_lshlrev_b32 v14, 5, v13
  v_add_nc_u32 v3, v3, v14
  s_lshl_b32 s24, s61, 7
  v_add_nc_u32 v3, s24, v3
  s_lshl_b32 s26, s12, 1
  s_mul_i32 s24, s20, s26
  s_mul_hi_u32 s25, s20, s26
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, s25
  v_min_u32 v14, s27, v12
  v_mul_lo_u32 v4, v14, s26
  v_lshlrev_b32 v14, 4, v13
  v_add_nc_u32 v4, v4, v14
  s_lshl_b32 s24, s61, 6
  v_add_nc_u32 v4, s24, v4
  s_mov_b32 s29, 0
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  global_load_b128 v[24:27], v4, s[4:5] offset:0
  v_add_nc_u32 v3, s33, v3
  v_add_nc_u32 v4, 64, v4
.Lloop:
  s_waitcnt vmcnt(0)
  ds_store_b128 v7, v[24:27]
  v_bfe_u32 v28, v16, 16, 1
  v_add_nc_u32 v28, s31, v28
  v_add_nc_u32 v16, v16, v28
  v_bfe_u32 v29, v17, 16, 1
  v_add_nc_u32 v29, s31, v29
  v_add_nc_u32 v17, v17, v29
  v_perm_b32 v16, v17, v16, s30
  v_bfe_u32 v28, v18, 16, 1
  v_add_nc_u32 v28, s31, v28
  v_add_nc_u32 v18, v18, v28
  v_bfe_u32 v29, v19, 16, 1
  v_add_nc_u32 v29, s31, v29
  v_add_nc_u32 v19, v19, v29
  v_perm_b32 v17, v19, v18, s30
  v_bfe_u32 v28, v20, 16, 1
  v_add_nc_u32 v28, s31, v28
  v_add_nc_u32 v20, v20, v28
  v_bfe_u32 v29, v21, 16, 1
  v_add_nc_u32 v29, s31, v29
  v_add_nc_u32 v21, v21, v29
  v_perm_b32 v18, v21, v20, s30
  v_bfe_u32 v28, v22, 16, 1
  v_add_nc_u32 v28, s31, v28
  v_add_nc_u32 v22, v22, v28
  v_bfe_u32 v29, v23, 16, 1
  v_add_nc_u32 v29, s31, v29
  v_add_nc_u32 v23, v23, v29
  v_perm_b32 v19, v23, v22, s30
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s29, s29, 1
  s_cmp_lt_u32 s29, s54
  s_cbranch_scc0 .Lno_pf
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  global_load_b128 v[24:27], v4, s[4:5] offset:0
  v_add_nc_u32 v3, s33, v3
  v_add_nc_u32 v4, 64, v4
.Lno_pf:
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[72:75], v9 offset:1280
  ds_load_b128 v[76:79], v9 offset:1296
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_bf16 v[56:63], v[32:39], v[40:47], v[56:63]
  v_wmma_f32_16x16x16_bf16 v[64:71], v[72:79], v[40:47], v[64:71]
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  ds_load_b128 v[72:75], v9 offset:1312
  ds_load_b128 v[76:79], v9 offset:1328
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_bf16 v[56:63], v[32:39], v[40:47], v[56:63]
  v_wmma_f32_16x16x16_bf16 v[64:71], v[72:79], v[40:47], v[64:71]
  s_cmp_lt_u32 s29, s54
  s_cbranch_scc0 .Lepilogue
  s_barrier
  s_branch .Lloop
.Lepilogue:
  s_cmp_eq_u32 s56, 0
  s_cbranch_scc1 .Lepilogue_direct
  s_lshl_b32 s26, s2, 14
  s_add_u32 s26, s26, 4096
  s_add_u32 s24, s10, s26
  s_addc_u32 s25, s11, 0
  s_movk_i32 s26, 4096
  v_lshlrev_b32 v32, 4, v0
  v_add_nc_u32 v33, s26, v32
  v_add_nc_u32 v34, s26, v33
  v_add_nc_u32 v35, s26, v34
  global_store_b128 v32, v[56:59], s[24:25] glc dlc
  global_store_b128 v33, v[60:63], s[24:25] glc dlc
  global_store_b128 v34, v[64:67], s[24:25] glc dlc
  global_store_b128 v35, v[68:71], s[24:25] glc dlc
  s_waitcnt_vscnt null, 0x0
  s_barrier
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s27, vcc_lo
  s_cbranch_execz .Lsk_not0
  s_lshl_b32 s28, s60, 2
  v_mov_b32 v36, s28
  v_mov_b32 v37, 1
  global_atomic_add_u32 v38, v36, v37, s[10:11] glc
  s_waitcnt vmcnt(0)
  v_readfirstlane_b32 s28, v38
  s_cmp_eq_u32 s28, s58
  s_cselect_b32 s28, 1, 0
  v_mov_b32 v38, s28
  v_mov_b32 v39, 0
  ds_store_b32 v39, v38
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Lsk_not0
  global_store_b32 v36, v39, s[10:11] glc dlc
.Lsk_not0:
  s_mov_b32 exec_lo, s27
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v39, 0
  ds_load_b32 v38, v39
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s28, v38
  s_cmp_eq_u32 s28, 0
  s_cbranch_scc1 .Ldone
  s_lshl_b32 s28, s60, s56
  s_lshl_b32 s28, s28, 14
  s_add_u32 s28, s28, 4096
  s_add_u32 s24, s10, s28
  s_addc_u32 s25, s11, 0
  s_add_u32 s29, s58, 1
  s_movk_i32 s30, 16384
  global_load_b128 v[56:59], v32, s[24:25] glc dlc
  global_load_b128 v[60:63], v33, s[24:25] glc dlc
  global_load_b128 v[64:67], v34, s[24:25] glc dlc
  global_load_b128 v[68:71], v35, s[24:25] glc dlc
  s_add_u32 s24, s24, s30
  s_addc_u32 s25, s25, 0
  s_sub_u32 s29, s29, 1
  s_waitcnt vmcnt(0)
.Lsk_red:
  global_load_b128 v[36:39], v32, s[24:25] glc dlc
  global_load_b128 v[40:43], v33, s[24:25] glc dlc
  global_load_b128 v[44:47], v34, s[24:25] glc dlc
  global_load_b128 v[48:51], v35, s[24:25] glc dlc
  s_add_u32 s24, s24, s30
  s_addc_u32 s25, s25, 0
  s_waitcnt vmcnt(0)
  v_add_f32 v56, v56, v36
  v_add_f32 v57, v57, v37
  v_add_f32 v58, v58, v38
  v_add_f32 v59, v59, v39
  v_add_f32 v60, v60, v40
  v_add_f32 v61, v61, v41
  v_add_f32 v62, v62, v42
  v_add_f32 v63, v63, v43
  v_add_f32 v64, v64, v44
  v_add_f32 v65, v65, v45
  v_add_f32 v66, v66, v46
  v_add_f32 v67, v67, v47
  v_add_f32 v68, v68, v48
  v_add_f32 v69, v69, v49
  v_add_f32 v70, v70, v50
  v_add_f32 v71, v71, v51
  s_sub_u32 s29, s29, 1
  s_cmp_lg_u32 s29, 0
  s_cbranch_scc1 .Lsk_red
.Lepilogue_direct:
  s_add_u32 s35, s20, s35
  v_add_nc_u32 v12, s35, v1
  v_cmp_lt_u32 vcc_lo, v12, s13
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Ldone
  s_add_u32 s34, s19, s34
  v_add_nc_u32 v13, s34, v2
  v_mul_lo_u32 v14, v13, s16
  v_lshlrev_b32 v15, 2, v12
  v_add_nc_u32 v14, v14, v15
  s_lshl_b32 s37, s16, 1
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v56, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v57, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v58, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v59, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v60, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v61, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v62, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v63, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v64, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v65, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v66, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v67, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v68, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v69, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v70, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s14
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v71, s[8:9]
.Ldone:
  s_endpgm
