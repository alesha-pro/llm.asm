// kd: name=gemm_q4k_moe512_wmma karg=32 lds=1344 vgprs=64 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_moe_wmma.py q4k512
// doc: RDNA3 16-token WMMA grouped Q4_K Down projection (N=2048, K=512).
// doc: 2 waves (64 threads)/WG: 32 output rows x 16 tokens; W_va==0 fast-zeros Y8.
// doc: Grid = n_groups * 64 * 64, wg = 64, lds = 1344 B, 128-byte group descriptor.
// doc: Kernarg (32 B): +0 desc_base, +8 x_base, +16 y_base, +24 K, +28 N.
  s_load_b256 s[4:11], s[0:1], 0x0
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s12, v1
  s_lshr_b32 s13, s2, 6
  s_and_b32 s14, s2, 63
  s_lshl_b32 s14, s14, 5
  s_lshl_b32 s15, s12, 4
  s_add_u32 s14, s14, s15
  v_and_b32 v1, 15, v0
  v_bfe_u32 v2, v0, 4, 1
  v_lshrrev_b32 v20, 2, v0
  v_and_b32 v21, 3, v0
  s_movk_i32 s38, 80
  v_mul_u32_u24 v7, s38, v20
  v_lshlrev_b32 v22, 4, v21
  v_add_nc_u32 v7, v7, v22
  v_mul_u32_u24 v12, s38, v1
  v_lshlrev_b32 v8, 2, v20
  v_lshlrev_b32 v9, 2, v2
  v_mov_b32 v10, v21
  v_mov_b32 v56, 0
  v_mov_b32 v57, 0
  v_mov_b32 v58, 0
  v_mov_b32 v59, 0
  v_mov_b32 v60, 0
  v_mov_b32 v61, 0
  v_mov_b32 v62, 0
  v_mov_b32 v63, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_mov_b32 s30, 0xc800c800
  s_movk_i32 s31, 128
  s_mov_b32 s44, 0x477fe000
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s22, s13, 4
  s_lshr_b32 s23, s13, 28
  s_add_u32 s22, s4, s22
  s_addc_u32 s23, s5, s23
  s_load_b128 s[40:43], s[22:23], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s42
  s_sub_u32 s22, s20, 1
  v_min_u32 v3, v20, s22
  v_add_nc_u32 v3, s43, v3
  v_lshlrev_b32 v3, 11, v3
  v_lshlrev_b32 v22, 5, v21
  v_add_nc_u32 v3, v3, v22
  s_mov_b64 s[4:5], s[40:41]
  s_cmp_eq_u64 s[4:5], 0
  s_cbranch_scc1 .Lstore
  s_mul_i32 s24, s11, s10
  s_lshr_b32 s25, s24, 1
  s_add_u32 s16, s4, s25
  s_addc_u32 s17, s5, 0
  s_lshr_b32 s25, s24, 4
  s_add_u32 s18, s16, s25
  s_addc_u32 s19, s17, 0
  s_lshr_b32 s32, s10, 1
  s_mul_i32 s24, s14, s32
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  s_lshr_b32 s33, s10, 4
  s_mul_i32 s24, s14, s33
  s_add_u32 s16, s16, s24
  s_addc_u32 s17, s17, 0
  s_lshr_b32 s34, s10, 6
  s_mul_i32 s24, s14, s34
  s_add_u32 s18, s18, s24
  s_addc_u32 s19, s19, 0
  v_mul_lo_u32 v4, v1, s32
  v_mul_lo_u32 v5, v1, s33
  v_mul_lo_u32 v6, v1, s34
  s_mov_b32 s21, 0
  s_lshr_b32 s35, s10, 5
.Lloop:
  s_lshr_b32 s36, s21, 3
  s_lshl_b32 s36, s36, 2
  v_add_nc_u32 v15, s36, v6
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  global_load_b128 v[24:27], v4, s[4:5]
  global_load_u16 v13, v5, s[16:17]
  global_load_b32 v14, v15, s[18:19]
  v_add_nc_u32 v3, s31, v3
  v_add_nc_u32 v4, 16, v4
  v_add_nc_u32 v5, 2, v5
  s_waitcnt vmcnt(3)
  v_med3_f32 v16, v16, -s44, s44
  v_med3_f32 v17, v17, -s44, s44
  v_med3_f32 v18, v18, -s44, s44
  v_med3_f32 v19, v19, -s44, s44
  v_med3_f32 v20, v20, -s44, s44
  v_med3_f32 v21, v21, -s44, s44
  v_med3_f32 v22, v22, -s44, s44
  v_med3_f32 v23, v23, -s44, s44
  v_add_f32 v28, v16, v17
  v_add_f32 v29, v18, v19
  v_add_f32 v30, v20, v21
  v_add_f32 v31, v22, v23
  v_add_f32 v28, v28, v29
  v_add_f32 v30, v30, v31
  v_add_f32 v28, v28, v30
  ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v28, v28, v29
  ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v28, v28, v29
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v7, v[16:19]
  v_cmp_eq_u32 vcc_lo, 0, v10
  s_and_saveexec_b32 s37, vcc_lo
  ds_store_b32 v8, v28 offset:1280
  s_mov_b32 exec_lo, s37
  s_waitcnt lgkmcnt(0) vmcnt(0)
  s_barrier
  ds_load_b128 v[32:35], v12 offset:0
  ds_load_b128 v[36:39], v12 offset:16
  v_and_b32 v20, s27, v24
  v_cvt_f32_ubyte0 v40, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v40, v40, v15
  v_cvt_f32_ubyte2 v41, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v41, v41, v15
  v_pk_add_f16 v40, v40, s30
  v_pk_add_f16 v41, v41, s30
  v_and_b32 v20, s27, v25
  v_cvt_f32_ubyte0 v42, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v42, v42, v15
  v_cvt_f32_ubyte2 v43, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v43, v43, v15
  v_pk_add_f16 v42, v42, s30
  v_pk_add_f16 v43, v43, s30
  v_and_b32 v20, s27, v26
  v_cvt_f32_ubyte0 v44, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v44, v44, v15
  v_cvt_f32_ubyte2 v45, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v45, v45, v15
  v_pk_add_f16 v44, v44, s30
  v_pk_add_f16 v45, v45, s30
  v_and_b32 v20, s27, v27
  v_cvt_f32_ubyte0 v46, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v46, v46, v15
  v_cvt_f32_ubyte2 v47, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v47, v47, v15
  v_pk_add_f16 v46, v46, s30
  v_pk_add_f16 v47, v47, s30
  v_mov_b32 v48, 0
  v_mov_b32 v49, 0
  v_mov_b32 v50, 0
  v_mov_b32 v51, 0
  v_mov_b32 v52, 0
  v_mov_b32 v53, 0
  v_mov_b32 v54, 0
  v_mov_b32 v55, 0
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  ds_load_b128 v[32:35], v12 offset:32
  ds_load_b128 v[36:39], v12 offset:48
  v_lshrrev_b32 v20, 4, v24
  v_and_b32 v20, s27, v20
  v_cvt_f32_ubyte0 v40, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v40, v40, v15
  v_cvt_f32_ubyte2 v41, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v41, v41, v15
  v_pk_add_f16 v40, v40, s30
  v_pk_add_f16 v41, v41, s30
  v_lshrrev_b32 v20, 4, v25
  v_and_b32 v20, s27, v20
  v_cvt_f32_ubyte0 v42, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v42, v42, v15
  v_cvt_f32_ubyte2 v43, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v43, v43, v15
  v_pk_add_f16 v42, v42, s30
  v_pk_add_f16 v43, v43, s30
  v_lshrrev_b32 v20, 4, v26
  v_and_b32 v20, s27, v20
  v_cvt_f32_ubyte0 v44, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v44, v44, v15
  v_cvt_f32_ubyte2 v45, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v45, v45, v15
  v_pk_add_f16 v44, v44, s30
  v_pk_add_f16 v45, v45, s30
  v_lshrrev_b32 v20, 4, v27
  v_and_b32 v20, s27, v20
  v_cvt_f32_ubyte0 v46, v20
  v_cvt_f32_ubyte1 v15, v20
  v_cvt_pk_rtz_f16_f32 v46, v46, v15
  v_cvt_f32_ubyte2 v47, v20
  v_cvt_f32_ubyte3 v15, v20
  v_cvt_pk_rtz_f16_f32 v47, v47, v15
  v_pk_add_f16 v46, v46, s30
  v_pk_add_f16 v47, v47, s30
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  ds_load_b32 v32, v9 offset:1280
  ds_load_b32 v33, v9 offset:1288
  ds_load_b32 v34, v9 offset:1296
  ds_load_b32 v35, v9 offset:1304
  ds_load_b32 v36, v9 offset:1312
  ds_load_b32 v37, v9 offset:1320
  ds_load_b32 v38, v9 offset:1328
  ds_load_b32 v39, v9 offset:1336
  v_cvt_f32_f16 v15, v14
  v_cvt_f32_ubyte0 v20, v13
  v_mul_f32 v15, v15, v20
  v_lshrrev_b32 v21, 16, v14
  v_cvt_f32_f16 v21, v21
  v_cvt_f32_ubyte1 v22, v13
  v_mul_f32 v21, v21, v22
  v_mul_f32 v20, 0x41000000, v15
  v_sub_f32 v20, v20, v21
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v48
  v_fmac_f32 v56, v20, v32
  v_fmac_f32 v57, v15, v49
  v_fmac_f32 v57, v20, v33
  v_fmac_f32 v58, v15, v50
  v_fmac_f32 v58, v20, v34
  v_fmac_f32 v59, v15, v51
  v_fmac_f32 v59, v20, v35
  v_fmac_f32 v60, v15, v52
  v_fmac_f32 v60, v20, v36
  v_fmac_f32 v61, v15, v53
  v_fmac_f32 v61, v20, v37
  v_fmac_f32 v62, v15, v54
  v_fmac_f32 v62, v20, v38
  v_fmac_f32 v63, v15, v55
  v_fmac_f32 v63, v20, v39
  s_barrier
  s_add_u32 s21, s21, 1
  s_cmp_lt_u32 s21, s35
  s_cbranch_scc1 .Lloop
.Lstore:
  v_add_nc_u32 v15, s14, v1
  v_lshlrev_b32 v15, 2, v15
  v_mov_b32 v20, v2
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v56, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v57, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v58, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v59, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v60, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v61, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v62, s[8:9]
  v_add_nc_u32 v20, 2, v20
  v_cmp_lt_u32 vcc_lo, v20, s20
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  v_add_nc_u32 v21, s43, v20
  v_lshlrev_b32 v21, 13, v21
  v_add_nc_u32 v21, v15, v21
  global_store_b32 v21, v63, s[8:9]
.Ldone:
  s_endpgm
