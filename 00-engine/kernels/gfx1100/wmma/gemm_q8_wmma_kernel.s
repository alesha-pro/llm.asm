// kd: name=gemm_q8_wmma karg=56 lds=23552 vgprs=96 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_wmma.py q8
// doc:
// doc: RDNA3 64x64 K=128-coalesced software-pipelined Matrix Core Q8_0-SoA GEMM
// doc: with fused single-dispatch deterministic Split-K reduction (K % 128 == 0).
// doc: Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.
// doc: Launch: wg=256, lds=23552, grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256.
// doc: Kernarg (56 B): +0 W0, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok,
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
  s_movk_i32 s40, 272
  v_mul_u32_u24 v7, s40, v12
  v_lshlrev_b32 v14, 6, v13
  v_add_nc_u32 v7, v7, v14
  v_add_nc_u32 v7, s39, v7
  v_and_b32 v8, 63, v0
  v_lshlrev_b32 v8, 2, v8
  s_lshl_b32 s34, s22, 5
  v_add_nc_u32 v9, s34, v1
  v_mul_u32_u24 v9, s38, v9
  s_lshl_b32 s35, s23, 4
  v_add_nc_u32 v10, s35, v1
  v_lshlrev_b32 v11, 2, v10
  v_mul_u32_u24 v10, s40, v10
  v_add_nc_u32 v10, s39, v10
  s_mov_b32 s30, 0x80808080
  s_mov_b32 s31, 0xd800d800
  s_movk_i32 s33, 128
  s_mov_b32 s62, 0x477fe000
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
  s_lshr_b32 s54, s12, 7
  s_lshr_b32 s54, s54, s56
  s_mul_i32 s61, s59, s54
  v_add_nc_u32 v14, s19, v12
  v_min_u32 v14, s28, v14
  v_mul_lo_u32 v3, v14, s15
  v_lshlrev_b32 v14, 5, v13
  v_add_nc_u32 v3, v3, v14
  s_lshl_b32 s24, s61, 9
  v_add_nc_u32 v3, s24, v3
  s_mul_i32 s24, s13, s12
  s_mul_hi_u32 s25, s13, s12
  s_add_u32 s46, s4, s24
  s_addc_u32 s47, s5, s25
  s_mul_i32 s24, s20, s12
  s_mul_hi_u32 s25, s20, s12
  s_add_u32 s44, s4, s24
  s_addc_u32 s45, s5, s25
  s_lshr_b32 s26, s12, 4
  s_mul_i32 s24, s20, s26
  s_mul_hi_u32 s25, s20, s26
  s_add_u32 s46, s46, s24
  s_addc_u32 s47, s47, s25
  v_min_u32 v14, s27, v12
  v_mul_lo_u32 v4, v14, s12
  v_lshlrev_b32 v14, 5, v13
  v_add_nc_u32 v4, v4, v14
  s_lshl_b32 s24, s61, 7
  v_add_nc_u32 v4, s24, v4
  v_and_b32 v14, 63, v0
  v_min_u32 v14, s27, v14
  v_mul_lo_u32 v5, v14, s26
  s_lshl_b32 s24, s61, 3
  v_add_nc_u32 v5, s24, v5
  s_mov_b32 s29, 0
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s33, v3
  global_load_b128 v[24:27], v4, s[44:45] offset:0
  global_load_b128 v[28:31], v4, s[44:45] offset:16
  s_cmp_lt_u32 s21, 2
  s_cbranch_scc0 .Lno_dl_pro
  global_load_b64 v[80:81], v5, s[46:47]
.Lno_dl_pro:
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, 8, v5
.Lloop:
  s_waitcnt vmcnt(0)
  v_med3_f32 v16, v16, -s62, s62
  v_med3_f32 v17, v17, -s62, s62
  v_med3_f32 v18, v18, -s62, s62
  v_med3_f32 v19, v19, -s62, s62
  v_med3_f32 v20, v20, -s62, s62
  v_med3_f32 v21, v21, -s62, s62
  v_med3_f32 v22, v22, -s62, s62
  v_med3_f32 v23, v23, -s62, s62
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
  ds_store_b128 v6, v[16:19]
  v_xor_b32 v24, s30, v24
  v_xor_b32 v25, s30, v25
  v_cvt_f32_ubyte0 v32, v24
  v_cvt_f32_ubyte1 v33, v24
  v_cvt_f32_ubyte2 v34, v24
  v_cvt_f32_ubyte3 v35, v24
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v34, v35
  v_cvt_f32_ubyte0 v34, v25
  v_cvt_f32_ubyte1 v35, v25
  v_cvt_f32_ubyte2 v36, v25
  v_cvt_f32_ubyte3 v37, v25
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v36, v37
  v_pk_add_f16 v32, v32, s31
  v_pk_add_f16 v33, v33, s31
  v_pk_add_f16 v34, v34, s31
  v_pk_add_f16 v35, v35, s31
  ds_store_b128 v7, v[32:35] offset:0
  v_xor_b32 v26, s30, v26
  v_xor_b32 v27, s30, v27
  v_cvt_f32_ubyte0 v32, v26
  v_cvt_f32_ubyte1 v33, v26
  v_cvt_f32_ubyte2 v34, v26
  v_cvt_f32_ubyte3 v35, v26
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v34, v35
  v_cvt_f32_ubyte0 v34, v27
  v_cvt_f32_ubyte1 v35, v27
  v_cvt_f32_ubyte2 v36, v27
  v_cvt_f32_ubyte3 v37, v27
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v36, v37
  v_pk_add_f16 v32, v32, s31
  v_pk_add_f16 v33, v33, s31
  v_pk_add_f16 v34, v34, s31
  v_pk_add_f16 v35, v35, s31
  ds_store_b128 v7, v[32:35] offset:16
  v_xor_b32 v28, s30, v28
  v_xor_b32 v29, s30, v29
  v_cvt_f32_ubyte0 v32, v28
  v_cvt_f32_ubyte1 v33, v28
  v_cvt_f32_ubyte2 v34, v28
  v_cvt_f32_ubyte3 v35, v28
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v34, v35
  v_cvt_f32_ubyte0 v34, v29
  v_cvt_f32_ubyte1 v35, v29
  v_cvt_f32_ubyte2 v36, v29
  v_cvt_f32_ubyte3 v37, v29
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v36, v37
  v_pk_add_f16 v32, v32, s31
  v_pk_add_f16 v33, v33, s31
  v_pk_add_f16 v34, v34, s31
  v_pk_add_f16 v35, v35, s31
  ds_store_b128 v7, v[32:35] offset:32
  v_xor_b32 v30, s30, v30
  v_xor_b32 v31, s30, v31
  v_cvt_f32_ubyte0 v32, v30
  v_cvt_f32_ubyte1 v33, v30
  v_cvt_f32_ubyte2 v34, v30
  v_cvt_f32_ubyte3 v35, v30
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v34, v35
  v_cvt_f32_ubyte0 v34, v31
  v_cvt_f32_ubyte1 v35, v31
  v_cvt_f32_ubyte2 v36, v31
  v_cvt_f32_ubyte3 v37, v31
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v36, v37
  v_pk_add_f16 v32, v32, s31
  v_pk_add_f16 v33, v33, s31
  v_pk_add_f16 v34, v34, s31
  v_pk_add_f16 v35, v35, s31
  ds_store_b128 v7, v[32:35] offset:48
  s_cmp_lt_u32 s21, 2
  s_cbranch_scc0 .Lno_dstore
  v_cvt_f32_f16 v32, v80
  v_lshrrev_b32 v33, 16, v80
  v_cvt_f32_f16 v33, v33
  v_cvt_f32_f16 v34, v81
  v_lshrrev_b32 v35, 16, v81
  v_cvt_f32_f16 v35, v35
  ds_store_b32 v8, v32 offset:22528
  ds_store_b32 v8, v33 offset:22784
  ds_store_b32 v8, v34 offset:23040
  ds_store_b32 v8, v35 offset:23296
.Lno_dstore:
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s33, v3
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22528
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  ds_load_b128 v[88:91], v9 offset:1312
  ds_load_b128 v[92:95], v9 offset:1328
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
  v_fmac_f32 v56, v14, v48
  v_fmac_f32 v64, v14, v72
  v_fmac_f32 v57, v14, v49
  v_fmac_f32 v65, v14, v73
  v_fmac_f32 v58, v14, v50
  v_fmac_f32 v66, v14, v74
  v_fmac_f32 v59, v14, v51
  v_fmac_f32 v67, v14, v75
  v_fmac_f32 v60, v14, v52
  v_fmac_f32 v68, v14, v76
  v_fmac_f32 v61, v14, v53
  v_fmac_f32 v69, v14, v77
  v_fmac_f32 v62, v14, v54
  v_fmac_f32 v70, v14, v78
  v_fmac_f32 v63, v14, v55
  v_fmac_f32 v71, v14, v79
  s_barrier
  s_waitcnt vmcnt(0)
  v_med3_f32 v16, v16, -s62, s62
  v_med3_f32 v17, v17, -s62, s62
  v_med3_f32 v18, v18, -s62, s62
  v_med3_f32 v19, v19, -s62, s62
  v_med3_f32 v20, v20, -s62, s62
  v_med3_f32 v21, v21, -s62, s62
  v_med3_f32 v22, v22, -s62, s62
  v_med3_f32 v23, v23, -s62, s62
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
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s33, v3
  ds_load_b128 v[40:43], v10 offset:64
  ds_load_b128 v[44:47], v10 offset:80
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22784
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:96
  ds_load_b128 v[44:47], v10 offset:112
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  ds_load_b128 v[88:91], v9 offset:1312
  ds_load_b128 v[92:95], v9 offset:1328
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
  v_fmac_f32 v56, v14, v48
  v_fmac_f32 v64, v14, v72
  v_fmac_f32 v57, v14, v49
  v_fmac_f32 v65, v14, v73
  v_fmac_f32 v58, v14, v50
  v_fmac_f32 v66, v14, v74
  v_fmac_f32 v59, v14, v51
  v_fmac_f32 v67, v14, v75
  v_fmac_f32 v60, v14, v52
  v_fmac_f32 v68, v14, v76
  v_fmac_f32 v61, v14, v53
  v_fmac_f32 v69, v14, v77
  v_fmac_f32 v62, v14, v54
  v_fmac_f32 v70, v14, v78
  v_fmac_f32 v63, v14, v55
  v_fmac_f32 v71, v14, v79
  s_barrier
  s_waitcnt vmcnt(0)
  v_med3_f32 v16, v16, -s62, s62
  v_med3_f32 v17, v17, -s62, s62
  v_med3_f32 v18, v18, -s62, s62
  v_med3_f32 v19, v19, -s62, s62
  v_med3_f32 v20, v20, -s62, s62
  v_med3_f32 v21, v21, -s62, s62
  v_med3_f32 v22, v22, -s62, s62
  v_med3_f32 v23, v23, -s62, s62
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
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s33, v3
  ds_load_b128 v[40:43], v10 offset:128
  ds_load_b128 v[44:47], v10 offset:144
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23040
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:160
  ds_load_b128 v[44:47], v10 offset:176
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  ds_load_b128 v[88:91], v9 offset:1312
  ds_load_b128 v[92:95], v9 offset:1328
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
  v_fmac_f32 v56, v14, v48
  v_fmac_f32 v64, v14, v72
  v_fmac_f32 v57, v14, v49
  v_fmac_f32 v65, v14, v73
  v_fmac_f32 v58, v14, v50
  v_fmac_f32 v66, v14, v74
  v_fmac_f32 v59, v14, v51
  v_fmac_f32 v67, v14, v75
  v_fmac_f32 v60, v14, v52
  v_fmac_f32 v68, v14, v76
  v_fmac_f32 v61, v14, v53
  v_fmac_f32 v69, v14, v77
  v_fmac_f32 v62, v14, v54
  v_fmac_f32 v70, v14, v78
  v_fmac_f32 v63, v14, v55
  v_fmac_f32 v71, v14, v79
  s_barrier
  s_waitcnt vmcnt(0)
  v_med3_f32 v16, v16, -s62, s62
  v_med3_f32 v17, v17, -s62, s62
  v_med3_f32 v18, v18, -s62, s62
  v_med3_f32 v19, v19, -s62, s62
  v_med3_f32 v20, v20, -s62, s62
  v_med3_f32 v21, v21, -s62, s62
  v_med3_f32 v22, v22, -s62, s62
  v_med3_f32 v23, v23, -s62, s62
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
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_add_u32 s29, s29, 1
  s_cmp_lt_u32 s29, s54
  s_cbranch_scc0 .Lno_pf
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s33, v3
  global_load_b128 v[24:27], v4, s[44:45] offset:0
  global_load_b128 v[28:31], v4, s[44:45] offset:16
  s_cmp_lt_u32 s21, 2
  s_cbranch_scc0 .Lno_dl_nxt
  global_load_b64 v[80:81], v5, s[46:47]
.Lno_dl_nxt:
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, 8, v5
.Lno_pf:
  ds_load_b128 v[40:43], v10 offset:192
  ds_load_b128 v[44:47], v10 offset:208
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23296
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:224
  ds_load_b128 v[44:47], v10 offset:240
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  ds_load_b128 v[88:91], v9 offset:1312
  ds_load_b128 v[92:95], v9 offset:1328
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
  v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
  v_fmac_f32 v56, v14, v48
  v_fmac_f32 v64, v14, v72
  v_fmac_f32 v57, v14, v49
  v_fmac_f32 v65, v14, v73
  v_fmac_f32 v58, v14, v50
  v_fmac_f32 v66, v14, v74
  v_fmac_f32 v59, v14, v51
  v_fmac_f32 v67, v14, v75
  v_fmac_f32 v60, v14, v52
  v_fmac_f32 v68, v14, v76
  v_fmac_f32 v61, v14, v53
  v_fmac_f32 v69, v14, v77
  v_fmac_f32 v62, v14, v54
  v_fmac_f32 v70, v14, v78
  v_fmac_f32 v63, v14, v55
  v_fmac_f32 v71, v14, v79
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
