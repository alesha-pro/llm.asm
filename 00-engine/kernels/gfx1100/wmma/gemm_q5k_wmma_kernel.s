// kd: name=gemm_q5k_wmma karg=48 lds=24832 vgprs=96 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_wmma.py q5k
// doc:
// doc: RDNA3 64x64 8-wave K=256-coalesced software-pipelined repacked Q5_K GEMM.
// doc: Contiguous repacked W layout: [Q (NK/2) | QH (NK/8) | S (NK/16) | D (NK/64)].
// doc: Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.
// doc: Launch: wg=256, lds=24832, grid = (((N + 63) >> 6) << m_shift) * 256.
// doc: Kernarg (48 B): +0 W0, +8 x, +16 y, +24 K, +28 N, +32 ntok, +36 m_shift,
// doc:                 +40 x_stride, +44 y_stride.
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s21, v1
  s_lshr_b32 s22, s21, 2
  s_and_b32 s23, s21, 3
  v_and_b32 v1, 15, v0
  v_bfe_u32 v2, v0, 4, 1
  v_lshrrev_b32 v30, 2, v0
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
  v_mul_u32_u24 v6, s38, v30
  v_lshlrev_b32 v14, 4, v13
  v_add_nc_u32 v6, v6, v14
  s_movk_i32 s39, 5120
  s_movk_i32 s40, 272
  v_mul_u32_u24 v7, s40, v30
  v_lshlrev_b32 v14, 6, v13
  v_add_nc_u32 v7, v7, v14
  v_add_nc_u32 v7, s39, v7
  v_lshlrev_b32 v8, 8, v13
  v_lshlrev_b32 v81, 2, v30
  v_add_nc_u32 v8, v8, v81
  s_lshl_b32 s34, s22, 5
  v_add_nc_u32 v9, s34, v1
  v_mul_u32_u24 v9, s38, v9
  s_lshl_b32 s35, s23, 4
  v_add_nc_u32 v10, s35, v1
  v_lshlrev_b32 v11, 2, v10
  v_mul_u32_u24 v10, s40, v10
  v_add_nc_u32 v10, s39, v10
  s_movk_i32 s41, 24576
  v_add_nc_u32 v80, s34, v2
  v_lshlrev_b32 v80, 2, v80
  v_add_nc_u32 v80, s41, v80
  s_mov_b32 s30, 0x0f0f0f0f
  s_mov_b32 s31, 0x10101010
  s_mov_b32 s32, 0x80000000
  s_movk_i32 s33, 128
  s_mov_b32 s42, 0xcc00cc00
  s_mov_b32 s43, 0x41800000
  s_movk_i32 s56, 1024
  s_mov_b32 s62, 0x477fe000
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s18, 1, s13
  s_sub_u32 s18, s18, 1
  s_and_b32 s19, s2, s18
  s_lshl_b32 s19, s19, 6
  s_cmp_lt_u32 s19, s12
  s_cbranch_scc0 .Ldone
  s_lshr_b32 s20, s2, s13
  s_lshl_b32 s20, s20, 6
  s_sub_u32 s27, s11, s20
  s_min_u32 s27, s27, 64
  s_sub_u32 s27, s27, 1
  s_sub_u32 s28, s12, 1
  v_add_nc_u32 v14, s19, v30
  v_min_u32 v14, s28, v14
  v_mul_lo_u32 v3, v14, s14
  v_lshlrev_b32 v14, 5, v13
  v_add_nc_u32 v3, v3, v14
  s_mul_i32 s24, s11, s10
  s_mul_hi_u32 s25, s11, s10
  s_mov_b64 s[44:45], s[4:5]
  s_lshr_b32 s52, s24, 1
  s_lshl_b32 s53, s25, 31
  s_or_b32 s52, s52, s53
  s_lshr_b32 s53, s25, 1
  s_add_u32 s46, s44, s52
  s_addc_u32 s47, s45, s53
  s_lshr_b32 s52, s24, 3
  s_lshl_b32 s53, s25, 29
  s_or_b32 s52, s52, s53
  s_lshr_b32 s53, s25, 3
  s_add_u32 s48, s46, s52
  s_addc_u32 s49, s47, s53
  s_lshr_b32 s52, s24, 4
  s_lshl_b32 s53, s25, 28
  s_or_b32 s52, s52, s53
  s_lshr_b32 s53, s25, 4
  s_add_u32 s50, s48, s52
  s_addc_u32 s51, s49, s53
  s_lshr_b32 s26, s10, 1
  s_mul_i32 s52, s20, s26
  s_mul_hi_u32 s53, s20, s26
  s_add_u32 s44, s44, s52
  s_addc_u32 s45, s45, s53
  s_lshr_b32 s26, s10, 3
  s_mul_i32 s52, s20, s26
  s_mul_hi_u32 s53, s20, s26
  s_add_u32 s46, s46, s52
  s_addc_u32 s47, s47, s53
  s_lshr_b32 s26, s10, 4
  s_mul_i32 s52, s20, s26
  s_mul_hi_u32 s53, s20, s26
  s_add_u32 s48, s48, s52
  s_addc_u32 s49, s49, s53
  s_lshr_b32 s26, s10, 6
  s_mul_i32 s52, s20, s26
  s_mul_hi_u32 s53, s20, s26
  s_add_u32 s50, s50, s52
  s_addc_u32 s51, s51, s53
  v_min_u32 v14, s27, v30
  s_lshr_b32 s26, s10, 1
  v_mul_lo_u32 v4, v14, s26
  v_lshlrev_b32 v15, 4, v13
  v_add_nc_u32 v4, v4, v15
  s_lshr_b32 s26, s10, 3
  v_mul_lo_u32 v5, v14, s26
  v_lshlrev_b32 v15, 2, v13
  v_add_nc_u32 v5, v5, v15
  s_lshr_b32 s26, s10, 4
  v_mul_lo_u32 v12, v14, s26
  v_lshlrev_b32 v15, 1, v13
  v_add_nc_u32 v12, v12, v15
  s_lshr_b32 s26, s10, 6
  v_mul_lo_u32 v84, v14, s26
  s_mov_b32 s29, 0
  s_lshr_b32 s54, s10, 8
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  global_load_b128 v[24:27], v4, s[44:45] offset:0
  global_load_b128 v[28:31], v4, s[44:45] offset:64
  global_load_b32 v82, v5, s[46:47] offset:0
  global_load_b32 v83, v5, s[46:47] offset:16
  global_load_u16 v85, v12, s[48:49] offset:0
  global_load_u16 v87, v12, s[48:49] offset:8
  global_load_b32 v86, v84, s[50:51]
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, 32, v5
  v_add_nc_u32 v12, 16, v12
  v_add_nc_u32 v84, 4, v84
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  v_and_b32 v36, s30, v24
  v_lshlrev_b32 v37, 4, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_and_b32 v36, s30, v25
  v_lshlrev_b32 v37, 3, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:0
  v_and_b32 v36, s30, v26
  v_lshlrev_b32 v37, 2, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_and_b32 v36, s30, v27
  v_lshlrev_b32 v37, 1, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:16
  v_lshrrev_b32 v36, 4, v24
  v_and_b32 v36, s30, v36
  v_and_or_b32 v36, v82, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_lshrrev_b32 v36, 4, v25
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 1, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:32
  v_lshrrev_b32 v36, 4, v26
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 2, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_lshrrev_b32 v36, 4, v27
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 3, v82
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:48
  v_cvt_f32_f16 v36, v86
  v_lshrrev_b32 v37, 16, v86
  v_cvt_f32_f16 v37, v37
  v_cvt_f32_ubyte0 v38, v85
  v_mul_f32 v38, v36, v38
  ds_store_b32 v8, v38 offset:22528
  v_cvt_f32_ubyte1 v39, v85
  v_mul_f32 v39, v37, v39
  v_xor_b32 v39, s32, v39
  v_fmac_f32 v39, s43, v38
  ds_store_b32 v8, v39 offset:23552
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:128
  global_load_b128 v[20:23], v3, s[6:7] offset:144
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22528
  ds_load_b32 v15, v11 offset:23552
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:256
  global_load_b128 v[20:23], v3, s[6:7] offset:272
  ds_load_b128 v[40:43], v10 offset:64
  ds_load_b128 v[44:47], v10 offset:80
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22784
  ds_load_b32 v15, v11 offset:23808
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:384
  global_load_b128 v[20:23], v3, s[6:7] offset:400
  ds_load_b128 v[40:43], v10 offset:128
  ds_load_b128 v[44:47], v10 offset:144
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23040
  ds_load_b32 v15, v11 offset:24064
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:512
  global_load_b128 v[20:23], v3, s[6:7] offset:528
  ds_load_b128 v[40:43], v10 offset:192
  ds_load_b128 v[44:47], v10 offset:208
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23296
  ds_load_b32 v15, v11 offset:24320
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  v_and_b32 v36, s30, v28
  v_lshlrev_b32 v37, 4, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_and_b32 v36, s30, v29
  v_lshlrev_b32 v37, 3, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:0
  v_and_b32 v36, s30, v30
  v_lshlrev_b32 v37, 2, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_and_b32 v36, s30, v31
  v_lshlrev_b32 v37, 1, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:16
  v_lshrrev_b32 v36, 4, v28
  v_and_b32 v36, s30, v36
  v_and_or_b32 v36, v83, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_lshrrev_b32 v36, 4, v29
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 1, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:32
  v_lshrrev_b32 v36, 4, v30
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 2, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v32, v36
  v_cvt_f32_ubyte1 v33, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v32, v32, v33
  v_cvt_pk_rtz_f16_f32 v33, v38, v39
  v_pk_add_f16 v32, v32, s42
  v_pk_add_f16 v33, v33, s42
  v_lshrrev_b32 v36, 4, v31
  v_and_b32 v36, s30, v36
  v_lshrrev_b32 v37, 3, v83
  v_and_or_b32 v36, v37, s31, v36
  v_cvt_f32_ubyte0 v34, v36
  v_cvt_f32_ubyte1 v35, v36
  v_cvt_f32_ubyte2 v38, v36
  v_cvt_f32_ubyte3 v39, v36
  v_cvt_pk_rtz_f16_f32 v34, v34, v35
  v_cvt_pk_rtz_f16_f32 v35, v38, v39
  v_pk_add_f16 v34, v34, s42
  v_pk_add_f16 v35, v35, s42
  ds_store_b128 v7, v[32:35] offset:48
  v_cvt_f32_f16 v36, v86
  v_lshrrev_b32 v37, 16, v86
  v_cvt_f32_f16 v37, v37
  v_cvt_f32_ubyte0 v38, v87
  v_mul_f32 v38, v36, v38
  ds_store_b32 v8, v38 offset:22528
  v_cvt_f32_ubyte1 v39, v87
  v_mul_f32 v39, v37, v39
  v_xor_b32 v39, s32, v39
  v_fmac_f32 v39, s43, v38
  ds_store_b32 v8, v39 offset:23552
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:640
  global_load_b128 v[20:23], v3, s[6:7] offset:656
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22528
  ds_load_b32 v15, v11 offset:23552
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:768
  global_load_b128 v[20:23], v3, s[6:7] offset:784
  ds_load_b128 v[40:43], v10 offset:64
  ds_load_b128 v[44:47], v10 offset:80
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:22784
  ds_load_b32 v15, v11 offset:23808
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
  v_pack_b32_f16 v16, v16, v17
  v_pack_b32_f16 v17, v18, v19
  v_pack_b32_f16 v18, v20, v21
  v_pack_b32_f16 v19, v22, v23
  ds_store_b128 v6, v[16:19]
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b128 v[16:19], v3, s[6:7] offset:896
  global_load_b128 v[20:23], v3, s[6:7] offset:912
  ds_load_b128 v[40:43], v10 offset:128
  ds_load_b128 v[44:47], v10 offset:144
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23040
  ds_load_b32 v15, v11 offset:24064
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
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
  v_add_f32 v32, v16, v17
  v_add_f32 v33, v18, v19
  v_add_f32 v34, v20, v21
  v_add_f32 v35, v22, v23
  v_add_f32 v32, v32, v33
  v_add_f32 v34, v34, v35
  v_add_f32 v32, v32, v34
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
  v_cvt_f16_f32 v16, v16
  v_cvt_f16_f32 v17, v17
  v_cvt_f16_f32 v18, v18
  v_cvt_f16_f32 v19, v19
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
  v_cvt_f16_f32 v20, v20
  v_cvt_f16_f32 v21, v21
  v_cvt_f16_f32 v22, v22
  v_cvt_f16_f32 v23, v23
  s_waitcnt lgkmcnt(0)
  v_add_f32 v32, v32, v33
  v_cmp_eq_u32 vcc_lo, 0, v13
  s_and_saveexec_b32 s55, vcc_lo
  ds_store_b32 v81, v32 offset:24576
  s_mov_b32 exec_lo, s55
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
  v_add_nc_u32 v3, s56, v3
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  global_load_b128 v[24:27], v4, s[44:45] offset:0
  global_load_b128 v[28:31], v4, s[44:45] offset:64
  global_load_b32 v82, v5, s[46:47] offset:0
  global_load_b32 v83, v5, s[46:47] offset:16
  global_load_u16 v85, v12, s[48:49] offset:0
  global_load_u16 v87, v12, s[48:49] offset:8
  global_load_b32 v86, v84, s[50:51]
  v_add_nc_u32 v4, s33, v4
  v_add_nc_u32 v5, 32, v5
  v_add_nc_u32 v12, 16, v12
  v_add_nc_u32 v84, 4, v84
.Lno_pf:
  ds_load_b128 v[40:43], v10 offset:192
  ds_load_b128 v[44:47], v10 offset:208
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b128 v[88:91], v9 offset:1280
  ds_load_b128 v[92:95], v9 offset:1296
  ds_load_b32 v14, v11 offset:23296
  ds_load_b32 v15, v11 offset:24320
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
  ds_load_2addr_b32 v[32:33], v80 offset0:0 offset1:2
  ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
  ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
  ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
  ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
  ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
  ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
  ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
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
  s_waitcnt lgkmcnt(0)
  v_fmac_f32 v56, v15, v32
  v_fmac_f32 v64, v15, v88
  v_fmac_f32 v57, v15, v33
  v_fmac_f32 v65, v15, v89
  v_fmac_f32 v58, v15, v34
  v_fmac_f32 v66, v15, v90
  v_fmac_f32 v59, v15, v35
  v_fmac_f32 v67, v15, v91
  v_fmac_f32 v60, v15, v36
  v_fmac_f32 v68, v15, v92
  v_fmac_f32 v61, v15, v37
  v_fmac_f32 v69, v15, v93
  v_fmac_f32 v62, v15, v38
  v_fmac_f32 v70, v15, v94
  v_fmac_f32 v63, v15, v39
  v_fmac_f32 v71, v15, v95
  s_cmp_lt_u32 s29, s54
  s_cbranch_scc0 .Lepilogue
  s_barrier
  s_branch .Lloop
.Lepilogue:
  s_add_u32 s35, s20, s35
  v_add_nc_u32 v12, s35, v1
  v_cmp_lt_u32 vcc_lo, v12, s11
  s_and_saveexec_b32 s36, vcc_lo
  s_cbranch_execz .Ldone
  s_add_u32 s34, s19, s34
  v_add_nc_u32 v13, s34, v2
  v_mul_lo_u32 v14, v13, s15
  v_lshlrev_b32 v15, 2, v12
  v_add_nc_u32 v14, v14, v15
  s_lshl_b32 s37, s15, 1
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v56, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v57, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v58, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v59, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v60, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v61, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v62, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v63, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v64, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v65, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v66, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v67, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v68, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v69, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v70, s[8:9]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s12
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v71, s[8:9]
.Ldone:
  s_endpgm
