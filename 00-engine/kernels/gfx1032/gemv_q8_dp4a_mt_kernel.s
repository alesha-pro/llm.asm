// doc: RDNA2 DP4A (v_dot4_i32_i8) Q8_0 multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).
// doc: Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xd stride K/4.
// doc: kernarg (56 B): +0 W0, +8 W1, +16 xq, +24 xd, +32 y, +40 K, +44 ntok, +48 ystr.
// kd: name=gemv_q8_dp4a_mt karg=56 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dword s31, s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s16, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s17, s2, 4
  s_lshl_b32 s16, s16, 1
  s_add_u32 s16, s17, s16
  v_lshlrev_b32 v2, 5, v1
  v_lshlrev_b32 v3, 3, v1
  v_lshlrev_b32 v4, 1, v1
  v_mov_b32 v80, 0
  v_mov_b32 v81, 0
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_mov_b32 v84, 0
  v_mov_b32 v85, 0
  v_mov_b32 v86, 0
  v_mov_b32 v87, 0
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  s_movk_i32 s20, 0x400
  s_movk_i32 s21, 0x100
  s_movk_i32 s22, 0x40
  s_waitcnt lgkmcnt(0)
  s_lshr_b32 s18, s14, 10
  s_lshr_b32 s23, s14, 2
  s_sub_u32 s19, s15, 1
  s_min_u32 s17, s19, 0
  s_mul_i32 s24, s17, s14
  s_add_u32 s32, s8, s24
  s_addc_u32 s33, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s48, s10, s24
  s_addc_u32 s49, s11, 0
  s_mul_i32 s24, s31, 0
  s_add_u32 s64, s12, s24
  s_addc_u32 s65, s13, 0
  s_min_u32 s17, s19, 1
  s_mul_i32 s24, s17, s14
  s_add_u32 s34, s8, s24
  s_addc_u32 s35, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s50, s10, s24
  s_addc_u32 s51, s11, 0
  s_mul_i32 s24, s31, 1
  s_add_u32 s66, s12, s24
  s_addc_u32 s67, s13, 0
  s_min_u32 s17, s19, 2
  s_mul_i32 s24, s17, s14
  s_add_u32 s36, s8, s24
  s_addc_u32 s37, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s52, s10, s24
  s_addc_u32 s53, s11, 0
  s_mul_i32 s24, s31, 2
  s_add_u32 s68, s12, s24
  s_addc_u32 s69, s13, 0
  s_min_u32 s17, s19, 3
  s_mul_i32 s24, s17, s14
  s_add_u32 s38, s8, s24
  s_addc_u32 s39, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s54, s10, s24
  s_addc_u32 s55, s11, 0
  s_mul_i32 s24, s31, 3
  s_add_u32 s70, s12, s24
  s_addc_u32 s71, s13, 0
  s_min_u32 s17, s19, 4
  s_mul_i32 s24, s17, s14
  s_add_u32 s40, s8, s24
  s_addc_u32 s41, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s56, s10, s24
  s_addc_u32 s57, s11, 0
  s_mul_i32 s24, s31, 4
  s_add_u32 s72, s12, s24
  s_addc_u32 s73, s13, 0
  s_min_u32 s17, s19, 5
  s_mul_i32 s24, s17, s14
  s_add_u32 s42, s8, s24
  s_addc_u32 s43, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s58, s10, s24
  s_addc_u32 s59, s11, 0
  s_mul_i32 s24, s31, 5
  s_add_u32 s74, s12, s24
  s_addc_u32 s75, s13, 0
  s_min_u32 s17, s19, 6
  s_mul_i32 s24, s17, s14
  s_add_u32 s44, s8, s24
  s_addc_u32 s45, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s60, s10, s24
  s_addc_u32 s61, s11, 0
  s_mul_i32 s24, s31, 6
  s_add_u32 s76, s12, s24
  s_addc_u32 s77, s13, 0
  s_min_u32 s17, s19, 7
  s_mul_i32 s24, s17, s14
  s_add_u32 s46, s8, s24
  s_addc_u32 s47, s9, 0
  s_mul_i32 s24, s17, s23
  s_add_u32 s62, s10, s24
  s_addc_u32 s63, s11, 0
  s_mul_i32 s24, s31, 7
  s_add_u32 s78, s12, s24
  s_addc_u32 s79, s13, 0
  s_mul_i32 s24, s16, s14
  s_mul_hi_u32 s25, s16, s14
  s_add_u32 s80, s4, s24
  s_addc_u32 s81, s5, s25
  s_add_u32 s82, s80, s14
  s_addc_u32 s83, s81, 0
  s_lshr_b32 s26, s14, 4
  s_mul_i32 s24, s16, s26
  s_mul_hi_u32 s25, s16, s26
  s_add_u32 s84, s6, s24
  s_addc_u32 s85, s7, s25
  s_add_u32 s86, s84, s26
  s_addc_u32 s87, s85, 0
.Lloop:
  global_load_dwordx4 v[8:11], v2, s[32:33]
  global_load_dwordx4 v[12:15], v2, s[32:33] offset:16
  global_load_dword v72, v3, s[48:49]
  global_load_dwordx4 v[16:19], v2, s[34:35]
  global_load_dwordx4 v[20:23], v2, s[34:35] offset:16
  global_load_dword v73, v3, s[50:51]
  global_load_dwordx4 v[24:27], v2, s[36:37]
  global_load_dwordx4 v[28:31], v2, s[36:37] offset:16
  global_load_dword v74, v3, s[52:53]
  global_load_dwordx4 v[32:35], v2, s[38:39]
  global_load_dwordx4 v[36:39], v2, s[38:39] offset:16
  global_load_dword v75, v3, s[54:55]
  global_load_dwordx4 v[40:43], v2, s[40:41]
  global_load_dwordx4 v[44:47], v2, s[40:41] offset:16
  global_load_dword v76, v3, s[56:57]
  global_load_dwordx4 v[48:51], v2, s[42:43]
  global_load_dwordx4 v[52:55], v2, s[42:43] offset:16
  global_load_dword v77, v3, s[58:59]
  global_load_dwordx4 v[56:59], v2, s[44:45]
  global_load_dwordx4 v[60:63], v2, s[44:45] offset:16
  global_load_dword v78, v3, s[60:61]
  global_load_dwordx4 v[64:67], v2, s[46:47]
  global_load_dwordx4 v[68:71], v2, s[46:47] offset:16
  global_load_dword v79, v3, s[62:63]
  global_load_dwordx4 v[96:99], v2, s[80:81]
  global_load_dwordx4 v[100:103], v2, s[80:81] offset:16
  global_load_ushort v104, v4, s[84:85]
  global_load_dwordx4 v[105:108], v2, s[82:83]
  global_load_dwordx4 v[109:112], v2, s[82:83] offset:16
  global_load_ushort v113, v4, s[86:87]
  s_waitcnt vmcnt(0)
  v_mov_b32 v114, 0
  v_mov_b32 v115, 0
  v_mov_b32 v116, 0
  v_mov_b32 v117, 0
  v_mov_b32 v118, 0
  v_mov_b32 v119, 0
  v_mov_b32 v120, 0
  v_mov_b32 v121, 0
  v_dot4_i32_i8 v114, v96, v8, v114
  v_dot4_i32_i8 v115, v96, v16, v115
  v_dot4_i32_i8 v116, v96, v24, v116
  v_dot4_i32_i8 v117, v96, v32, v117
  v_dot4_i32_i8 v118, v96, v40, v118
  v_dot4_i32_i8 v119, v96, v48, v119
  v_dot4_i32_i8 v120, v96, v56, v120
  v_dot4_i32_i8 v121, v96, v64, v121
  v_dot4_i32_i8 v114, v97, v9, v114
  v_dot4_i32_i8 v115, v97, v17, v115
  v_dot4_i32_i8 v116, v97, v25, v116
  v_dot4_i32_i8 v117, v97, v33, v117
  v_dot4_i32_i8 v118, v97, v41, v118
  v_dot4_i32_i8 v119, v97, v49, v119
  v_dot4_i32_i8 v120, v97, v57, v120
  v_dot4_i32_i8 v121, v97, v65, v121
  v_dot4_i32_i8 v114, v98, v10, v114
  v_dot4_i32_i8 v115, v98, v18, v115
  v_dot4_i32_i8 v116, v98, v26, v116
  v_dot4_i32_i8 v117, v98, v34, v117
  v_dot4_i32_i8 v118, v98, v42, v118
  v_dot4_i32_i8 v119, v98, v50, v119
  v_dot4_i32_i8 v120, v98, v58, v120
  v_dot4_i32_i8 v121, v98, v66, v121
  v_dot4_i32_i8 v114, v99, v11, v114
  v_dot4_i32_i8 v115, v99, v19, v115
  v_dot4_i32_i8 v116, v99, v27, v116
  v_dot4_i32_i8 v117, v99, v35, v117
  v_dot4_i32_i8 v118, v99, v43, v118
  v_dot4_i32_i8 v119, v99, v51, v119
  v_dot4_i32_i8 v120, v99, v59, v120
  v_dot4_i32_i8 v121, v99, v67, v121
  v_dot4_i32_i8 v114, v100, v12, v114
  v_dot4_i32_i8 v115, v100, v20, v115
  v_dot4_i32_i8 v116, v100, v28, v116
  v_dot4_i32_i8 v117, v100, v36, v117
  v_dot4_i32_i8 v118, v100, v44, v118
  v_dot4_i32_i8 v119, v100, v52, v119
  v_dot4_i32_i8 v120, v100, v60, v120
  v_dot4_i32_i8 v121, v100, v68, v121
  v_dot4_i32_i8 v114, v101, v13, v114
  v_dot4_i32_i8 v115, v101, v21, v115
  v_dot4_i32_i8 v116, v101, v29, v116
  v_dot4_i32_i8 v117, v101, v37, v117
  v_dot4_i32_i8 v118, v101, v45, v118
  v_dot4_i32_i8 v119, v101, v53, v119
  v_dot4_i32_i8 v120, v101, v61, v120
  v_dot4_i32_i8 v121, v101, v69, v121
  v_dot4_i32_i8 v114, v102, v14, v114
  v_dot4_i32_i8 v115, v102, v22, v115
  v_dot4_i32_i8 v116, v102, v30, v116
  v_dot4_i32_i8 v117, v102, v38, v117
  v_dot4_i32_i8 v118, v102, v46, v118
  v_dot4_i32_i8 v119, v102, v54, v119
  v_dot4_i32_i8 v120, v102, v62, v120
  v_dot4_i32_i8 v121, v102, v70, v121
  v_dot4_i32_i8 v114, v103, v15, v114
  v_dot4_i32_i8 v115, v103, v23, v115
  v_dot4_i32_i8 v116, v103, v31, v116
  v_dot4_i32_i8 v117, v103, v39, v117
  v_dot4_i32_i8 v118, v103, v47, v118
  v_dot4_i32_i8 v119, v103, v55, v119
  v_dot4_i32_i8 v120, v103, v63, v120
  v_dot4_i32_i8 v121, v103, v71, v121
  v_cvt_f32_f16 v123, v104
  v_cvt_f32_i32 v122, v114
  v_mul_f32 v122, v122, v72
  v_fmac_f32 v80, v123, v122
  v_cvt_f32_i32 v122, v115
  v_mul_f32 v122, v122, v73
  v_fmac_f32 v81, v123, v122
  v_cvt_f32_i32 v122, v116
  v_mul_f32 v122, v122, v74
  v_fmac_f32 v82, v123, v122
  v_cvt_f32_i32 v122, v117
  v_mul_f32 v122, v122, v75
  v_fmac_f32 v83, v123, v122
  v_cvt_f32_i32 v122, v118
  v_mul_f32 v122, v122, v76
  v_fmac_f32 v84, v123, v122
  v_cvt_f32_i32 v122, v119
  v_mul_f32 v122, v122, v77
  v_fmac_f32 v85, v123, v122
  v_cvt_f32_i32 v122, v120
  v_mul_f32 v122, v122, v78
  v_fmac_f32 v86, v123, v122
  v_cvt_f32_i32 v122, v121
  v_mul_f32 v122, v122, v79
  v_fmac_f32 v87, v123, v122
  v_mov_b32 v114, 0
  v_mov_b32 v115, 0
  v_mov_b32 v116, 0
  v_mov_b32 v117, 0
  v_mov_b32 v118, 0
  v_mov_b32 v119, 0
  v_mov_b32 v120, 0
  v_mov_b32 v121, 0
  v_dot4_i32_i8 v114, v105, v8, v114
  v_dot4_i32_i8 v115, v105, v16, v115
  v_dot4_i32_i8 v116, v105, v24, v116
  v_dot4_i32_i8 v117, v105, v32, v117
  v_dot4_i32_i8 v118, v105, v40, v118
  v_dot4_i32_i8 v119, v105, v48, v119
  v_dot4_i32_i8 v120, v105, v56, v120
  v_dot4_i32_i8 v121, v105, v64, v121
  v_dot4_i32_i8 v114, v106, v9, v114
  v_dot4_i32_i8 v115, v106, v17, v115
  v_dot4_i32_i8 v116, v106, v25, v116
  v_dot4_i32_i8 v117, v106, v33, v117
  v_dot4_i32_i8 v118, v106, v41, v118
  v_dot4_i32_i8 v119, v106, v49, v119
  v_dot4_i32_i8 v120, v106, v57, v120
  v_dot4_i32_i8 v121, v106, v65, v121
  v_dot4_i32_i8 v114, v107, v10, v114
  v_dot4_i32_i8 v115, v107, v18, v115
  v_dot4_i32_i8 v116, v107, v26, v116
  v_dot4_i32_i8 v117, v107, v34, v117
  v_dot4_i32_i8 v118, v107, v42, v118
  v_dot4_i32_i8 v119, v107, v50, v119
  v_dot4_i32_i8 v120, v107, v58, v120
  v_dot4_i32_i8 v121, v107, v66, v121
  v_dot4_i32_i8 v114, v108, v11, v114
  v_dot4_i32_i8 v115, v108, v19, v115
  v_dot4_i32_i8 v116, v108, v27, v116
  v_dot4_i32_i8 v117, v108, v35, v117
  v_dot4_i32_i8 v118, v108, v43, v118
  v_dot4_i32_i8 v119, v108, v51, v119
  v_dot4_i32_i8 v120, v108, v59, v120
  v_dot4_i32_i8 v121, v108, v67, v121
  v_dot4_i32_i8 v114, v109, v12, v114
  v_dot4_i32_i8 v115, v109, v20, v115
  v_dot4_i32_i8 v116, v109, v28, v116
  v_dot4_i32_i8 v117, v109, v36, v117
  v_dot4_i32_i8 v118, v109, v44, v118
  v_dot4_i32_i8 v119, v109, v52, v119
  v_dot4_i32_i8 v120, v109, v60, v120
  v_dot4_i32_i8 v121, v109, v68, v121
  v_dot4_i32_i8 v114, v110, v13, v114
  v_dot4_i32_i8 v115, v110, v21, v115
  v_dot4_i32_i8 v116, v110, v29, v116
  v_dot4_i32_i8 v117, v110, v37, v117
  v_dot4_i32_i8 v118, v110, v45, v118
  v_dot4_i32_i8 v119, v110, v53, v119
  v_dot4_i32_i8 v120, v110, v61, v120
  v_dot4_i32_i8 v121, v110, v69, v121
  v_dot4_i32_i8 v114, v111, v14, v114
  v_dot4_i32_i8 v115, v111, v22, v115
  v_dot4_i32_i8 v116, v111, v30, v116
  v_dot4_i32_i8 v117, v111, v38, v117
  v_dot4_i32_i8 v118, v111, v46, v118
  v_dot4_i32_i8 v119, v111, v54, v119
  v_dot4_i32_i8 v120, v111, v62, v120
  v_dot4_i32_i8 v121, v111, v70, v121
  v_dot4_i32_i8 v114, v112, v15, v114
  v_dot4_i32_i8 v115, v112, v23, v115
  v_dot4_i32_i8 v116, v112, v31, v116
  v_dot4_i32_i8 v117, v112, v39, v117
  v_dot4_i32_i8 v118, v112, v47, v118
  v_dot4_i32_i8 v119, v112, v55, v119
  v_dot4_i32_i8 v120, v112, v63, v120
  v_dot4_i32_i8 v121, v112, v71, v121
  v_cvt_f32_f16 v123, v113
  v_cvt_f32_i32 v122, v114
  v_mul_f32 v122, v122, v72
  v_fmac_f32 v88, v123, v122
  v_cvt_f32_i32 v122, v115
  v_mul_f32 v122, v122, v73
  v_fmac_f32 v89, v123, v122
  v_cvt_f32_i32 v122, v116
  v_mul_f32 v122, v122, v74
  v_fmac_f32 v90, v123, v122
  v_cvt_f32_i32 v122, v117
  v_mul_f32 v122, v122, v75
  v_fmac_f32 v91, v123, v122
  v_cvt_f32_i32 v122, v118
  v_mul_f32 v122, v122, v76
  v_fmac_f32 v92, v123, v122
  v_cvt_f32_i32 v122, v119
  v_mul_f32 v122, v122, v77
  v_fmac_f32 v93, v123, v122
  v_cvt_f32_i32 v122, v120
  v_mul_f32 v122, v122, v78
  v_fmac_f32 v94, v123, v122
  v_cvt_f32_i32 v122, v121
  v_mul_f32 v122, v122, v79
  v_fmac_f32 v95, v123, v122
  v_add_nc_u32 v2, s20, v2
  v_add_nc_u32 v3, s21, v3
  v_add_nc_u32 v4, s22, v4
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v8
  v_add_f32 v81, v81, v9
  v_add_f32 v82, v82, v10
  v_add_f32 v83, v83, v11
  v_add_f32 v84, v84, v12
  v_add_f32 v85, v85, v13
  v_add_f32 v86, v86, v14
  v_add_f32 v87, v87, v15
  v_add_f32 v88, v88, v16
  v_add_f32 v89, v89, v17
  v_add_f32 v90, v90, v18
  v_add_f32 v91, v91, v19
  v_add_f32 v92, v92, v20
  v_add_f32 v93, v93, v21
  v_add_f32 v94, v94, v22
  v_add_f32 v95, v95, v23
  ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v8
  v_add_f32 v81, v81, v9
  v_add_f32 v82, v82, v10
  v_add_f32 v83, v83, v11
  v_add_f32 v84, v84, v12
  v_add_f32 v85, v85, v13
  v_add_f32 v86, v86, v14
  v_add_f32 v87, v87, v15
  v_add_f32 v88, v88, v16
  v_add_f32 v89, v89, v17
  v_add_f32 v90, v90, v18
  v_add_f32 v91, v91, v19
  v_add_f32 v92, v92, v20
  v_add_f32 v93, v93, v21
  v_add_f32 v94, v94, v22
  v_add_f32 v95, v95, v23
  ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v8
  v_add_f32 v81, v81, v9
  v_add_f32 v82, v82, v10
  v_add_f32 v83, v83, v11
  v_add_f32 v84, v84, v12
  v_add_f32 v85, v85, v13
  v_add_f32 v86, v86, v14
  v_add_f32 v87, v87, v15
  v_add_f32 v88, v88, v16
  v_add_f32 v89, v89, v17
  v_add_f32 v90, v90, v18
  v_add_f32 v91, v91, v19
  v_add_f32 v92, v92, v20
  v_add_f32 v93, v93, v21
  v_add_f32 v94, v94, v22
  v_add_f32 v95, v95, v23
  ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v8
  v_add_f32 v81, v81, v9
  v_add_f32 v82, v82, v10
  v_add_f32 v83, v83, v11
  v_add_f32 v84, v84, v12
  v_add_f32 v85, v85, v13
  v_add_f32 v86, v86, v14
  v_add_f32 v87, v87, v15
  v_add_f32 v88, v88, v16
  v_add_f32 v89, v89, v17
  v_add_f32 v90, v90, v18
  v_add_f32 v91, v91, v19
  v_add_f32 v92, v92, v20
  v_add_f32 v93, v93, v21
  v_add_f32 v94, v94, v22
  v_add_f32 v95, v95, v23
  ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v80, v80, v8
  v_add_f32 v81, v81, v9
  v_add_f32 v82, v82, v10
  v_add_f32 v83, v83, v11
  v_add_f32 v84, v84, v12
  v_add_f32 v85, v85, v13
  v_add_f32 v86, v86, v14
  v_add_f32 v87, v87, v15
  v_add_f32 v88, v88, v16
  v_add_f32 v89, v89, v17
  v_add_f32 v90, v90, v18
  v_add_f32 v91, v91, v19
  v_add_f32 v92, v92, v20
  v_add_f32 v93, v93, v21
  v_add_f32 v94, v94, v22
  v_add_f32 v95, v95, v23
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s16, 2
  s_cmp_le_u32 s15, 0
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v80
  v_mov_b32 v9, v88
  s_add_u32 s24, s64, s17
  s_addc_u32 s25, s65, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 1
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v81
  v_mov_b32 v9, v89
  s_add_u32 s24, s66, s17
  s_addc_u32 s25, s67, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 2
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v82
  v_mov_b32 v9, v90
  s_add_u32 s24, s68, s17
  s_addc_u32 s25, s69, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 3
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v83
  v_mov_b32 v9, v91
  s_add_u32 s24, s70, s17
  s_addc_u32 s25, s71, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 4
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v84
  v_mov_b32 v9, v92
  s_add_u32 s24, s72, s17
  s_addc_u32 s25, s73, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 5
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v85
  v_mov_b32 v9, v93
  s_add_u32 s24, s74, s17
  s_addc_u32 s25, s75, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 6
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v86
  v_mov_b32 v9, v94
  s_add_u32 s24, s76, s17
  s_addc_u32 s25, s77, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s15, 7
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v87
  v_mov_b32 v9, v95
  s_add_u32 s24, s78, s17
  s_addc_u32 s25, s79, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
.Ldone:
  s_endpgm
