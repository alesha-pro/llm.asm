// doc: RDNA2 DP4A (v_dot4_i32_i8) Q5_K multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).
// doc: Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xdbs stride K/4.
// doc: kernarg (64 B): +0 Q, +8 QH, +16 S, +24 D, +32 xq, +40 xdbs, +48 y, +56 K|(ntok<<16), +60 ystr.
// kd: name=gemv_q5k_dp4a_mt karg=64 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx8 s[12:19], s[0:1], 0x20
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s30, v1
  v_and_b32 v1, 31, v0
  s_lshl_b32 s26, s2, 4
  s_lshl_b32 s30, s30, 1
  s_add_u32 s30, s26, s30
  v_lshlrev_b32 v2, 5, v1
  v_lshlrev_b32 v3, 4, v1
  v_lshlrev_b32 v4, 2, v1
  v_lshlrev_b32 v5, 1, v1
  v_lshrrev_b32 v6, 3, v1
  v_lshlrev_b32 v6, 2, v6
  v_lshlrev_b32 v7, 3, v1
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_mov_b32 v100, 0
  v_mov_b32 v101, 0
  v_mov_b32 v102, 0
  v_mov_b32 v103, 0
  s_mov_b32 s27, 0x0f0f0f0f
  s_movk_i32 s20, 0x400
  s_movk_i32 s21, 0x200
  s_movk_i32 s22, 0x80
  s_movk_i32 s23, 0x40
  s_movk_i32 s24, 0x10
  s_movk_i32 s25, 0x100
  s_waitcnt lgkmcnt(0)
  s_and_b32 s26, s18, 0xffff
  s_lshr_b32 s31, s18, 16
  s_lshr_b32 s18, s26, 10
  s_lshr_b32 s28, s26, 1
  s_mul_i32 s2, s30, s28
  s_mul_hi_u32 s29, s30, s28
  s_add_u32 s80, s4, s2
  s_addc_u32 s81, s5, s29
  s_add_u32 s82, s80, s28
  s_addc_u32 s83, s81, 0
  s_lshr_b32 s28, s26, 3
  s_mul_i32 s2, s30, s28
  s_mul_hi_u32 s29, s30, s28
  s_add_u32 s84, s6, s2
  s_addc_u32 s85, s7, s29
  s_add_u32 s86, s84, s28
  s_addc_u32 s87, s85, 0
  s_lshr_b32 s28, s26, 4
  s_mul_i32 s2, s30, s28
  s_mul_hi_u32 s29, s30, s28
  s_add_u32 s88, s8, s2
  s_addc_u32 s89, s9, s29
  s_add_u32 s90, s88, s28
  s_addc_u32 s91, s89, 0
  s_lshr_b32 s28, s26, 6
  s_mul_i32 s2, s30, s28
  s_mul_hi_u32 s29, s30, s28
  s_add_u32 s92, s10, s2
  s_addc_u32 s93, s11, s29
  s_add_u32 s94, s92, s28
  s_addc_u32 s95, s93, 0
  s_mov_b32 s29, 0x10101010
  s_lshr_b32 s4, s26, 2
  s_sub_u32 s5, s31, 1
  s_min_u32 s6, s5, 0
  s_mul_i32 s7, s6, s26
  s_add_u32 s32, s12, s7
  s_addc_u32 s33, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s48, s14, s7
  s_addc_u32 s49, s15, 0
  s_mul_i32 s7, s19, 0
  s_add_u32 s64, s16, s7
  s_addc_u32 s65, s17, 0
  s_min_u32 s6, s5, 1
  s_mul_i32 s7, s6, s26
  s_add_u32 s34, s12, s7
  s_addc_u32 s35, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s50, s14, s7
  s_addc_u32 s51, s15, 0
  s_mul_i32 s7, s19, 1
  s_add_u32 s66, s16, s7
  s_addc_u32 s67, s17, 0
  s_min_u32 s6, s5, 2
  s_mul_i32 s7, s6, s26
  s_add_u32 s36, s12, s7
  s_addc_u32 s37, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s52, s14, s7
  s_addc_u32 s53, s15, 0
  s_mul_i32 s7, s19, 2
  s_add_u32 s68, s16, s7
  s_addc_u32 s69, s17, 0
  s_min_u32 s6, s5, 3
  s_mul_i32 s7, s6, s26
  s_add_u32 s38, s12, s7
  s_addc_u32 s39, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s54, s14, s7
  s_addc_u32 s55, s15, 0
  s_mul_i32 s7, s19, 3
  s_add_u32 s70, s16, s7
  s_addc_u32 s71, s17, 0
  s_min_u32 s6, s5, 4
  s_mul_i32 s7, s6, s26
  s_add_u32 s40, s12, s7
  s_addc_u32 s41, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s56, s14, s7
  s_addc_u32 s57, s15, 0
  s_mul_i32 s7, s19, 4
  s_add_u32 s72, s16, s7
  s_addc_u32 s73, s17, 0
  s_min_u32 s6, s5, 5
  s_mul_i32 s7, s6, s26
  s_add_u32 s42, s12, s7
  s_addc_u32 s43, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s58, s14, s7
  s_addc_u32 s59, s15, 0
  s_mul_i32 s7, s19, 5
  s_add_u32 s74, s16, s7
  s_addc_u32 s75, s17, 0
  s_min_u32 s6, s5, 6
  s_mul_i32 s7, s6, s26
  s_add_u32 s44, s12, s7
  s_addc_u32 s45, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s60, s14, s7
  s_addc_u32 s61, s15, 0
  s_mul_i32 s7, s19, 6
  s_add_u32 s76, s16, s7
  s_addc_u32 s77, s17, 0
  s_min_u32 s6, s5, 7
  s_mul_i32 s7, s6, s26
  s_add_u32 s46, s12, s7
  s_addc_u32 s47, s13, 0
  s_mul_i32 s7, s6, s4
  s_add_u32 s62, s14, s7
  s_addc_u32 s63, s15, 0
  s_mul_i32 s7, s19, 7
  s_add_u32 s78, s16, s7
  s_addc_u32 s79, s17, 0
.Lloop:
  global_load_dwordx4 v[8:11], v2, s[32:33]
  global_load_dwordx4 v[12:15], v2, s[32:33] offset:16
  global_load_dwordx2 v[72:73], v7, s[48:49]
  global_load_dwordx4 v[16:19], v2, s[34:35]
  global_load_dwordx4 v[20:23], v2, s[34:35] offset:16
  global_load_dwordx2 v[74:75], v7, s[50:51]
  global_load_dwordx4 v[24:27], v2, s[36:37]
  global_load_dwordx4 v[28:31], v2, s[36:37] offset:16
  global_load_dwordx2 v[76:77], v7, s[52:53]
  global_load_dwordx4 v[32:35], v2, s[38:39]
  global_load_dwordx4 v[36:39], v2, s[38:39] offset:16
  global_load_dwordx2 v[78:79], v7, s[54:55]
  global_load_dwordx4 v[40:43], v2, s[40:41]
  global_load_dwordx4 v[44:47], v2, s[40:41] offset:16
  global_load_dwordx2 v[80:81], v7, s[56:57]
  global_load_dwordx4 v[48:51], v2, s[42:43]
  global_load_dwordx4 v[52:55], v2, s[42:43] offset:16
  global_load_dwordx2 v[82:83], v7, s[58:59]
  global_load_dwordx4 v[56:59], v2, s[44:45]
  global_load_dwordx4 v[60:63], v2, s[44:45] offset:16
  global_load_dwordx2 v[84:85], v7, s[60:61]
  global_load_dwordx4 v[64:67], v2, s[46:47]
  global_load_dwordx4 v[68:71], v2, s[46:47] offset:16
  global_load_dwordx2 v[86:87], v7, s[62:63]
  global_load_dwordx4 v[104:107], v3, s[80:81]
  global_load_dword v108, v4, s[84:85]
  global_load_ushort v109, v5, s[88:89]
  global_load_dword v110, v6, s[92:93]
  s_waitcnt vmcnt(0)
  v_mov_b32 v111, 0
  v_mov_b32 v112, 0
  v_mov_b32 v113, 0
  v_mov_b32 v114, 0
  v_mov_b32 v115, 0
  v_mov_b32 v116, 0
  v_mov_b32 v117, 0
  v_mov_b32 v118, 0
  v_and_b32 v120, s27, v104
  v_lshlrev_b32 v121, 4, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v8, v111
  v_dot4_i32_i8 v112, v120, v16, v112
  v_dot4_i32_i8 v113, v120, v24, v113
  v_dot4_i32_i8 v114, v120, v32, v114
  v_dot4_i32_i8 v115, v120, v40, v115
  v_dot4_i32_i8 v116, v120, v48, v116
  v_dot4_i32_i8 v117, v120, v56, v117
  v_dot4_i32_i8 v118, v120, v64, v118
  v_lshrrev_b32 v120, 4, v104
  v_and_b32 v120, s27, v120
  v_and_or_b32 v120, v108, s29, v120
  v_dot4_i32_i8 v111, v120, v12, v111
  v_dot4_i32_i8 v112, v120, v20, v112
  v_dot4_i32_i8 v113, v120, v28, v113
  v_dot4_i32_i8 v114, v120, v36, v114
  v_dot4_i32_i8 v115, v120, v44, v115
  v_dot4_i32_i8 v116, v120, v52, v116
  v_dot4_i32_i8 v117, v120, v60, v117
  v_dot4_i32_i8 v118, v120, v68, v118
  v_and_b32 v120, s27, v105
  v_lshlrev_b32 v121, 3, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v9, v111
  v_dot4_i32_i8 v112, v120, v17, v112
  v_dot4_i32_i8 v113, v120, v25, v113
  v_dot4_i32_i8 v114, v120, v33, v114
  v_dot4_i32_i8 v115, v120, v41, v115
  v_dot4_i32_i8 v116, v120, v49, v116
  v_dot4_i32_i8 v117, v120, v57, v117
  v_dot4_i32_i8 v118, v120, v65, v118
  v_lshrrev_b32 v120, 4, v105
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 1, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v13, v111
  v_dot4_i32_i8 v112, v120, v21, v112
  v_dot4_i32_i8 v113, v120, v29, v113
  v_dot4_i32_i8 v114, v120, v37, v114
  v_dot4_i32_i8 v115, v120, v45, v115
  v_dot4_i32_i8 v116, v120, v53, v116
  v_dot4_i32_i8 v117, v120, v61, v117
  v_dot4_i32_i8 v118, v120, v69, v118
  v_and_b32 v120, s27, v106
  v_lshlrev_b32 v121, 2, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v10, v111
  v_dot4_i32_i8 v112, v120, v18, v112
  v_dot4_i32_i8 v113, v120, v26, v113
  v_dot4_i32_i8 v114, v120, v34, v114
  v_dot4_i32_i8 v115, v120, v42, v115
  v_dot4_i32_i8 v116, v120, v50, v116
  v_dot4_i32_i8 v117, v120, v58, v117
  v_dot4_i32_i8 v118, v120, v66, v118
  v_lshrrev_b32 v120, 4, v106
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 2, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v14, v111
  v_dot4_i32_i8 v112, v120, v22, v112
  v_dot4_i32_i8 v113, v120, v30, v113
  v_dot4_i32_i8 v114, v120, v38, v114
  v_dot4_i32_i8 v115, v120, v46, v115
  v_dot4_i32_i8 v116, v120, v54, v116
  v_dot4_i32_i8 v117, v120, v62, v117
  v_dot4_i32_i8 v118, v120, v70, v118
  v_and_b32 v120, s27, v107
  v_lshlrev_b32 v121, 1, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v11, v111
  v_dot4_i32_i8 v112, v120, v19, v112
  v_dot4_i32_i8 v113, v120, v27, v113
  v_dot4_i32_i8 v114, v120, v35, v114
  v_dot4_i32_i8 v115, v120, v43, v115
  v_dot4_i32_i8 v116, v120, v51, v116
  v_dot4_i32_i8 v117, v120, v59, v117
  v_dot4_i32_i8 v118, v120, v67, v118
  v_lshrrev_b32 v120, 4, v107
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 3, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v15, v111
  v_dot4_i32_i8 v112, v120, v23, v112
  v_dot4_i32_i8 v113, v120, v31, v113
  v_dot4_i32_i8 v114, v120, v39, v114
  v_dot4_i32_i8 v115, v120, v47, v115
  v_dot4_i32_i8 v116, v120, v55, v116
  v_dot4_i32_i8 v117, v120, v63, v117
  v_dot4_i32_i8 v118, v120, v71, v118
  v_cvt_f32_f16 v122, v110
  v_cvt_f32_ubyte0 v119, v109
  v_mul_f32 v122, v122, v119
  v_lshrrev_b32 v123, 16, v110
  v_cvt_f32_f16 v123, v123
  v_cvt_f32_ubyte1 v119, v109
  v_mul_f32 v123, v123, v119
  v_cvt_f32_i32 v119, v111
  v_mul_f32 v119, v119, v72
  v_fmac_f32 v88, v122, v119
  v_mul_f32 v119, v123, v73
  v_sub_f32 v88, v88, v119
  v_cvt_f32_i32 v119, v112
  v_mul_f32 v119, v119, v74
  v_fmac_f32 v89, v122, v119
  v_mul_f32 v119, v123, v75
  v_sub_f32 v89, v89, v119
  v_cvt_f32_i32 v119, v113
  v_mul_f32 v119, v119, v76
  v_fmac_f32 v90, v122, v119
  v_mul_f32 v119, v123, v77
  v_sub_f32 v90, v90, v119
  v_cvt_f32_i32 v119, v114
  v_mul_f32 v119, v119, v78
  v_fmac_f32 v91, v122, v119
  v_mul_f32 v119, v123, v79
  v_sub_f32 v91, v91, v119
  v_cvt_f32_i32 v119, v115
  v_mul_f32 v119, v119, v80
  v_fmac_f32 v92, v122, v119
  v_mul_f32 v119, v123, v81
  v_sub_f32 v92, v92, v119
  v_cvt_f32_i32 v119, v116
  v_mul_f32 v119, v119, v82
  v_fmac_f32 v93, v122, v119
  v_mul_f32 v119, v123, v83
  v_sub_f32 v93, v93, v119
  v_cvt_f32_i32 v119, v117
  v_mul_f32 v119, v119, v84
  v_fmac_f32 v94, v122, v119
  v_mul_f32 v119, v123, v85
  v_sub_f32 v94, v94, v119
  v_cvt_f32_i32 v119, v118
  v_mul_f32 v119, v119, v86
  v_fmac_f32 v95, v122, v119
  v_mul_f32 v119, v123, v87
  v_sub_f32 v95, v95, v119
  global_load_dwordx4 v[104:107], v3, s[82:83]
  global_load_dword v108, v4, s[86:87]
  global_load_ushort v109, v5, s[90:91]
  global_load_dword v110, v6, s[94:95]
  s_waitcnt vmcnt(0)
  v_mov_b32 v111, 0
  v_mov_b32 v112, 0
  v_mov_b32 v113, 0
  v_mov_b32 v114, 0
  v_mov_b32 v115, 0
  v_mov_b32 v116, 0
  v_mov_b32 v117, 0
  v_mov_b32 v118, 0
  v_and_b32 v120, s27, v104
  v_lshlrev_b32 v121, 4, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v8, v111
  v_dot4_i32_i8 v112, v120, v16, v112
  v_dot4_i32_i8 v113, v120, v24, v113
  v_dot4_i32_i8 v114, v120, v32, v114
  v_dot4_i32_i8 v115, v120, v40, v115
  v_dot4_i32_i8 v116, v120, v48, v116
  v_dot4_i32_i8 v117, v120, v56, v117
  v_dot4_i32_i8 v118, v120, v64, v118
  v_lshrrev_b32 v120, 4, v104
  v_and_b32 v120, s27, v120
  v_and_or_b32 v120, v108, s29, v120
  v_dot4_i32_i8 v111, v120, v12, v111
  v_dot4_i32_i8 v112, v120, v20, v112
  v_dot4_i32_i8 v113, v120, v28, v113
  v_dot4_i32_i8 v114, v120, v36, v114
  v_dot4_i32_i8 v115, v120, v44, v115
  v_dot4_i32_i8 v116, v120, v52, v116
  v_dot4_i32_i8 v117, v120, v60, v117
  v_dot4_i32_i8 v118, v120, v68, v118
  v_and_b32 v120, s27, v105
  v_lshlrev_b32 v121, 3, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v9, v111
  v_dot4_i32_i8 v112, v120, v17, v112
  v_dot4_i32_i8 v113, v120, v25, v113
  v_dot4_i32_i8 v114, v120, v33, v114
  v_dot4_i32_i8 v115, v120, v41, v115
  v_dot4_i32_i8 v116, v120, v49, v116
  v_dot4_i32_i8 v117, v120, v57, v117
  v_dot4_i32_i8 v118, v120, v65, v118
  v_lshrrev_b32 v120, 4, v105
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 1, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v13, v111
  v_dot4_i32_i8 v112, v120, v21, v112
  v_dot4_i32_i8 v113, v120, v29, v113
  v_dot4_i32_i8 v114, v120, v37, v114
  v_dot4_i32_i8 v115, v120, v45, v115
  v_dot4_i32_i8 v116, v120, v53, v116
  v_dot4_i32_i8 v117, v120, v61, v117
  v_dot4_i32_i8 v118, v120, v69, v118
  v_and_b32 v120, s27, v106
  v_lshlrev_b32 v121, 2, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v10, v111
  v_dot4_i32_i8 v112, v120, v18, v112
  v_dot4_i32_i8 v113, v120, v26, v113
  v_dot4_i32_i8 v114, v120, v34, v114
  v_dot4_i32_i8 v115, v120, v42, v115
  v_dot4_i32_i8 v116, v120, v50, v116
  v_dot4_i32_i8 v117, v120, v58, v117
  v_dot4_i32_i8 v118, v120, v66, v118
  v_lshrrev_b32 v120, 4, v106
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 2, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v14, v111
  v_dot4_i32_i8 v112, v120, v22, v112
  v_dot4_i32_i8 v113, v120, v30, v113
  v_dot4_i32_i8 v114, v120, v38, v114
  v_dot4_i32_i8 v115, v120, v46, v115
  v_dot4_i32_i8 v116, v120, v54, v116
  v_dot4_i32_i8 v117, v120, v62, v117
  v_dot4_i32_i8 v118, v120, v70, v118
  v_and_b32 v120, s27, v107
  v_lshlrev_b32 v121, 1, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v11, v111
  v_dot4_i32_i8 v112, v120, v19, v112
  v_dot4_i32_i8 v113, v120, v27, v113
  v_dot4_i32_i8 v114, v120, v35, v114
  v_dot4_i32_i8 v115, v120, v43, v115
  v_dot4_i32_i8 v116, v120, v51, v116
  v_dot4_i32_i8 v117, v120, v59, v117
  v_dot4_i32_i8 v118, v120, v67, v118
  v_lshrrev_b32 v120, 4, v107
  v_and_b32 v120, s27, v120
  v_lshrrev_b32 v121, 3, v108
  v_and_or_b32 v120, v121, s29, v120
  v_dot4_i32_i8 v111, v120, v15, v111
  v_dot4_i32_i8 v112, v120, v23, v112
  v_dot4_i32_i8 v113, v120, v31, v113
  v_dot4_i32_i8 v114, v120, v39, v114
  v_dot4_i32_i8 v115, v120, v47, v115
  v_dot4_i32_i8 v116, v120, v55, v116
  v_dot4_i32_i8 v117, v120, v63, v117
  v_dot4_i32_i8 v118, v120, v71, v118
  v_cvt_f32_f16 v122, v110
  v_cvt_f32_ubyte0 v119, v109
  v_mul_f32 v122, v122, v119
  v_lshrrev_b32 v123, 16, v110
  v_cvt_f32_f16 v123, v123
  v_cvt_f32_ubyte1 v119, v109
  v_mul_f32 v123, v123, v119
  v_cvt_f32_i32 v119, v111
  v_mul_f32 v119, v119, v72
  v_fmac_f32 v96, v122, v119
  v_mul_f32 v119, v123, v73
  v_sub_f32 v96, v96, v119
  v_cvt_f32_i32 v119, v112
  v_mul_f32 v119, v119, v74
  v_fmac_f32 v97, v122, v119
  v_mul_f32 v119, v123, v75
  v_sub_f32 v97, v97, v119
  v_cvt_f32_i32 v119, v113
  v_mul_f32 v119, v119, v76
  v_fmac_f32 v98, v122, v119
  v_mul_f32 v119, v123, v77
  v_sub_f32 v98, v98, v119
  v_cvt_f32_i32 v119, v114
  v_mul_f32 v119, v119, v78
  v_fmac_f32 v99, v122, v119
  v_mul_f32 v119, v123, v79
  v_sub_f32 v99, v99, v119
  v_cvt_f32_i32 v119, v115
  v_mul_f32 v119, v119, v80
  v_fmac_f32 v100, v122, v119
  v_mul_f32 v119, v123, v81
  v_sub_f32 v100, v100, v119
  v_cvt_f32_i32 v119, v116
  v_mul_f32 v119, v119, v82
  v_fmac_f32 v101, v122, v119
  v_mul_f32 v119, v123, v83
  v_sub_f32 v101, v101, v119
  v_cvt_f32_i32 v119, v117
  v_mul_f32 v119, v119, v84
  v_fmac_f32 v102, v122, v119
  v_mul_f32 v119, v123, v85
  v_sub_f32 v102, v102, v119
  v_cvt_f32_i32 v119, v118
  v_mul_f32 v119, v119, v86
  v_fmac_f32 v103, v122, v119
  v_mul_f32 v119, v123, v87
  v_sub_f32 v103, v103, v119
  v_add_nc_u32 v2, s20, v2
  v_add_nc_u32 v3, s21, v3
  v_add_nc_u32 v4, s22, v4
  v_add_nc_u32 v5, s23, v5
  v_add_nc_u32 v6, s24, v6
  v_add_nc_u32 v7, s25, v7
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v8
  v_add_f32 v89, v89, v9
  v_add_f32 v90, v90, v10
  v_add_f32 v91, v91, v11
  v_add_f32 v92, v92, v12
  v_add_f32 v93, v93, v13
  v_add_f32 v94, v94, v14
  v_add_f32 v95, v95, v15
  v_add_f32 v96, v96, v16
  v_add_f32 v97, v97, v17
  v_add_f32 v98, v98, v18
  v_add_f32 v99, v99, v19
  v_add_f32 v100, v100, v20
  v_add_f32 v101, v101, v21
  v_add_f32 v102, v102, v22
  v_add_f32 v103, v103, v23
  ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v8
  v_add_f32 v89, v89, v9
  v_add_f32 v90, v90, v10
  v_add_f32 v91, v91, v11
  v_add_f32 v92, v92, v12
  v_add_f32 v93, v93, v13
  v_add_f32 v94, v94, v14
  v_add_f32 v95, v95, v15
  v_add_f32 v96, v96, v16
  v_add_f32 v97, v97, v17
  v_add_f32 v98, v98, v18
  v_add_f32 v99, v99, v19
  v_add_f32 v100, v100, v20
  v_add_f32 v101, v101, v21
  v_add_f32 v102, v102, v22
  v_add_f32 v103, v103, v23
  ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v8
  v_add_f32 v89, v89, v9
  v_add_f32 v90, v90, v10
  v_add_f32 v91, v91, v11
  v_add_f32 v92, v92, v12
  v_add_f32 v93, v93, v13
  v_add_f32 v94, v94, v14
  v_add_f32 v95, v95, v15
  v_add_f32 v96, v96, v16
  v_add_f32 v97, v97, v17
  v_add_f32 v98, v98, v18
  v_add_f32 v99, v99, v19
  v_add_f32 v100, v100, v20
  v_add_f32 v101, v101, v21
  v_add_f32 v102, v102, v22
  v_add_f32 v103, v103, v23
  ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v8
  v_add_f32 v89, v89, v9
  v_add_f32 v90, v90, v10
  v_add_f32 v91, v91, v11
  v_add_f32 v92, v92, v12
  v_add_f32 v93, v93, v13
  v_add_f32 v94, v94, v14
  v_add_f32 v95, v95, v15
  v_add_f32 v96, v96, v16
  v_add_f32 v97, v97, v17
  v_add_f32 v98, v98, v18
  v_add_f32 v99, v99, v19
  v_add_f32 v100, v100, v20
  v_add_f32 v101, v101, v21
  v_add_f32 v102, v102, v22
  v_add_f32 v103, v103, v23
  ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v88, v88, v8
  v_add_f32 v89, v89, v9
  v_add_f32 v90, v90, v10
  v_add_f32 v91, v91, v11
  v_add_f32 v92, v92, v12
  v_add_f32 v93, v93, v13
  v_add_f32 v94, v94, v14
  v_add_f32 v95, v95, v15
  v_add_f32 v96, v96, v16
  v_add_f32 v97, v97, v17
  v_add_f32 v98, v98, v18
  v_add_f32 v99, v99, v19
  v_add_f32 v100, v100, v20
  v_add_f32 v101, v101, v21
  v_add_f32 v102, v102, v22
  v_add_f32 v103, v103, v23
  s_mov_b32 exec_lo, 1
  v_mov_b32 v2, 0
  s_lshl_b32 s17, s30, 2
  s_cmp_le_u32 s31, 0
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v88
  v_mov_b32 v9, v96
  s_add_u32 s24, s64, s17
  s_addc_u32 s25, s65, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 1
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v89
  v_mov_b32 v9, v97
  s_add_u32 s24, s66, s17
  s_addc_u32 s25, s67, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 2
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v90
  v_mov_b32 v9, v98
  s_add_u32 s24, s68, s17
  s_addc_u32 s25, s69, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 3
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v91
  v_mov_b32 v9, v99
  s_add_u32 s24, s70, s17
  s_addc_u32 s25, s71, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 4
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v92
  v_mov_b32 v9, v100
  s_add_u32 s24, s72, s17
  s_addc_u32 s25, s73, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 5
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v93
  v_mov_b32 v9, v101
  s_add_u32 s24, s74, s17
  s_addc_u32 s25, s75, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 6
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v94
  v_mov_b32 v9, v102
  s_add_u32 s24, s76, s17
  s_addc_u32 s25, s77, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
  s_cmp_le_u32 s31, 7
  s_cbranch_scc1 .Ldone
  v_mov_b32 v8, v95
  v_mov_b32 v9, v103
  s_add_u32 s24, s78, s17
  s_addc_u32 s25, s79, 0
  global_store_dwordx2 v2, v[8:9], s[24:25]
.Ldone:
  s_endpgm
