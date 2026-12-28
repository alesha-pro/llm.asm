// kd: name=hcup_mt karg=56 lds=0 vgprs=128 rsrc2=RSRC2_KARG_TGIDX
// doc: One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded
// doc: once per stream s=0..3 and multiplied across up to 8 tokens:
// doc:   h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)
// doc:   out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})
// doc: kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
// doc:          +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok (1..8)
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx2 s[16:17], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s18, v1
  v_and_b32 v1, 31, v0
  v_lshlrev_b32 v2, 2, v1
  s_lshl_b32 s19, s2, 3
  s_add_u32 s19, s19, s18
  s_lshl_b32 s21, s19, 2
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s22, s17, 1
  s_min_u32 s20, s22, 0
  s_mul_i32 s23, s20, s14
  s_add_u32 s26, s6, s23
  s_addc_u32 s27, s7, 0
  s_mul_i32 s23, s16, 0
  s_add_u32 s42, s10, s23
  s_addc_u32 s43, s11, 0
  s_min_u32 s20, s22, 1
  s_mul_i32 s23, s20, s14
  s_add_u32 s28, s6, s23
  s_addc_u32 s29, s7, 0
  s_mul_i32 s23, s16, 1
  s_add_u32 s44, s10, s23
  s_addc_u32 s45, s11, 0
  s_min_u32 s20, s22, 2
  s_mul_i32 s23, s20, s14
  s_add_u32 s30, s6, s23
  s_addc_u32 s31, s7, 0
  s_mul_i32 s23, s16, 2
  s_add_u32 s46, s10, s23
  s_addc_u32 s47, s11, 0
  s_min_u32 s20, s22, 3
  s_mul_i32 s23, s20, s14
  s_add_u32 s32, s6, s23
  s_addc_u32 s33, s7, 0
  s_mul_i32 s23, s16, 3
  s_add_u32 s48, s10, s23
  s_addc_u32 s49, s11, 0
  s_min_u32 s20, s22, 4
  s_mul_i32 s23, s20, s14
  s_add_u32 s34, s6, s23
  s_addc_u32 s35, s7, 0
  s_mul_i32 s23, s16, 4
  s_add_u32 s50, s10, s23
  s_addc_u32 s51, s11, 0
  s_min_u32 s20, s22, 5
  s_mul_i32 s23, s20, s14
  s_add_u32 s36, s6, s23
  s_addc_u32 s37, s7, 0
  s_mul_i32 s23, s16, 5
  s_add_u32 s52, s10, s23
  s_addc_u32 s53, s11, 0
  s_min_u32 s20, s22, 6
  s_mul_i32 s23, s20, s14
  s_add_u32 s38, s6, s23
  s_addc_u32 s39, s7, 0
  s_mul_i32 s23, s16, 6
  s_add_u32 s54, s10, s23
  s_addc_u32 s55, s11, 0
  s_min_u32 s20, s22, 7
  s_mul_i32 s23, s20, s14
  s_add_u32 s40, s6, s23
  s_addc_u32 s41, s7, 0
  s_mul_i32 s23, s16, 7
  s_add_u32 s56, s10, s23
  s_addc_u32 s57, s11, 0
  global_load_dword v8, v2, s[26:27] offset:0
  global_load_dword v9, v2, s[26:27] offset:128
  global_load_dword v10, v2, s[26:27] offset:256
  global_load_dword v11, v2, s[26:27] offset:384
  global_load_dword v12, v2, s[26:27] offset:512
  global_load_dword v13, v2, s[26:27] offset:640
  global_load_dword v14, v2, s[26:27] offset:768
  global_load_dword v15, v2, s[26:27] offset:896
  global_load_dword v16, v2, s[28:29] offset:0
  global_load_dword v17, v2, s[28:29] offset:128
  global_load_dword v18, v2, s[28:29] offset:256
  global_load_dword v19, v2, s[28:29] offset:384
  global_load_dword v20, v2, s[28:29] offset:512
  global_load_dword v21, v2, s[28:29] offset:640
  global_load_dword v22, v2, s[28:29] offset:768
  global_load_dword v23, v2, s[28:29] offset:896
  global_load_dword v24, v2, s[30:31] offset:0
  global_load_dword v25, v2, s[30:31] offset:128
  global_load_dword v26, v2, s[30:31] offset:256
  global_load_dword v27, v2, s[30:31] offset:384
  global_load_dword v28, v2, s[30:31] offset:512
  global_load_dword v29, v2, s[30:31] offset:640
  global_load_dword v30, v2, s[30:31] offset:768
  global_load_dword v31, v2, s[30:31] offset:896
  global_load_dword v32, v2, s[32:33] offset:0
  global_load_dword v33, v2, s[32:33] offset:128
  global_load_dword v34, v2, s[32:33] offset:256
  global_load_dword v35, v2, s[32:33] offset:384
  global_load_dword v36, v2, s[32:33] offset:512
  global_load_dword v37, v2, s[32:33] offset:640
  global_load_dword v38, v2, s[32:33] offset:768
  global_load_dword v39, v2, s[32:33] offset:896
  global_load_dword v40, v2, s[34:35] offset:0
  global_load_dword v41, v2, s[34:35] offset:128
  global_load_dword v42, v2, s[34:35] offset:256
  global_load_dword v43, v2, s[34:35] offset:384
  global_load_dword v44, v2, s[34:35] offset:512
  global_load_dword v45, v2, s[34:35] offset:640
  global_load_dword v46, v2, s[34:35] offset:768
  global_load_dword v47, v2, s[34:35] offset:896
  global_load_dword v48, v2, s[36:37] offset:0
  global_load_dword v49, v2, s[36:37] offset:128
  global_load_dword v50, v2, s[36:37] offset:256
  global_load_dword v51, v2, s[36:37] offset:384
  global_load_dword v52, v2, s[36:37] offset:512
  global_load_dword v53, v2, s[36:37] offset:640
  global_load_dword v54, v2, s[36:37] offset:768
  global_load_dword v55, v2, s[36:37] offset:896
  global_load_dword v56, v2, s[38:39] offset:0
  global_load_dword v57, v2, s[38:39] offset:128
  global_load_dword v58, v2, s[38:39] offset:256
  global_load_dword v59, v2, s[38:39] offset:384
  global_load_dword v60, v2, s[38:39] offset:512
  global_load_dword v61, v2, s[38:39] offset:640
  global_load_dword v62, v2, s[38:39] offset:768
  global_load_dword v63, v2, s[38:39] offset:896
  global_load_dword v64, v2, s[40:41] offset:0
  global_load_dword v65, v2, s[40:41] offset:128
  global_load_dword v66, v2, s[40:41] offset:256
  global_load_dword v67, v2, s[40:41] offset:384
  global_load_dword v68, v2, s[40:41] offset:512
  global_load_dword v69, v2, s[40:41] offset:640
  global_load_dword v70, v2, s[40:41] offset:768
  global_load_dword v71, v2, s[40:41] offset:896
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 0
  s_add_u32 s66, s4, s23
  s_addc_u32 s67, s5, 0
  s_load_dwordx4 s[60:63], s[66:67], 0xc0
  s_load_dword s64, s[66:67], 0xd0
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 458752
  s_add_u32 s74, s4, s23
  s_addc_u32 s75, s5, 0
  s_load_dwordx4 s[68:71], s[74:75], 0xc0
  s_load_dword s72, s[74:75], 0xd0
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 917504
  s_add_u32 s82, s4, s23
  s_addc_u32 s83, s5, 0
  s_load_dwordx4 s[76:79], s[82:83], 0xc0
  s_load_dword s80, s[82:83], 0xd0
  s_mul_i32 s23, s19, 224
  s_add_u32 s23, s23, 1376256
  s_add_u32 s90, s4, s23
  s_addc_u32 s91, s5, 0
  s_load_dwordx4 s[84:87], s[90:91], 0xc0
  s_load_dword s88, s[90:91], 0xd0
  v_cmp_le_u32 s92, 16, v1
  s_mov_b32 s93, 0xbfb8aa3b
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32 v8, s12, v8
  v_mul_f32 v110, s93, v8
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v8, v8, v110
  v_mul_f32 v9, s12, v9
  v_mul_f32 v110, s93, v9
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v9, v9, v110
  v_mul_f32 v10, s12, v10
  v_mul_f32 v110, s93, v10
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v10, v10, v110
  v_mul_f32 v11, s12, v11
  v_mul_f32 v110, s93, v11
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v11, v11, v110
  v_mul_f32 v12, s12, v12
  v_mul_f32 v110, s93, v12
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v12, v12, v110
  v_mul_f32 v13, s12, v13
  v_mul_f32 v110, s93, v13
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v13, v13, v110
  v_mul_f32 v14, s12, v14
  v_mul_f32 v110, s93, v14
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v14, v14, v110
  v_mul_f32 v15, s12, v15
  v_mul_f32 v110, s93, v15
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v15, v15, v110
  v_mul_f32 v16, s12, v16
  v_mul_f32 v110, s93, v16
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v16, v16, v110
  v_mul_f32 v17, s12, v17
  v_mul_f32 v110, s93, v17
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v17, v17, v110
  v_mul_f32 v18, s12, v18
  v_mul_f32 v110, s93, v18
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v18, v18, v110
  v_mul_f32 v19, s12, v19
  v_mul_f32 v110, s93, v19
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v19, v19, v110
  v_mul_f32 v20, s12, v20
  v_mul_f32 v110, s93, v20
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v20, v20, v110
  v_mul_f32 v21, s12, v21
  v_mul_f32 v110, s93, v21
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v21, v21, v110
  v_mul_f32 v22, s12, v22
  v_mul_f32 v110, s93, v22
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v22, v22, v110
  v_mul_f32 v23, s12, v23
  v_mul_f32 v110, s93, v23
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v23, v23, v110
  v_mul_f32 v24, s12, v24
  v_mul_f32 v110, s93, v24
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v24, v24, v110
  v_mul_f32 v25, s12, v25
  v_mul_f32 v110, s93, v25
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v25, v25, v110
  v_mul_f32 v26, s12, v26
  v_mul_f32 v110, s93, v26
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v26, v26, v110
  v_mul_f32 v27, s12, v27
  v_mul_f32 v110, s93, v27
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v27, v27, v110
  v_mul_f32 v28, s12, v28
  v_mul_f32 v110, s93, v28
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v28, v28, v110
  v_mul_f32 v29, s12, v29
  v_mul_f32 v110, s93, v29
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v29, v29, v110
  v_mul_f32 v30, s12, v30
  v_mul_f32 v110, s93, v30
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v30, v30, v110
  v_mul_f32 v31, s12, v31
  v_mul_f32 v110, s93, v31
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v31, v31, v110
  v_mul_f32 v32, s12, v32
  v_mul_f32 v110, s93, v32
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v32, v32, v110
  v_mul_f32 v33, s12, v33
  v_mul_f32 v110, s93, v33
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v33, v33, v110
  v_mul_f32 v34, s12, v34
  v_mul_f32 v110, s93, v34
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v34, v34, v110
  v_mul_f32 v35, s12, v35
  v_mul_f32 v110, s93, v35
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v35, v35, v110
  v_mul_f32 v36, s12, v36
  v_mul_f32 v110, s93, v36
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v36, v36, v110
  v_mul_f32 v37, s12, v37
  v_mul_f32 v110, s93, v37
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v37, v37, v110
  v_mul_f32 v38, s12, v38
  v_mul_f32 v110, s93, v38
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v38, v38, v110
  v_mul_f32 v39, s12, v39
  v_mul_f32 v110, s93, v39
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v39, v39, v110
  v_mul_f32 v40, s12, v40
  v_mul_f32 v110, s93, v40
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v40, v40, v110
  v_mul_f32 v41, s12, v41
  v_mul_f32 v110, s93, v41
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v41, v41, v110
  v_mul_f32 v42, s12, v42
  v_mul_f32 v110, s93, v42
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v42, v42, v110
  v_mul_f32 v43, s12, v43
  v_mul_f32 v110, s93, v43
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v43, v43, v110
  v_mul_f32 v44, s12, v44
  v_mul_f32 v110, s93, v44
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v44, v44, v110
  v_mul_f32 v45, s12, v45
  v_mul_f32 v110, s93, v45
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v45, v45, v110
  v_mul_f32 v46, s12, v46
  v_mul_f32 v110, s93, v46
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v46, v46, v110
  v_mul_f32 v47, s12, v47
  v_mul_f32 v110, s93, v47
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v47, v47, v110
  v_mul_f32 v48, s12, v48
  v_mul_f32 v110, s93, v48
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v48, v48, v110
  v_mul_f32 v49, s12, v49
  v_mul_f32 v110, s93, v49
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v49, v49, v110
  v_mul_f32 v50, s12, v50
  v_mul_f32 v110, s93, v50
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v50, v50, v110
  v_mul_f32 v51, s12, v51
  v_mul_f32 v110, s93, v51
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v51, v51, v110
  v_mul_f32 v52, s12, v52
  v_mul_f32 v110, s93, v52
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v52, v52, v110
  v_mul_f32 v53, s12, v53
  v_mul_f32 v110, s93, v53
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v53, v53, v110
  v_mul_f32 v54, s12, v54
  v_mul_f32 v110, s93, v54
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v54, v54, v110
  v_mul_f32 v55, s12, v55
  v_mul_f32 v110, s93, v55
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v55, v55, v110
  v_mul_f32 v56, s12, v56
  v_mul_f32 v110, s93, v56
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v56, v56, v110
  v_mul_f32 v57, s12, v57
  v_mul_f32 v110, s93, v57
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v57, v57, v110
  v_mul_f32 v58, s12, v58
  v_mul_f32 v110, s93, v58
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v58, v58, v110
  v_mul_f32 v59, s12, v59
  v_mul_f32 v110, s93, v59
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v59, v59, v110
  v_mul_f32 v60, s12, v60
  v_mul_f32 v110, s93, v60
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v60, v60, v110
  v_mul_f32 v61, s12, v61
  v_mul_f32 v110, s93, v61
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v61, v61, v110
  v_mul_f32 v62, s12, v62
  v_mul_f32 v110, s93, v62
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v62, v62, v110
  v_mul_f32 v63, s12, v63
  v_mul_f32 v110, s93, v63
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v63, v63, v110
  v_mul_f32 v64, s12, v64
  v_mul_f32 v110, s93, v64
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v64, v64, v110
  v_mul_f32 v65, s12, v65
  v_mul_f32 v110, s93, v65
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v65, v65, v110
  v_mul_f32 v66, s12, v66
  v_mul_f32 v110, s93, v66
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v66, v66, v110
  v_mul_f32 v67, s12, v67
  v_mul_f32 v110, s93, v67
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v67, v67, v110
  v_mul_f32 v68, s12, v68
  v_mul_f32 v110, s93, v68
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v68, v68, v110
  v_mul_f32 v69, s12, v69
  v_mul_f32 v110, s93, v69
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v69, v69, v110
  v_mul_f32 v70, s12, v70
  v_mul_f32 v110, s93, v70
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v70, v70, v110
  v_mul_f32 v71, s12, v71
  v_mul_f32 v110, s93, v71
  v_exp_f32 v110, v110
  v_add_f32 v110, 1.0, v110
  v_rcp_f32 v110, v110
  v_mul_f32 v71, v71, v110
  global_load_ubyte v104, v1, s[66:67] offset:0
  global_load_ubyte v105, v1, s[66:67] offset:32
  global_load_ubyte v106, v1, s[66:67] offset:128
  global_load_ubyte v107, v1, s[66:67] offset:64
  global_load_ubyte v108, v1, s[66:67] offset:96
  global_load_ubyte v109, v1, s[66:67] offset:160
  v_mov_b32 v72, 0
  v_mov_b32 v73, 0
  v_mov_b32 v74, 0
  v_mov_b32 v75, 0
  v_mov_b32 v76, 0
  v_mov_b32 v77, 0
  v_mov_b32 v78, 0
  v_mov_b32 v79, 0
  s_waitcnt vmcnt(0)
  v_bfe_u32 v110, v104, 0, 4
  v_bfe_u32 v111, v106, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s60, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s60, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v8
  v_fmac_f32 v73, v112, v16
  v_fmac_f32 v74, v112, v24
  v_fmac_f32 v75, v112, v32
  v_fmac_f32 v76, v112, v40
  v_fmac_f32 v77, v112, v48
  v_fmac_f32 v78, v112, v56
  v_fmac_f32 v79, v112, v64
  v_bfe_u32 v110, v105, 0, 4
  v_bfe_u32 v111, v106, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s60, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s60, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v9
  v_fmac_f32 v73, v112, v17
  v_fmac_f32 v74, v112, v25
  v_fmac_f32 v75, v112, v33
  v_fmac_f32 v76, v112, v41
  v_fmac_f32 v77, v112, v49
  v_fmac_f32 v78, v112, v57
  v_fmac_f32 v79, v112, v65
  v_bfe_u32 v110, v104, 4, 4
  v_bfe_u32 v111, v106, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s61, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s61, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v10
  v_fmac_f32 v73, v112, v18
  v_fmac_f32 v74, v112, v26
  v_fmac_f32 v75, v112, v34
  v_fmac_f32 v76, v112, v42
  v_fmac_f32 v77, v112, v50
  v_fmac_f32 v78, v112, v58
  v_fmac_f32 v79, v112, v66
  v_bfe_u32 v110, v105, 4, 4
  v_bfe_u32 v111, v106, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s61, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s61, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v11
  v_fmac_f32 v73, v112, v19
  v_fmac_f32 v74, v112, v27
  v_fmac_f32 v75, v112, v35
  v_fmac_f32 v76, v112, v43
  v_fmac_f32 v77, v112, v51
  v_fmac_f32 v78, v112, v59
  v_fmac_f32 v79, v112, v67
  v_bfe_u32 v110, v107, 0, 4
  v_bfe_u32 v111, v109, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s62, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s62, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v12
  v_fmac_f32 v73, v112, v20
  v_fmac_f32 v74, v112, v28
  v_fmac_f32 v75, v112, v36
  v_fmac_f32 v76, v112, v44
  v_fmac_f32 v77, v112, v52
  v_fmac_f32 v78, v112, v60
  v_fmac_f32 v79, v112, v68
  v_bfe_u32 v110, v108, 0, 4
  v_bfe_u32 v111, v109, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s62, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s62, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v13
  v_fmac_f32 v73, v112, v21
  v_fmac_f32 v74, v112, v29
  v_fmac_f32 v75, v112, v37
  v_fmac_f32 v76, v112, v45
  v_fmac_f32 v77, v112, v53
  v_fmac_f32 v78, v112, v61
  v_fmac_f32 v79, v112, v69
  v_bfe_u32 v110, v107, 4, 4
  v_bfe_u32 v111, v109, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s63, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s63, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v14
  v_fmac_f32 v73, v112, v22
  v_fmac_f32 v74, v112, v30
  v_fmac_f32 v75, v112, v38
  v_fmac_f32 v76, v112, v46
  v_fmac_f32 v77, v112, v54
  v_fmac_f32 v78, v112, v62
  v_fmac_f32 v79, v112, v70
  v_bfe_u32 v110, v108, 4, 4
  v_bfe_u32 v111, v109, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s63, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s63, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v72, v112, v15
  v_fmac_f32 v73, v112, v23
  v_fmac_f32 v74, v112, v31
  v_fmac_f32 v75, v112, v39
  v_fmac_f32 v76, v112, v47
  v_fmac_f32 v77, v112, v55
  v_fmac_f32 v78, v112, v63
  v_fmac_f32 v79, v112, v71
  global_load_ubyte v104, v1, s[74:75] offset:0
  global_load_ubyte v105, v1, s[74:75] offset:32
  global_load_ubyte v106, v1, s[74:75] offset:128
  global_load_ubyte v107, v1, s[74:75] offset:64
  global_load_ubyte v108, v1, s[74:75] offset:96
  global_load_ubyte v109, v1, s[74:75] offset:160
  v_mov_b32 v80, 0
  v_mov_b32 v81, 0
  v_mov_b32 v82, 0
  v_mov_b32 v83, 0
  v_mov_b32 v84, 0
  v_mov_b32 v85, 0
  v_mov_b32 v86, 0
  v_mov_b32 v87, 0
  s_waitcnt vmcnt(0)
  v_bfe_u32 v110, v104, 0, 4
  v_bfe_u32 v111, v106, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s68, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s68, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v8
  v_fmac_f32 v81, v112, v16
  v_fmac_f32 v82, v112, v24
  v_fmac_f32 v83, v112, v32
  v_fmac_f32 v84, v112, v40
  v_fmac_f32 v85, v112, v48
  v_fmac_f32 v86, v112, v56
  v_fmac_f32 v87, v112, v64
  v_bfe_u32 v110, v105, 0, 4
  v_bfe_u32 v111, v106, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s68, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s68, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v9
  v_fmac_f32 v81, v112, v17
  v_fmac_f32 v82, v112, v25
  v_fmac_f32 v83, v112, v33
  v_fmac_f32 v84, v112, v41
  v_fmac_f32 v85, v112, v49
  v_fmac_f32 v86, v112, v57
  v_fmac_f32 v87, v112, v65
  v_bfe_u32 v110, v104, 4, 4
  v_bfe_u32 v111, v106, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s69, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s69, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v10
  v_fmac_f32 v81, v112, v18
  v_fmac_f32 v82, v112, v26
  v_fmac_f32 v83, v112, v34
  v_fmac_f32 v84, v112, v42
  v_fmac_f32 v85, v112, v50
  v_fmac_f32 v86, v112, v58
  v_fmac_f32 v87, v112, v66
  v_bfe_u32 v110, v105, 4, 4
  v_bfe_u32 v111, v106, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s69, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s69, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v11
  v_fmac_f32 v81, v112, v19
  v_fmac_f32 v82, v112, v27
  v_fmac_f32 v83, v112, v35
  v_fmac_f32 v84, v112, v43
  v_fmac_f32 v85, v112, v51
  v_fmac_f32 v86, v112, v59
  v_fmac_f32 v87, v112, v67
  v_bfe_u32 v110, v107, 0, 4
  v_bfe_u32 v111, v109, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s70, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s70, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v12
  v_fmac_f32 v81, v112, v20
  v_fmac_f32 v82, v112, v28
  v_fmac_f32 v83, v112, v36
  v_fmac_f32 v84, v112, v44
  v_fmac_f32 v85, v112, v52
  v_fmac_f32 v86, v112, v60
  v_fmac_f32 v87, v112, v68
  v_bfe_u32 v110, v108, 0, 4
  v_bfe_u32 v111, v109, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s70, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s70, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v13
  v_fmac_f32 v81, v112, v21
  v_fmac_f32 v82, v112, v29
  v_fmac_f32 v83, v112, v37
  v_fmac_f32 v84, v112, v45
  v_fmac_f32 v85, v112, v53
  v_fmac_f32 v86, v112, v61
  v_fmac_f32 v87, v112, v69
  v_bfe_u32 v110, v107, 4, 4
  v_bfe_u32 v111, v109, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s71, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s71, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v14
  v_fmac_f32 v81, v112, v22
  v_fmac_f32 v82, v112, v30
  v_fmac_f32 v83, v112, v38
  v_fmac_f32 v84, v112, v46
  v_fmac_f32 v85, v112, v54
  v_fmac_f32 v86, v112, v62
  v_fmac_f32 v87, v112, v70
  v_bfe_u32 v110, v108, 4, 4
  v_bfe_u32 v111, v109, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s71, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s71, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v80, v112, v15
  v_fmac_f32 v81, v112, v23
  v_fmac_f32 v82, v112, v31
  v_fmac_f32 v83, v112, v39
  v_fmac_f32 v84, v112, v47
  v_fmac_f32 v85, v112, v55
  v_fmac_f32 v86, v112, v63
  v_fmac_f32 v87, v112, v71
  global_load_ubyte v104, v1, s[82:83] offset:0
  global_load_ubyte v105, v1, s[82:83] offset:32
  global_load_ubyte v106, v1, s[82:83] offset:128
  global_load_ubyte v107, v1, s[82:83] offset:64
  global_load_ubyte v108, v1, s[82:83] offset:96
  global_load_ubyte v109, v1, s[82:83] offset:160
  v_mov_b32 v88, 0
  v_mov_b32 v89, 0
  v_mov_b32 v90, 0
  v_mov_b32 v91, 0
  v_mov_b32 v92, 0
  v_mov_b32 v93, 0
  v_mov_b32 v94, 0
  v_mov_b32 v95, 0
  s_waitcnt vmcnt(0)
  v_bfe_u32 v110, v104, 0, 4
  v_bfe_u32 v111, v106, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s76, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s76, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v8
  v_fmac_f32 v89, v112, v16
  v_fmac_f32 v90, v112, v24
  v_fmac_f32 v91, v112, v32
  v_fmac_f32 v92, v112, v40
  v_fmac_f32 v93, v112, v48
  v_fmac_f32 v94, v112, v56
  v_fmac_f32 v95, v112, v64
  v_bfe_u32 v110, v105, 0, 4
  v_bfe_u32 v111, v106, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s76, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s76, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v9
  v_fmac_f32 v89, v112, v17
  v_fmac_f32 v90, v112, v25
  v_fmac_f32 v91, v112, v33
  v_fmac_f32 v92, v112, v41
  v_fmac_f32 v93, v112, v49
  v_fmac_f32 v94, v112, v57
  v_fmac_f32 v95, v112, v65
  v_bfe_u32 v110, v104, 4, 4
  v_bfe_u32 v111, v106, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s77, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s77, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v10
  v_fmac_f32 v89, v112, v18
  v_fmac_f32 v90, v112, v26
  v_fmac_f32 v91, v112, v34
  v_fmac_f32 v92, v112, v42
  v_fmac_f32 v93, v112, v50
  v_fmac_f32 v94, v112, v58
  v_fmac_f32 v95, v112, v66
  v_bfe_u32 v110, v105, 4, 4
  v_bfe_u32 v111, v106, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s77, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s77, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v11
  v_fmac_f32 v89, v112, v19
  v_fmac_f32 v90, v112, v27
  v_fmac_f32 v91, v112, v35
  v_fmac_f32 v92, v112, v43
  v_fmac_f32 v93, v112, v51
  v_fmac_f32 v94, v112, v59
  v_fmac_f32 v95, v112, v67
  v_bfe_u32 v110, v107, 0, 4
  v_bfe_u32 v111, v109, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s78, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s78, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v12
  v_fmac_f32 v89, v112, v20
  v_fmac_f32 v90, v112, v28
  v_fmac_f32 v91, v112, v36
  v_fmac_f32 v92, v112, v44
  v_fmac_f32 v93, v112, v52
  v_fmac_f32 v94, v112, v60
  v_fmac_f32 v95, v112, v68
  v_bfe_u32 v110, v108, 0, 4
  v_bfe_u32 v111, v109, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s78, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s78, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v13
  v_fmac_f32 v89, v112, v21
  v_fmac_f32 v90, v112, v29
  v_fmac_f32 v91, v112, v37
  v_fmac_f32 v92, v112, v45
  v_fmac_f32 v93, v112, v53
  v_fmac_f32 v94, v112, v61
  v_fmac_f32 v95, v112, v69
  v_bfe_u32 v110, v107, 4, 4
  v_bfe_u32 v111, v109, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s79, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s79, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v14
  v_fmac_f32 v89, v112, v22
  v_fmac_f32 v90, v112, v30
  v_fmac_f32 v91, v112, v38
  v_fmac_f32 v92, v112, v46
  v_fmac_f32 v93, v112, v54
  v_fmac_f32 v94, v112, v62
  v_fmac_f32 v95, v112, v70
  v_bfe_u32 v110, v108, 4, 4
  v_bfe_u32 v111, v109, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s79, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s79, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v88, v112, v15
  v_fmac_f32 v89, v112, v23
  v_fmac_f32 v90, v112, v31
  v_fmac_f32 v91, v112, v39
  v_fmac_f32 v92, v112, v47
  v_fmac_f32 v93, v112, v55
  v_fmac_f32 v94, v112, v63
  v_fmac_f32 v95, v112, v71
  global_load_ubyte v104, v1, s[90:91] offset:0
  global_load_ubyte v105, v1, s[90:91] offset:32
  global_load_ubyte v106, v1, s[90:91] offset:128
  global_load_ubyte v107, v1, s[90:91] offset:64
  global_load_ubyte v108, v1, s[90:91] offset:96
  global_load_ubyte v109, v1, s[90:91] offset:160
  v_mov_b32 v96, 0
  v_mov_b32 v97, 0
  v_mov_b32 v98, 0
  v_mov_b32 v99, 0
  v_mov_b32 v100, 0
  v_mov_b32 v101, 0
  v_mov_b32 v102, 0
  v_mov_b32 v103, 0
  s_waitcnt vmcnt(0)
  v_bfe_u32 v110, v104, 0, 4
  v_bfe_u32 v111, v106, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s84, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s84, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v8
  v_fmac_f32 v97, v112, v16
  v_fmac_f32 v98, v112, v24
  v_fmac_f32 v99, v112, v32
  v_fmac_f32 v100, v112, v40
  v_fmac_f32 v101, v112, v48
  v_fmac_f32 v102, v112, v56
  v_fmac_f32 v103, v112, v64
  v_bfe_u32 v110, v105, 0, 4
  v_bfe_u32 v111, v106, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s84, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s84, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v9
  v_fmac_f32 v97, v112, v17
  v_fmac_f32 v98, v112, v25
  v_fmac_f32 v99, v112, v33
  v_fmac_f32 v100, v112, v41
  v_fmac_f32 v101, v112, v49
  v_fmac_f32 v102, v112, v57
  v_fmac_f32 v103, v112, v65
  v_bfe_u32 v110, v104, 4, 4
  v_bfe_u32 v111, v106, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s85, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s85, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v10
  v_fmac_f32 v97, v112, v18
  v_fmac_f32 v98, v112, v26
  v_fmac_f32 v99, v112, v34
  v_fmac_f32 v100, v112, v42
  v_fmac_f32 v101, v112, v50
  v_fmac_f32 v102, v112, v58
  v_fmac_f32 v103, v112, v66
  v_bfe_u32 v110, v105, 4, 4
  v_bfe_u32 v111, v106, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s85, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s85, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v11
  v_fmac_f32 v97, v112, v19
  v_fmac_f32 v98, v112, v27
  v_fmac_f32 v99, v112, v35
  v_fmac_f32 v100, v112, v43
  v_fmac_f32 v101, v112, v51
  v_fmac_f32 v102, v112, v59
  v_fmac_f32 v103, v112, v67
  v_bfe_u32 v110, v107, 0, 4
  v_bfe_u32 v111, v109, 0, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s86, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s86, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v12
  v_fmac_f32 v97, v112, v20
  v_fmac_f32 v98, v112, v28
  v_fmac_f32 v99, v112, v36
  v_fmac_f32 v100, v112, v44
  v_fmac_f32 v101, v112, v52
  v_fmac_f32 v102, v112, v60
  v_fmac_f32 v103, v112, v68
  v_bfe_u32 v110, v108, 0, 4
  v_bfe_u32 v111, v109, 2, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s86, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s86, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v13
  v_fmac_f32 v97, v112, v21
  v_fmac_f32 v98, v112, v29
  v_fmac_f32 v99, v112, v37
  v_fmac_f32 v100, v112, v45
  v_fmac_f32 v101, v112, v53
  v_fmac_f32 v102, v112, v61
  v_fmac_f32 v103, v112, v69
  v_bfe_u32 v110, v107, 4, 4
  v_bfe_u32 v111, v109, 4, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s87, 524288
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s87, 524296
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v14
  v_fmac_f32 v97, v112, v22
  v_fmac_f32 v98, v112, v30
  v_fmac_f32 v99, v112, v38
  v_fmac_f32 v100, v112, v46
  v_fmac_f32 v101, v112, v54
  v_fmac_f32 v102, v112, v62
  v_fmac_f32 v103, v112, v70
  v_bfe_u32 v110, v108, 4, 4
  v_bfe_u32 v111, v109, 6, 2
  v_lshl_or_b32 v110, v111, 4, v110
  v_subrev_nc_u32 v110, 32, v110
  v_cvt_f32_i32 v110, v110
  s_bfe_i32 s23, s87, 524304
  v_cvt_f32_i32 v113, s23
  s_bfe_i32 s23, s87, 524312
  v_cvt_f32_i32 v114, s23
  v_cndmask_b32_e64 v113, v113, v114, s92
  v_mul_f32 v112, v110, v113
  v_fmac_f32 v96, v112, v15
  v_fmac_f32 v97, v112, v23
  v_fmac_f32 v98, v112, v31
  v_fmac_f32 v99, v112, v39
  v_fmac_f32 v100, v112, v47
  v_fmac_f32 v101, v112, v55
  v_fmac_f32 v102, v112, v63
  v_fmac_f32 v103, v112, v71
  ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v72, v72, v8
  v_add_f32 v73, v73, v9
  v_add_f32 v74, v74, v10
  v_add_f32 v75, v75, v11
  v_add_f32 v76, v76, v12
  v_add_f32 v77, v77, v13
  v_add_f32 v78, v78, v14
  v_add_f32 v79, v79, v15
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  v_add_f32 v96, v96, v32
  v_add_f32 v97, v97, v33
  v_add_f32 v98, v98, v34
  v_add_f32 v99, v99, v35
  v_add_f32 v100, v100, v36
  v_add_f32 v101, v101, v37
  v_add_f32 v102, v102, v38
  v_add_f32 v103, v103, v39
  ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v72, v72, v8
  v_add_f32 v73, v73, v9
  v_add_f32 v74, v74, v10
  v_add_f32 v75, v75, v11
  v_add_f32 v76, v76, v12
  v_add_f32 v77, v77, v13
  v_add_f32 v78, v78, v14
  v_add_f32 v79, v79, v15
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  v_add_f32 v96, v96, v32
  v_add_f32 v97, v97, v33
  v_add_f32 v98, v98, v34
  v_add_f32 v99, v99, v35
  v_add_f32 v100, v100, v36
  v_add_f32 v101, v101, v37
  v_add_f32 v102, v102, v38
  v_add_f32 v103, v103, v39
  ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v72, v72, v8
  v_add_f32 v73, v73, v9
  v_add_f32 v74, v74, v10
  v_add_f32 v75, v75, v11
  v_add_f32 v76, v76, v12
  v_add_f32 v77, v77, v13
  v_add_f32 v78, v78, v14
  v_add_f32 v79, v79, v15
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  v_add_f32 v96, v96, v32
  v_add_f32 v97, v97, v33
  v_add_f32 v98, v98, v34
  v_add_f32 v99, v99, v35
  v_add_f32 v100, v100, v36
  v_add_f32 v101, v101, v37
  v_add_f32 v102, v102, v38
  v_add_f32 v103, v103, v39
  ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v72, v72, v8
  v_add_f32 v73, v73, v9
  v_add_f32 v74, v74, v10
  v_add_f32 v75, v75, v11
  v_add_f32 v76, v76, v12
  v_add_f32 v77, v77, v13
  v_add_f32 v78, v78, v14
  v_add_f32 v79, v79, v15
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  v_add_f32 v96, v96, v32
  v_add_f32 v97, v97, v33
  v_add_f32 v98, v98, v34
  v_add_f32 v99, v99, v35
  v_add_f32 v100, v100, v36
  v_add_f32 v101, v101, v37
  v_add_f32 v102, v102, v38
  v_add_f32 v103, v103, v39
  ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v72, v72, v8
  v_add_f32 v73, v73, v9
  v_add_f32 v74, v74, v10
  v_add_f32 v75, v75, v11
  v_add_f32 v76, v76, v12
  v_add_f32 v77, v77, v13
  v_add_f32 v78, v78, v14
  v_add_f32 v79, v79, v15
  v_add_f32 v80, v80, v16
  v_add_f32 v81, v81, v17
  v_add_f32 v82, v82, v18
  v_add_f32 v83, v83, v19
  v_add_f32 v84, v84, v20
  v_add_f32 v85, v85, v21
  v_add_f32 v86, v86, v22
  v_add_f32 v87, v87, v23
  v_add_f32 v88, v88, v24
  v_add_f32 v89, v89, v25
  v_add_f32 v90, v90, v26
  v_add_f32 v91, v91, v27
  v_add_f32 v92, v92, v28
  v_add_f32 v93, v93, v29
  v_add_f32 v94, v94, v30
  v_add_f32 v95, v95, v31
  v_add_f32 v96, v96, v32
  v_add_f32 v97, v97, v33
  v_add_f32 v98, v98, v34
  v_add_f32 v99, v99, v35
  v_add_f32 v100, v100, v36
  v_add_f32 v101, v101, v37
  v_add_f32 v102, v102, v38
  v_add_f32 v103, v103, v39
  s_mov_b32 exec_lo, 1
  s_min_u32 s20, s22, 0
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v8, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v9, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v10, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v11, v115, s[24:25]
  s_min_u32 s20, s22, 1
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v12, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v13, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v14, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v15, v115, s[24:25]
  s_min_u32 s20, s22, 2
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v16, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v17, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v18, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v19, v115, s[24:25]
  s_min_u32 s20, s22, 3
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v20, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v21, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v22, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v23, v115, s[24:25]
  s_min_u32 s20, s22, 4
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v24, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v25, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v26, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v27, v115, s[24:25]
  s_min_u32 s20, s22, 5
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v28, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v29, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v30, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v31, v115, s[24:25]
  s_min_u32 s20, s22, 6
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v32, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v33, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v34, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v35, v115, s[24:25]
  s_min_u32 s20, s22, 7
  s_mul_i32 s23, s20, s15
  s_add_u32 s24, s8, s23
  s_addc_u32 s25, s9, 0
  v_mov_b32 v115, 0
  v_add_nc_u32 v115, s21, v115
  global_load_dword v36, v115, s[24:25]
  v_mov_b32 v115, 8192
  v_add_nc_u32 v115, s21, v115
  global_load_dword v37, v115, s[24:25]
  v_mov_b32 v115, 16384
  v_add_nc_u32 v115, s21, v115
  global_load_dword v38, v115, s[24:25]
  v_mov_b32 v115, 24576
  v_add_nc_u32 v115, s21, v115
  global_load_dword v39, v115, s[24:25]
  v_cvt_f32_f16 v110, s64
  v_mul_f32 v72, v72, v110
  v_mul_f32 v72, s93, v72
  v_exp_f32 v72, v72
  v_add_f32 v72, 1.0, v72
  v_rcp_f32 v72, v72
  v_mul_f32 v73, v73, v110
  v_mul_f32 v73, s93, v73
  v_exp_f32 v73, v73
  v_add_f32 v73, 1.0, v73
  v_rcp_f32 v73, v73
  v_mul_f32 v74, v74, v110
  v_mul_f32 v74, s93, v74
  v_exp_f32 v74, v74
  v_add_f32 v74, 1.0, v74
  v_rcp_f32 v74, v74
  v_mul_f32 v75, v75, v110
  v_mul_f32 v75, s93, v75
  v_exp_f32 v75, v75
  v_add_f32 v75, 1.0, v75
  v_rcp_f32 v75, v75
  v_mul_f32 v76, v76, v110
  v_mul_f32 v76, s93, v76
  v_exp_f32 v76, v76
  v_add_f32 v76, 1.0, v76
  v_rcp_f32 v76, v76
  v_mul_f32 v77, v77, v110
  v_mul_f32 v77, s93, v77
  v_exp_f32 v77, v77
  v_add_f32 v77, 1.0, v77
  v_rcp_f32 v77, v77
  v_mul_f32 v78, v78, v110
  v_mul_f32 v78, s93, v78
  v_exp_f32 v78, v78
  v_add_f32 v78, 1.0, v78
  v_rcp_f32 v78, v78
  v_mul_f32 v79, v79, v110
  v_mul_f32 v79, s93, v79
  v_exp_f32 v79, v79
  v_add_f32 v79, 1.0, v79
  v_rcp_f32 v79, v79
  v_cvt_f32_f16 v110, s72
  v_mul_f32 v80, v80, v110
  v_mul_f32 v80, s93, v80
  v_exp_f32 v80, v80
  v_add_f32 v80, 1.0, v80
  v_rcp_f32 v80, v80
  v_mul_f32 v81, v81, v110
  v_mul_f32 v81, s93, v81
  v_exp_f32 v81, v81
  v_add_f32 v81, 1.0, v81
  v_rcp_f32 v81, v81
  v_mul_f32 v82, v82, v110
  v_mul_f32 v82, s93, v82
  v_exp_f32 v82, v82
  v_add_f32 v82, 1.0, v82
  v_rcp_f32 v82, v82
  v_mul_f32 v83, v83, v110
  v_mul_f32 v83, s93, v83
  v_exp_f32 v83, v83
  v_add_f32 v83, 1.0, v83
  v_rcp_f32 v83, v83
  v_mul_f32 v84, v84, v110
  v_mul_f32 v84, s93, v84
  v_exp_f32 v84, v84
  v_add_f32 v84, 1.0, v84
  v_rcp_f32 v84, v84
  v_mul_f32 v85, v85, v110
  v_mul_f32 v85, s93, v85
  v_exp_f32 v85, v85
  v_add_f32 v85, 1.0, v85
  v_rcp_f32 v85, v85
  v_mul_f32 v86, v86, v110
  v_mul_f32 v86, s93, v86
  v_exp_f32 v86, v86
  v_add_f32 v86, 1.0, v86
  v_rcp_f32 v86, v86
  v_mul_f32 v87, v87, v110
  v_mul_f32 v87, s93, v87
  v_exp_f32 v87, v87
  v_add_f32 v87, 1.0, v87
  v_rcp_f32 v87, v87
  v_cvt_f32_f16 v110, s80
  v_mul_f32 v88, v88, v110
  v_mul_f32 v88, s93, v88
  v_exp_f32 v88, v88
  v_add_f32 v88, 1.0, v88
  v_rcp_f32 v88, v88
  v_mul_f32 v89, v89, v110
  v_mul_f32 v89, s93, v89
  v_exp_f32 v89, v89
  v_add_f32 v89, 1.0, v89
  v_rcp_f32 v89, v89
  v_mul_f32 v90, v90, v110
  v_mul_f32 v90, s93, v90
  v_exp_f32 v90, v90
  v_add_f32 v90, 1.0, v90
  v_rcp_f32 v90, v90
  v_mul_f32 v91, v91, v110
  v_mul_f32 v91, s93, v91
  v_exp_f32 v91, v91
  v_add_f32 v91, 1.0, v91
  v_rcp_f32 v91, v91
  v_mul_f32 v92, v92, v110
  v_mul_f32 v92, s93, v92
  v_exp_f32 v92, v92
  v_add_f32 v92, 1.0, v92
  v_rcp_f32 v92, v92
  v_mul_f32 v93, v93, v110
  v_mul_f32 v93, s93, v93
  v_exp_f32 v93, v93
  v_add_f32 v93, 1.0, v93
  v_rcp_f32 v93, v93
  v_mul_f32 v94, v94, v110
  v_mul_f32 v94, s93, v94
  v_exp_f32 v94, v94
  v_add_f32 v94, 1.0, v94
  v_rcp_f32 v94, v94
  v_mul_f32 v95, v95, v110
  v_mul_f32 v95, s93, v95
  v_exp_f32 v95, v95
  v_add_f32 v95, 1.0, v95
  v_rcp_f32 v95, v95
  v_cvt_f32_f16 v110, s88
  v_mul_f32 v96, v96, v110
  v_mul_f32 v96, s93, v96
  v_exp_f32 v96, v96
  v_add_f32 v96, 1.0, v96
  v_rcp_f32 v96, v96
  v_mul_f32 v97, v97, v110
  v_mul_f32 v97, s93, v97
  v_exp_f32 v97, v97
  v_add_f32 v97, 1.0, v97
  v_rcp_f32 v97, v97
  v_mul_f32 v98, v98, v110
  v_mul_f32 v98, s93, v98
  v_exp_f32 v98, v98
  v_add_f32 v98, 1.0, v98
  v_rcp_f32 v98, v98
  v_mul_f32 v99, v99, v110
  v_mul_f32 v99, s93, v99
  v_exp_f32 v99, v99
  v_add_f32 v99, 1.0, v99
  v_rcp_f32 v99, v99
  v_mul_f32 v100, v100, v110
  v_mul_f32 v100, s93, v100
  v_exp_f32 v100, v100
  v_add_f32 v100, 1.0, v100
  v_rcp_f32 v100, v100
  v_mul_f32 v101, v101, v110
  v_mul_f32 v101, s93, v101
  v_exp_f32 v101, v101
  v_add_f32 v101, 1.0, v101
  v_rcp_f32 v101, v101
  v_mul_f32 v102, v102, v110
  v_mul_f32 v102, s93, v102
  v_exp_f32 v102, v102
  v_add_f32 v102, 1.0, v102
  v_rcp_f32 v102, v102
  v_mul_f32 v103, v103, v110
  v_mul_f32 v103, s93, v103
  v_exp_f32 v103, v103
  v_add_f32 v103, 1.0, v103
  v_rcp_f32 v103, v103
  s_waitcnt vmcnt(0)
  v_mov_b32 v115, s21
  s_cmp_le_u32 s17, 0
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v8, v72
  v_fmac_f32 v112, v9, v80
  v_fmac_f32 v112, v10, v88
  v_fmac_f32 v112, v11, v96
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[42:43]
  s_cmp_le_u32 s17, 1
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v12, v73
  v_fmac_f32 v112, v13, v81
  v_fmac_f32 v112, v14, v89
  v_fmac_f32 v112, v15, v97
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[44:45]
  s_cmp_le_u32 s17, 2
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v16, v74
  v_fmac_f32 v112, v17, v82
  v_fmac_f32 v112, v18, v90
  v_fmac_f32 v112, v19, v98
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[46:47]
  s_cmp_le_u32 s17, 3
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v20, v75
  v_fmac_f32 v112, v21, v83
  v_fmac_f32 v112, v22, v91
  v_fmac_f32 v112, v23, v99
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[48:49]
  s_cmp_le_u32 s17, 4
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v24, v76
  v_fmac_f32 v112, v25, v84
  v_fmac_f32 v112, v26, v92
  v_fmac_f32 v112, v27, v100
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[50:51]
  s_cmp_le_u32 s17, 5
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v28, v77
  v_fmac_f32 v112, v29, v85
  v_fmac_f32 v112, v30, v93
  v_fmac_f32 v112, v31, v101
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[52:53]
  s_cmp_le_u32 s17, 6
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v32, v78
  v_fmac_f32 v112, v33, v86
  v_fmac_f32 v112, v34, v94
  v_fmac_f32 v112, v35, v102
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[54:55]
  s_cmp_le_u32 s17, 7
  s_cbranch_scc1 .Ldone
  v_mul_f32 v112, v36, v79
  v_fmac_f32 v112, v37, v87
  v_fmac_f32 v112, v38, v95
  v_fmac_f32 v112, v39, v103
  v_mul_f32 v112, s13, v112
  global_store_dword v115, v112, s[56:57]
.Ldone:
  s_endpgm
