// kd: name=hcup_wmma karg=64 lds=40960 vgprs=72 rsrc2=RSRC2_KARG_TGIDX
// doc:   tools/gen_wmma.py hcup
// doc:
// doc: RDNA3 64x32 8-wave ping-pong software-pipelined Matrix Core hyper-connection up
// doc: (Q6_K, K=256, 4 streams fused, 4-weight/thread byte-parallel q6-32 unpack, exact f32 d*sc).
// doc:   h_t[k] = silu(s_in * li_t[k]), k < 256 (staged once in H_lds[64][256] for all 4 streams)
// doc:   g_{t,s}[i] = U[s*2048 + i] . h_t,  s < 4, i < 2048
// doc:   out_t[i] = s_out * sum_s xn_t[s*2048 + i] * sigmoid(g_{t,s}[i])
// doc:
// doc: Launch: workgroup 256, lds 40960, grid = (64 << m_shift) * 256, m_shift=ceil_log2(ceil(ntok/64)).
// doc: Kernarg (60 B): +0 U, +8 li, +16 xn, +24 out, +32 s_in, +36 s_out,
// doc:                 +40 li_stride, +44 xn_stride, +48 out_stride, +52 ntok, +56 m_shift.
  s_load_b256 s[4:11], s[0:1], 0x0
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_readfirstlane_b32 s21, v1
  s_lshr_b32 s22, s21, 1
  s_and_b32 s23, s21, 1
  v_and_b32 v1, 15, v0
  v_bfe_u32 v2, v0, 4, 1
  v_lshrrev_b32 v12, 2, v0
  v_and_b32 v13, 3, v0
  v_lshrrev_b32 v28, 3, v0
  v_bfe_u32 v29, v0, 2, 1
  v_mov_b32 v56, 0
  v_mov_b32 v57, 0
  v_mov_b32 v58, 0
  v_mov_b32 v59, 0
  v_mov_b32 v60, 0
  v_mov_b32 v61, 0
  v_mov_b32 v62, 0
  v_mov_b32 v63, 0
  s_movk_i32 s38, 528
  v_mul_u32_u24 v6, s38, v12
  v_lshlrev_b32 v14, 4, v13
  v_add_nc_u32 v6, v6, v14
  s_movk_i32 s39, 80
  v_mul_u32_u24 v7, s39, v28
  v_add_nc_u32 v7, v7, v14
  v_lshlrev_b32 v14, 3, v29
  v_add_nc_u32 v7, v7, v14
  s_mov_b32 s40, 33792
  v_add_nc_u32 v7, s40, v7
  v_and_b32 v8, 31, v0
  v_lshlrev_b32 v8, 2, v8
  s_lshl_b32 s24, s21, 9
  v_add_nc_u32 v8, s24, v8
  s_lshl_b32 s34, s22, 4
  v_add_nc_u32 v9, s34, v1
  v_mul_u32_u24 v9, s38, v9
  s_lshl_b32 s35, s23, 4
  v_add_nc_u32 v10, s35, v1
  v_lshlrev_b32 v11, 2, v10
  v_mul_u32_u24 v10, s39, v10
  v_add_nc_u32 v10, s40, v10
  s_mov_b32 s30, 0xbfb8aa3b
  s_movk_i32 s32, 128
  s_movk_i32 s33, 224
  s_mov_b32 s45, 0x0f0f0f0f
  s_mov_b32 s46, 0x30303030
  s_mov_b32 s47, 0xd000d000
  s_mov_b32 s62, 0x477fe000
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s24, 1, s18
  s_sub_u32 s24, s24, 1
  s_and_b32 s19, s2, s24
  s_lshl_b32 s19, s19, 6
  s_cmp_lt_u32 s19, s17
  s_cbranch_scc0 .Ldone
  s_lshr_b32 s20, s2, s18
  s_lshl_b32 s20, s20, 5
  s_sub_u32 s28, s17, 1
  s_mul_i32 s24, s20, s33
  s_add_u32 s4, s4, s24
  s_addc_u32 s5, s5, 0
  v_add_nc_u32 v14, s19, v12
  v_min_u32 v14, s28, v14
  v_mul_lo_u32 v3, v14, s14
  v_lshlrev_b32 v15, 5, v13
  v_add_nc_u32 v3, v3, v15
  global_load_b128 v[16:19], v3, s[6:7] offset:0
  global_load_b128 v[20:23], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s32, v3
  s_mov_b32 s29, 8
  s_waitcnt vmcnt(0)
.Lpre_h:
  s_cmp_gt_u32 s29, 1
  s_cbranch_scc0 .Lpre_h_nopf
  global_load_b128 v[24:27], v3, s[6:7] offset:0
  global_load_b128 v[32:35], v3, s[6:7] offset:16
  v_add_nc_u32 v3, s32, v3
.Lpre_h_nopf:
  v_mul_f32 v16, s12, v16
  v_mul_f32 v36, s30, v16
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v16, v16, v36
  v_mul_f32 v17, s12, v17
  v_mul_f32 v36, s30, v17
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v17, v17, v36
  v_mul_f32 v18, s12, v18
  v_mul_f32 v36, s30, v18
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v18, v18, v36
  v_mul_f32 v19, s12, v19
  v_mul_f32 v36, s30, v19
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v19, v19, v36
  v_mul_f32 v20, s12, v20
  v_mul_f32 v36, s30, v20
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v20, v20, v36
  v_mul_f32 v21, s12, v21
  v_mul_f32 v36, s30, v21
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v21, v21, v36
  v_mul_f32 v22, s12, v22
  v_mul_f32 v36, s30, v22
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v22, v22, v36
  v_mul_f32 v23, s12, v23
  v_mul_f32 v36, s30, v23
  v_exp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v36, 1.0, v36
  v_rcp_f32 v36, v36
  s_waitcnt_depctr depctr_va_vdst(0)
  v_mul_f32 v23, v23, v36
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
  v_add_nc_u32 v6, 64, v6
  s_sub_u32 s29, s29, 1
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lpre_h_done
  s_waitcnt vmcnt(0)
  v_mov_b32 v16, v24
  v_mov_b32 v20, v32
  v_mov_b32 v17, v25
  v_mov_b32 v21, v33
  v_mov_b32 v18, v26
  v_mov_b32 v22, v34
  v_mov_b32 v19, v27
  v_mov_b32 v23, v35
  s_branch .Lpre_h
.Lpre_h_done:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mul_u32_u24 v4, s33, v28
  v_lshlrev_b32 v14, 3, v13
  v_add_nc_u32 v4, v4, v14
  v_lshlrev_b32 v14, 2, v29
  v_add_nc_u32 v4, v4, v14
  v_and_b32 v14, 31, v0
  v_mul_u32_u24 v12, s33, v14
  s_lshl_b32 s24, s21, 2
  v_add_nc_u32 v5, s24, v12
  s_add_u32 s42, s20, s35
  v_add_nc_u32 v6, s42, v1
  v_lshlrev_b32 v6, 2, v6
  s_add_u32 s36, s19, s34
  s_mov_b32 s43, 458752
  s_movk_i32 s44, 8192
  s_mov_b32 s27, 0
.Lstream:
  global_load_b32 v16, v4, s[4:5] offset:0
  global_load_b32 v17, v4, s[4:5] offset:32
  global_load_b32 v18, v4, s[4:5] offset:128
  s_cmp_lt_u32 s21, 4
  s_cbranch_scc0 .Lno_sc_ld
  global_load_b32 v19, v5, s[4:5] offset:192
  global_load_u16 v20, v12, s[4:5] offset:208
.Lno_sc_ld:
  v_mov_b32 v64, 0
  v_mov_b32 v65, 0
  v_mov_b32 v66, 0
  v_mov_b32 v67, 0
  v_mov_b32 v68, 0
  v_mov_b32 v69, 0
  v_mov_b32 v70, 0
  v_mov_b32 v71, 0
  s_waitcnt vmcnt(0)
  s_cmp_lt_u32 s21, 4
  s_cbranch_scc0 .Lno_sc_st
  v_cvt_f32_f16 v20, v20
  v_bfe_i32 v21, v19, 0, 8
  v_cvt_f32_i32 v21, v21
  v_mul_f32 v21, v20, v21
  ds_store_b32 v8, v21 offset:38912
  v_bfe_i32 v21, v19, 8, 8
  v_cvt_f32_i32 v21, v21
  v_mul_f32 v21, v20, v21
  ds_store_b32 v8, v21 offset:39040
  v_bfe_i32 v21, v19, 16, 8
  v_cvt_f32_i32 v21, v21
  v_mul_f32 v21, v20, v21
  ds_store_b32 v8, v21 offset:39168
  v_bfe_i32 v21, v19, 24, 8
  v_cvt_f32_i32 v21, v21
  v_mul_f32 v21, v20, v21
  ds_store_b32 v8, v21 offset:39296
.Lno_sc_st:
  v_and_b32 v22, s45, v16
  v_lshlrev_b32 v23, 4, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:0
  ds_load_b128 v[36:39], v9 offset:16
  ds_load_b32 v14, v11 offset:38912
  ds_load_b32 v15, v11 offset:39040
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:32
  ds_load_b128 v[36:39], v9 offset:48
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_and_b32 v22, s45, v17
  v_lshlrev_b32 v23, 2, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:2560
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:2560
  ds_load_b128 v[44:47], v10 offset:2576
  ds_load_b128 v[32:35], v9 offset:64
  ds_load_b128 v[36:39], v9 offset:80
  ds_load_b32 v14, v11 offset:39168
  ds_load_b32 v15, v11 offset:39296
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:2592
  ds_load_b128 v[44:47], v10 offset:2608
  ds_load_b128 v[32:35], v9 offset:96
  ds_load_b128 v[36:39], v9 offset:112
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_lshrrev_b32 v22, 4, v16
  v_and_b32 v22, s45, v22
  v_and_or_b32 v22, v18, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:128
  ds_load_b128 v[36:39], v9 offset:144
  ds_load_b32 v14, v11 offset:39424
  ds_load_b32 v15, v11 offset:39552
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:160
  ds_load_b128 v[36:39], v9 offset:176
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_lshrrev_b32 v22, 4, v17
  v_and_b32 v22, s45, v22
  v_lshrrev_b32 v23, 2, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:2560
  s_waitcnt lgkmcnt(0)
  s_barrier
  global_load_b32 v16, v4, s[4:5] offset:64
  global_load_b32 v17, v4, s[4:5] offset:96
  global_load_b32 v18, v4, s[4:5] offset:160
  ds_load_b128 v[40:43], v10 offset:2560
  ds_load_b128 v[44:47], v10 offset:2576
  ds_load_b128 v[32:35], v9 offset:192
  ds_load_b128 v[36:39], v9 offset:208
  ds_load_b32 v14, v11 offset:39680
  ds_load_b32 v15, v11 offset:39808
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:2592
  ds_load_b128 v[44:47], v10 offset:2608
  ds_load_b128 v[32:35], v9 offset:224
  ds_load_b128 v[36:39], v9 offset:240
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  s_waitcnt vmcnt(0)
  v_and_b32 v22, s45, v16
  v_lshlrev_b32 v23, 4, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:256
  ds_load_b128 v[36:39], v9 offset:272
  ds_load_b32 v14, v11 offset:39936
  ds_load_b32 v15, v11 offset:40064
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:288
  ds_load_b128 v[36:39], v9 offset:304
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_and_b32 v22, s45, v17
  v_lshlrev_b32 v23, 2, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:2560
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:2560
  ds_load_b128 v[44:47], v10 offset:2576
  ds_load_b128 v[32:35], v9 offset:320
  ds_load_b128 v[36:39], v9 offset:336
  ds_load_b32 v14, v11 offset:40192
  ds_load_b32 v15, v11 offset:40320
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:2592
  ds_load_b128 v[44:47], v10 offset:2608
  ds_load_b128 v[32:35], v9 offset:352
  ds_load_b128 v[36:39], v9 offset:368
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_lshrrev_b32 v22, 4, v16
  v_and_b32 v22, s45, v22
  v_and_or_b32 v22, v18, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_load_b128 v[40:43], v10 offset:0
  ds_load_b128 v[44:47], v10 offset:16
  ds_load_b128 v[32:35], v9 offset:384
  ds_load_b128 v[36:39], v9 offset:400
  ds_load_b32 v14, v11 offset:40448
  ds_load_b32 v15, v11 offset:40576
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:32
  ds_load_b128 v[44:47], v10 offset:48
  ds_load_b128 v[32:35], v9 offset:416
  ds_load_b128 v[36:39], v9 offset:432
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_lshrrev_b32 v22, 4, v17
  v_and_b32 v22, s45, v22
  v_lshrrev_b32 v23, 2, v18
  v_and_or_b32 v22, v23, s46, v22
  v_cvt_f32_ubyte0 v28, v22
  v_cvt_f32_ubyte1 v29, v22
  v_cvt_f32_ubyte2 v24, v22
  v_cvt_f32_ubyte3 v25, v22
  v_cvt_pk_rtz_f16_f32 v28, v28, v29
  v_cvt_pk_rtz_f16_f32 v29, v24, v25
  v_pk_add_f16 v28, v28, s47
  v_pk_add_f16 v29, v29, s47
  ds_store_b64 v7, v[28:29] offset:2560
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_add_nc_u32 v3, s36, v2
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v16, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v17, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v18, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v19, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v20, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v21, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v22, v32, s[8:9]
  v_add_nc_u32 v3, 2, v3
  v_min_u32 v32, s28, v3
  v_mul_lo_u32 v32, v32, s15
  v_add_nc_u32 v32, v32, v6
  global_load_b32 v23, v32, s[8:9]
  ds_load_b128 v[40:43], v10 offset:2560
  ds_load_b128 v[44:47], v10 offset:2576
  ds_load_b128 v[32:35], v9 offset:448
  ds_load_b128 v[36:39], v9 offset:464
  ds_load_b32 v14, v11 offset:40704
  ds_load_b32 v15, v11 offset:40832
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  ds_load_b128 v[40:43], v10 offset:2592
  ds_load_b128 v[44:47], v10 offset:2608
  ds_load_b128 v[32:35], v9 offset:480
  ds_load_b128 v[36:39], v9 offset:496
  v_fmac_f32 v64, v14, v48
  v_fmac_f32 v65, v14, v49
  v_fmac_f32 v66, v14, v50
  v_fmac_f32 v67, v14, v51
  v_fmac_f32 v68, v14, v52
  v_fmac_f32 v69, v14, v53
  v_fmac_f32 v70, v14, v54
  v_fmac_f32 v71, v14, v55
  s_waitcnt lgkmcnt(0)
  v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
  v_fmac_f32 v64, v15, v48
  v_fmac_f32 v65, v15, v49
  v_fmac_f32 v66, v15, v50
  v_fmac_f32 v67, v15, v51
  v_fmac_f32 v68, v15, v52
  v_fmac_f32 v69, v15, v53
  v_fmac_f32 v70, v15, v54
  v_fmac_f32 v71, v15, v55
  v_mul_f32 v64, s30, v64
  v_mul_f32 v65, s30, v65
  v_mul_f32 v66, s30, v66
  v_mul_f32 v67, s30, v67
  v_mul_f32 v68, s30, v68
  v_mul_f32 v69, s30, v69
  v_mul_f32 v70, s30, v70
  v_mul_f32 v71, s30, v71
  v_exp_f32 v64, v64
  v_exp_f32 v65, v65
  v_exp_f32 v66, v66
  v_exp_f32 v67, v67
  v_exp_f32 v68, v68
  v_exp_f32 v69, v69
  v_exp_f32 v70, v70
  v_exp_f32 v71, v71
  s_waitcnt_depctr depctr_va_vdst(0)
  v_add_f32 v64, 1.0, v64
  v_add_f32 v65, 1.0, v65
  v_add_f32 v66, 1.0, v66
  v_add_f32 v67, 1.0, v67
  v_add_f32 v68, 1.0, v68
  v_add_f32 v69, 1.0, v69
  v_add_f32 v70, 1.0, v70
  v_add_f32 v71, 1.0, v71
  v_rcp_f32 v64, v64
  v_rcp_f32 v65, v65
  v_rcp_f32 v66, v66
  v_rcp_f32 v67, v67
  v_rcp_f32 v68, v68
  v_rcp_f32 v69, v69
  v_rcp_f32 v70, v70
  v_rcp_f32 v71, v71
  s_waitcnt_depctr depctr_va_vdst(0)
  s_waitcnt vmcnt(0)
  v_fmac_f32 v56, v16, v64
  v_fmac_f32 v57, v17, v65
  v_fmac_f32 v58, v18, v66
  v_fmac_f32 v59, v19, v67
  v_fmac_f32 v60, v20, v68
  v_fmac_f32 v61, v21, v69
  v_fmac_f32 v62, v22, v70
  v_fmac_f32 v63, v23, v71
  s_add_u32 s4, s4, s43
  s_addc_u32 s5, s5, 0
  s_add_u32 s8, s8, s44
  s_addc_u32 s9, s9, 0
  s_add_u32 s27, s27, 1
  s_cmp_lt_u32 s27, 4
  s_cbranch_scc0 .Lphase3
  s_barrier
  s_branch .Lstream
.Lphase3:
  v_mul_f32 v56, s13, v56
  v_mul_f32 v57, s13, v57
  v_mul_f32 v58, s13, v58
  v_mul_f32 v59, s13, v59
  v_mul_f32 v60, s13, v60
  v_mul_f32 v61, s13, v61
  v_mul_f32 v62, s13, v62
  v_mul_f32 v63, s13, v63
  v_add_nc_u32 v13, s36, v2
  v_mul_lo_u32 v14, v13, s16
  v_add_nc_u32 v14, v14, v6
  s_lshl_b32 s37, s16, 1
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v56, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v57, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v58, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v59, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v60, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v61, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v62, s[10:11]
  v_add_nc_u32 v13, 2, v13
  v_add_nc_u32 v14, s37, v14
  v_cmp_lt_u32 vcc_lo, v13, s17
  s_and_b32 exec_lo, exec_lo, vcc_lo
  s_cbranch_execz .Ldone
  global_store_b32 v14, v63, s[10:11]
.Ldone:
  s_endpgm
