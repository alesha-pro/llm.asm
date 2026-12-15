// kd: name=attn256s karg=64 lds=1664 vgprs=72 rsrc2=RSRC2_KARG_TGIDX
// doc: attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
// doc: against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
// doc: follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
// doc: f32) relative to its max, then max and sum. Groups past the count exit at once.
// doc: attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
// doc: gate = qg[h * 512 + 256 + t].
// doc: attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
// doc:   +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
// doc: attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  v_lshlrev_b32 v1, 2, v0
  v_lshrrev_b32 v2, 5, v0
  v_readfirstlane_b32 s27, v2
  v_and_b32 v2, 31, v0
  s_and_b32 s30, s2, 15
  s_lshr_b32 s31, s2, 4
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s28, s18
  s_mov_b32 s29, s19
  s_load_dword s19, s[28:29], 0x0
  s_mul_i32 s33, s31, 128
  s_lshr_b32 s20, s30, 3
  s_mul_i32 s20, s20, s14
  s_lshl_b32 s20, s20, 9
  s_add_u32 s6, s6, s20
  s_addc_u32 s7, s7, 0
  s_add_u32 s8, s8, s20
  s_addc_u32 s9, s9, 0
  s_lshl_b32 s21, s30, 10
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s33, s19
  s_cbranch_scc1 .Lend
  s_sub_u32 s34, s19, s33
  s_min_u32 s34, s34, 128
  global_load_dword v3, v1, s[4:5]
  s_waitcnt vmcnt(0)
  ds_write_b32 v1, v3
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_lshlrev_b32 v4, 5, v2
  v_lshlrev_b32 v9, 4, v2
  v_lshrrev_b32 v70, 1, v1
  ds_read_b128 v[20:23], v4
  ds_read_b128 v[24:27], v4 offset:16
  s_waitcnt lgkmcnt(0)
  s_lshl_b32 s22, s27, 2
.Lscore:
  s_cmp_ge_u32 s22, s34
  s_cbranch_scc1 .Lscored
  s_add_u32 s23, s22, s33
  s_lshl_b32 s23, s23, 2
  s_add_u32 s23, s23, 4
  s_load_dwordx4 s[40:43], s[28:29], s23
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s22, 0
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s40, s40, 0
  s_lshl_b32 s40, s40, 9
  s_add_u32 s24, s22, 1
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s41, s41, 0
  s_lshl_b32 s41, s41, 9
  s_add_u32 s24, s22, 2
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s42, s42, 0
  s_lshl_b32 s42, s42, 9
  s_add_u32 s24, s22, 3
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s43, s43, 0
  s_lshl_b32 s43, s43, 9
  v_add_nc_u32 v5, s40, v9
  global_load_dwordx4 v[32:35], v5, s[6:7]
  v_add_nc_u32 v5, s41, v9
  global_load_dwordx4 v[40:43], v5, s[6:7]
  v_add_nc_u32 v5, s42, v9
  global_load_dwordx4 v[48:51], v5, s[6:7]
  v_add_nc_u32 v5, s43, v9
  global_load_dwordx4 v[56:59], v5, s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v28, v32
  v_lshrrev_b32 v29, 16, v32
  v_cvt_f32_f16 v29, v29
  v_cvt_f32_f16 v30, v33
  v_lshrrev_b32 v31, 16, v33
  v_cvt_f32_f16 v31, v31
  v_cvt_f32_f16 v32, v34
  v_lshrrev_b32 v33, 16, v34
  v_cvt_f32_f16 v33, v33
  v_cvt_f32_f16 v34, v35
  v_lshrrev_b32 v35, 16, v35
  v_cvt_f32_f16 v35, v35
  v_cvt_f32_f16 v36, v40
  v_lshrrev_b32 v37, 16, v40
  v_cvt_f32_f16 v37, v37
  v_cvt_f32_f16 v38, v41
  v_lshrrev_b32 v39, 16, v41
  v_cvt_f32_f16 v39, v39
  v_cvt_f32_f16 v40, v42
  v_lshrrev_b32 v41, 16, v42
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v43
  v_lshrrev_b32 v43, 16, v43
  v_cvt_f32_f16 v43, v43
  v_cvt_f32_f16 v44, v48
  v_lshrrev_b32 v45, 16, v48
  v_cvt_f32_f16 v45, v45
  v_cvt_f32_f16 v46, v49
  v_lshrrev_b32 v47, 16, v49
  v_cvt_f32_f16 v47, v47
  v_cvt_f32_f16 v48, v50
  v_lshrrev_b32 v49, 16, v50
  v_cvt_f32_f16 v49, v49
  v_cvt_f32_f16 v50, v51
  v_lshrrev_b32 v51, 16, v51
  v_cvt_f32_f16 v51, v51
  v_cvt_f32_f16 v52, v56
  v_lshrrev_b32 v53, 16, v56
  v_cvt_f32_f16 v53, v53
  v_cvt_f32_f16 v54, v57
  v_lshrrev_b32 v55, 16, v57
  v_cvt_f32_f16 v55, v55
  v_cvt_f32_f16 v56, v58
  v_lshrrev_b32 v57, 16, v58
  v_cvt_f32_f16 v57, v57
  v_cvt_f32_f16 v58, v59
  v_lshrrev_b32 v59, 16, v59
  v_cvt_f32_f16 v59, v59
  v_mul_f32 v60, v28, v20
  v_fmac_f32 v60, v29, v21
  v_fmac_f32 v60, v30, v22
  v_fmac_f32 v60, v31, v23
  v_fmac_f32 v60, v32, v24
  v_fmac_f32 v60, v33, v25
  v_fmac_f32 v60, v34, v26
  v_fmac_f32 v60, v35, v27
  v_mul_f32 v61, v36, v20
  v_fmac_f32 v61, v37, v21
  v_fmac_f32 v61, v38, v22
  v_fmac_f32 v61, v39, v23
  v_fmac_f32 v61, v40, v24
  v_fmac_f32 v61, v41, v25
  v_fmac_f32 v61, v42, v26
  v_fmac_f32 v61, v43, v27
  v_mul_f32 v62, v44, v20
  v_fmac_f32 v62, v45, v21
  v_fmac_f32 v62, v46, v22
  v_fmac_f32 v62, v47, v23
  v_fmac_f32 v62, v48, v24
  v_fmac_f32 v62, v49, v25
  v_fmac_f32 v62, v50, v26
  v_fmac_f32 v62, v51, v27
  v_mul_f32 v63, v52, v20
  v_fmac_f32 v63, v53, v21
  v_fmac_f32 v63, v54, v22
  v_fmac_f32 v63, v55, v23
  v_fmac_f32 v63, v56, v24
  v_fmac_f32 v63, v57, v25
  v_fmac_f32 v63, v58, v26
  v_fmac_f32 v63, v59, v27
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,16)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,8)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,4)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,2)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,1)
  ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v60, v60, v64
  v_add_f32 v61, v61, v65
  v_add_f32 v62, v62, v66
  v_add_f32 v63, v63, v67
  s_lshl_b32 s23, s22, 2
  v_mov_b32 v7, s23
  v_mul_f32 v60, s15, v60
  ds_write_b32 v7, v60 offset:1024
  v_mul_f32 v61, s15, v61
  ds_write_b32 v7, v61 offset:1028
  v_mul_f32 v62, s15, v62
  ds_write_b32 v7, v62 offset:1032
  v_mul_f32 v63, s15, v63
  ds_write_b32 v7, v63 offset:1036
  s_add_u32 s22, s22, 32
  s_branch .Lscore
.Lscored:
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v6, 0xff800000
  v_cmp_gt_u32 vcc_lo, s34, v0
  s_and_saveexec_b32 s24, vcc_lo
  ds_read_b32 v6, v1 offset:1024
  s_waitcnt lgkmcnt(0)
  s_mov_b32 exec_lo, s24
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v6, v6, v7
  v_lshrrev_b32 v10, 5, v0
  v_lshlrev_b32 v10, 2, v10
  ds_write_b32 v10, v6 offset:1600
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v11, 0
  ds_read_b128 v[12:15], v11 offset:1600
  ds_read_b128 v[16:19], v11 offset:1616
  s_waitcnt lgkmcnt(0)
  v_max_f32 v12, v12, v13
  v_max_f32 v12, v14, v12
  v_max_f32 v12, v15, v12
  v_max_f32 v12, v16, v12
  v_max_f32 v12, v17, v12
  v_max_f32 v12, v18, v12
  v_max_f32 v12, v19, v12
  v_mov_b32 v6, 0
  v_cmp_gt_u32 vcc_lo, s34, v0
  s_and_saveexec_b32 s24, vcc_lo
  ds_read_b32 v8, v1 offset:1024
  s_waitcnt lgkmcnt(0)
  v_sub_f32 v8, v8, v12
  v_mul_f32 v8, 0x3fb8aa3b, v8
  v_exp_f32 v8, v8
  v_mov_b32 v6, v8
  ds_write_b32 v1, v8 offset:1024
  s_mov_b32 exec_lo, s24
  v_cmp_gt_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_lshl_b32 s23, s34, 2
  v_add_nc_u32 v9, s23, v1
  v_mov_b32 v8, 0
  ds_write_b32 v9, v8 offset:1024
  s_mov_b32 exec_lo, s24
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v6, v6, v7
  ds_write_b32 v10, v6 offset:1632
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b128 v[16:19], v11 offset:1632
  ds_read_b128 v[60:63], v11 offset:1648
  s_waitcnt lgkmcnt(0)
  v_add_f32 v13, v16, v17
  v_add_f32 v13, v18, v13
  v_add_f32 v13, v19, v13
  v_add_f32 v13, v60, v13
  v_add_f32 v13, v61, v13
  v_add_f32 v13, v62, v13
  v_add_f32 v13, v63, v13
  v_mov_b32 v6, 0
  s_mov_b32 s22, 0
.Lpv:
  s_add_u32 s23, s22, s33
  s_lshl_b32 s23, s23, 2
  s_add_u32 s23, s23, 4
  s_load_dwordx8 s[40:47], s[28:29], s23
  s_lshl_b32 s25, s22, 2
  v_mov_b32 v7, s25
  ds_read_b128 v[50:53], v7 offset:1024
  ds_read_b128 v[54:57], v7 offset:1040
  s_waitcnt lgkmcnt(0)
  s_add_u32 s24, s22, 0
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s40, s40, 0
  s_lshl_b32 s40, s40, 9
  s_add_u32 s24, s22, 1
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s41, s41, 0
  s_lshl_b32 s41, s41, 9
  s_add_u32 s24, s22, 2
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s42, s42, 0
  s_lshl_b32 s42, s42, 9
  s_add_u32 s24, s22, 3
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s43, s43, 0
  s_lshl_b32 s43, s43, 9
  s_add_u32 s24, s22, 4
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s44, s44, 0
  s_lshl_b32 s44, s44, 9
  s_add_u32 s24, s22, 5
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s45, s45, 0
  s_lshl_b32 s45, s45, 9
  s_add_u32 s24, s22, 6
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s46, s46, 0
  s_lshl_b32 s46, s46, 9
  s_add_u32 s24, s22, 7
  s_cmp_lt_u32 s24, s34
  s_cselect_b32 s47, s47, 0
  s_lshl_b32 s47, s47, 9
  v_add_nc_u32 v30, s40, v70
  global_load_ushort v40, v30, s[8:9]
  v_add_nc_u32 v31, s41, v70
  global_load_ushort v41, v31, s[8:9]
  v_add_nc_u32 v32, s42, v70
  global_load_ushort v42, v32, s[8:9]
  v_add_nc_u32 v33, s43, v70
  global_load_ushort v43, v33, s[8:9]
  v_add_nc_u32 v34, s44, v70
  global_load_ushort v44, v34, s[8:9]
  v_add_nc_u32 v35, s45, v70
  global_load_ushort v45, v35, s[8:9]
  v_add_nc_u32 v36, s46, v70
  global_load_ushort v46, v36, s[8:9]
  v_add_nc_u32 v37, s47, v70
  global_load_ushort v47, v37, s[8:9]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16 v40, v40
  v_cvt_f32_f16 v41, v41
  v_cvt_f32_f16 v42, v42
  v_cvt_f32_f16 v43, v43
  v_cvt_f32_f16 v44, v44
  v_cvt_f32_f16 v45, v45
  v_cvt_f32_f16 v46, v46
  v_cvt_f32_f16 v47, v47
  v_fmac_f32 v6, v50, v40
  v_fmac_f32 v6, v51, v41
  v_fmac_f32 v6, v52, v42
  v_fmac_f32 v6, v53, v43
  v_fmac_f32 v6, v54, v44
  v_fmac_f32 v6, v55, v45
  v_fmac_f32 v6, v56, v46
  v_fmac_f32 v6, v57, v47
  s_add_u32 s22, s22, 8
  s_cmp_lt_u32 s22, s34
  s_cbranch_scc1 .Lpv
  s_mul_i32 s23, s30, 17680
  s_mul_i32 s25, s31, 1040
  s_add_u32 s23, s23, s25
  s_add_u32 s10, s10, s23
  s_addc_u32 s11, s11, 0
  global_store_dword v1, v6, s[10:11]
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  v_mov_b32 v14, 0
  global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024
.Lend:
  s_endpgm
