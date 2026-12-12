// kd: name=qsaprep karg=64 lds=1088 vgprs=16 rsrc2=RSRC2_KARG_TGIDX
// doc: Qwen4 QSA layer input: per head RMSNorm (head_dim 256), RoPE on dims 0..63 (NeoX
// doc: pairs i, i + 32, cos/sin of 32 frequencies in P), K and V appended to the cache.
// doc: grid 18 * 256: groups 0..15 q heads (q at qkv[h*512], gate follows), 16..17 kv heads.
// doc: kernarg +0 qkv (q|gate [16][512], k [2][256], v [2][256]), +8 q_norm, +16 k_norm,
// doc:         +24 P (u32 pos at +4, cos[32] at +64, sin[32] at +192), +32 K cache, +40 V cache
// doc:         ([kvh][max_seq][256] f16), +48 q out [16][256], +56 u32 max_seq, +60 f32 eps
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx8 s[12:19], s[0:1], 0x20
  v_lshlrev_b32 v1, 2, v0
  s_waitcnt lgkmcnt(0)
  s_load_dword s20, s[10:11], 0x4
  s_cmp_lt_u32 s2, 16
  s_cbranch_scc0 .Lkv
  s_lshl_b32 s21, s2, 11
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_lshl_b32 s21, s2, 10
  s_add_u32 s16, s16, s21
  s_addc_u32 s17, s17, 0
  s_branch .Lgo
.Lkv:
  s_sub_u32 s22, s2, 16
  s_lshl_b32 s21, s22, 10
  s_add_u32 s21, s21, 0x8000
  s_add_u32 s4, s4, s21
  s_addc_u32 s5, s5, 0
  s_mov_b32 s6, s8
  s_mov_b32 s7, s9
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s23, s22, s18
  s_add_u32 s23, s23, s20
  s_lshl_b32 s23, s23, 9
  s_add_u32 s16, s12, s23
  s_addc_u32 s17, s13, 0
  s_add_u32 s14, s14, s23
  s_addc_u32 s15, s15, 0
  v_add_nc_u32 v3, 0x800, v1
  global_load_dword v3, v3, s[4:5]
  s_waitcnt vmcnt(0)
  v_cvt_f16_f32 v3, v3
  v_lshrrev_b32 v4, 1, v1
  global_store_short v4, v3, s[14:15]
.Lgo:
  global_load_dword v2, v1, s[4:5]
  global_load_dword v3, v1, s[6:7]
  s_waitcnt vmcnt(0)
  v_mul_f32 v4, v2, v2
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_f32 v4, v4, v5
  v_lshrrev_b32 v6, 5, v0
  v_lshlrev_b32 v6, 2, v6
  ds_write_b32 v6, v4
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_mov_b32 v6, 0
  ds_read_b128 v[8:11], v6
  ds_read_b128 v[12:15], v6 offset:16
  s_waitcnt lgkmcnt(0)
  v_add_f32 v8, v8, v9
  v_add_f32 v8, v10, v8
  v_add_f32 v8, v11, v8
  v_add_f32 v8, v12, v8
  v_add_f32 v8, v13, v8
  v_add_f32 v8, v14, v8
  v_add_f32 v8, v15, v8
  v_mul_f32 v8, 0x3b800000, v8
  v_add_f32 v8, s19, v8
  v_rsq_f32 v8, v8
  v_mul_f32 v2, v2, v8
  v_mul_f32 v2, v2, v3
  ds_write_b32 v1, v2 offset:64
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_gt_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lstore
  v_xor_b32 v9, 0x80, v1
  ds_read_b32 v10, v9 offset:64
  v_and_b32 v11, 0x7c, v1
  global_load_dword v12, v11, s[10:11] offset:64
  global_load_dword v13, v11, s[10:11] offset:192
  v_cmp_gt_u32 vcc_lo, 32, v0
  v_cndmask_b32 v14, 1.0, -1.0, vcc_lo
  s_waitcnt vmcnt(0) lgkmcnt(0)
  v_mul_f32 v10, v10, v14
  v_mul_f32 v10, v10, v13
  v_fmac_f32 v10, v2, v12
  v_mov_b32 v2, v10
.Lstore:
  s_mov_b32 exec_lo, -1
  s_cmp_lt_u32 s2, 16
  s_cbranch_scc1 .Lq
  v_cvt_f16_f32 v2, v2
  v_lshrrev_b32 v4, 1, v1
  global_store_short v4, v2, s[16:17]
  s_endpgm
.Lq:
  global_store_dword v1, v2, s[16:17]
  s_endpgm
