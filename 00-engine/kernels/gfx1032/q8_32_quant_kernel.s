// doc: VRAM Q8_0 activation quantizer (32-element blocks, interleaved (d, bs) scales).
// doc: Preconditions: K % 512 == 0, WG=64, grid = ntok * 64. Output strides: xq=K, xd=K/4.
// doc: kernarg (32 B): +0 x (f32), +8 xq (i8), +16 xd (f32 d, bs pairs), +24 K, +28 xstr.
// kd: name=q8_32_quant karg=32 lds=0 vgprs=32 rsrc2=RSRC2_KARG_TGIDX
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  v_lshlrev_b32 v2, 5, v0
  v_lshlrev_b32 v3, 3, v0
  v_lshrrev_b32 v4, 2, v0
  v_lshlrev_b32 v4, 3, v4
  s_mov_b32 s20, 0x7fffffff
  s_mov_b32 s21, 0x0d800000
  s_mov_b32 s22, 0x42fe0000
  s_mov_b32 s23, 0x3c010204
  s_mov_b32 s24, 0xc2fe0000
  s_mov_b32 s25, 0xff
  s_movk_i32 s26, 0x800
  s_movk_i32 s27, 0x200
  s_movk_i32 s28, 0x80
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s12, s2, s11
  s_add_u32 s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_mul_i32 s12, s2, s10
  s_add_u32 s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_lshr_b32 s12, s12, 2
  s_add_u32 s8, s8, s12
  s_addc_u32 s9, s9, 0
  s_lshr_b32 s18, s10, 9
.Lloop:
  global_load_dwordx4 v[8:11], v2, s[4:5]
  global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
  s_waitcnt vmcnt(0)
  v_and_b32 v16, s20, v8
  v_and_b32 v17, s20, v9
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v10
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v11
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v12
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v13
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v14
  v_max_f32 v16, v16, v17
  v_and_b32 v17, s20, v15
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_max_f32 v16, v16, v17
  v_max_f32 v16, v16, s21
  v_mul_f32 v18, v16, s23
  v_rcp_f32 v20, v16
  v_mul_f32 v20, v20, s22
  v_mov_b32 v19, 0
  v_mul_f32 v8, v8, v20
  v_max_f32 v8, v8, s24
  v_min_f32 v8, v8, s22
  v_rndne_f32 v8, v8
  v_cvt_i32_f32 v8, v8
  v_add_nc_u32 v19, v19, v8
  v_mul_f32 v9, v9, v20
  v_max_f32 v9, v9, s24
  v_min_f32 v9, v9, s22
  v_rndne_f32 v9, v9
  v_cvt_i32_f32 v9, v9
  v_add_nc_u32 v19, v19, v9
  v_mul_f32 v10, v10, v20
  v_max_f32 v10, v10, s24
  v_min_f32 v10, v10, s22
  v_rndne_f32 v10, v10
  v_cvt_i32_f32 v10, v10
  v_add_nc_u32 v19, v19, v10
  v_mul_f32 v11, v11, v20
  v_max_f32 v11, v11, s24
  v_min_f32 v11, v11, s22
  v_rndne_f32 v11, v11
  v_cvt_i32_f32 v11, v11
  v_add_nc_u32 v19, v19, v11
  v_mul_f32 v12, v12, v20
  v_max_f32 v12, v12, s24
  v_min_f32 v12, v12, s22
  v_rndne_f32 v12, v12
  v_cvt_i32_f32 v12, v12
  v_add_nc_u32 v19, v19, v12
  v_mul_f32 v13, v13, v20
  v_max_f32 v13, v13, s24
  v_min_f32 v13, v13, s22
  v_rndne_f32 v13, v13
  v_cvt_i32_f32 v13, v13
  v_add_nc_u32 v19, v19, v13
  v_mul_f32 v14, v14, v20
  v_max_f32 v14, v14, s24
  v_min_f32 v14, v14, s22
  v_rndne_f32 v14, v14
  v_cvt_i32_f32 v14, v14
  v_add_nc_u32 v19, v19, v14
  v_mul_f32 v15, v15, v20
  v_max_f32 v15, v15, s24
  v_min_f32 v15, v15, s22
  v_rndne_f32 v15, v15
  v_cvt_i32_f32 v15, v15
  v_add_nc_u32 v19, v19, v15
  v_and_b32 v22, s25, v8
  v_and_b32 v17, s25, v9
  v_lshlrev_b32 v17, 8, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v17, s25, v10
  v_lshlrev_b32 v17, 16, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v17, s25, v11
  v_lshlrev_b32 v17, 24, v17
  v_or_b32 v22, v22, v17
  v_and_b32 v23, s25, v12
  v_and_b32 v17, s25, v13
  v_lshlrev_b32 v17, 8, v17
  v_or_b32 v23, v23, v17
  v_and_b32 v17, s25, v14
  v_lshlrev_b32 v17, 16, v17
  v_or_b32 v23, v23, v17
  v_and_b32 v17, s25, v15
  v_lshlrev_b32 v17, 24, v17
  v_or_b32 v23, v23, v17
  global_store_dwordx2 v3, v[22:23], s[6:7]
  ds_swizzle_b32 v17, v19 offset:swizzle(SWAP,2)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v19, v19, v17
  ds_swizzle_b32 v17, v19 offset:swizzle(SWAP,1)
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v19, v19, v17
  v_cvt_f32_i32 v19, v19
  v_mul_f32 v19, v19, v18
  s_mov_b32 s29, exec_lo
  s_mov_b32 exec_lo, 0x11111111
  global_store_dwordx2 v4, v[18:19], s[8:9]
  s_mov_b32 exec_lo, s29
  v_add_nc_u32 v2, s26, v2
  v_add_nc_u32 v3, s27, v3
  v_add_nc_u32 v4, s28, v4
  s_sub_u32 s18, s18, 1
  s_cmp_lg_u32 s18, 0
  s_cbranch_scc1 .Lloop
  s_endpgm
