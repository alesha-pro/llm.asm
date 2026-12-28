// doc: 2D multi-token SwiGLU (grid_y = ntok, s3 = token index).
// doc: kernarg (32 B): +0 in (gate|up), +8 out, +16 n (u32), +20 in_tstr, +24 out_tstr.
// kd: name=swiglu_mt karg=32 lds=0 vgprs=8 rsrc2=RSRC2_KARG_TGIDXY
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx4 s[8:11], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s12, s3, s9
  s_add_u32 s4, s4, s12
  s_addc_u32 s5, s5, 0
  s_mul_i32 s12, s3, s10
  s_add_u32 s6, s6, s12
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s9, s2, 8
  v_add_nc_u32 v1, s9, v0
  v_lshlrev_b32 v1, 2, v1
  s_lshl_b32 s10, s8, 2
  v_add_nc_u32 v2, s10, v1
  global_load_dword v3, v1, s[4:5]
  global_load_dword v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_mul_f32 v5, 0xbfb8aa3b, v3
  v_exp_f32 v5, v5
  v_add_f32 v5, 1.0, v5
  v_rcp_f32 v5, v5
  v_mul_f32 v3, v3, v4
  v_mul_f32 v3, v3, v5
  global_store_dword v1, v3, s[6:7]
  s_endpgm
