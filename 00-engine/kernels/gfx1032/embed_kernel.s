// Reference for embed_kernel.inc: x[i] = d[tok][i/32] * q[tok][i] from a Q8_0-SoA matrix
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dword s12, s[0:1], 0x20
  s_lshl_b32 s13, s2, 8
  v_add_nc_u32 v1, s13, v0
  s_waitcnt lgkmcnt(0)
  s_load_dword s14, s[8:9], 0x0
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s15, s14, s12
  s_add_u32 s4, s4, s15
  s_addc_u32 s5, s5, 0
  s_lshr_b32 s16, s12, 4
  s_mul_i32 s15, s14, s16
  s_add_u32 s6, s6, s15
  s_addc_u32 s7, s7, 0
  global_load_sbyte v2, v1, s[4:5]
  v_lshrrev_b32 v3, 5, v1
  v_lshlrev_b32 v3, 1, v3
  global_load_ushort v4, v3, s[6:7]
  s_waitcnt vmcnt(0)
  v_cvt_f32_i32 v2, v2
  v_cvt_f32_f16 v4, v4
  v_mul_f32 v2, v2, v4
  v_lshlrev_b32 v1, 2, v1
  global_store_dword v1, v2, s[10:11]
  s_endpgm
