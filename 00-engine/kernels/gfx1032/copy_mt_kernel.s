// doc: 2D multi-token dword copy (grid_y = ntok, s3 = token index).
// doc: kernarg (24 B): +0 src, +8 dst, +16 src_tstr (u32), +20 dst_tstr (u32).
// kd: name=copy_mt karg=24 lds=0 vgprs=4 rsrc2=RSRC2_KARG_TGIDXY
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_waitcnt lgkmcnt(0)
  s_mul_i32 s10, s3, s8
  s_add_u32 s4, s4, s10
  s_addc_u32 s5, s5, 0
  s_mul_i32 s10, s3, s9
  s_add_u32 s6, s6, s10
  s_addc_u32 s7, s7, 0
  s_lshl_b32 s8, s2, 8
  v_add_nc_u32 v0, s8, v0
  v_lshlrev_b32 v2, 2, v0
  global_load_dword v3, v2, s[4:5]
  s_waitcnt vmcnt(0)
  global_store_dword v2, v3, s[6:7]
  s_endpgm
