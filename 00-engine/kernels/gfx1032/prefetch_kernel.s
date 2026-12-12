// kd: name=prefetch karg=16 lds=0 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: read bytes [0, n) of a buffer and drop them: pulls them into L2 / the Infinity Cache.
// doc: 16 KB per group of 256. kernarg +0 buffer, +8 u32 n
  s_load_dwordx2 s[4:5], s[0:1], 0x0
  s_load_dword s6, s[0:1], 0x8
  v_lshrrev_b32 v1, 5, v0
  v_lshlrev_b32 v1, 11, v1
  v_and_b32 v2, 31, v0
  v_lshl_or_b32 v1, v2, 4, v1
  s_lshl_b32 s7, s2, 14
  v_add_nc_u32 v1, s7, v1
  s_mov_b32 s8, exec_lo
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v2, 0, v1
  v_cmp_gt_u32 vcc_lo, s6, v2
  s_and_b32 exec_lo, s8, vcc_lo
  global_load_dwordx4 v[4:7], v2, s[4:5]
  v_add_nc_u32 v2, 512, v1
  v_cmp_gt_u32 vcc_lo, s6, v2
  s_and_b32 exec_lo, s8, vcc_lo
  global_load_dwordx4 v[8:11], v2, s[4:5]
  v_add_nc_u32 v2, 1024, v1
  v_cmp_gt_u32 vcc_lo, s6, v2
  s_and_b32 exec_lo, s8, vcc_lo
  global_load_dwordx4 v[12:15], v2, s[4:5]
  v_add_nc_u32 v2, 1536, v1
  v_cmp_gt_u32 vcc_lo, s6, v2
  s_and_b32 exec_lo, s8, vcc_lo
  global_load_dwordx4 v[16:19], v2, s[4:5]
  s_waitcnt vmcnt(0)
  s_endpgm
