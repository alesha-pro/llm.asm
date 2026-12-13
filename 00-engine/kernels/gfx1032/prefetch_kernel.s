// kd: name=prefetch karg=64 lds=0 vgprs=24 rsrc2=RSRC2_KARG_TGIDX
// doc: read bytes [0, n_k) of up to 4 buffers and drop them: pulls into L2 / Infinity Cache.
// doc: 16 KB per group of 256. kernarg +0..+24 ptr0..ptr3, +32 g0, +36 g1, +40 g2 (cumulative
// doc: group counts), +44 n0, +48 n1, +52 n2, +56 n3
  s_load_dwordx8 s[4:11], s[0:1], 0x0
  s_load_dwordx4 s[12:15], s[0:1], 0x20
  s_load_dwordx4 s[16:19], s[0:1], 0x30
  v_lshrrev_b32 v1, 5, v0
  v_lshlrev_b32 v1, 11, v1
  v_and_b32 v2, 31, v0
  v_lshl_or_b32 v1, v2, 4, v1
  s_mov_b32 s22, exec_lo
  s_waitcnt lgkmcnt(0)
  s_mov_b32 s20, s2
  s_mov_b32 s21, s15
  s_cmp_lt_u32 s2, s12
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[4:5], s[6:7]
  s_sub_u32 s20, s2, s12
  s_mov_b32 s21, s16
  s_cmp_lt_u32 s2, s13
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[4:5], s[8:9]
  s_sub_u32 s20, s2, s13
  s_mov_b32 s21, s17
  s_cmp_lt_u32 s2, s14
  s_cbranch_scc1 .Lgo
  s_mov_b64 s[4:5], s[10:11]
  s_sub_u32 s20, s2, s14
  s_mov_b32 s21, s18
.Lgo:
  s_lshl_b32 s20, s20, 14
  v_add_nc_u32 v1, s20, v1
  v_add_nc_u32 v2, 0, v1
  v_cmp_gt_u32 vcc_lo, s21, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[4:7], v2, s[4:5]
  v_add_nc_u32 v2, 512, v1
  v_cmp_gt_u32 vcc_lo, s21, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[8:11], v2, s[4:5]
  v_add_nc_u32 v2, 1024, v1
  v_cmp_gt_u32 vcc_lo, s21, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[12:15], v2, s[4:5]
  v_add_nc_u32 v2, 1536, v1
  v_cmp_gt_u32 vcc_lo, s21, v2
  s_and_b32 exec_lo, s22, vcc_lo
  global_load_dwordx4 v[16:19], v2, s[4:5]
  s_waitcnt vmcnt(0)
  s_endpgm
