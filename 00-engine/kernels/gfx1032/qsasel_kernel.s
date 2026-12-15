// kd: name=qsasel karg=32 lds=3200 vgprs=200 rsrc2=RSRC2_KARG_TGIDX
// doc: One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
// doc: 0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
// doc: block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
// doc: list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
// doc: Thread t keeps blocks 128 t .. 128 t + 127 in v64..v191 (read once). The threshold T (the
// doc: ntop-th largest) comes from a radix select, 8 bits per pass with an LDS histogram; then
// doc: per thread counts of > T and == T, two scans give each thread its ties and output slot.
// doc: kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
  s_load_dwordx4 s[4:7], s[0:1], 0x0
  s_load_dwordx2 s[8:9], s[0:1], 0x10
  s_load_dword s10, s[0:1], 0x18
  v_lshlrev_b32 v5, 2, v0
  v_mov_b32 v9, 0
  s_waitcnt lgkmcnt(0)
  s_load_dword s11, s[6:7], 0x4
  s_waitcnt lgkmcnt(0)
  s_add_u32 s11, s11, 1
  s_lshr_b32 s12, s11, 2
  s_cmp_gt_u32 s12, s10
  s_cbranch_scc1 .Lsel
  s_mov_b32 s16, 0
.Ldense:
  v_add_nc_u32 v3, s16, v0
  v_cmp_gt_u32 vcc_lo, s11, v3
  s_and_saveexec_b32 s15, vcc_lo
  v_lshlrev_b32 v4, 2, v3
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s16, s16, 0x100
  s_cmp_lt_u32 s16, s11
  s_cbranch_scc1 .Ldense
  s_mov_b32 s18, s11
  s_branch .Lcount
.Lsel:
  v_lshlrev_b32 v6, 9, v0
  global_load_dwordx4 v[64:67], v6, s[4:5] offset:0
  global_load_dwordx4 v[68:71], v6, s[4:5] offset:16
  global_load_dwordx4 v[72:75], v6, s[4:5] offset:32
  global_load_dwordx4 v[76:79], v6, s[4:5] offset:48
  global_load_dwordx4 v[80:83], v6, s[4:5] offset:64
  global_load_dwordx4 v[84:87], v6, s[4:5] offset:80
  global_load_dwordx4 v[88:91], v6, s[4:5] offset:96
  global_load_dwordx4 v[92:95], v6, s[4:5] offset:112
  global_load_dwordx4 v[96:99], v6, s[4:5] offset:128
  global_load_dwordx4 v[100:103], v6, s[4:5] offset:144
  global_load_dwordx4 v[104:107], v6, s[4:5] offset:160
  global_load_dwordx4 v[108:111], v6, s[4:5] offset:176
  global_load_dwordx4 v[112:115], v6, s[4:5] offset:192
  global_load_dwordx4 v[116:119], v6, s[4:5] offset:208
  global_load_dwordx4 v[120:123], v6, s[4:5] offset:224
  global_load_dwordx4 v[124:127], v6, s[4:5] offset:240
  global_load_dwordx4 v[128:131], v6, s[4:5] offset:256
  global_load_dwordx4 v[132:135], v6, s[4:5] offset:272
  global_load_dwordx4 v[136:139], v6, s[4:5] offset:288
  global_load_dwordx4 v[140:143], v6, s[4:5] offset:304
  global_load_dwordx4 v[144:147], v6, s[4:5] offset:320
  global_load_dwordx4 v[148:151], v6, s[4:5] offset:336
  global_load_dwordx4 v[152:155], v6, s[4:5] offset:352
  global_load_dwordx4 v[156:159], v6, s[4:5] offset:368
  global_load_dwordx4 v[160:163], v6, s[4:5] offset:384
  global_load_dwordx4 v[164:167], v6, s[4:5] offset:400
  global_load_dwordx4 v[168:171], v6, s[4:5] offset:416
  global_load_dwordx4 v[172:175], v6, s[4:5] offset:432
  global_load_dwordx4 v[176:179], v6, s[4:5] offset:448
  global_load_dwordx4 v[180:183], v6, s[4:5] offset:464
  global_load_dwordx4 v[184:187], v6, s[4:5] offset:480
  global_load_dwordx4 v[188:191], v6, s[4:5] offset:496
  v_lshlrev_b32 v17, 7, v0
  v_sub_nc_u32 v10, s12, v17
  s_movk_i32 s24, 0x80
  v_med3_i32 v10, v10, 0, s24
  v_mov_b32 v11, 1
  s_mov_b32 s20, 0
  s_mov_b32 s21, 0
  s_mov_b32 s22, s10
  s_waitcnt vmcnt(0)
  ds_write_b32 v5, v9 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh0:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  v_bfe_u32 v2, v1, 24, 8
  v_lshlrev_b32 v2, 2, v2
  ds_add_u32 v2, v11 offset:0
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lh0
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v12, v6 offset:0
  s_waitcnt lgkmcnt(0)
  ds_write_b32 v5, v12 offset:1024
  v_mov_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v13, v8, v12
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:3072
  ds_write_b32 v9, v16 offset:3076
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 24
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff000000
  s_barrier
  ds_write_b32 v5, v9 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh1:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  v_bfe_u32 v2, v1, 16, 8
  v_lshlrev_b32 v2, 2, v2
  ds_add_u32 v2, v11 offset:0
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lh1
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v12, v6 offset:0
  s_waitcnt lgkmcnt(0)
  ds_write_b32 v5, v12 offset:1024
  v_mov_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v13, v8, v12
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:3072
  ds_write_b32 v9, v16 offset:3076
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 16
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff0000
  s_barrier
  ds_write_b32 v5, v9 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh2:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  v_bfe_u32 v2, v1, 8, 8
  v_lshlrev_b32 v2, 2, v2
  ds_add_u32 v2, v11 offset:0
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lh2
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v12, v6 offset:0
  s_waitcnt lgkmcnt(0)
  ds_write_b32 v5, v12 offset:1024
  v_mov_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v13, v8, v12
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:3072
  ds_write_b32 v9, v16 offset:3076
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 8
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff00
  s_barrier
  ds_write_b32 v5, v9 offset:0
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_mov_b32 s40, 0
.Lh3:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_and_b32 v2, s21, v1
  v_cmp_eq_u32 s50, s20, v2
  s_and_b32 s50, s50, vcc_lo
  s_and_saveexec_b32 s51, s50
  v_bfe_u32 v2, v1, 0, 8
  v_lshlrev_b32 v2, 2, v2
  ds_add_u32 v2, v11 offset:0
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lh3
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v6, 0x3fc, v5
  ds_read_b32 v12, v6 offset:0
  s_waitcnt lgkmcnt(0)
  ds_write_b32 v5, v12 offset:1024
  v_mov_b32 v8, v12
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v13, v8, v12
  v_add_nc_u32 v14, v13, v12
  v_cmp_le_u32 s50, s22, v14
  v_cmp_gt_u32 s52, s22, v13
  s_and_b32 s50, s50, s52
  s_and_saveexec_b32 s51, s50
  v_sub_nc_u32 v15, 0xff, v0
  v_sub_nc_u32 v16, s22, v13
  ds_write_b32 v9, v15 offset:3072
  ds_write_b32 v9, v16 offset:3076
  s_mov_b32 exec_lo, s51
  s_waitcnt lgkmcnt(0)
  s_barrier
  ds_read_b64 v[15:16], v9 offset:3072
  s_waitcnt lgkmcnt(0)
  v_readfirstlane_b32 s23, v15
  v_readfirstlane_b32 s22, v16
  s_lshl_b32 s23, s23, 0
  s_or_b32 s20, s20, s23
  s_or_b32 s21, s21, 0xff
  s_barrier
  v_mov_b32 v12, 0
  v_mov_b32 v13, 0
  s_mov_b32 s40, 0
.Lcnt:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_cmp_lt_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cndmask_b32_e64 v2, 0, 1, s50
  v_add_nc_u32 v12, v12, v2
  v_cmp_eq_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cndmask_b32_e64 v2, 0, 1, s50
  v_add_nc_u32 v13, v13, v2
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lcnt
  ds_write_b32 v5, v13 offset:1024
  v_mov_b32 v8, v13
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v14, v8, v13
  v_sub_nc_u32 v14, s22, v14
  v_max_i32 v14, 0, v14
  v_min_u32 v14, v14, v13
  v_add_nc_u32 v18, v12, v14
  ds_write_b32 v5, v18 offset:1024
  v_mov_b32 v8, v18
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 1, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 4, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 2, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 8, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 4, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 16, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 8, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 32, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 16, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 64, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 32, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 128, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 64, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 256, v5
  ds_read_b32 v7, v6 offset:1024
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:2048
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_cmp_le_u32 vcc_lo, 128, v0
  s_and_saveexec_b32 s51, vcc_lo
  v_subrev_nc_u32 v6, 512, v5
  ds_read_b32 v7, v6 offset:2048
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32 v8, v8, v7
  s_mov_b32 exec_lo, s51
  ds_write_b32 v5, v8 offset:1024
  s_waitcnt lgkmcnt(0)
  s_barrier
  v_sub_nc_u32 v15, v8, v18
  v_mov_b32 v16, 0
  s_mov_b32 s40, 0
.Lemit:
  s_mov_b32 m0, s40
  v_movrels_b32 v1, v64
  v_cmp_lt_u32 vcc_lo, s40, v10
  v_cmp_lt_u32 s50, s20, v1
  s_and_b32 s50, s50, vcc_lo
  v_cmp_eq_u32 s52, s20, v1
  v_cmp_lt_u32 s53, v16, v14
  s_and_b32 s52, s52, s53
  s_and_b32 s52, s52, vcc_lo
  s_or_b32 s54, s50, s52
  s_and_saveexec_b32 s51, s54
  v_add_nc_u32 v2, s40, v17
  v_lshlrev_b32 v3, 2, v2
  v_lshlrev_b32 v4, 4, v15
  global_store_dword v4, v3, s[8:9] offset:4
  v_add_nc_u32 v3, 1, v3
  global_store_dword v4, v3, s[8:9] offset:8
  v_add_nc_u32 v3, 1, v3
  global_store_dword v4, v3, s[8:9] offset:12
  v_add_nc_u32 v3, 1, v3
  global_store_dword v4, v3, s[8:9] offset:16
  v_add_nc_u32 v15, 1, v15
  s_mov_b32 exec_lo, s52
  v_add_nc_u32 v16, 1, v16
  s_mov_b32 exec_lo, s51
  s_add_u32 s40, s40, 1
  s_cmpk_lt_u32 s40, 0x80
  s_cbranch_scc1 .Lemit
  s_and_b32 s19, s11, 3
  s_lshl_b32 s18, s10, 2
  s_lshl_b32 s14, s12, 2
  v_cmp_gt_u32 vcc_lo, s19, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_add_nc_u32 v3, s14, v0
  v_add_nc_u32 v4, s18, v0
  v_lshlrev_b32 v4, 2, v4
  global_store_dword v4, v3, s[8:9] offset:4
  s_mov_b32 exec_lo, s15
  s_add_u32 s18, s18, s19
.Lcount:
  v_cmp_eq_u32 vcc_lo, 0, v0
  s_and_saveexec_b32 s15, vcc_lo
  v_mov_b32 v3, s18
  global_store_dword v9, v3, s[8:9]
  s_mov_b32 exec_lo, s15
  s_endpgm
