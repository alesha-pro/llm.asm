; qsasel_kernel.inc - RDNA2 (gfx1032).
;   One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
;   0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
;   block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
;   list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
;   Thread t keeps blocks 128 t .. 128 t + 127 in v64..v191 (read once). The threshold T (the
;   ntop-th largest) comes from a radix select, 8 bits per pass with an LDS histogram; then
;   per thread counts of > T and == T, two scans give each thread its ties and output slot.
;   kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
; Generated from qsasel_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsasel_kd, amd_qsasel_code, 32, 3200, RSRC1_GFX10(200), RSRC2_KARG_TGIDX
amd_qsasel_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_LOAD      SMEM_LOAD_DWORD, 10, 0, 0x18                   ; s_load_dword s10, s[0:1], 0x18
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(2), 0                  ; v_lshlrev_b32_e32 v5, 2, v0
    V_VOP1      VOP1_MOV_B32, 9, IK(0)                         ; v_mov_b32_e32 v9, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 11, 6, 0x4                    ; s_load_dword s11, s[6:7], 0x4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 11, 11, IK(1)                    ; s_add_u32 s11, s11, 1
    S_SOP2      SOP2_LSHR_B32, 12, 11, IK(2)                   ; s_lshr_b32 s12, s11, 2
    S_SOPC      SOPC_CMP_GT_U32, 12, 10                        ; s_cmp_gt_u32 s12, s10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sel                        ; s_cbranch_scc1 .Lsel
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.dense:
    V_VOP2      VOP2_ADD_NC_U32, 3, 16, 0                      ; v_add_nc_u32_e32 v3, s16, v0
    V_VOPC      VOPC_GT_U32, 11, 3                             ; v_cmp_gt_u32_e32 vcc_lo, s11, v3
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 3                  ; v_lshlrev_b32_e32 v4, 2, v3
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 4                 ; global_store_dword v4, v3, s[8:9] offset:4
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x100
    dd          0x00000100
    S_SOPC      SOPC_CMP_LT_U32, 16, 11                        ; s_cmp_lt_u32 s16, s11
    S_CBRANCH   SOPP_CBRANCH_SCC1, .dense                      ; s_cbranch_scc1 .Ldense
    S_SOP1      SOP1_MOV_B32, 18, 11                           ; s_mov_b32 s18, s11
    S_CBRANCH   SOPP_BRANCH, .count                            ; s_branch .Lcount
.sel:
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(9), 0                  ; v_lshlrev_b32_e32 v6, 9, v0
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 6, 4, 0               ; global_load_dwordx4 v[64:67], v6, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 6, 4, 16              ; global_load_dwordx4 v[68:71], v6, s[4:5] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX4, 72, 6, 4, 32              ; global_load_dwordx4 v[72:75], v6, s[4:5] offset:32
    G_LOADX     GLOBAL_LOAD_DWORDX4, 76, 6, 4, 48              ; global_load_dwordx4 v[76:79], v6, s[4:5] offset:48
    G_LOADX     GLOBAL_LOAD_DWORDX4, 80, 6, 4, 64              ; global_load_dwordx4 v[80:83], v6, s[4:5] offset:64
    G_LOADX     GLOBAL_LOAD_DWORDX4, 84, 6, 4, 80              ; global_load_dwordx4 v[84:87], v6, s[4:5] offset:80
    G_LOADX     GLOBAL_LOAD_DWORDX4, 88, 6, 4, 96              ; global_load_dwordx4 v[88:91], v6, s[4:5] offset:96
    G_LOADX     GLOBAL_LOAD_DWORDX4, 92, 6, 4, 112             ; global_load_dwordx4 v[92:95], v6, s[4:5] offset:112
    G_LOADX     GLOBAL_LOAD_DWORDX4, 96, 6, 4, 128             ; global_load_dwordx4 v[96:99], v6, s[4:5] offset:128
    G_LOADX     GLOBAL_LOAD_DWORDX4, 100, 6, 4, 144            ; global_load_dwordx4 v[100:103], v6, s[4:5] offset:144
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 6, 4, 160            ; global_load_dwordx4 v[104:107], v6, s[4:5] offset:160
    G_LOADX     GLOBAL_LOAD_DWORDX4, 108, 6, 4, 176            ; global_load_dwordx4 v[108:111], v6, s[4:5] offset:176
    G_LOADX     GLOBAL_LOAD_DWORDX4, 112, 6, 4, 192            ; global_load_dwordx4 v[112:115], v6, s[4:5] offset:192
    G_LOADX     GLOBAL_LOAD_DWORDX4, 116, 6, 4, 208            ; global_load_dwordx4 v[116:119], v6, s[4:5] offset:208
    G_LOADX     GLOBAL_LOAD_DWORDX4, 120, 6, 4, 224            ; global_load_dwordx4 v[120:123], v6, s[4:5] offset:224
    G_LOADX     GLOBAL_LOAD_DWORDX4, 124, 6, 4, 240            ; global_load_dwordx4 v[124:127], v6, s[4:5] offset:240
    G_LOADX     GLOBAL_LOAD_DWORDX4, 128, 6, 4, 256            ; global_load_dwordx4 v[128:131], v6, s[4:5] offset:256
    G_LOADX     GLOBAL_LOAD_DWORDX4, 132, 6, 4, 272            ; global_load_dwordx4 v[132:135], v6, s[4:5] offset:272
    G_LOADX     GLOBAL_LOAD_DWORDX4, 136, 6, 4, 288            ; global_load_dwordx4 v[136:139], v6, s[4:5] offset:288
    G_LOADX     GLOBAL_LOAD_DWORDX4, 140, 6, 4, 304            ; global_load_dwordx4 v[140:143], v6, s[4:5] offset:304
    G_LOADX     GLOBAL_LOAD_DWORDX4, 144, 6, 4, 320            ; global_load_dwordx4 v[144:147], v6, s[4:5] offset:320
    G_LOADX     GLOBAL_LOAD_DWORDX4, 148, 6, 4, 336            ; global_load_dwordx4 v[148:151], v6, s[4:5] offset:336
    G_LOADX     GLOBAL_LOAD_DWORDX4, 152, 6, 4, 352            ; global_load_dwordx4 v[152:155], v6, s[4:5] offset:352
    G_LOADX     GLOBAL_LOAD_DWORDX4, 156, 6, 4, 368            ; global_load_dwordx4 v[156:159], v6, s[4:5] offset:368
    G_LOADX     GLOBAL_LOAD_DWORDX4, 160, 6, 4, 384            ; global_load_dwordx4 v[160:163], v6, s[4:5] offset:384
    G_LOADX     GLOBAL_LOAD_DWORDX4, 164, 6, 4, 400            ; global_load_dwordx4 v[164:167], v6, s[4:5] offset:400
    G_LOADX     GLOBAL_LOAD_DWORDX4, 168, 6, 4, 416            ; global_load_dwordx4 v[168:171], v6, s[4:5] offset:416
    G_LOADX     GLOBAL_LOAD_DWORDX4, 172, 6, 4, 432            ; global_load_dwordx4 v[172:175], v6, s[4:5] offset:432
    G_LOADX     GLOBAL_LOAD_DWORDX4, 176, 6, 4, 448            ; global_load_dwordx4 v[176:179], v6, s[4:5] offset:448
    G_LOADX     GLOBAL_LOAD_DWORDX4, 180, 6, 4, 464            ; global_load_dwordx4 v[180:183], v6, s[4:5] offset:464
    G_LOADX     GLOBAL_LOAD_DWORDX4, 184, 6, 4, 480            ; global_load_dwordx4 v[184:187], v6, s[4:5] offset:480
    G_LOADX     GLOBAL_LOAD_DWORDX4, 188, 6, 4, 496            ; global_load_dwordx4 v[188:191], v6, s[4:5] offset:496
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(7), 0                 ; v_lshlrev_b32_e32 v17, 7, v0
    V_VOP2      VOP2_SUB_NC_U32, 10, 12, 17                    ; v_sub_nc_u32_e32 v10, s12, v17
    S_SOPK      SOPK_MOVK_I32, 24, 0x80                        ; s_movk_i32 s24, 0x80
    V_VOP3      VOP3_MED3_I32, 10, V(10), IK(0), 24, 0x0, 0x0  ; v_med3_i32 v10, v10, 0, s24
    V_VOP1      VOP1_MOV_B32, 11, IK(1)                        ; v_mov_b32_e32 v11, 1
    S_SOP1      SOP1_MOV_B32, 20, IK(0)                        ; s_mov_b32 s20, 0
    S_SOP1      SOP1_MOV_B32, 21, IK(0)                        ; s_mov_b32 s21, 0
    S_SOP1      SOP1_MOV_B32, 22, 10                           ; s_mov_b32 s22, s10
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 5, 9, 0, 0x0                  ; ds_write_b32 v5, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h0:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(24), IK(8), 0x0, 0x0 ; v_bfe_u32 v2, v1, 24, 8
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h0                         ; s_cbranch_scc1 .Lh0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 12, 6, 0, 0, 0x0                  ; ds_read_b32 v12, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 5, 12, 0, 0x400               ; ds_write_b32 v5, v12 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0xc00               ; ds_write_b32 v9, v15 offset:3072
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0xc04               ; ds_write_b32 v9, v16 offset:3076
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0xc00                ; ds_read_b64 v[15:16], v9 offset:3072
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(24)                  ; s_lshl_b32 s23, s23, 24
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff000000
    dd          0xFF000000
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B32, 0, 5, 9, 0, 0x0                  ; ds_write_b32 v5, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h1:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(16), IK(8), 0x0, 0x0 ; v_bfe_u32 v2, v1, 16, 8
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h1                         ; s_cbranch_scc1 .Lh1
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 12, 6, 0, 0, 0x0                  ; ds_read_b32 v12, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 5, 12, 0, 0x400               ; ds_write_b32 v5, v12 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0xc00               ; ds_write_b32 v9, v15 offset:3072
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0xc04               ; ds_write_b32 v9, v16 offset:3076
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0xc00                ; ds_read_b64 v[15:16], v9 offset:3072
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(16)                  ; s_lshl_b32 s23, s23, 16
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff0000
    dd          0x00FF0000
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B32, 0, 5, 9, 0, 0x0                  ; ds_write_b32 v5, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h2:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(8), IK(8), 0x0, 0x0  ; v_bfe_u32 v2, v1, 8, 8
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h2                         ; s_cbranch_scc1 .Lh2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 12, 6, 0, 0, 0x0                  ; ds_read_b32 v12, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 5, 12, 0, 0x400               ; ds_write_b32 v5, v12 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0xc00               ; ds_write_b32 v9, v15 offset:3072
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0xc04               ; ds_write_b32 v9, v16 offset:3076
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0xc00                ; ds_read_b64 v[15:16], v9 offset:3072
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(8)                   ; s_lshl_b32 s23, s23, 8
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff00
    dd          0x0000FF00
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_WRITE_B32, 0, 5, 9, 0, 0x0                  ; ds_write_b32 v5, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.h3:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP2      VOP2_AND_B32, 2, 21, 1                         ; v_and_b32_e32 v2, s21, v1
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(2), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v2
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP3      VOP3_BFE_U32, 2, V(1), IK(0), IK(8), 0x0, 0x0  ; v_bfe_u32 v2, v1, 0, 8
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 2                  ; v_lshlrev_b32_e32 v2, 2, v2
    DS_OP       DS_ADD_U32, 0, 2, 11, 0, 0x0                   ; ds_add_u32 v2, v11
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .h3                         ; s_cbranch_scc1 .Lh3
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 6, LIT, 5                     ; v_sub_nc_u32_e32 v6, 0x3fc, v5
    dd          0x000003FC
    DS_OP       DS_READ_B32, 12, 6, 0, 0, 0x0                  ; ds_read_b32 v12, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 5, 12, 0, 0x400               ; ds_write_b32 v5, v12 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(12)                         ; v_mov_b32_e32 v8, v12
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 13, V(8), 12                  ; v_sub_nc_u32_e32 v13, v8, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(13), 12                 ; v_add_nc_u32_e32 v14, v13, v12
    V_VOP3      VOP3_CMP_LE_U32, 50, 22, V(14), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s50, s22, v14
    V_VOP3      VOP3_CMP_GT_U32, 52, 22, V(13), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s52, s22, v13
    S_SOP2      SOP2_AND_B32, 50, 50, 52                       ; s_and_b32 s50, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 50                  ; s_and_saveexec_b32 s51, s50
    V_VOP2      VOP2_SUB_NC_U32, 15, LIT, 0                    ; v_sub_nc_u32_e32 v15, 0xff, v0
    dd          0x000000FF
    V_VOP2      VOP2_SUB_NC_U32, 16, 22, 13                    ; v_sub_nc_u32_e32 v16, s22, v13
    DS_OP       DS_WRITE_B32, 0, 9, 15, 0, 0xc00               ; ds_write_b32 v9, v15 offset:3072
    DS_OP       DS_WRITE_B32, 0, 9, 16, 0, 0xc04               ; ds_write_b32 v9, v16 offset:3076
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B64, 15, 9, 0, 0, 0xc00                ; ds_read_b64 v[15:16], v9 offset:3072
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(15)              ; v_readfirstlane_b32 s23, v15
    V_VOP1      VOP1_READFIRSTLANE_B32, 22, V(16)              ; v_readfirstlane_b32 s22, v16
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(0)                   ; s_lshl_b32 s23, s23, 0
    S_SOP2      SOP2_OR_B32, 20, 20, 23                        ; s_or_b32 s20, s20, s23
    S_SOP2      SOP2_OR_B32, 21, 21, LIT                       ; s_or_b32 s21, s21, 0xff
    dd          0x000000FF
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 12, IK(0)                        ; v_mov_b32_e32 v12, 0
    V_VOP1      VOP1_MOV_B32, 13, IK(0)                        ; v_mov_b32_e32 v13, 0
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.cnt:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP3      VOP3_CMP_LT_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CNDMASK_B32, 2, IK(0), IK(1), 50, 0x0, 0x0 ; v_cndmask_b32_e64 v2, 0, 1, s50
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 2                  ; v_add_nc_u32_e32 v12, v12, v2
    V_VOP3      VOP3_CMP_EQ_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CNDMASK_B32, 2, IK(0), IK(1), 50, 0x0, 0x0 ; v_cndmask_b32_e64 v2, 0, 1, s50
    V_VOP2      VOP2_ADD_NC_U32, 13, V(13), 2                  ; v_add_nc_u32_e32 v13, v13, v2
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .cnt                        ; s_cbranch_scc1 .Lcnt
    DS_OP       DS_WRITE_B32, 0, 5, 13, 0, 0x400               ; ds_write_b32 v5, v13 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(13)                         ; v_mov_b32_e32 v8, v13
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 14, V(8), 13                  ; v_sub_nc_u32_e32 v14, v8, v13
    V_VOP2      VOP2_SUB_NC_U32, 14, 22, 14                    ; v_sub_nc_u32_e32 v14, s22, v14
    V_VOP2      VOP2_MAX_I32, 14, IK(0), 14                    ; v_max_i32_e32 v14, 0, v14
    V_VOP2      VOP2_MIN_U32, 14, V(14), 13                    ; v_min_u32_e32 v14, v14, v13
    V_VOP2      VOP2_ADD_NC_U32, 18, V(12), 14                 ; v_add_nc_u32_e32 v18, v12, v14
    DS_OP       DS_WRITE_B32, 0, 5, 18, 0, 0x400               ; ds_write_b32 v5, v18 offset:1024
    V_VOP1      VOP1_MOV_B32, 8, V(18)                         ; v_mov_b32_e32 v8, v18
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(1), 0                          ; v_cmp_le_u32_e32 vcc_lo, 1, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(4), 5                ; v_subrev_nc_u32_e32 v6, 4, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(2), 0                          ; v_cmp_le_u32_e32 vcc_lo, 2, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(8), 5                ; v_subrev_nc_u32_e32 v6, 8, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(4), 0                          ; v_cmp_le_u32_e32 vcc_lo, 4, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(16), 5               ; v_subrev_nc_u32_e32 v6, 16, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(8), 0                          ; v_cmp_le_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(32), 5               ; v_subrev_nc_u32_e32 v6, 32, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(16), 0                         ; v_cmp_le_u32_e32 vcc_lo, 16, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, IK(64), 5               ; v_subrev_nc_u32_e32 v6, 64, v5
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(32), 0                         ; v_cmp_le_u32_e32 vcc_lo, 32, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x80, v5
    dd          0x00000080
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, IK(64), 0                         ; v_cmp_le_u32_e32 vcc_lo, 64, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x100, v5
    dd          0x00000100
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x400                 ; ds_read_b32 v7, v6 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x800                ; ds_write_b32 v5, v8 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOPC      VOPC_LE_U32, LIT, 0                            ; v_cmp_le_u32_e32 vcc_lo, 0x80, v0
    dd          0x00000080
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, R_VCC_LO            ; s_and_saveexec_b32 s51, vcc_lo
    V_VOP2      VOP2_SUBREV_NC_U32, 6, LIT, 5                  ; v_subrev_nc_u32_e32 v6, 0x200, v5
    dd          0x00000200
    DS_OP       DS_READ_B32, 7, 6, 0, 0, 0x800                 ; ds_read_b32 v7, v6 offset:2048
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 7                    ; v_add_nc_u32_e32 v8, v8, v7
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    DS_OP       DS_WRITE_B32, 0, 5, 8, 0, 0x400                ; ds_write_b32 v5, v8 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_SUB_NC_U32, 15, V(8), 18                  ; v_sub_nc_u32_e32 v15, v8, v18
    V_VOP1      VOP1_MOV_B32, 16, IK(0)                        ; v_mov_b32_e32 v16, 0
    S_SOP1      SOP1_MOV_B32, 40, IK(0)                        ; s_mov_b32 s40, 0
.emit:
    S_SOP1      SOP1_MOV_B32, R_M0, 40                         ; s_mov_b32 m0, s40
    V_VOP1      VOP1_MOVRELS_B32, 1, V(64)                     ; v_movrels_b32_e32 v1, v64
    V_VOPC      VOPC_LT_U32, 40, 10                            ; v_cmp_lt_u32_e32 vcc_lo, s40, v10
    V_VOP3      VOP3_CMP_LT_U32, 50, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s50, s20, v1
    S_SOP2      SOP2_AND_B32, 50, 50, R_VCC_LO                 ; s_and_b32 s50, s50, vcc_lo
    V_VOP3      VOP3_CMP_EQ_U32, 52, 20, V(1), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s52, s20, v1
    V_VOP3      VOP3_CMP_LT_U32, 53, V(16), V(14), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s53, v16, v14
    S_SOP2      SOP2_AND_B32, 52, 52, 53                       ; s_and_b32 s52, s52, s53
    S_SOP2      SOP2_AND_B32, 52, 52, R_VCC_LO                 ; s_and_b32 s52, s52, vcc_lo
    S_SOP2      SOP2_OR_B32, 54, 50, 52                        ; s_or_b32 s54, s50, s52
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 51, 54                  ; s_and_saveexec_b32 s51, s54
    V_VOP2      VOP2_ADD_NC_U32, 2, 40, 17                     ; v_add_nc_u32_e32 v2, s40, v17
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(2), 2                  ; v_lshlrev_b32_e32 v3, 2, v2
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(4), 15                 ; v_lshlrev_b32_e32 v4, 4, v15
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 4                 ; global_store_dword v4, v3, s[8:9] offset:4
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(1), 3                   ; v_add_nc_u32_e32 v3, 1, v3
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 8                 ; global_store_dword v4, v3, s[8:9] offset:8
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(1), 3                   ; v_add_nc_u32_e32 v3, 1, v3
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 12                ; global_store_dword v4, v3, s[8:9] offset:12
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(1), 3                   ; v_add_nc_u32_e32 v3, 1, v3
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 16                ; global_store_dword v4, v3, s[8:9] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 15, IK(1), 15                 ; v_add_nc_u32_e32 v15, 1, v15
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 52                    ; s_mov_b32 exec_lo, s52
    V_VOP2      VOP2_ADD_NC_U32, 16, IK(1), 16                 ; v_add_nc_u32_e32 v16, 1, v16
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 51                    ; s_mov_b32 exec_lo, s51
    S_SOP2      SOP2_ADD_U32, 40, 40, IK(1)                    ; s_add_u32 s40, s40, 1
    S_SOPK      SOPK_CMPK_LT_U32, 40, 0x80                     ; s_cmpk_lt_u32 s40, 0x80
    S_CBRANCH   SOPP_CBRANCH_SCC1, .emit                       ; s_cbranch_scc1 .Lemit
    S_SOP2      SOP2_AND_B32, 19, 11, IK(3)                    ; s_and_b32 s19, s11, 3
    S_SOP2      SOP2_LSHL_B32, 18, 10, IK(2)                   ; s_lshl_b32 s18, s10, 2
    S_SOP2      SOP2_LSHL_B32, 14, 12, IK(2)                   ; s_lshl_b32 s14, s12, 2
    V_VOPC      VOPC_GT_U32, 19, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s19, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP2      VOP2_ADD_NC_U32, 3, 14, 0                      ; v_add_nc_u32_e32 v3, s14, v0
    V_VOP2      VOP2_ADD_NC_U32, 4, 18, 0                      ; v_add_nc_u32_e32 v4, s18, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    G_STOREX    GLOBAL_STORE_DWORD, 4, 3, 8, 4                 ; global_store_dword v4, v3, s[8:9] offset:4
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_SOP2      SOP2_ADD_U32, 18, 18, 19                       ; s_add_u32 s18, s18, s19
.count:
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP1      VOP1_MOV_B32, 3, 18                            ; v_mov_b32_e32 v3, s18
    G_STOREX    GLOBAL_STORE_DWORD, 9, 3, 8, 0                 ; global_store_dword v9, v3, s[8:9]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    S_ENDPGM                                                   ; s_endpgm
amd_qsasel_code_end:
    S_CODE_END_PAD
amd_qsasel_end:
%define AMD_QSASEL_SIZE (amd_qsasel_end - amd_qsasel_kd)
