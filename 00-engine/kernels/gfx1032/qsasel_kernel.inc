; qsasel_kernel.inc - RDNA2 (gfx1032).
;   Qwen4 QSA cell list for one decode token (one group of 256 threads). n = pos + 1,
;   nv = n / 4 complete blocks. nv <= ntop: list = 0..pos. Otherwise the ntop blocks with
;   the highest scores (ties at the threshold taken in block order), in block order,
;   4 cells each, then the n % 4 cells of the incomplete block. list[0] = count, cells
;   follow. nv <= 8192 (scores live in LDS). Scores are >= 0, so their bits order as u32;
;   the threshold is found bit by bit (largest T with count(score >= T) >= ntop).
;   kernarg +0 scores f32 [max_seq / 4], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
; Generated from qsasel_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_qsasel_kd, amd_qsasel_code, 32, 33024, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_qsasel_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_LOAD      SMEM_LOAD_DWORD, 10, 0, 0x18                   ; s_load_dword s10, s[0:1], 0x18
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP2      VOP2_LSHRREV_B32, 2, IK(5), 0                  ; v_lshrrev_b32_e32 v2, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 13, V(2)               ; v_readfirstlane_b32 s13, v2
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 2                  ; v_lshlrev_b32_e32 v8, 2, v2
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
    S_SOP2      SOP2_ADD_U32, 17, 12, LIT                      ; s_add_u32 s17, s12, 0x3ff
    dd          0x000003FF
    S_SOP2      SOP2_AND_B32, 17, 17, LIT                      ; s_and_b32 s17, s17, 0xfffffc00
    dd          0xFFFFFC00
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.load:
    V_VOP2      VOP2_ADD_NC_U32, 3, 16, 0                      ; v_add_nc_u32_e32 v3, s16, v0
    V_VOP1      VOP1_MOV_B32, 5, IK(0)                         ; v_mov_b32_e32 v5, 0
    V_VOPC      VOPC_GT_U32, 12, 3                             ; v_cmp_gt_u32_e32 vcc_lo, s12, v3
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 15, R_VCC_LO            ; s_and_saveexec_b32 s15, vcc_lo
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 3                  ; v_lshlrev_b32_e32 v4, 2, v3
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 4, 4, 0                  ; global_load_dword v5, v4, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 15                    ; s_mov_b32 exec_lo, s15
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 3                  ; v_lshlrev_b32_e32 v4, 2, v3
    DS_OP       DS_WRITE_B32, 0, 4, 5, 0, 0x100                ; ds_write_b32 v4, v5 offset:256
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x100
    dd          0x00000100
    S_SOPC      SOPC_CMP_LT_U32, 16, 17                        ; s_cmp_lt_u32 s16, s17
    S_CBRANCH   SOPP_CBRANCH_SCC1, .load                       ; s_cbranch_scc1 .Lload
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP2      SOP2_LSHL_B32, 17, 17, IK(2)                   ; s_lshl_b32 s17, s17, 2
    S_SOP1      SOP1_MOV_B32, 20, IK(0)                        ; s_mov_b32 s20, 0
    S_SOP1      SOP1_BREV_B32, 21, IK(2)                       ; s_brev_b32 s21, 2
.bit:
    S_SOP2      SOP2_OR_B32, 22, 20, 21                        ; s_or_b32 s22, s20, s21
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.c:
    V_VOP3      VOP3_LSHL_ADD_U32, 4, V(0), IK(4), 16, 0x0, 0x0 ; v_lshl_add_u32 v4, v0, 4, s16
    DS_OP       DS_READ_B128, 20, 4, 0, 0, 0x100               ; ds_read_b128 v[20:23], v4 offset:256
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, 22, 20                            ; v_cmp_le_u32_e32 vcc_lo, s22, v20
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 21                            ; v_cmp_le_u32_e32 vcc_lo, s22, v21
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 22                            ; v_cmp_le_u32_e32 vcc_lo, s22, v22
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 23                            ; v_cmp_le_u32_e32 vcc_lo, s22, v23
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x1000
    dd          0x00001000
    S_SOPC      SOPC_CMP_LT_U32, 16, 17                        ; s_cmp_lt_u32 s16, s17
    S_CBRANCH   SOPP_CBRANCH_SCC1, .c                          ; s_cbranch_scc1 .Lc
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_WRITE_B32, 0, 8, 6, 0, 0x0                  ; ds_write_b32 v8, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 12, 9, 0, 0, 0x0                 ; ds_read_b128 v[12:15], v9
    DS_OP       DS_READ_B128, 16, 9, 0, 0, 0x10                ; ds_read_b128 v[16:19], v9 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 13                 ; v_add_nc_u32_e32 v12, v12, v13
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 14                 ; v_add_nc_u32_e32 v12, v12, v14
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 15                 ; v_add_nc_u32_e32 v12, v12, v15
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 16                 ; v_add_nc_u32_e32 v12, v12, v16
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 17                 ; v_add_nc_u32_e32 v12, v12, v17
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 18                 ; v_add_nc_u32_e32 v12, v12, v18
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 19                 ; v_add_nc_u32_e32 v12, v12, v19
    V_VOP1      VOP1_READFIRSTLANE_B32, 23, V(12)              ; v_readfirstlane_b32 s23, v12
    S_SOPC      SOPC_CMP_GE_U32, 23, 10                        ; s_cmp_ge_u32 s23, s10
    S_SOP2      SOP2_CSELECT_B32, 20, 22, 20                   ; s_cselect_b32 s20, s22, s20
    S_SOP2      SOP2_LSHR_B32, 21, 21, IK(1)                   ; s_lshr_b32 s21, s21, 1
    S_SOPC      SOPC_CMP_LG_U32, 21, IK(0)                     ; s_cmp_lg_u32 s21, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .bit                        ; s_cbranch_scc1 .Lbit
    S_SOP2      SOP2_ADD_U32, 22, 20, IK(1)                    ; s_add_u32 s22, s20, 1
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.g:
    V_VOP3      VOP3_LSHL_ADD_U32, 4, V(0), IK(4), 16, 0x0, 0x0 ; v_lshl_add_u32 v4, v0, 4, s16
    DS_OP       DS_READ_B128, 20, 4, 0, 0, 0x100               ; ds_read_b128 v[20:23], v4 offset:256
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOPC      VOPC_LE_U32, 22, 20                            ; v_cmp_le_u32_e32 vcc_lo, s22, v20
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 21                            ; v_cmp_le_u32_e32 vcc_lo, s22, v21
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 22                            ; v_cmp_le_u32_e32 vcc_lo, s22, v22
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    V_VOPC      VOPC_LE_U32, 22, 23                            ; v_cmp_le_u32_e32 vcc_lo, s22, v23
    V_VOP2      VOP2_ADD_CO_CI_U32, 6, IK(0), 6                ; v_add_co_ci_u32_e32 v6, vcc_lo, 0, v6, vcc_lo
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x1000
    dd          0x00001000
    S_SOPC      SOPC_CMP_LT_U32, 16, 17                        ; s_cmp_lt_u32 s16, s17
    S_CBRANCH   SOPP_CBRANCH_SCC1, .g                          ; s_cbranch_scc1 .Lg
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 7                    ; v_add_nc_u32_e32 v6, v6, v7
    DS_OP       DS_WRITE_B32, 0, 8, 6, 0, 0x0                  ; ds_write_b32 v8, v6
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 12, 9, 0, 0, 0x0                 ; ds_read_b128 v[12:15], v9
    DS_OP       DS_READ_B128, 16, 9, 0, 0, 0x10                ; ds_read_b128 v[16:19], v9 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 13                 ; v_add_nc_u32_e32 v12, v12, v13
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 14                 ; v_add_nc_u32_e32 v12, v12, v14
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 15                 ; v_add_nc_u32_e32 v12, v12, v15
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 16                 ; v_add_nc_u32_e32 v12, v12, v16
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 17                 ; v_add_nc_u32_e32 v12, v12, v17
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 18                 ; v_add_nc_u32_e32 v12, v12, v18
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 19                 ; v_add_nc_u32_e32 v12, v12, v19
    V_VOP1      VOP1_READFIRSTLANE_B32, 24, V(12)              ; v_readfirstlane_b32 s24, v12
    S_SOP2      SOP2_SUB_U32, 25, 10, 24                       ; s_sub_u32 s25, s10, s24
    S_SOP1      SOP1_MOV_B32, 26, IK(0)                        ; s_mov_b32 s26, 0
    S_SOP1      SOP1_MOV_B32, 27, IK(0)                        ; s_mov_b32 s27, 0
    S_SOP1      SOP1_MOV_B32, 16, IK(0)                        ; s_mov_b32 s16, 0
.cp:
    V_VOP2      VOP2_ADD_NC_U32, 3, 16, 0                      ; v_add_nc_u32_e32 v3, s16, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 3                  ; v_lshlrev_b32_e32 v4, 2, v3
    DS_OP       DS_READ_B32, 5, 4, 0, 0, 0x100                 ; ds_read_b32 v5, v4 offset:256
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP3      VOP3_CMP_GT_U32, 30, 12, V(3), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s30, s12, v3
    V_VOP3      VOP3_CMP_EQ_U32, 31, 20, V(5), IK(0), 0x0, 0x0 ; v_cmp_eq_u32_e64 s31, s20, v5
    S_SOP2      SOP2_AND_B32, 31, 31, 30                       ; s_and_b32 s31, s31, s30
    V_VOP3      VOP3_CMP_LT_U32, 33, 20, V(5), IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 s33, s20, v5
    S_SOP2      SOP2_AND_B32, 33, 33, 30                       ; s_and_b32 s33, s33, s30
    V_VOP3      VOP3_MBCNT_LO_U32_B32, 6, 31, IK(0), IK(0), 0x0, 0x0 ; v_mbcnt_lo_u32_b32 v6, s31, 0
    S_SOP1      SOP1_BCNT1_I32_B32, 34, 31                     ; s_bcnt1_i32_b32 s34, s31
    V_VOP1      VOP1_MOV_B32, 7, 34                            ; v_mov_b32_e32 v7, s34
    DS_OP       DS_WRITE_B32, 0, 8, 7, 0, 0x0                  ; ds_write_b32 v8, v7
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 12, 9, 0, 0, 0x0                 ; ds_read_b128 v[12:15], v9
    DS_OP       DS_READ_B128, 16, 9, 0, 0, 0x10                ; ds_read_b128 v[16:19], v9 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 36, IK(0)                        ; s_mov_b32 s36, 0
    S_SOP1      SOP1_MOV_B32, 37, IK(0)                        ; s_mov_b32 s37, 0
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(12)              ; v_readfirstlane_b32 s35, v12
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(0)                     ; s_cmp_gt_u32 s13, 0
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(13)              ; v_readfirstlane_b32 s35, v13
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(1)                     ; s_cmp_gt_u32 s13, 1
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(14)              ; v_readfirstlane_b32 s35, v14
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(2)                     ; s_cmp_gt_u32 s13, 2
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(15)              ; v_readfirstlane_b32 s35, v15
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(3)                     ; s_cmp_gt_u32 s13, 3
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(16)              ; v_readfirstlane_b32 s35, v16
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(4)                     ; s_cmp_gt_u32 s13, 4
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(17)              ; v_readfirstlane_b32 s35, v17
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(5)                     ; s_cmp_gt_u32 s13, 5
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(18)              ; v_readfirstlane_b32 s35, v18
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(6)                     ; s_cmp_gt_u32 s13, 6
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(19)              ; v_readfirstlane_b32 s35, v19
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(7)                     ; s_cmp_gt_u32 s13, 7
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP2      VOP2_ADD_NC_U32, 6, 36, 6                      ; v_add_nc_u32_e32 v6, s36, v6
    V_VOP2      VOP2_ADD_NC_U32, 6, 26, 6                      ; v_add_nc_u32_e32 v6, s26, v6
    V_VOP3      VOP3_CMP_GT_U32, 38, 25, V(6), IK(0), 0x0, 0x0 ; v_cmp_gt_u32_e64 s38, s25, v6
    S_SOP2      SOP2_AND_B32, 38, 38, 31                       ; s_and_b32 s38, s38, s31
    S_SOP2      SOP2_OR_B32, 38, 38, 33                        ; s_or_b32 s38, s38, s33
    S_SOP2      SOP2_ADD_U32, 26, 26, 37                       ; s_add_u32 s26, s26, s37
    V_VOP3      VOP3_MBCNT_LO_U32_B32, 6, 38, IK(0), IK(0), 0x0, 0x0 ; v_mbcnt_lo_u32_b32 v6, s38, 0
    S_SOP1      SOP1_BCNT1_I32_B32, 34, 38                     ; s_bcnt1_i32_b32 s34, s38
    V_VOP1      VOP1_MOV_B32, 7, 34                            ; v_mov_b32_e32 v7, s34
    DS_OP       DS_WRITE_B32, 0, 8, 7, 0, 0x0                  ; ds_write_b32 v8, v7
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 12, 9, 0, 0, 0x0                 ; ds_read_b128 v[12:15], v9
    DS_OP       DS_READ_B128, 16, 9, 0, 0, 0x10                ; ds_read_b128 v[16:19], v9 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    S_SOP1      SOP1_MOV_B32, 36, IK(0)                        ; s_mov_b32 s36, 0
    S_SOP1      SOP1_MOV_B32, 37, IK(0)                        ; s_mov_b32 s37, 0
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(12)              ; v_readfirstlane_b32 s35, v12
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(0)                     ; s_cmp_gt_u32 s13, 0
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(13)              ; v_readfirstlane_b32 s35, v13
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(1)                     ; s_cmp_gt_u32 s13, 1
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(14)              ; v_readfirstlane_b32 s35, v14
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(2)                     ; s_cmp_gt_u32 s13, 2
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(15)              ; v_readfirstlane_b32 s35, v15
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(3)                     ; s_cmp_gt_u32 s13, 3
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(16)              ; v_readfirstlane_b32 s35, v16
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(4)                     ; s_cmp_gt_u32 s13, 4
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(17)              ; v_readfirstlane_b32 s35, v17
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(5)                     ; s_cmp_gt_u32 s13, 5
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(18)              ; v_readfirstlane_b32 s35, v18
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(6)                     ; s_cmp_gt_u32 s13, 6
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP1      VOP1_READFIRSTLANE_B32, 35, V(19)              ; v_readfirstlane_b32 s35, v19
    S_SOP2      SOP2_ADD_U32, 37, 37, 35                       ; s_add_u32 s37, s37, s35
    S_SOPC      SOPC_CMP_GT_U32, 13, IK(7)                     ; s_cmp_gt_u32 s13, 7
    S_SOP2      SOP2_CSELECT_B32, 35, 35, IK(0)                ; s_cselect_b32 s35, s35, 0
    S_SOP2      SOP2_ADD_U32, 36, 36, 35                       ; s_add_u32 s36, s36, s35
    V_VOP2      VOP2_ADD_NC_U32, 6, 36, 6                      ; v_add_nc_u32_e32 v6, s36, v6
    V_VOP2      VOP2_ADD_NC_U32, 6, 27, 6                      ; v_add_nc_u32_e32 v6, s27, v6
    S_SOP2      SOP2_ADD_U32, 27, 27, 37                       ; s_add_u32 s27, s27, s37
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 39, 38                  ; s_and_saveexec_b32 s39, s38
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(4), 6                  ; v_lshlrev_b32_e32 v6, 4, v6
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 3                 ; v_lshlrev_b32_e32 v10, 2, v3
    V_VOP2      VOP2_ADD_NC_U32, 11, IK(1), 10                 ; v_add_nc_u32_e32 v11, 1, v10
    V_VOP2      VOP2_ADD_NC_U32, 12, IK(2), 10                 ; v_add_nc_u32_e32 v12, 2, v10
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(3), 10                 ; v_add_nc_u32_e32 v13, 3, v10
    G_STOREX    GLOBAL_STORE_DWORD, 6, 10, 8, 4                ; global_store_dword v6, v10, s[8:9] offset:4
    G_STOREX    GLOBAL_STORE_DWORD, 6, 11, 8, 8                ; global_store_dword v6, v11, s[8:9] offset:8
    G_STOREX    GLOBAL_STORE_DWORD, 6, 12, 8, 12               ; global_store_dword v6, v12, s[8:9] offset:12
    G_STOREX    GLOBAL_STORE_DWORD, 6, 13, 8, 16               ; global_store_dword v6, v13, s[8:9] offset:16
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 39                    ; s_mov_b32 exec_lo, s39
    S_SOP2      SOP2_ADD_U32, 16, 16, LIT                      ; s_add_u32 s16, s16, 0x100
    dd          0x00000100
    S_SOPC      SOPC_CMP_LT_U32, 16, 12                        ; s_cmp_lt_u32 s16, s12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .cp                         ; s_cbranch_scc1 .Lcp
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
