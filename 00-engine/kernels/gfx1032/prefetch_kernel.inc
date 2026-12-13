; prefetch_kernel.inc - RDNA2 (gfx1032).
;   read bytes [0, n_k) of up to 4 buffers and drop them: pulls into L2 / Infinity Cache.
;   16 KB per group of 256. kernarg +0..+24 ptr0..ptr3, +32 g0, +36 g1, +40 g2 (cumulative
;   group counts), +44 n0, +48 n1, +52 n2, +56 n3
; Generated from prefetch_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_prefetch_kd, amd_prefetch_code, 64, 0, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_prefetch_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(11), 1                 ; v_lshlrev_b32_e32 v1, 11, v1
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    V_VOP3      VOP3_LSHL_OR_B32, 1, V(2), IK(4), V(1), 0x0, 0x0 ; v_lshl_or_b32 v1, v2, 4, v1
    S_SOP1      SOP1_MOV_B32, 22, R_EXEC_LO                    ; s_mov_b32 s22, exec_lo
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, 20, 2                            ; s_mov_b32 s20, s2
    S_SOP1      SOP1_MOV_B32, 21, 15                           ; s_mov_b32 s21, s15
    S_SOPC      SOPC_CMP_LT_U32, 2, 12                         ; s_cmp_lt_u32 s2, s12
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 4, 6                             ; s_mov_b64 s[4:5], s[6:7]
    S_SOP2      SOP2_SUB_U32, 20, 2, 12                        ; s_sub_u32 s20, s2, s12
    S_SOP1      SOP1_MOV_B32, 21, 16                           ; s_mov_b32 s21, s16
    S_SOPC      SOPC_CMP_LT_U32, 2, 13                         ; s_cmp_lt_u32 s2, s13
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 4, 8                             ; s_mov_b64 s[4:5], s[8:9]
    S_SOP2      SOP2_SUB_U32, 20, 2, 13                        ; s_sub_u32 s20, s2, s13
    S_SOP1      SOP1_MOV_B32, 21, 17                           ; s_mov_b32 s21, s17
    S_SOPC      SOPC_CMP_LT_U32, 2, 14                         ; s_cmp_lt_u32 s2, s14
    S_CBRANCH   SOPP_CBRANCH_SCC1, .go                         ; s_cbranch_scc1 .Lgo
    S_SOP1      SOP1_MOV_B64, 4, 10                            ; s_mov_b64 s[4:5], s[10:11]
    S_SOP2      SOP2_SUB_U32, 20, 2, 14                        ; s_sub_u32 s20, s2, s14
    S_SOP1      SOP1_MOV_B32, 21, 18                           ; s_mov_b32 s21, s18
.go:
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(14)                  ; s_lshl_b32 s20, s20, 14
    V_VOP2      VOP2_ADD_NC_U32, 1, 20, 1                      ; v_add_nc_u32_e32 v1, s20, v1
    V_VOP2      VOP2_ADD_NC_U32, 2, IK(0), 1                   ; v_add_nc_u32_e32 v2, 0, v1
    V_VOPC      VOPC_GT_U32, 21, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s21, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 4, 2, 4, 0                ; global_load_dwordx4 v[4:7], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x200, v1
    dd          0x00000200
    V_VOPC      VOPC_GT_U32, 21, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s21, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0                ; global_load_dwordx4 v[8:11], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x400, v1
    dd          0x00000400
    V_VOPC      VOPC_GT_U32, 21, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s21, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 4, 0               ; global_load_dwordx4 v[12:15], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x600, v1
    dd          0x00000600
    V_VOPC      VOPC_GT_U32, 21, 2                             ; v_cmp_gt_u32_e32 vcc_lo, s21, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 22, R_VCC_LO          ; s_and_b32 exec_lo, s22, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 4, 0               ; global_load_dwordx4 v[16:19], v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    S_ENDPGM                                                   ; s_endpgm
amd_prefetch_code_end:
    S_CODE_END_PAD
amd_prefetch_end:
%define AMD_PREFETCH_SIZE (amd_prefetch_end - amd_prefetch_kd)
