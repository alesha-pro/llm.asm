; prefetch_kernel.inc - RDNA2 (gfx1032).
;   read bytes [0, n) of a buffer and drop them: pulls them into L2 / the Infinity Cache.
;   16 KB per group of 256. kernarg +0 buffer, +8 u32 n
; Generated from prefetch_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_prefetch_kd, amd_prefetch_code, 16, 0, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_prefetch_code:
    S_LOAD      SMEM_LOAD_DWORDX2, 4, 0, 0x0                   ; s_load_dwordx2 s[4:5], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 6, 0, 0x8                     ; s_load_dword s6, s[0:1], 0x8
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(11), 1                 ; v_lshlrev_b32_e32 v1, 11, v1
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    V_VOP3      VOP3_LSHL_OR_B32, 1, V(2), IK(4), V(1), 0x0, 0x0 ; v_lshl_or_b32 v1, v2, 4, v1
    S_SOP2      SOP2_LSHL_B32, 7, 2, IK(14)                    ; s_lshl_b32 s7, s2, 14
    V_VOP2      VOP2_ADD_NC_U32, 1, 7, 1                       ; v_add_nc_u32_e32 v1, s7, v1
    S_SOP1      SOP1_MOV_B32, 8, R_EXEC_LO                     ; s_mov_b32 s8, exec_lo
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 2, IK(0), 1                   ; v_add_nc_u32_e32 v2, 0, v1
    V_VOPC      VOPC_GT_U32, 6, 2                              ; v_cmp_gt_u32_e32 vcc_lo, s6, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 8, R_VCC_LO           ; s_and_b32 exec_lo, s8, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 4, 2, 4, 0                ; global_load_dwordx4 v[4:7], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x200, v1
    dd          0x00000200
    V_VOPC      VOPC_GT_U32, 6, 2                              ; v_cmp_gt_u32_e32 vcc_lo, s6, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 8, R_VCC_LO           ; s_and_b32 exec_lo, s8, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0                ; global_load_dwordx4 v[8:11], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x400, v1
    dd          0x00000400
    V_VOPC      VOPC_GT_U32, 6, 2                              ; v_cmp_gt_u32_e32 vcc_lo, s6, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 8, R_VCC_LO           ; s_and_b32 exec_lo, s8, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 4, 0               ; global_load_dwordx4 v[12:15], v2, s[4:5]
    V_VOP2      VOP2_ADD_NC_U32, 2, LIT, 1                     ; v_add_nc_u32_e32 v2, 0x600, v1
    dd          0x00000600
    V_VOPC      VOPC_GT_U32, 6, 2                              ; v_cmp_gt_u32_e32 vcc_lo, s6, v2
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, 8, R_VCC_LO           ; s_and_b32 exec_lo, s8, vcc_lo
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 4, 0               ; global_load_dwordx4 v[16:19], v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    S_ENDPGM                                                   ; s_endpgm
amd_prefetch_code_end:
    S_CODE_END_PAD
amd_prefetch_end:
%define AMD_PREFETCH_SIZE (amd_prefetch_end - amd_prefetch_kd)
