; copy_mt_kernel.inc - RDNA2 (gfx1032).
;   2D multi-token dword copy (grid_y = ntok, s3 = token index).
;   kernarg (24 B): +0 src, +8 dst, +16 src_tstr (u32), +20 dst_tstr (u32).
; Generated from copy_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_copy_mt_kd, amd_copy_mt_code, 24, 0, RSRC1_GFX10(4), RSRC2_KARG_TGIDXY
amd_copy_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 10, 3, 8                         ; s_mul_i32 s10, s3, s8
    S_SOP2      SOP2_ADD_U32, 4, 4, 10                         ; s_add_u32 s4, s4, s10
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_MUL_I32, 10, 3, 9                         ; s_mul_i32 s10, s3, s9
    S_SOP2      SOP2_ADD_U32, 6, 6, 10                         ; s_add_u32 s6, s6, s10
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_LSHL_B32, 8, 2, IK(8)                     ; s_lshl_b32 s8, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 0, 8, 0                       ; v_add_nc_u32_e32 v0, s8, v0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 0                  ; v_lshlrev_b32_e32 v2, 2, v0
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 2, 4, 0                  ; global_load_dword v3, v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    G_STOREX    GLOBAL_STORE_DWORD, 2, 3, 6, 0                 ; global_store_dword v2, v3, s[6:7]
    S_ENDPGM                                                   ; s_endpgm
amd_copy_mt_code_end:
    S_CODE_END_PAD
amd_copy_mt_end:
%define AMD_COPY_MT_SIZE (amd_copy_mt_end - amd_copy_mt_kd)
