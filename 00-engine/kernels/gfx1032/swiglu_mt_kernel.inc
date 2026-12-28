; swiglu_mt_kernel.inc - RDNA2 (gfx1032).
;   2D multi-token SwiGLU (grid_y = ntok, s3 = token index).
;   kernarg (32 B): +0 in (gate|up), +8 out, +16 n (u32), +20 in_tstr, +24 out_tstr.
; Generated from swiglu_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_swiglu_mt_kd, amd_swiglu_mt_code, 32, 0, RSRC1_GFX10(8), RSRC2_KARG_TGIDXY
amd_swiglu_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 8, 0, 0x10                  ; s_load_dwordx4 s[8:11], s[0:1], 0x10
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 12, 3, 9                         ; s_mul_i32 s12, s3, s9
    S_SOP2      SOP2_ADD_U32, 4, 4, 12                         ; s_add_u32 s4, s4, s12
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_MUL_I32, 12, 3, 10                        ; s_mul_i32 s12, s3, s10
    S_SOP2      SOP2_ADD_U32, 6, 6, 12                         ; s_add_u32 s6, s6, s12
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_LSHL_B32, 9, 2, IK(8)                     ; s_lshl_b32 s9, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 1, 9, 0                       ; v_add_nc_u32_e32 v1, s9, v0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 1                  ; v_lshlrev_b32_e32 v1, 2, v1
    S_SOP2      SOP2_LSHL_B32, 10, 8, IK(2)                    ; s_lshl_b32 s10, s8, 2
    V_VOP2      VOP2_ADD_NC_U32, 2, 10, 1                      ; v_add_nc_u32_e32 v2, s10, v1
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 2, 4, 0                  ; global_load_dword v4, v2, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 5, LIT, 3                        ; v_mul_f32_e32 v5, 0xbfb8aa3b, v3
    dd          0xBFB8AA3B
    V_VOP1      VOP1_EXP_F32, 5, V(5)                          ; v_exp_f32_e32 v5, v5
    V_VOP2      VOP2_ADD_F32, 5, 242, 5                        ; v_add_f32_e32 v5, 1.0, v5
    V_VOP1      VOP1_RCP_F32, 5, V(5)                          ; v_rcp_f32_e32 v5, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 4                       ; v_mul_f32_e32 v3, v3, v4
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                       ; v_mul_f32_e32 v3, v3, v5
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 6, 0                 ; global_store_dword v1, v3, s[6:7]
    S_ENDPGM                                                   ; s_endpgm
amd_swiglu_mt_code_end:
    S_CODE_END_PAD
amd_swiglu_mt_end:
%define AMD_SWIGLU_MT_SIZE (amd_swiglu_mt_end - amd_swiglu_mt_kd)
