; embed_kernel.inc - token embedding row from a Q8_0-SoA matrix. RDNA2 (gfx1032).
;   kernarg +0 Wq, +8 Wd (see gemv_q8_kernel.inc), +16 P (step params: +0 u32 token),
;           +24 x (f32[K] out), +32 u32 K
; Launch: grid K, workgroup 256. x[i] = f16 d[tok][i/32] * i8 q[tok][i].
; Generated from embed_kernel.s by the s2inc translator; verify_isa.sh checks the bytes.

AMD_KD amd_embed_kd, amd_embed_code, 36, 0, RSRC1_GFX10(8), RSRC2_KARG_TGIDX
amd_embed_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0                      ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORD, 12, 0, 32                      ; s_load_dword s12, s[0:1], 0x20
    S_SOP2      SOP2_LSHL_B32, 13, 2, IK(8)                     ; s_lshl_b32 s13, s2, 8
    V_VOP2      VOP2_ADD_NC_U32, 1, 13, 0                       ; v_add_nc_u32 v1, s13, v0
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_LOAD      SMEM_LOAD_DWORD, 14, 8, 0                       ; s_load_dword s14, s[8:9], 0x0
    S_WAIT_LGKM0                                                ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 15, 14, 12                        ; s_mul_i32 s15, s14, s12
    S_SOP2      SOP2_ADD_U32, 4, 4, 15                          ; s_add_u32 s4, s4, s15
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                      ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_LSHR_B32, 16, 12, IK(4)                    ; s_lshr_b32 s16, s12, 4
    S_SOP2      SOP2_MUL_I32, 15, 14, 16                        ; s_mul_i32 s15, s14, s16
    S_SOP2      SOP2_ADD_U32, 6, 6, 15                          ; s_add_u32 s6, s6, s15
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                      ; s_addc_u32 s7, s7, 0
    G_LOADX     GLOBAL_LOAD_SBYTE, 2, 1, 4, 0                   ; global_load_sbyte v2, v1, s[4:5]
    V_VOP2      VOP2_LSHRREV_B32, 3, IK(5), 1                   ; v_lshrrev_b32 v3, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(1), 3                   ; v_lshlrev_b32 v3, 1, v3
    G_LOADX     GLOBAL_LOAD_USHORT, 4, 3, 6, 0                  ; global_load_ushort v4, v3, s[6:7]
    S_WAIT_VM0                                                  ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_I32, 2, V(2)                       ; v_cvt_f32_i32 v2, v2
    V_VOP1      VOP1_CVT_F32_F16, 4, V(4)                       ; v_cvt_f32_f16 v4, v4
    V_VOP2      VOP2_MUL_F32, 2, V(2), 4                        ; v_mul_f32 v2, v2, v4
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 1                   ; v_lshlrev_b32 v1, 2, v1
    G_STOREX    GLOBAL_STORE_DWORD, 1, 2, 10, 0                 ; global_store_dword v1, v2, s[10:11]
    S_ENDPGM                                                    ; s_endpgm
amd_embed_code_end:
    S_CODE_END_PAD
amd_embed_end:
%define AMD_EMBED_SIZE (amd_embed_end - amd_embed_kd)
