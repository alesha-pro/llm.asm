; gemv_f16_kernel.inc - RDNA2 (gfx1032).
;   y[r] (+)= W[r] . x with f16 row-major W [N][K]; one wave per row, 8 rows per
;   256-thread workgroup (grid ceil(N/8)*256). K % 128 == 0, any N.
;   kernarg +0 W, +8 x, +16 y, +24 u32 N, +28 u32 K, +32 u32 acc
; Generated from gemv_f16_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_f16_kd, amd_gemv_f16_code, 36, 0, RSRC1_GFX10(24), RSRC2_KARG_TGIDX
amd_gemv_f16_code:
    S_LOAD      SMEM_LOAD_DWORDX4, 4, 0, 0x0                   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX2, 8, 0, 0x10                  ; s_load_dwordx2 s[8:9], s[0:1], 0x10
    S_LOAD      SMEM_LOAD_DWORDX2, 10, 0, 0x18                 ; s_load_dwordx2 s[10:11], s[0:1], 0x18
    S_LOAD      SMEM_LOAD_DWORD, 12, 0, 0x20                   ; s_load_dword s12, s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 13, V(1)               ; v_readfirstlane_b32 s13, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 14, 2, IK(3)                    ; s_lshl_b32 s14, s2, 3
    S_SOP2      SOP2_ADD_U32, 13, 14, 13                       ; s_add_u32 s13, s14, s13
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_GE_U32, 13, 10                        ; s_cmp_ge_u32 s13, s10
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP2      SOP2_MUL_I32, 14, 13, 11                       ; s_mul_i32 s14, s13, s11
    S_SOP2      SOP2_LSHL_B32, 14, 14, IK(1)                   ; s_lshl_b32 s14, s14, 1
    S_SOP2      SOP2_ADD_U32, 4, 4, 14                         ; s_add_u32 s4, s4, s14
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(3), 1                  ; v_lshlrev_b32_e32 v2, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    S_SOP2      SOP2_LSHR_B32, 15, 11, IK(7)                   ; s_lshr_b32 s15, s11, 7
    S_SOPK      SOPK_MOVK_I32, 16, 0x100                       ; s_movk_i32 s16, 0x100
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX2, 12, 2, 4, 0               ; global_load_dwordx2 v[12:13], v2, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 3, 6, 0               ; global_load_dwordx4 v[16:19], v3, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 8, V(12)                     ; v_cvt_f32_f16_e32 v8, v12
    V_VOP2      VOP2_LSHRREV_B32, 12, IK(16), 12               ; v_lshrrev_b32_e32 v12, 16, v12
    V_VOP1      VOP1_CVT_F32_F16, 9, V(12)                     ; v_cvt_f32_f16_e32 v9, v12
    V_VOP1      VOP1_CVT_F32_F16, 10, V(13)                    ; v_cvt_f32_f16_e32 v10, v13
    V_VOP2      VOP2_LSHRREV_B32, 13, IK(16), 13               ; v_lshrrev_b32_e32 v13, 16, v13
    V_VOP1      VOP1_CVT_F32_F16, 11, V(13)                    ; v_cvt_f32_f16_e32 v11, v13
    V_VOP2      VOP2_FMAC_F32, 4, V(8), 16                     ; v_fmac_f32_e32 v4, v8, v16
    V_VOP2      VOP2_FMAC_F32, 4, V(9), 17                     ; v_fmac_f32_e32 v4, v9, v17
    V_VOP2      VOP2_FMAC_F32, 4, V(10), 18                    ; v_fmac_f32_e32 v4, v10, v18
    V_VOP2      VOP2_FMAC_F32, 4, V(11), 19                    ; v_fmac_f32_e32 v4, v11, v19
    V_VOP2      VOP2_ADD_NC_U32, 2, 16, 2                      ; v_add_nc_u32_e32 v2, s16, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, LIT, 3                     ; v_add_nc_u32_e32 v3, 0x200, v3
    dd          0x00000200
    S_SOP2      SOP2_SUB_U32, 15, 15, IK(1)                    ; s_sub_u32 s15, s15, 1
    S_SOPC      SOPC_CMP_LG_U32, 15, IK(0)                     ; s_cmp_lg_u32 s15, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x401f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x201f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x101f             ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x81f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    DS_OP       DS_SWIZZLE_B32, 5, 4, 0, 0, 0x41f              ; ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    S_SOP2      SOP2_LSHL_B32, 14, 13, IK(2)                   ; s_lshl_b32 s14, s13, 2
    V_VOP1      VOP1_MOV_B32, 2, 14                            ; v_mov_b32_e32 v2, s14
    S_SOPC      SOPC_CMP_EQ_U32, 12, IK(0)                     ; s_cmp_eq_u32 s12, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .store                      ; s_cbranch_scc1 .Lstore
    G_LOADX     GLOBAL_LOAD_DWORD, 5, 2, 8, 0                  ; global_load_dword v5, v2, s[8:9]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 4, V(4), 5                       ; v_add_f32_e32 v4, v4, v5
.store:
    G_STOREX    GLOBAL_STORE_DWORD, 2, 4, 8, 0                 ; global_store_dword v2, v4, s[8:9]
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_f16_code_end:
    S_CODE_END_PAD
amd_gemv_f16_end:
%define AMD_GEMV_F16_SIZE (amd_gemv_f16_end - amd_gemv_f16_kd)
