; rmsrows_kernel.inc - RDNA2 (gfx1032).
;   RMSNorm of one row per 128-thread workgroup: out = x * rsqrt(mean(x^2) + eps) * w
;   (* sigmoid(z) when flags & 1). Row r = workgroup id; n % 128 == 0.
;   kernarg +0 x, +8 w, +16 out, +24 z, +32 u32 n, +36 f32 eps, +40 u32 x_stride,
;           +44 u32 w_stride, +48 u32 out_stride, +52 u32 z_stride, +56 u32 flags (strides in floats)
; Generated from rmsrows_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_rmsrows_kd, amd_rmsrows_code, 60, 16, RSRC1_GFX10(12), RSRC2_KARG_TGIDX
amd_rmsrows_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 20, 2, 14                        ; s_mul_i32 s20, s2, s14
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 4, 4, 20                         ; s_add_u32 s4, s4, s20
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 15                        ; s_mul_i32 s20, s2, s15
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 6, 6, 20                         ; s_add_u32 s6, s6, s20
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 16                        ; s_mul_i32 s20, s2, s16
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 8, 8, 20                         ; s_add_u32 s8, s8, s20
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_MUL_I32, 20, 2, 17                        ; s_mul_i32 s20, s2, s17
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(2)                   ; s_lshl_b32 s20, s20, 2
    S_SOP2      SOP2_ADD_U32, 10, 10, 20                       ; s_add_u32 s10, s10, s20
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHR_B32, 21, 12, IK(7)                   ; s_lshr_b32 s21, s12, 7
    S_SOP1      SOP1_MOV_B32, 22, 21                           ; s_mov_b32 s22, s21
    S_SOP2      SOP2_AND_B32, 24, 21, IK(3)                    ; s_and_b32 s24, s21, 3
    S_SOPC      SOPC_CMP_EQ_U32, 24, IK(0)                     ; s_cmp_eq_u32 s24, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .sq                         ; s_cbranch_scc0 .Lsq
.sq4:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 4, 512                ; global_load_dword v6, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 4, 1024               ; global_load_dword v7, v1, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 1, 4, 1536               ; global_load_dword v8, v1, s[4:5] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(3), 3                      ; v_fmac_f32_e32 v2, v3, v3
    V_VOP2      VOP2_FMAC_F32, 2, V(6), 6                      ; v_fmac_f32_e32 v2, v6, v6
    V_VOP2      VOP2_FMAC_F32, 2, V(7), 7                      ; v_fmac_f32_e32 v2, v7, v7
    V_VOP2      VOP2_FMAC_F32, 2, V(8), 8                      ; v_fmac_f32_e32 v2, v8, v8
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x800, v1
    dd          0x00000800
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(4)                    ; s_sub_u32 s22, s22, 4
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sq4                        ; s_cbranch_scc1 .Lsq4
    S_CBRANCH   SOPP_BRANCH, .sqdone                           ; s_branch .Lsqdone
.sq:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 2, V(3), 3                      ; v_fmac_f32_e32 v2, v3, v3
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x200, v1
    dd          0x00000200
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(1)                    ; s_sub_u32 s22, s22, 1
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sq                         ; s_cbranch_scc1 .Lsq
.sqdone:
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x401f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x201f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x101f             ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x81f              ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    DS_OP       DS_SWIZZLE_B32, 3, 2, 0, 0, 0x41f              ; ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 2, V(2), 3                       ; v_add_f32_e32 v2, v2, v3
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(5), 0                  ; v_lshrrev_b32_e32 v4, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 4                  ; v_lshlrev_b32_e32 v4, 2, v4
    DS_OP       DS_WRITE_B32, 0, 4, 2, 0, 0x0                  ; ds_write_b32 v4, v2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 4, IK(0)                         ; v_mov_b32_e32 v4, 0
    DS_OP       DS_READ_B128, 5, 4, 0, 0, 0x0                  ; ds_read_b128 v[5:8], v4
    V_VOP1      VOP1_CVT_F32_U32, 9, 12                        ; v_cvt_f32_u32_e32 v9, s12
    V_VOP1      VOP1_RCP_F32, 9, V(9)                          ; v_rcp_f32_e32 v9, v9
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 5, V(5), 6                       ; v_add_f32_e32 v5, v5, v6
    V_VOP2      VOP2_ADD_F32, 5, V(7), 5                       ; v_add_f32_e32 v5, v7, v5
    V_VOP2      VOP2_ADD_F32, 5, V(8), 5                       ; v_add_f32_e32 v5, v8, v5
    V_VOP2      VOP2_MUL_F32, 5, V(5), 9                       ; v_mul_f32_e32 v5, v5, v9
    V_VOP2      VOP2_ADD_F32, 5, 13, 5                         ; v_add_f32_e32 v5, s13, v5
    V_VOP1      VOP1_RSQ_F32, 5, V(5)                          ; v_rsq_f32_e32 v5, v5
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    S_SOP1      SOP1_MOV_B32, 22, 21                           ; s_mov_b32 s22, s21
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(0)                    ; s_bitcmp1_b32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                        ; s_cbranch_scc1 .Lout
    S_SOPC      SOPC_CMP_EQ_U32, 24, IK(0)                     ; s_cmp_eq_u32 s24, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .out                        ; s_cbranch_scc0 .Lout
.out4:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 4, 1, 4, 512                ; global_load_dword v4, v1, s[4:5] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 4, 1024               ; global_load_dword v7, v1, s[4:5] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 1, 4, 1536               ; global_load_dword v8, v1, s[4:5] offset:1536
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 6, 0                  ; global_load_dword v6, v1, s[6:7]
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 1, 6, 512                ; global_load_dword v9, v1, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 1, 6, 1024              ; global_load_dword v10, v1, s[6:7] offset:1024
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 1, 6, 1536              ; global_load_dword v11, v1, s[6:7] offset:1536
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                       ; v_mul_f32_e32 v3, v3, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 6                       ; v_mul_f32_e32 v3, v3, v6
    V_VOP2      VOP2_MUL_F32, 4, V(4), 5                       ; v_mul_f32_e32 v4, v4, v5
    V_VOP2      VOP2_MUL_F32, 4, V(4), 9                       ; v_mul_f32_e32 v4, v4, v9
    V_VOP2      VOP2_MUL_F32, 7, V(7), 5                       ; v_mul_f32_e32 v7, v7, v5
    V_VOP2      VOP2_MUL_F32, 7, V(7), 10                      ; v_mul_f32_e32 v7, v7, v10
    V_VOP2      VOP2_MUL_F32, 8, V(8), 5                       ; v_mul_f32_e32 v8, v8, v5
    V_VOP2      VOP2_MUL_F32, 8, V(8), 11                      ; v_mul_f32_e32 v8, v8, v11
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 8, 0                 ; global_store_dword v1, v3, s[8:9]
    G_STOREX    GLOBAL_STORE_DWORD, 1, 4, 8, 512               ; global_store_dword v1, v4, s[8:9] offset:512
    G_STOREX    GLOBAL_STORE_DWORD, 1, 7, 8, 1024              ; global_store_dword v1, v7, s[8:9] offset:1024
    G_STOREX    GLOBAL_STORE_DWORD, 1, 8, 8, 1536              ; global_store_dword v1, v8, s[8:9] offset:1536
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x800, v1
    dd          0x00000800
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(4)                    ; s_sub_u32 s22, s22, 4
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out4                       ; s_cbranch_scc1 .Lout4
    S_ENDPGM                                                   ; s_endpgm
.out:
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORD, 6, 1, 6, 0                  ; global_load_dword v6, v1, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 3, V(3), 5                       ; v_mul_f32_e32 v3, v3, v5
    V_VOP2      VOP2_MUL_F32, 3, V(3), 6                       ; v_mul_f32_e32 v3, v3, v6
    S_SOPC      SOPC_BITCMP1_B32, 18, IK(0)                    ; s_bitcmp1_b32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC0, .nogate                     ; s_cbranch_scc0 .Lnogate
    G_LOADX     GLOBAL_LOAD_DWORD, 7, 1, 10, 0                 ; global_load_dword v7, v1, s[10:11]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_MUL_F32, 7, 23, 7                         ; v_mul_f32_e32 v7, s23, v7
    V_VOP1      VOP1_EXP_F32, 7, V(7)                          ; v_exp_f32_e32 v7, v7
    V_VOP2      VOP2_ADD_F32, 7, 242, 7                        ; v_add_f32_e32 v7, 1.0, v7
    V_VOP1      VOP1_RCP_F32, 7, V(7)                          ; v_rcp_f32_e32 v7, v7
    V_VOP2      VOP2_MUL_F32, 3, V(3), 7                       ; v_mul_f32_e32 v3, v3, v7
.nogate:
    G_STOREX    GLOBAL_STORE_DWORD, 1, 3, 8, 0                 ; global_store_dword v1, v3, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 1, LIT, 1                     ; v_add_nc_u32_e32 v1, 0x200, v1
    dd          0x00000200
    S_SOP2      SOP2_SUB_U32, 22, 22, IK(1)                    ; s_sub_u32 s22, s22, 1
    S_SOPC      SOPC_CMP_LG_U32, 22, IK(0)                     ; s_cmp_lg_u32 s22, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .out                        ; s_cbranch_scc1 .Lout
    S_ENDPGM                                                   ; s_endpgm
amd_rmsrows_code_end:
    S_CODE_END_PAD
amd_rmsrows_end:
%define AMD_RMSROWS_SIZE (amd_rmsrows_end - amd_rmsrows_kd)
