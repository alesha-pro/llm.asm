; gemm_q5k_wmma_kernel.inc - RDNA3 (gfx1100) Matrix Core (WMMA) kernel.
;     tools/gen_wmma.py q5k
;   // doc: RDNA3 64x64 8-wave K=256-coalesced software-pipelined repacked Q5_K GEMM.
;   Contiguous repacked W layout: [Q (NK/2) | QH (NK/8) | S (NK/16) | D (NK/64)].
;   Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.
;   Launch: wg=256, lds=24832, grid = (((N + 63) >> 6) << m_shift) * 256.
;   Kernarg (48 B): +0 W0, +8 x, +16 y, +24 K, +28 N, +32 ntok, +36 m_shift,
;                   +40 x_stride, +44 y_stride.
; Generated from gemm_q5k_wmma_kernel.s by tools/gen_wmma.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemm_q5k_wmma_kd, amd_gemm_q5k_wmma_code, 48, 24832, RSRC1_GFX11(96), RSRC2_KARG_TGIDX
amd_gemm_q5k_wmma_code:
    S_LOAD      SMEM_LOAD_B256, 4, 0, 0x0                        ; s_load_b256 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_B128, 12, 0, 0x20                      ; s_load_b128 s[12:15], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                    ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 21, V(1)                 ; v_readfirstlane_b32 s21, v1
    S_SOP2      SOP2_LSHR_B32, 22, 21, IK(2)                     ; s_lshr_b32 s22, s21, 2
    S_SOP2      SOP2_AND_B32, 23, 21, IK(3)                      ; s_and_b32 s23, s21, 3
    V_VOP2      VOP2_AND_B32, 1, IK(15), 0                       ; v_and_b32_e32 v1, 15, v0
    V_VOP3      VOP3_BFE_U32, 2, V(0), IK(4), IK(1), 0x0, 0x0    ; v_bfe_u32 v2, v0, 4, 1
    V_VOP2      VOP2_LSHRREV_B32, 30, IK(2), 0                   ; v_lshrrev_b32_e32 v30, 2, v0
    V_VOP2      VOP2_AND_B32, 13, IK(3), 0                       ; v_and_b32_e32 v13, 3, v0
    V_VOP1      VOP1_MOV_B32, 56, IK(0)                          ; v_mov_b32_e32 v56, 0
    V_VOP1      VOP1_MOV_B32, 57, IK(0)                          ; v_mov_b32_e32 v57, 0
    V_VOP1      VOP1_MOV_B32, 58, IK(0)                          ; v_mov_b32_e32 v58, 0
    V_VOP1      VOP1_MOV_B32, 59, IK(0)                          ; v_mov_b32_e32 v59, 0
    V_VOP1      VOP1_MOV_B32, 60, IK(0)                          ; v_mov_b32_e32 v60, 0
    V_VOP1      VOP1_MOV_B32, 61, IK(0)                          ; v_mov_b32_e32 v61, 0
    V_VOP1      VOP1_MOV_B32, 62, IK(0)                          ; v_mov_b32_e32 v62, 0
    V_VOP1      VOP1_MOV_B32, 63, IK(0)                          ; v_mov_b32_e32 v63, 0
    V_VOP1      VOP1_MOV_B32, 64, IK(0)                          ; v_mov_b32_e32 v64, 0
    V_VOP1      VOP1_MOV_B32, 65, IK(0)                          ; v_mov_b32_e32 v65, 0
    V_VOP1      VOP1_MOV_B32, 66, IK(0)                          ; v_mov_b32_e32 v66, 0
    V_VOP1      VOP1_MOV_B32, 67, IK(0)                          ; v_mov_b32_e32 v67, 0
    V_VOP1      VOP1_MOV_B32, 68, IK(0)                          ; v_mov_b32_e32 v68, 0
    V_VOP1      VOP1_MOV_B32, 69, IK(0)                          ; v_mov_b32_e32 v69, 0
    V_VOP1      VOP1_MOV_B32, 70, IK(0)                          ; v_mov_b32_e32 v70, 0
    V_VOP1      VOP1_MOV_B32, 71, IK(0)                          ; v_mov_b32_e32 v71, 0
    S_SOPK      SOPK_MOVK_I32, 38, 0x50                          ; s_movk_i32 s38, 0x50
    V_VOP2      VOP2_MUL_U32_U24, 6, 38, 30                      ; v_mul_u32_u24_e32 v6, s38, v30
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(4), 13                  ; v_lshlrev_b32_e32 v14, 4, v13
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 14                     ; v_add_nc_u32_e32 v6, v6, v14
    S_SOPK      SOPK_MOVK_I32, 39, 0x1400                        ; s_movk_i32 s39, 0x1400
    S_SOPK      SOPK_MOVK_I32, 40, 0x110                         ; s_movk_i32 s40, 0x110
    V_VOP2      VOP2_MUL_U32_U24, 7, 40, 30                      ; v_mul_u32_u24_e32 v7, s40, v30
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(6), 13                  ; v_lshlrev_b32_e32 v14, 6, v13
    V_VOP2      VOP2_ADD_NC_U32, 7, V(7), 14                     ; v_add_nc_u32_e32 v7, v7, v14
    V_VOP2      VOP2_ADD_NC_U32, 7, 39, 7                        ; v_add_nc_u32_e32 v7, s39, v7
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(8), 13                   ; v_lshlrev_b32_e32 v8, 8, v13
    V_VOP2      VOP2_LSHLREV_B32, 81, IK(2), 30                  ; v_lshlrev_b32_e32 v81, 2, v30
    V_VOP2      VOP2_ADD_NC_U32, 8, V(8), 81                     ; v_add_nc_u32_e32 v8, v8, v81
    S_SOP2      SOP2_LSHL_B32, 34, 22, IK(5)                     ; s_lshl_b32 s34, s22, 5
    V_VOP2      VOP2_ADD_NC_U32, 9, 34, 1                        ; v_add_nc_u32_e32 v9, s34, v1
    V_VOP2      VOP2_MUL_U32_U24, 9, 38, 9                       ; v_mul_u32_u24_e32 v9, s38, v9
    S_SOP2      SOP2_LSHL_B32, 35, 23, IK(4)                     ; s_lshl_b32 s35, s23, 4
    V_VOP2      VOP2_ADD_NC_U32, 10, 35, 1                       ; v_add_nc_u32_e32 v10, s35, v1
    V_VOP2      VOP2_LSHLREV_B32, 11, IK(2), 10                  ; v_lshlrev_b32_e32 v11, 2, v10
    V_VOP2      VOP2_MUL_U32_U24, 10, 40, 10                     ; v_mul_u32_u24_e32 v10, s40, v10
    V_VOP2      VOP2_ADD_NC_U32, 10, 39, 10                      ; v_add_nc_u32_e32 v10, s39, v10
    S_SOPK      SOPK_MOVK_I32, 41, 0x6000                        ; s_movk_i32 s41, 0x6000
    V_VOP2      VOP2_ADD_NC_U32, 80, 34, 2                       ; v_add_nc_u32_e32 v80, s34, v2
    V_VOP2      VOP2_LSHLREV_B32, 80, IK(2), 80                  ; v_lshlrev_b32_e32 v80, 2, v80
    V_VOP2      VOP2_ADD_NC_U32, 80, 41, 80                      ; v_add_nc_u32_e32 v80, s41, v80
    S_SOP1      SOP1_MOV_B32, 30, LIT                            ; s_mov_b32 s30, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 31, LIT                            ; s_mov_b32 s31, 0x10101010
    dd          0x10101010
    S_SOP1      SOP1_MOV_B32, 32, LIT                            ; s_mov_b32 s32, 0x80000000
    dd          0x80000000
    S_SOPK      SOPK_MOVK_I32, 33, 0x80                          ; s_movk_i32 s33, 0x80
    S_SOP1      SOP1_MOV_B32, 42, LIT                            ; s_mov_b32 s42, 0xcc00cc00
    dd          0xCC00CC00
    S_SOP1      SOP1_MOV_B32, 43, LIT                            ; s_mov_b32 s43, 0x41800000
    dd          0x41800000
    S_SOPK      SOPK_MOVK_I32, 56, 0x400                         ; s_movk_i32 s56, 0x400
    S_SOP1      SOP1_MOV_B32, 62, LIT                            ; s_mov_b32 s62, 0x477fe000
    dd          0x477FE000
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 18, IK(1), 13                     ; s_lshl_b32 s18, 1, s13
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                      ; s_sub_u32 s18, s18, 1
    S_SOP2      SOP2_AND_B32, 19, 2, 18                          ; s_and_b32 s19, s2, s18
    S_SOP2      SOP2_LSHL_B32, 19, 19, IK(6)                     ; s_lshl_b32 s19, s19, 6
    S_SOPC      SOPC_CMP_LT_U32, 19, 12                          ; s_cmp_lt_u32 s19, s12
    S_CBRANCH   SOPP_CBRANCH_SCC0, .done                         ; s_cbranch_scc0 .Ldone
    S_SOP2      SOP2_LSHR_B32, 20, 2, 13                         ; s_lshr_b32 s20, s2, s13
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(6)                     ; s_lshl_b32 s20, s20, 6
    S_SOP2      SOP2_SUB_U32, 27, 11, 20                         ; s_sub_u32 s27, s11, s20
    S_SOP2      SOP2_MIN_U32, 27, 27, IK(64)                     ; s_min_u32 s27, s27, 64
    S_SOP2      SOP2_SUB_U32, 27, 27, IK(1)                      ; s_sub_u32 s27, s27, 1
    S_SOP2      SOP2_SUB_U32, 28, 12, IK(1)                      ; s_sub_u32 s28, s12, 1
    V_VOP2      VOP2_ADD_NC_U32, 14, 19, 30                      ; v_add_nc_u32_e32 v14, s19, v30
    V_VOP2      VOP2_MIN_U32, 14, 28, 14                         ; v_min_u32_e32 v14, s28, v14
    V_VOP3      VOP3_MUL_LO_U32, 3, V(14), 14, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v3, v14, s14
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(5), 13                  ; v_lshlrev_b32_e32 v14, 5, v13
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 14                     ; v_add_nc_u32_e32 v3, v3, v14
    S_SOP2      SOP2_MUL_I32, 24, 11, 10                         ; s_mul_i32 s24, s11, s10
    S_SOP2      SOP2_MUL_HI_U32, 25, 11, 10                      ; s_mul_hi_u32 s25, s11, s10
    S_SOP1      SOP1_MOV_B64, 44, 4                              ; s_mov_b64 s[44:45], s[4:5]
    S_SOP2      SOP2_LSHR_B32, 52, 24, IK(1)                     ; s_lshr_b32 s52, s24, 1
    S_SOP2      SOP2_LSHL_B32, 53, 25, IK(31)                    ; s_lshl_b32 s53, s25, 31
    S_SOP2      SOP2_OR_B32, 52, 52, 53                          ; s_or_b32 s52, s52, s53
    S_SOP2      SOP2_LSHR_B32, 53, 25, IK(1)                     ; s_lshr_b32 s53, s25, 1
    S_SOP2      SOP2_ADD_U32, 46, 44, 52                         ; s_add_u32 s46, s44, s52
    S_SOP2      SOP2_ADDC_U32, 47, 45, 53                        ; s_addc_u32 s47, s45, s53
    S_SOP2      SOP2_LSHR_B32, 52, 24, IK(3)                     ; s_lshr_b32 s52, s24, 3
    S_SOP2      SOP2_LSHL_B32, 53, 25, IK(29)                    ; s_lshl_b32 s53, s25, 29
    S_SOP2      SOP2_OR_B32, 52, 52, 53                          ; s_or_b32 s52, s52, s53
    S_SOP2      SOP2_LSHR_B32, 53, 25, IK(3)                     ; s_lshr_b32 s53, s25, 3
    S_SOP2      SOP2_ADD_U32, 48, 46, 52                         ; s_add_u32 s48, s46, s52
    S_SOP2      SOP2_ADDC_U32, 49, 47, 53                        ; s_addc_u32 s49, s47, s53
    S_SOP2      SOP2_LSHR_B32, 52, 24, IK(4)                     ; s_lshr_b32 s52, s24, 4
    S_SOP2      SOP2_LSHL_B32, 53, 25, IK(28)                    ; s_lshl_b32 s53, s25, 28
    S_SOP2      SOP2_OR_B32, 52, 52, 53                          ; s_or_b32 s52, s52, s53
    S_SOP2      SOP2_LSHR_B32, 53, 25, IK(4)                     ; s_lshr_b32 s53, s25, 4
    S_SOP2      SOP2_ADD_U32, 50, 48, 52                         ; s_add_u32 s50, s48, s52
    S_SOP2      SOP2_ADDC_U32, 51, 49, 53                        ; s_addc_u32 s51, s49, s53
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(1)                     ; s_lshr_b32 s26, s10, 1
    S_SOP2      SOP2_MUL_I32, 52, 20, 26                         ; s_mul_i32 s52, s20, s26
    S_SOP2      SOP2_MUL_HI_U32, 53, 20, 26                      ; s_mul_hi_u32 s53, s20, s26
    S_SOP2      SOP2_ADD_U32, 44, 44, 52                         ; s_add_u32 s44, s44, s52
    S_SOP2      SOP2_ADDC_U32, 45, 45, 53                        ; s_addc_u32 s45, s45, s53
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(3)                     ; s_lshr_b32 s26, s10, 3
    S_SOP2      SOP2_MUL_I32, 52, 20, 26                         ; s_mul_i32 s52, s20, s26
    S_SOP2      SOP2_MUL_HI_U32, 53, 20, 26                      ; s_mul_hi_u32 s53, s20, s26
    S_SOP2      SOP2_ADD_U32, 46, 46, 52                         ; s_add_u32 s46, s46, s52
    S_SOP2      SOP2_ADDC_U32, 47, 47, 53                        ; s_addc_u32 s47, s47, s53
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(4)                     ; s_lshr_b32 s26, s10, 4
    S_SOP2      SOP2_MUL_I32, 52, 20, 26                         ; s_mul_i32 s52, s20, s26
    S_SOP2      SOP2_MUL_HI_U32, 53, 20, 26                      ; s_mul_hi_u32 s53, s20, s26
    S_SOP2      SOP2_ADD_U32, 48, 48, 52                         ; s_add_u32 s48, s48, s52
    S_SOP2      SOP2_ADDC_U32, 49, 49, 53                        ; s_addc_u32 s49, s49, s53
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(6)                     ; s_lshr_b32 s26, s10, 6
    S_SOP2      SOP2_MUL_I32, 52, 20, 26                         ; s_mul_i32 s52, s20, s26
    S_SOP2      SOP2_MUL_HI_U32, 53, 20, 26                      ; s_mul_hi_u32 s53, s20, s26
    S_SOP2      SOP2_ADD_U32, 50, 50, 52                         ; s_add_u32 s50, s50, s52
    S_SOP2      SOP2_ADDC_U32, 51, 51, 53                        ; s_addc_u32 s51, s51, s53
    V_VOP2      VOP2_MIN_U32, 14, 27, 30                         ; v_min_u32_e32 v14, s27, v30
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(1)                     ; s_lshr_b32 s26, s10, 1
    V_VOP3      VOP3_MUL_LO_U32, 4, V(14), 26, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v4, v14, s26
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(4), 13                  ; v_lshlrev_b32_e32 v15, 4, v13
    V_VOP2      VOP2_ADD_NC_U32, 4, V(4), 15                     ; v_add_nc_u32_e32 v4, v4, v15
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(3)                     ; s_lshr_b32 s26, s10, 3
    V_VOP3      VOP3_MUL_LO_U32, 5, V(14), 26, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v5, v14, s26
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(2), 13                  ; v_lshlrev_b32_e32 v15, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 5, V(5), 15                     ; v_add_nc_u32_e32 v5, v5, v15
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(4)                     ; s_lshr_b32 s26, s10, 4
    V_VOP3      VOP3_MUL_LO_U32, 12, V(14), 26, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v12, v14, s26
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(1), 13                  ; v_lshlrev_b32_e32 v15, 1, v13
    V_VOP2      VOP2_ADD_NC_U32, 12, V(12), 15                   ; v_add_nc_u32_e32 v12, v12, v15
    S_SOP2      SOP2_LSHR_B32, 26, 10, IK(6)                     ; s_lshr_b32 s26, s10, 6
    V_VOP3      VOP3_MUL_LO_U32, 84, V(14), 26, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v84, v14, s26
    S_SOP1      SOP1_MOV_B32, 29, IK(0)                          ; s_mov_b32 s29, 0
    S_SOP2      SOP2_LSHR_B32, 54, 10, IK(8)                     ; s_lshr_b32 s54, s10, 8
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    G_LOADX     GLOBAL_LOAD_B128, 24, 4, 44, 0                   ; global_load_b128 v[24:27], v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_B128, 28, 4, 44, 64                  ; global_load_b128 v[28:31], v4, s[44:45] offset:64
    G_LOADX     GLOBAL_LOAD_B32, 82, 5, 46, 0                    ; global_load_b32 v82, v5, s[46:47]
    G_LOADX     GLOBAL_LOAD_B32, 83, 5, 46, 16                   ; global_load_b32 v83, v5, s[46:47] offset:16
    G_LOADX     GLOBAL_LOAD_U16, 85, 12, 48, 0                   ; global_load_u16 v85, v12, s[48:49]
    G_LOADX     GLOBAL_LOAD_U16, 87, 12, 48, 8                   ; global_load_u16 v87, v12, s[48:49] offset:8
    G_LOADX     GLOBAL_LOAD_B32, 86, 84, 50, 0                   ; global_load_b32 v86, v84, s[50:51]
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                        ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, IK(32), 5                    ; v_add_nc_u32_e32 v5, 32, v5
    V_VOP2      VOP2_ADD_NC_U32, 12, IK(16), 12                  ; v_add_nc_u32_e32 v12, 16, v12
    V_VOP2      VOP2_ADD_NC_U32, 84, IK(4), 84                   ; v_add_nc_u32_e32 v84, 4, v84
.loop:
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    V_VOP2      VOP2_AND_B32, 36, 30, 24                         ; v_and_b32_e32 v36, s30, v24
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(4), 82                  ; v_lshlrev_b32_e32 v37, 4, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_AND_B32, 36, 30, 25                         ; v_and_b32_e32 v36, s30, v25
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(3), 82                  ; v_lshlrev_b32_e32 v37, 3, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x0                        ; ds_store_b128 v7, v[32:35]
    V_VOP2      VOP2_AND_B32, 36, 30, 26                         ; v_and_b32_e32 v36, s30, v26
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(2), 82                  ; v_lshlrev_b32_e32 v37, 2, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_AND_B32, 36, 30, 27                         ; v_and_b32_e32 v36, s30, v27
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(1), 82                  ; v_lshlrev_b32_e32 v37, 1, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x10                       ; ds_store_b128 v7, v[32:35] offset:16
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 24                  ; v_lshrrev_b32_e32 v36, 4, v24
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP3      VOP3_AND_OR_B32, 36, V(82), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v82, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 25                  ; v_lshrrev_b32_e32 v36, 4, v25
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(1), 82                  ; v_lshrrev_b32_e32 v37, 1, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x20                       ; ds_store_b128 v7, v[32:35] offset:32
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 26                  ; v_lshrrev_b32_e32 v36, 4, v26
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(2), 82                  ; v_lshrrev_b32_e32 v37, 2, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 27                  ; v_lshrrev_b32_e32 v36, 4, v27
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(3), 82                  ; v_lshrrev_b32_e32 v37, 3, v82
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x30                       ; ds_store_b128 v7, v[32:35] offset:48
    V_VOP1      VOP1_CVT_F32_F16, 36, V(86)                      ; v_cvt_f32_f16_e32 v36, v86
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(16), 86                 ; v_lshrrev_b32_e32 v37, 16, v86
    V_VOP1      VOP1_CVT_F32_F16, 37, V(37)                      ; v_cvt_f32_f16_e32 v37, v37
    V_VOP1      VOP1_CVT_F32_UBYTE0, 38, V(85)                   ; v_cvt_f32_ubyte0_e32 v38, v85
    V_VOP2      VOP2_MUL_F32, 38, V(36), 38                      ; v_mul_f32_e32 v38, v36, v38
    DS_WRITE    DS_WRITE_B32, 8, 38, 0x5800                      ; ds_store_b32 v8, v38 offset:22528
    V_VOP1      VOP1_CVT_F32_UBYTE1, 39, V(85)                   ; v_cvt_f32_ubyte1_e32 v39, v85
    V_VOP2      VOP2_MUL_F32, 39, V(37), 39                      ; v_mul_f32_e32 v39, v37, v39
    V_VOP2      VOP2_XOR_B32, 39, 32, 39                         ; v_xor_b32_e32 v39, s32, v39
    V_VOP2      VOP2_FMAC_F32, 39, 43, 38                        ; v_fmac_f32_e32 v39, s43, v38
    DS_WRITE    DS_WRITE_B32, 8, 39, 0x5c00                      ; ds_store_b32 v8, v39 offset:23552
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 128                  ; global_load_b128 v[16:19], v3, s[6:7] offset:128
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 144                  ; global_load_b128 v[20:23], v3, s[6:7] offset:144
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5800                      ; ds_load_b32 v14, v11 offset:22528
    DS_READ     DS_READ_B32, 15, 11, 0x5c00                      ; ds_load_b32 v15, v11 offset:23552
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 256                  ; global_load_b128 v[16:19], v3, s[6:7] offset:256
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 272                  ; global_load_b128 v[20:23], v3, s[6:7] offset:272
    DS_READ     DS_READ_B128, 40, 10, 0x40                       ; ds_load_b128 v[40:43], v10 offset:64
    DS_READ     DS_READ_B128, 44, 10, 0x50                       ; ds_load_b128 v[44:47], v10 offset:80
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5900                      ; ds_load_b32 v14, v11 offset:22784
    DS_READ     DS_READ_B32, 15, 11, 0x5d00                      ; ds_load_b32 v15, v11 offset:23808
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x60                       ; ds_load_b128 v[40:43], v10 offset:96
    DS_READ     DS_READ_B128, 44, 10, 0x70                       ; ds_load_b128 v[44:47], v10 offset:112
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 384                  ; global_load_b128 v[16:19], v3, s[6:7] offset:384
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 400                  ; global_load_b128 v[20:23], v3, s[6:7] offset:400
    DS_READ     DS_READ_B128, 40, 10, 0x80                       ; ds_load_b128 v[40:43], v10 offset:128
    DS_READ     DS_READ_B128, 44, 10, 0x90                       ; ds_load_b128 v[44:47], v10 offset:144
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5a00                      ; ds_load_b32 v14, v11 offset:23040
    DS_READ     DS_READ_B32, 15, 11, 0x5e00                      ; ds_load_b32 v15, v11 offset:24064
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa0                       ; ds_load_b128 v[40:43], v10 offset:160
    DS_READ     DS_READ_B128, 44, 10, 0xb0                       ; ds_load_b128 v[44:47], v10 offset:176
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 512                  ; global_load_b128 v[16:19], v3, s[6:7] offset:512
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 528                  ; global_load_b128 v[20:23], v3, s[6:7] offset:528
    DS_READ     DS_READ_B128, 40, 10, 0xc0                       ; ds_load_b128 v[40:43], v10 offset:192
    DS_READ     DS_READ_B128, 44, 10, 0xd0                       ; ds_load_b128 v[44:47], v10 offset:208
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5b00                      ; ds_load_b32 v14, v11 offset:23296
    DS_READ     DS_READ_B32, 15, 11, 0x5f00                      ; ds_load_b32 v15, v11 offset:24320
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xe0                       ; ds_load_b128 v[40:43], v10 offset:224
    DS_READ     DS_READ_B128, 44, 10, 0xf0                       ; ds_load_b128 v[44:47], v10 offset:240
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    V_VOP2      VOP2_AND_B32, 36, 30, 28                         ; v_and_b32_e32 v36, s30, v28
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(4), 83                  ; v_lshlrev_b32_e32 v37, 4, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_AND_B32, 36, 30, 29                         ; v_and_b32_e32 v36, s30, v29
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(3), 83                  ; v_lshlrev_b32_e32 v37, 3, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x0                        ; ds_store_b128 v7, v[32:35]
    V_VOP2      VOP2_AND_B32, 36, 30, 30                         ; v_and_b32_e32 v36, s30, v30
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(2), 83                  ; v_lshlrev_b32_e32 v37, 2, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_AND_B32, 36, 30, 31                         ; v_and_b32_e32 v36, s30, v31
    V_VOP2      VOP2_LSHLREV_B32, 37, IK(1), 83                  ; v_lshlrev_b32_e32 v37, 1, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x10                       ; ds_store_b128 v7, v[32:35] offset:16
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 28                  ; v_lshrrev_b32_e32 v36, 4, v28
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP3      VOP3_AND_OR_B32, 36, V(83), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v83, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 29                  ; v_lshrrev_b32_e32 v36, 4, v29
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(1), 83                  ; v_lshrrev_b32_e32 v37, 1, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x20                       ; ds_store_b128 v7, v[32:35] offset:32
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 30                  ; v_lshrrev_b32_e32 v36, 4, v30
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(2), 83                  ; v_lshrrev_b32_e32 v37, 2, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(36)                   ; v_cvt_f32_ubyte0_e32 v32, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(36)                   ; v_cvt_f32_ubyte1_e32 v33, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v33, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s42
    V_VOP2      VOP2_LSHRREV_B32, 36, IK(4), 31                  ; v_lshrrev_b32_e32 v36, 4, v31
    V_VOP2      VOP2_AND_B32, 36, 30, 36                         ; v_and_b32_e32 v36, s30, v36
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(3), 83                  ; v_lshrrev_b32_e32 v37, 3, v83
    V_VOP3      VOP3_AND_OR_B32, 36, V(37), 31, V(36), 0x0, 0x0  ; v_and_or_b32 v36, v37, s31, v36
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(36)                   ; v_cvt_f32_ubyte0_e32 v34, v36
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(36)                   ; v_cvt_f32_ubyte1_e32 v35, v36
    V_VOP1      VOP1_CVT_F32_UBYTE2, 38, V(36)                   ; v_cvt_f32_ubyte2_e32 v38, v36
    V_VOP1      VOP1_CVT_F32_UBYTE3, 39, V(36)                   ; v_cvt_f32_ubyte3_e32 v39, v36
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(38), 39           ; v_cvt_pk_rtz_f16_f32_e32 v35, v38, v39
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s42
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 42, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s42
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x30                       ; ds_store_b128 v7, v[32:35] offset:48
    V_VOP1      VOP1_CVT_F32_F16, 36, V(86)                      ; v_cvt_f32_f16_e32 v36, v86
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(16), 86                 ; v_lshrrev_b32_e32 v37, 16, v86
    V_VOP1      VOP1_CVT_F32_F16, 37, V(37)                      ; v_cvt_f32_f16_e32 v37, v37
    V_VOP1      VOP1_CVT_F32_UBYTE0, 38, V(87)                   ; v_cvt_f32_ubyte0_e32 v38, v87
    V_VOP2      VOP2_MUL_F32, 38, V(36), 38                      ; v_mul_f32_e32 v38, v36, v38
    DS_WRITE    DS_WRITE_B32, 8, 38, 0x5800                      ; ds_store_b32 v8, v38 offset:22528
    V_VOP1      VOP1_CVT_F32_UBYTE1, 39, V(87)                   ; v_cvt_f32_ubyte1_e32 v39, v87
    V_VOP2      VOP2_MUL_F32, 39, V(37), 39                      ; v_mul_f32_e32 v39, v37, v39
    V_VOP2      VOP2_XOR_B32, 39, 32, 39                         ; v_xor_b32_e32 v39, s32, v39
    V_VOP2      VOP2_FMAC_F32, 39, 43, 38                        ; v_fmac_f32_e32 v39, s43, v38
    DS_WRITE    DS_WRITE_B32, 8, 39, 0x5c00                      ; ds_store_b32 v8, v39 offset:23552
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 640                  ; global_load_b128 v[16:19], v3, s[6:7] offset:640
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 656                  ; global_load_b128 v[20:23], v3, s[6:7] offset:656
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5800                      ; ds_load_b32 v14, v11 offset:22528
    DS_READ     DS_READ_B32, 15, 11, 0x5c00                      ; ds_load_b32 v15, v11 offset:23552
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 768                  ; global_load_b128 v[16:19], v3, s[6:7] offset:768
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 784                  ; global_load_b128 v[20:23], v3, s[6:7] offset:784
    DS_READ     DS_READ_B128, 40, 10, 0x40                       ; ds_load_b128 v[40:43], v10 offset:64
    DS_READ     DS_READ_B128, 44, 10, 0x50                       ; ds_load_b128 v[44:47], v10 offset:80
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5900                      ; ds_load_b32 v14, v11 offset:22784
    DS_READ     DS_READ_B32, 15, 11, 0x5d00                      ; ds_load_b32 v15, v11 offset:23808
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x60                       ; ds_load_b128 v[40:43], v10 offset:96
    DS_READ     DS_READ_B128, 44, 10, 0x70                       ; ds_load_b128 v[44:47], v10 offset:112
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 896                  ; global_load_b128 v[16:19], v3, s[6:7] offset:896
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 912                  ; global_load_b128 v[20:23], v3, s[6:7] offset:912
    DS_READ     DS_READ_B128, 40, 10, 0x80                       ; ds_load_b128 v[40:43], v10 offset:128
    DS_READ     DS_READ_B128, 44, 10, 0x90                       ; ds_load_b128 v[44:47], v10 offset:144
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5a00                      ; ds_load_b32 v14, v11 offset:23040
    DS_READ     DS_READ_B32, 15, 11, 0x5e00                      ; ds_load_b32 v15, v11 offset:24064
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa0                       ; ds_load_b128 v[40:43], v10 offset:160
    DS_READ     DS_READ_B128, 44, 10, 0xb0                       ; ds_load_b128 v[44:47], v10 offset:176
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_BARRIER                                                    ; s_barrier
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 62, 62, 0x0, 0x8       ; v_med3_f32 v16, v16, -s62, s62
    V_VOP3      VOP3_MED3_F32, 17, V(17), 62, 62, 0x0, 0x8       ; v_med3_f32 v17, v17, -s62, s62
    V_VOP3      VOP3_MED3_F32, 18, V(18), 62, 62, 0x0, 0x8       ; v_med3_f32 v18, v18, -s62, s62
    V_VOP3      VOP3_MED3_F32, 19, V(19), 62, 62, 0x0, 0x8       ; v_med3_f32 v19, v19, -s62, s62
    V_VOP3      VOP3_MED3_F32, 20, V(20), 62, 62, 0x0, 0x8       ; v_med3_f32 v20, v20, -s62, s62
    V_VOP3      VOP3_MED3_F32, 21, V(21), 62, 62, 0x0, 0x8       ; v_med3_f32 v21, v21, -s62, s62
    V_VOP3      VOP3_MED3_F32, 22, V(22), 62, 62, 0x0, 0x8       ; v_med3_f32 v22, v22, -s62, s62
    V_VOP3      VOP3_MED3_F32, 23, V(23), 62, 62, 0x0, 0x8       ; v_med3_f32 v23, v23, -s62, s62
    V_VOP2      VOP2_ADD_F32, 32, V(16), 17                      ; v_add_f32_e32 v32, v16, v17
    V_VOP2      VOP2_ADD_F32, 33, V(18), 19                      ; v_add_f32_e32 v33, v18, v19
    V_VOP2      VOP2_ADD_F32, 34, V(20), 21                      ; v_add_f32_e32 v34, v20, v21
    V_VOP2      VOP2_ADD_F32, 35, V(22), 23                      ; v_add_f32_e32 v35, v22, v23
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOP2      VOP2_ADD_F32, 34, V(34), 35                      ; v_add_f32_e32 v34, v34, v35
    V_VOP2      VOP2_ADD_F32, 32, V(32), 34                      ; v_add_f32_e32 v32, v32, v34
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x41f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    DS_OP       DS_SWIZZLE_B32, 33, 32, 0, 0, 0x81f              ; ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 32, V(32), 33                      ; v_add_f32_e32 v32, v32, v33
    V_VOPC      VOPC_EQ_U32, IK(0), 13                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 55, R_VCC_LO              ; s_and_saveexec_b32 s55, vcc_lo
    DS_WRITE    DS_WRITE_B32, 81, 32, 0x6000                     ; ds_store_b32 v81, v32 offset:24576
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 55                      ; s_mov_b32 exec_lo, s55
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    S_SOP2      SOP2_ADD_U32, 29, 29, IK(1)                      ; s_add_u32 s29, s29, 1
    S_SOPC      SOPC_CMP_LT_U32, 29, 54                          ; s_cmp_lt_u32 s29, s54
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_pf                        ; s_cbranch_scc0 .Lno_pf
    V_VOP2      VOP2_ADD_NC_U32, 3, 56, 3                        ; v_add_nc_u32_e32 v3, s56, v3
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    G_LOADX     GLOBAL_LOAD_B128, 24, 4, 44, 0                   ; global_load_b128 v[24:27], v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_B128, 28, 4, 44, 64                  ; global_load_b128 v[28:31], v4, s[44:45] offset:64
    G_LOADX     GLOBAL_LOAD_B32, 82, 5, 46, 0                    ; global_load_b32 v82, v5, s[46:47]
    G_LOADX     GLOBAL_LOAD_B32, 83, 5, 46, 16                   ; global_load_b32 v83, v5, s[46:47] offset:16
    G_LOADX     GLOBAL_LOAD_U16, 85, 12, 48, 0                   ; global_load_u16 v85, v12, s[48:49]
    G_LOADX     GLOBAL_LOAD_U16, 87, 12, 48, 8                   ; global_load_u16 v87, v12, s[48:49] offset:8
    G_LOADX     GLOBAL_LOAD_B32, 86, 84, 50, 0                   ; global_load_b32 v86, v84, s[50:51]
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                        ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, IK(32), 5                    ; v_add_nc_u32_e32 v5, 32, v5
    V_VOP2      VOP2_ADD_NC_U32, 12, IK(16), 12                  ; v_add_nc_u32_e32 v12, 16, v12
    V_VOP2      VOP2_ADD_NC_U32, 84, IK(4), 84                   ; v_add_nc_u32_e32 v84, 4, v84
.no_pf:
    DS_READ     DS_READ_B128, 40, 10, 0xc0                       ; ds_load_b128 v[40:43], v10 offset:192
    DS_READ     DS_READ_B128, 44, 10, 0xd0                       ; ds_load_b128 v[44:47], v10 offset:208
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5b00                      ; ds_load_b32 v14, v11 offset:23296
    DS_READ     DS_READ_B32, 15, 11, 0x5f00                      ; ds_load_b32 v15, v11 offset:24320
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xe0                       ; ds_load_b128 v[40:43], v10 offset:224
    DS_READ     DS_READ_B128, 44, 10, 0xf0                       ; ds_load_b128 v[44:47], v10 offset:240
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    DS_READ     DS_READ_B128, 88, 9, 0x520                       ; ds_load_b128 v[88:91], v9 offset:1312
    DS_READ     DS_READ_B128, 92, 9, 0x530                       ; ds_load_b128 v[92:95], v9 offset:1328
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 72, V(88), V(40), V(72), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]
    DS_OP       DS_READ2_B32, 32, 80, 0, 0, 0x200                ; ds_load_2addr_b32 v[32:33], v80 offset1:2
    DS_OP       DS_READ2_B32, 34, 80, 0, 0, 0x604                ; ds_load_2addr_b32 v[34:35], v80 offset0:4 offset1:6
    DS_OP       DS_READ2_B32, 36, 80, 0, 0, 0xa08                ; ds_load_2addr_b32 v[36:37], v80 offset0:8 offset1:10
    DS_OP       DS_READ2_B32, 38, 80, 0, 0, 0xe0c                ; ds_load_2addr_b32 v[38:39], v80 offset0:12 offset1:14
    DS_OP       DS_READ2_B32, 88, 80, 0, 0, 0x1210               ; ds_load_2addr_b32 v[88:89], v80 offset0:16 offset1:18
    DS_OP       DS_READ2_B32, 90, 80, 0, 0, 0x1614               ; ds_load_2addr_b32 v[90:91], v80 offset0:20 offset1:22
    DS_OP       DS_READ2_B32, 92, 80, 0, 0, 0x1a18               ; ds_load_2addr_b32 v[92:93], v80 offset0:24 offset1:26
    DS_OP       DS_READ2_B32, 94, 80, 0, 0, 0x1e1c               ; ds_load_2addr_b32 v[94:95], v80 offset0:28 offset1:30
    V_VOP2      VOP2_FMAC_F32, 56, V(14), 48                     ; v_fmac_f32_e32 v56, v14, v48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 72                     ; v_fmac_f32_e32 v64, v14, v72
    V_VOP2      VOP2_FMAC_F32, 57, V(14), 49                     ; v_fmac_f32_e32 v57, v14, v49
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 73                     ; v_fmac_f32_e32 v65, v14, v73
    V_VOP2      VOP2_FMAC_F32, 58, V(14), 50                     ; v_fmac_f32_e32 v58, v14, v50
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 74                     ; v_fmac_f32_e32 v66, v14, v74
    V_VOP2      VOP2_FMAC_F32, 59, V(14), 51                     ; v_fmac_f32_e32 v59, v14, v51
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 75                     ; v_fmac_f32_e32 v67, v14, v75
    V_VOP2      VOP2_FMAC_F32, 60, V(14), 52                     ; v_fmac_f32_e32 v60, v14, v52
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 76                     ; v_fmac_f32_e32 v68, v14, v76
    V_VOP2      VOP2_FMAC_F32, 61, V(14), 53                     ; v_fmac_f32_e32 v61, v14, v53
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 77                     ; v_fmac_f32_e32 v69, v14, v77
    V_VOP2      VOP2_FMAC_F32, 62, V(14), 54                     ; v_fmac_f32_e32 v62, v14, v54
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 78                     ; v_fmac_f32_e32 v70, v14, v78
    V_VOP2      VOP2_FMAC_F32, 63, V(14), 55                     ; v_fmac_f32_e32 v63, v14, v55
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 79                     ; v_fmac_f32_e32 v71, v14, v79
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 32                     ; v_fmac_f32_e32 v56, v15, v32
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 88                     ; v_fmac_f32_e32 v64, v15, v88
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 33                     ; v_fmac_f32_e32 v57, v15, v33
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 89                     ; v_fmac_f32_e32 v65, v15, v89
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 34                     ; v_fmac_f32_e32 v58, v15, v34
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 90                     ; v_fmac_f32_e32 v66, v15, v90
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 35                     ; v_fmac_f32_e32 v59, v15, v35
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 91                     ; v_fmac_f32_e32 v67, v15, v91
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 36                     ; v_fmac_f32_e32 v60, v15, v36
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 92                     ; v_fmac_f32_e32 v68, v15, v92
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 37                     ; v_fmac_f32_e32 v61, v15, v37
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 93                     ; v_fmac_f32_e32 v69, v15, v93
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 38                     ; v_fmac_f32_e32 v62, v15, v38
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 94                     ; v_fmac_f32_e32 v70, v15, v94
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 39                     ; v_fmac_f32_e32 v63, v15, v39
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 95                     ; v_fmac_f32_e32 v71, v15, v95
    S_SOPC      SOPC_CMP_LT_U32, 29, 54                          ; s_cmp_lt_u32 s29, s54
    S_CBRANCH   SOPP_CBRANCH_SCC0, .epilogue                     ; s_cbranch_scc0 .Lepilogue
    S_BARRIER                                                    ; s_barrier
    S_CBRANCH   SOPP_BRANCH, .loop                               ; s_branch .Lloop
.epilogue:
    S_SOP2      SOP2_ADD_U32, 35, 20, 35                         ; s_add_u32 s35, s20, s35
    V_VOP2      VOP2_ADD_NC_U32, 12, 35, 1                       ; v_add_nc_u32_e32 v12, s35, v1
    V_VOP3      VOP3_CMP_LT_U32, 106, V(12), 11, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v12, s11
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 36, R_VCC_LO              ; s_and_saveexec_b32 s36, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    S_SOP2      SOP2_ADD_U32, 34, 19, 34                         ; s_add_u32 s34, s19, s34
    V_VOP2      VOP2_ADD_NC_U32, 13, 34, 2                       ; v_add_nc_u32_e32 v13, s34, v2
    V_VOP3      VOP3_MUL_LO_U32, 14, V(13), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v14, v13, s15
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(2), 12                  ; v_lshlrev_b32_e32 v15, 2, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 15                   ; v_add_nc_u32_e32 v14, v14, v15
    S_SOP2      SOP2_LSHL_B32, 37, 15, IK(1)                     ; s_lshl_b32 s37, s15, 1
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 56, 8, 0                   ; global_store_b32 v14, v56, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 57, 8, 0                   ; global_store_b32 v14, v57, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 58, 8, 0                   ; global_store_b32 v14, v58, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 59, 8, 0                   ; global_store_b32 v14, v59, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 60, 8, 0                   ; global_store_b32 v14, v60, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 61, 8, 0                   ; global_store_b32 v14, v61, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 62, 8, 0                   ; global_store_b32 v14, v62, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 63, 8, 0                   ; global_store_b32 v14, v63, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 64, 8, 0                   ; global_store_b32 v14, v64, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 65, 8, 0                   ; global_store_b32 v14, v65, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 66, 8, 0                   ; global_store_b32 v14, v66, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 67, 8, 0                   ; global_store_b32 v14, v67, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 68, 8, 0                   ; global_store_b32 v14, v68, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 69, 8, 0                   ; global_store_b32 v14, v69, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 70, 8, 0                   ; global_store_b32 v14, v70, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 12, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s12
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 71, 8, 0                   ; global_store_b32 v14, v71, s[8:9]
.done:
    S_ENDPGM                                                     ; s_endpgm
amd_gemm_q5k_wmma_code_end:
    S_CODE_END_PAD
amd_gemm_q5k_wmma_end:
%define AMD_GEMM_Q5K_WMMA_SIZE (amd_gemm_q5k_wmma_end - amd_gemm_q5k_wmma_kd)
