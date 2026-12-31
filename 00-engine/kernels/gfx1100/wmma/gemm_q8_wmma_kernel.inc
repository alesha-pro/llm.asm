; gemm_q8_wmma_kernel.inc - RDNA3 (gfx1100) Matrix Core (WMMA) kernel.
;     tools/gen_wmma.py q8
;   // doc: RDNA3 64x64 K=128-coalesced software-pipelined Matrix Core Q8_0-SoA GEMM
;   with fused single-dispatch deterministic Split-K reduction (K % 128 == 0).
;   Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.
;   Launch: wg=256, lds=23552, grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256.
;   Kernarg (56 B): +0 W0, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok,
;                   +44 x_stride, +48 y_stride, +52 packed (m_shift | (sk_shift << 8)).
; Generated from gemm_q8_wmma_kernel.s by tools/gen_wmma.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemm_q8_wmma_kd, amd_gemm_q8_wmma_code, 56, 23552, RSRC1_GFX11(96), RSRC2_KARG_TGIDX
amd_gemm_q8_wmma_code:
    S_LOAD      SMEM_LOAD_B256, 4, 0, 0x0                        ; s_load_b256 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_B128, 12, 0, 0x20                      ; s_load_b128 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_B64, 16, 0, 0x30                       ; s_load_b64 s[16:17], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                    ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 21, V(1)                 ; v_readfirstlane_b32 s21, v1
    S_SOP2      SOP2_LSHR_B32, 22, 21, IK(2)                     ; s_lshr_b32 s22, s21, 2
    S_SOP2      SOP2_AND_B32, 23, 21, IK(3)                      ; s_and_b32 s23, s21, 3
    V_VOP2      VOP2_AND_B32, 1, IK(15), 0                       ; v_and_b32_e32 v1, 15, v0
    V_VOP3      VOP3_BFE_U32, 2, V(0), IK(4), IK(1), 0x0, 0x0    ; v_bfe_u32 v2, v0, 4, 1
    V_VOP2      VOP2_LSHRREV_B32, 12, IK(2), 0                   ; v_lshrrev_b32_e32 v12, 2, v0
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
    V_VOP2      VOP2_MUL_U32_U24, 6, 38, 12                      ; v_mul_u32_u24_e32 v6, s38, v12
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(4), 13                  ; v_lshlrev_b32_e32 v14, 4, v13
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 14                     ; v_add_nc_u32_e32 v6, v6, v14
    S_SOPK      SOPK_MOVK_I32, 39, 0x1400                        ; s_movk_i32 s39, 0x1400
    S_SOPK      SOPK_MOVK_I32, 40, 0x110                         ; s_movk_i32 s40, 0x110
    V_VOP2      VOP2_MUL_U32_U24, 7, 40, 12                      ; v_mul_u32_u24_e32 v7, s40, v12
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(6), 13                  ; v_lshlrev_b32_e32 v14, 6, v13
    V_VOP2      VOP2_ADD_NC_U32, 7, V(7), 14                     ; v_add_nc_u32_e32 v7, v7, v14
    V_VOP2      VOP2_ADD_NC_U32, 7, 39, 7                        ; v_add_nc_u32_e32 v7, s39, v7
    V_VOP2      VOP2_AND_B32, 8, IK(63), 0                       ; v_and_b32_e32 v8, 63, v0
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 8                    ; v_lshlrev_b32_e32 v8, 2, v8
    S_SOP2      SOP2_LSHL_B32, 34, 22, IK(5)                     ; s_lshl_b32 s34, s22, 5
    V_VOP2      VOP2_ADD_NC_U32, 9, 34, 1                        ; v_add_nc_u32_e32 v9, s34, v1
    V_VOP2      VOP2_MUL_U32_U24, 9, 38, 9                       ; v_mul_u32_u24_e32 v9, s38, v9
    S_SOP2      SOP2_LSHL_B32, 35, 23, IK(4)                     ; s_lshl_b32 s35, s23, 4
    V_VOP2      VOP2_ADD_NC_U32, 10, 35, 1                       ; v_add_nc_u32_e32 v10, s35, v1
    V_VOP2      VOP2_LSHLREV_B32, 11, IK(2), 10                  ; v_lshlrev_b32_e32 v11, 2, v10
    V_VOP2      VOP2_MUL_U32_U24, 10, 40, 10                     ; v_mul_u32_u24_e32 v10, s40, v10
    V_VOP2      VOP2_ADD_NC_U32, 10, 39, 10                      ; v_add_nc_u32_e32 v10, s39, v10
    S_SOP1      SOP1_MOV_B32, 30, LIT                            ; s_mov_b32 s30, 0x80808080
    dd          0x80808080
    S_SOP1      SOP1_MOV_B32, 31, LIT                            ; s_mov_b32 s31, 0xd800d800
    dd          0xD800D800
    S_SOPK      SOPK_MOVK_I32, 33, 0x80                          ; s_movk_i32 s33, 0x80
    S_SOP1      SOP1_MOV_B32, 62, LIT                            ; s_mov_b32 s62, 0x477fe000
    dd          0x477FE000
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHR_B32, 56, 17, IK(8)                     ; s_lshr_b32 s56, s17, 8
    S_SOP2      SOP2_AND_B32, 57, 17, LIT                        ; s_and_b32 s57, s17, 0xff
    dd          0x000000FF
    S_SOP2      SOP2_LSHL_B32, 58, IK(1), 56                     ; s_lshl_b32 s58, 1, s56
    S_SOP2      SOP2_SUB_U32, 58, 58, IK(1)                      ; s_sub_u32 s58, s58, 1
    S_SOP2      SOP2_AND_B32, 59, 2, 58                          ; s_and_b32 s59, s2, s58
    S_SOP2      SOP2_LSHR_B32, 60, 2, 56                         ; s_lshr_b32 s60, s2, s56
    S_SOP2      SOP2_LSHL_B32, 18, IK(1), 57                     ; s_lshl_b32 s18, 1, s57
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                      ; s_sub_u32 s18, s18, 1
    S_SOP2      SOP2_AND_B32, 19, 60, 18                         ; s_and_b32 s19, s60, s18
    S_SOP2      SOP2_LSHL_B32, 19, 19, IK(6)                     ; s_lshl_b32 s19, s19, 6
    S_SOPC      SOPC_CMP_LT_U32, 19, 14                          ; s_cmp_lt_u32 s19, s14
    S_CBRANCH   SOPP_CBRANCH_SCC0, .done                         ; s_cbranch_scc0 .Ldone
    S_SOP2      SOP2_LSHR_B32, 20, 60, 57                        ; s_lshr_b32 s20, s60, s57
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(6)                     ; s_lshl_b32 s20, s20, 6
    S_SOP2      SOP2_SUB_U32, 27, 13, 20                         ; s_sub_u32 s27, s13, s20
    S_SOP2      SOP2_MIN_U32, 27, 27, IK(64)                     ; s_min_u32 s27, s27, 64
    S_SOP2      SOP2_SUB_U32, 27, 27, IK(1)                      ; s_sub_u32 s27, s27, 1
    S_SOP2      SOP2_SUB_U32, 28, 14, IK(1)                      ; s_sub_u32 s28, s14, 1
    S_SOP2      SOP2_LSHR_B32, 54, 12, IK(7)                     ; s_lshr_b32 s54, s12, 7
    S_SOP2      SOP2_LSHR_B32, 54, 54, 56                        ; s_lshr_b32 s54, s54, s56
    S_SOP2      SOP2_MUL_I32, 61, 59, 54                         ; s_mul_i32 s61, s59, s54
    V_VOP2      VOP2_ADD_NC_U32, 14, 19, 12                      ; v_add_nc_u32_e32 v14, s19, v12
    V_VOP2      VOP2_MIN_U32, 14, 28, 14                         ; v_min_u32_e32 v14, s28, v14
    V_VOP3      VOP3_MUL_LO_U32, 3, V(14), 15, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v3, v14, s15
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(5), 13                  ; v_lshlrev_b32_e32 v14, 5, v13
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 14                     ; v_add_nc_u32_e32 v3, v3, v14
    S_SOP2      SOP2_LSHL_B32, 24, 61, IK(9)                     ; s_lshl_b32 s24, s61, 9
    V_VOP2      VOP2_ADD_NC_U32, 3, 24, 3                        ; v_add_nc_u32_e32 v3, s24, v3
    S_SOP2      SOP2_MUL_I32, 24, 13, 12                         ; s_mul_i32 s24, s13, s12
    S_SOP2      SOP2_MUL_HI_U32, 25, 13, 12                      ; s_mul_hi_u32 s25, s13, s12
    S_SOP2      SOP2_ADD_U32, 46, 4, 24                          ; s_add_u32 s46, s4, s24
    S_SOP2      SOP2_ADDC_U32, 47, 5, 25                         ; s_addc_u32 s47, s5, s25
    S_SOP2      SOP2_MUL_I32, 24, 20, 12                         ; s_mul_i32 s24, s20, s12
    S_SOP2      SOP2_MUL_HI_U32, 25, 20, 12                      ; s_mul_hi_u32 s25, s20, s12
    S_SOP2      SOP2_ADD_U32, 44, 4, 24                          ; s_add_u32 s44, s4, s24
    S_SOP2      SOP2_ADDC_U32, 45, 5, 25                         ; s_addc_u32 s45, s5, s25
    S_SOP2      SOP2_LSHR_B32, 26, 12, IK(4)                     ; s_lshr_b32 s26, s12, 4
    S_SOP2      SOP2_MUL_I32, 24, 20, 26                         ; s_mul_i32 s24, s20, s26
    S_SOP2      SOP2_MUL_HI_U32, 25, 20, 26                      ; s_mul_hi_u32 s25, s20, s26
    S_SOP2      SOP2_ADD_U32, 46, 46, 24                         ; s_add_u32 s46, s46, s24
    S_SOP2      SOP2_ADDC_U32, 47, 47, 25                        ; s_addc_u32 s47, s47, s25
    V_VOP2      VOP2_MIN_U32, 14, 27, 12                         ; v_min_u32_e32 v14, s27, v12
    V_VOP3      VOP3_MUL_LO_U32, 4, V(14), 12, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v4, v14, s12
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(5), 13                  ; v_lshlrev_b32_e32 v14, 5, v13
    V_VOP2      VOP2_ADD_NC_U32, 4, V(4), 14                     ; v_add_nc_u32_e32 v4, v4, v14
    S_SOP2      SOP2_LSHL_B32, 24, 61, IK(7)                     ; s_lshl_b32 s24, s61, 7
    V_VOP2      VOP2_ADD_NC_U32, 4, 24, 4                        ; v_add_nc_u32_e32 v4, s24, v4
    V_VOP2      VOP2_AND_B32, 14, IK(63), 0                      ; v_and_b32_e32 v14, 63, v0
    V_VOP2      VOP2_MIN_U32, 14, 27, 14                         ; v_min_u32_e32 v14, s27, v14
    V_VOP3      VOP3_MUL_LO_U32, 5, V(14), 26, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v5, v14, s26
    S_SOP2      SOP2_LSHL_B32, 24, 61, IK(3)                     ; s_lshl_b32 s24, s61, 3
    V_VOP2      VOP2_ADD_NC_U32, 5, 24, 5                        ; v_add_nc_u32_e32 v5, s24, v5
    S_SOP1      SOP1_MOV_B32, 29, IK(0)                          ; s_mov_b32 s29, 0
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 33, 3                        ; v_add_nc_u32_e32 v3, s33, v3
    G_LOADX     GLOBAL_LOAD_B128, 24, 4, 44, 0                   ; global_load_b128 v[24:27], v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_B128, 28, 4, 44, 16                  ; global_load_b128 v[28:31], v4, s[44:45] offset:16
    S_SOPC      SOPC_CMP_LT_U32, 21, IK(2)                       ; s_cmp_lt_u32 s21, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_dl_pro                    ; s_cbranch_scc0 .Lno_dl_pro
    G_LOADX     GLOBAL_LOAD_B64, 80, 5, 46, 0                    ; global_load_b64 v[80:81], v5, s[46:47]
.no_dl_pro:
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                        ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, IK(8), 5                     ; v_add_nc_u32_e32 v5, 8, v5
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
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    V_VOP2      VOP2_XOR_B32, 24, 30, 24                         ; v_xor_b32_e32 v24, s30, v24
    V_VOP2      VOP2_XOR_B32, 25, 30, 25                         ; v_xor_b32_e32 v25, s30, v25
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(24)                   ; v_cvt_f32_ubyte0_e32 v32, v24
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(24)                   ; v_cvt_f32_ubyte1_e32 v33, v24
    V_VOP1      VOP1_CVT_F32_UBYTE2, 34, V(24)                   ; v_cvt_f32_ubyte2_e32 v34, v24
    V_VOP1      VOP1_CVT_F32_UBYTE3, 35, V(24)                   ; v_cvt_f32_ubyte3_e32 v35, v24
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v33, v34, v35
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(25)                   ; v_cvt_f32_ubyte0_e32 v34, v25
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(25)                   ; v_cvt_f32_ubyte1_e32 v35, v25
    V_VOP1      VOP1_CVT_F32_UBYTE2, 36, V(25)                   ; v_cvt_f32_ubyte2_e32 v36, v25
    V_VOP1      VOP1_CVT_F32_UBYTE3, 37, V(25)                   ; v_cvt_f32_ubyte3_e32 v37, v25
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(36), 37           ; v_cvt_pk_rtz_f16_f32_e32 v35, v36, v37
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s31
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x0                        ; ds_store_b128 v7, v[32:35]
    V_VOP2      VOP2_XOR_B32, 26, 30, 26                         ; v_xor_b32_e32 v26, s30, v26
    V_VOP2      VOP2_XOR_B32, 27, 30, 27                         ; v_xor_b32_e32 v27, s30, v27
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(26)                   ; v_cvt_f32_ubyte0_e32 v32, v26
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(26)                   ; v_cvt_f32_ubyte1_e32 v33, v26
    V_VOP1      VOP1_CVT_F32_UBYTE2, 34, V(26)                   ; v_cvt_f32_ubyte2_e32 v34, v26
    V_VOP1      VOP1_CVT_F32_UBYTE3, 35, V(26)                   ; v_cvt_f32_ubyte3_e32 v35, v26
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v33, v34, v35
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(27)                   ; v_cvt_f32_ubyte0_e32 v34, v27
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(27)                   ; v_cvt_f32_ubyte1_e32 v35, v27
    V_VOP1      VOP1_CVT_F32_UBYTE2, 36, V(27)                   ; v_cvt_f32_ubyte2_e32 v36, v27
    V_VOP1      VOP1_CVT_F32_UBYTE3, 37, V(27)                   ; v_cvt_f32_ubyte3_e32 v37, v27
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(36), 37           ; v_cvt_pk_rtz_f16_f32_e32 v35, v36, v37
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s31
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x10                       ; ds_store_b128 v7, v[32:35] offset:16
    V_VOP2      VOP2_XOR_B32, 28, 30, 28                         ; v_xor_b32_e32 v28, s30, v28
    V_VOP2      VOP2_XOR_B32, 29, 30, 29                         ; v_xor_b32_e32 v29, s30, v29
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(28)                   ; v_cvt_f32_ubyte0_e32 v32, v28
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(28)                   ; v_cvt_f32_ubyte1_e32 v33, v28
    V_VOP1      VOP1_CVT_F32_UBYTE2, 34, V(28)                   ; v_cvt_f32_ubyte2_e32 v34, v28
    V_VOP1      VOP1_CVT_F32_UBYTE3, 35, V(28)                   ; v_cvt_f32_ubyte3_e32 v35, v28
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v33, v34, v35
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(29)                   ; v_cvt_f32_ubyte0_e32 v34, v29
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(29)                   ; v_cvt_f32_ubyte1_e32 v35, v29
    V_VOP1      VOP1_CVT_F32_UBYTE2, 36, V(29)                   ; v_cvt_f32_ubyte2_e32 v36, v29
    V_VOP1      VOP1_CVT_F32_UBYTE3, 37, V(29)                   ; v_cvt_f32_ubyte3_e32 v37, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(36), 37           ; v_cvt_pk_rtz_f16_f32_e32 v35, v36, v37
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s31
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x20                       ; ds_store_b128 v7, v[32:35] offset:32
    V_VOP2      VOP2_XOR_B32, 30, 30, 30                         ; v_xor_b32_e32 v30, s30, v30
    V_VOP2      VOP2_XOR_B32, 31, 30, 31                         ; v_xor_b32_e32 v31, s30, v31
    V_VOP1      VOP1_CVT_F32_UBYTE0, 32, V(30)                   ; v_cvt_f32_ubyte0_e32 v32, v30
    V_VOP1      VOP1_CVT_F32_UBYTE1, 33, V(30)                   ; v_cvt_f32_ubyte1_e32 v33, v30
    V_VOP1      VOP1_CVT_F32_UBYTE2, 34, V(30)                   ; v_cvt_f32_ubyte2_e32 v34, v30
    V_VOP1      VOP1_CVT_F32_UBYTE3, 35, V(30)                   ; v_cvt_f32_ubyte3_e32 v35, v30
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 32, V(32), 33           ; v_cvt_pk_rtz_f16_f32_e32 v32, v32, v33
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 33, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v33, v34, v35
    V_VOP1      VOP1_CVT_F32_UBYTE0, 34, V(31)                   ; v_cvt_f32_ubyte0_e32 v34, v31
    V_VOP1      VOP1_CVT_F32_UBYTE1, 35, V(31)                   ; v_cvt_f32_ubyte1_e32 v35, v31
    V_VOP1      VOP1_CVT_F32_UBYTE2, 36, V(31)                   ; v_cvt_f32_ubyte2_e32 v36, v31
    V_VOP1      VOP1_CVT_F32_UBYTE3, 37, V(31)                   ; v_cvt_f32_ubyte3_e32 v37, v31
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 34, V(34), 35           ; v_cvt_pk_rtz_f16_f32_e32 v34, v34, v35
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 35, V(36), 37           ; v_cvt_pk_rtz_f16_f32_e32 v35, v36, v37
    V_VOP3P     VOP3P_PK_ADD_F16, 32, V(32), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v32, v32, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 33, V(33), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v33, v33, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 34, V(34), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v34, v34, s31
    V_VOP3P     VOP3P_PK_ADD_F16, 35, V(35), 31, IK(0), 0x40, 0x3 ; v_pk_add_f16 v35, v35, s31
    DS_WRITE    DS_WRITE_B128, 7, 32, 0x30                       ; ds_store_b128 v7, v[32:35] offset:48
    S_SOPC      SOPC_CMP_LT_U32, 21, IK(2)                       ; s_cmp_lt_u32 s21, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_dstore                    ; s_cbranch_scc0 .Lno_dstore
    V_VOP1      VOP1_CVT_F32_F16, 32, V(80)                      ; v_cvt_f32_f16_e32 v32, v80
    V_VOP2      VOP2_LSHRREV_B32, 33, IK(16), 80                 ; v_lshrrev_b32_e32 v33, 16, v80
    V_VOP1      VOP1_CVT_F32_F16, 33, V(33)                      ; v_cvt_f32_f16_e32 v33, v33
    V_VOP1      VOP1_CVT_F32_F16, 34, V(81)                      ; v_cvt_f32_f16_e32 v34, v81
    V_VOP2      VOP2_LSHRREV_B32, 35, IK(16), 81                 ; v_lshrrev_b32_e32 v35, 16, v81
    V_VOP1      VOP1_CVT_F32_F16, 35, V(35)                      ; v_cvt_f32_f16_e32 v35, v35
    DS_WRITE    DS_WRITE_B32, 8, 32, 0x5800                      ; ds_store_b32 v8, v32 offset:22528
    DS_WRITE    DS_WRITE_B32, 8, 33, 0x5900                      ; ds_store_b32 v8, v33 offset:22784
    DS_WRITE    DS_WRITE_B32, 8, 34, 0x5a00                      ; ds_store_b32 v8, v34 offset:23040
    DS_WRITE    DS_WRITE_B32, 8, 35, 0x5b00                      ; ds_store_b32 v8, v35 offset:23296
.no_dstore:
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 33, 3                        ; v_add_nc_u32_e32 v3, s33, v3
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5800                      ; ds_load_b32 v14, v11 offset:22528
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
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 33, 3                        ; v_add_nc_u32_e32 v3, s33, v3
    DS_READ     DS_READ_B128, 40, 10, 0x40                       ; ds_load_b128 v[40:43], v10 offset:64
    DS_READ     DS_READ_B128, 44, 10, 0x50                       ; ds_load_b128 v[44:47], v10 offset:80
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5900                      ; ds_load_b32 v14, v11 offset:22784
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
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
    V_VOP3      VOP3_PACK_B32_F16, 16, V(16), V(17), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v16, v16, v17
    V_VOP3      VOP3_PACK_B32_F16, 17, V(18), V(19), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v17, v18, v19
    V_VOP3      VOP3_PACK_B32_F16, 18, V(20), V(21), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v18, v20, v21
    V_VOP3      VOP3_PACK_B32_F16, 19, V(22), V(23), IK(0), 0x0, 0x0 ; v_pack_b32_f16 v19, v22, v23
    DS_WRITE    DS_WRITE_B128, 6, 16, 0x0                        ; ds_store_b128 v6, v[16:19]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 33, 3                        ; v_add_nc_u32_e32 v3, s33, v3
    DS_READ     DS_READ_B128, 40, 10, 0x80                       ; ds_load_b128 v[40:43], v10 offset:128
    DS_READ     DS_READ_B128, 44, 10, 0x90                       ; ds_load_b128 v[44:47], v10 offset:144
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5a00                      ; ds_load_b32 v14, v11 offset:23040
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
    V_VOP1      VOP1_CVT_F16_F32, 16, V(16)                      ; v_cvt_f16_f32_e32 v16, v16
    V_VOP1      VOP1_CVT_F16_F32, 17, V(17)                      ; v_cvt_f16_f32_e32 v17, v17
    V_VOP1      VOP1_CVT_F16_F32, 18, V(18)                      ; v_cvt_f16_f32_e32 v18, v18
    V_VOP1      VOP1_CVT_F16_F32, 19, V(19)                      ; v_cvt_f16_f32_e32 v19, v19
    V_VOP1      VOP1_CVT_F16_F32, 20, V(20)                      ; v_cvt_f16_f32_e32 v20, v20
    V_VOP1      VOP1_CVT_F16_F32, 21, V(21)                      ; v_cvt_f16_f32_e32 v21, v21
    V_VOP1      VOP1_CVT_F16_F32, 22, V(22)                      ; v_cvt_f16_f32_e32 v22, v22
    V_VOP1      VOP1_CVT_F16_F32, 23, V(23)                      ; v_cvt_f16_f32_e32 v23, v23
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
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 33, 3                        ; v_add_nc_u32_e32 v3, s33, v3
    G_LOADX     GLOBAL_LOAD_B128, 24, 4, 44, 0                   ; global_load_b128 v[24:27], v4, s[44:45]
    G_LOADX     GLOBAL_LOAD_B128, 28, 4, 44, 16                  ; global_load_b128 v[28:31], v4, s[44:45] offset:16
    S_SOPC      SOPC_CMP_LT_U32, 21, IK(2)                       ; s_cmp_lt_u32 s21, 2
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_dl_nxt                    ; s_cbranch_scc0 .Lno_dl_nxt
    G_LOADX     GLOBAL_LOAD_B64, 80, 5, 46, 0                    ; global_load_b64 v[80:81], v5, s[46:47]
.no_dl_nxt:
    V_VOP2      VOP2_ADD_NC_U32, 4, 33, 4                        ; v_add_nc_u32_e32 v4, s33, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, IK(8), 5                     ; v_add_nc_u32_e32 v5, 8, v5
.no_pf:
    DS_READ     DS_READ_B128, 40, 10, 0xc0                       ; ds_load_b128 v[40:43], v10 offset:192
    DS_READ     DS_READ_B128, 44, 10, 0xd0                       ; ds_load_b128 v[44:47], v10 offset:208
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B128, 88, 9, 0x500                       ; ds_load_b128 v[88:91], v9 offset:1280
    DS_READ     DS_READ_B128, 92, 9, 0x510                       ; ds_load_b128 v[92:95], v9 offset:1296
    DS_READ     DS_READ_B32, 14, 11, 0x5b00                      ; ds_load_b32 v14, v11 offset:23296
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
    S_SOPC      SOPC_CMP_LT_U32, 29, 54                          ; s_cmp_lt_u32 s29, s54
    S_CBRANCH   SOPP_CBRANCH_SCC0, .epilogue                     ; s_cbranch_scc0 .Lepilogue
    S_BARRIER                                                    ; s_barrier
    S_CBRANCH   SOPP_BRANCH, .loop                               ; s_branch .Lloop
.epilogue:
    S_SOPC      SOPC_CMP_EQ_U32, 56, IK(0)                       ; s_cmp_eq_u32 s56, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .epilogue_direct              ; s_cbranch_scc1 .Lepilogue_direct
    S_SOP2      SOP2_LSHL_B32, 26, 2, IK(14)                     ; s_lshl_b32 s26, s2, 14
    S_SOP2      SOP2_ADD_U32, 26, 26, LIT                        ; s_add_u32 s26, s26, 0x1000
    dd          0x00001000
    S_SOP2      SOP2_ADD_U32, 24, 10, 26                         ; s_add_u32 s24, s10, s26
    S_SOP2      SOP2_ADDC_U32, 25, 11, IK(0)                     ; s_addc_u32 s25, s11, 0
    S_SOPK      SOPK_MOVK_I32, 26, 0x1000                        ; s_movk_i32 s26, 0x1000
    V_VOP2      VOP2_LSHLREV_B32, 32, IK(4), 0                   ; v_lshlrev_b32_e32 v32, 4, v0
    V_VOP2      VOP2_ADD_NC_U32, 33, 26, 32                      ; v_add_nc_u32_e32 v33, s26, v32
    V_VOP2      VOP2_ADD_NC_U32, 34, 26, 33                      ; v_add_nc_u32_e32 v34, s26, v33
    V_VOP2      VOP2_ADD_NC_U32, 35, 26, 34                      ; v_add_nc_u32_e32 v35, s26, v34
    G_STOREX_GLC_DLC GLOBAL_STORE_B128, 32, 56, 24, 0                 ; global_store_b128 v32, v[56:59], s[24:25] glc dlc
    G_STOREX_GLC_DLC GLOBAL_STORE_B128, 33, 60, 24, 0                 ; global_store_b128 v33, v[60:63], s[24:25] glc dlc
    G_STOREX_GLC_DLC GLOBAL_STORE_B128, 34, 64, 24, 0                 ; global_store_b128 v34, v[64:67], s[24:25] glc dlc
    G_STOREX_GLC_DLC GLOBAL_STORE_B128, 35, 68, 24, 0                 ; global_store_b128 v35, v[68:71], s[24:25] glc dlc
    S_SOPK      SOPK_WAITCNT_VSCNT, R_NULL, 0x0                  ; s_waitcnt_vscnt null, 0x0
    S_BARRIER                                                    ; s_barrier
    V_VOPC      VOPC_EQ_U32, IK(0), 0                            ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 27, R_VCC_LO              ; s_and_saveexec_b32 s27, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .sk_not0                     ; s_cbranch_execz .Lsk_not0
    S_SOP2      SOP2_LSHL_B32, 28, 60, IK(2)                     ; s_lshl_b32 s28, s60, 2
    V_VOP1      VOP1_MOV_B32, 36, 28                             ; v_mov_b32_e32 v36, s28
    V_VOP1      VOP1_MOV_B32, 37, IK(1)                          ; v_mov_b32_e32 v37, 1
    G_ATOMIC_GLC GLOBAL_ATOMIC_ADD, 38, 36, 37, 10, 0             ; global_atomic_add_u32 v38, v36, v37, s[10:11] glc
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 28, V(38)                ; v_readfirstlane_b32 s28, v38
    S_SOPC      SOPC_CMP_EQ_U32, 28, 58                          ; s_cmp_eq_u32 s28, s58
    S_SOP2      SOP2_CSELECT_B32, 28, IK(1), IK(0)               ; s_cselect_b32 s28, 1, 0
    V_VOP1      VOP1_MOV_B32, 38, 28                             ; v_mov_b32_e32 v38, s28
    V_VOP1      VOP1_MOV_B32, 39, IK(0)                          ; v_mov_b32_e32 v39, 0
    DS_WRITE    DS_WRITE_B32, 39, 38, 0x0                        ; ds_store_b32 v39, v38
    S_SOPC      SOPC_CMP_EQ_U32, 28, IK(0)                       ; s_cmp_eq_u32 s28, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sk_not0                      ; s_cbranch_scc1 .Lsk_not0
    G_STOREX_GLC_DLC GLOBAL_STORE_B32, 36, 39, 10, 0                  ; global_store_b32 v36, v39, s[10:11] glc dlc
.sk_not0:
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 27                      ; s_mov_b32 exec_lo, s27
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    V_VOP1      VOP1_MOV_B32, 39, IK(0)                          ; v_mov_b32_e32 v39, 0
    DS_READ     DS_READ_B32, 38, 39, 0x0                         ; ds_load_b32 v38, v39
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP1      VOP1_READFIRSTLANE_B32, 28, V(38)                ; v_readfirstlane_b32 s28, v38
    S_SOPC      SOPC_CMP_EQ_U32, 28, IK(0)                       ; s_cmp_eq_u32 s28, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                         ; s_cbranch_scc1 .Ldone
    S_SOP2      SOP2_LSHL_B32, 28, 60, 56                        ; s_lshl_b32 s28, s60, s56
    S_SOP2      SOP2_LSHL_B32, 28, 28, IK(14)                    ; s_lshl_b32 s28, s28, 14
    S_SOP2      SOP2_ADD_U32, 28, 28, LIT                        ; s_add_u32 s28, s28, 0x1000
    dd          0x00001000
    S_SOP2      SOP2_ADD_U32, 24, 10, 28                         ; s_add_u32 s24, s10, s28
    S_SOP2      SOP2_ADDC_U32, 25, 11, IK(0)                     ; s_addc_u32 s25, s11, 0
    S_SOP2      SOP2_ADD_U32, 29, 58, IK(1)                      ; s_add_u32 s29, s58, 1
    S_SOPK      SOPK_MOVK_I32, 30, 0x4000                        ; s_movk_i32 s30, 0x4000
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 56, 32, 24, 0                  ; global_load_b128 v[56:59], v32, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 60, 33, 24, 0                  ; global_load_b128 v[60:63], v33, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 64, 34, 24, 0                  ; global_load_b128 v[64:67], v34, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 68, 35, 24, 0                  ; global_load_b128 v[68:71], v35, s[24:25] glc dlc
    S_SOP2      SOP2_ADD_U32, 24, 24, 30                         ; s_add_u32 s24, s24, s30
    S_SOP2      SOP2_ADDC_U32, 25, 25, IK(0)                     ; s_addc_u32 s25, s25, 0
    S_SOP2      SOP2_SUB_U32, 29, 29, IK(1)                      ; s_sub_u32 s29, s29, 1
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
.sk_red:
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 36, 32, 24, 0                  ; global_load_b128 v[36:39], v32, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 40, 33, 24, 0                  ; global_load_b128 v[40:43], v33, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 44, 34, 24, 0                  ; global_load_b128 v[44:47], v34, s[24:25] glc dlc
    G_LOADX_GLC_DLC GLOBAL_LOAD_B128, 48, 35, 24, 0                  ; global_load_b128 v[48:51], v35, s[24:25] glc dlc
    S_SOP2      SOP2_ADD_U32, 24, 24, 30                         ; s_add_u32 s24, s24, s30
    S_SOP2      SOP2_ADDC_U32, 25, 25, IK(0)                     ; s_addc_u32 s25, s25, 0
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_ADD_F32, 56, V(56), 36                      ; v_add_f32_e32 v56, v56, v36
    V_VOP2      VOP2_ADD_F32, 57, V(57), 37                      ; v_add_f32_e32 v57, v57, v37
    V_VOP2      VOP2_ADD_F32, 58, V(58), 38                      ; v_add_f32_e32 v58, v58, v38
    V_VOP2      VOP2_ADD_F32, 59, V(59), 39                      ; v_add_f32_e32 v59, v59, v39
    V_VOP2      VOP2_ADD_F32, 60, V(60), 40                      ; v_add_f32_e32 v60, v60, v40
    V_VOP2      VOP2_ADD_F32, 61, V(61), 41                      ; v_add_f32_e32 v61, v61, v41
    V_VOP2      VOP2_ADD_F32, 62, V(62), 42                      ; v_add_f32_e32 v62, v62, v42
    V_VOP2      VOP2_ADD_F32, 63, V(63), 43                      ; v_add_f32_e32 v63, v63, v43
    V_VOP2      VOP2_ADD_F32, 64, V(64), 44                      ; v_add_f32_e32 v64, v64, v44
    V_VOP2      VOP2_ADD_F32, 65, V(65), 45                      ; v_add_f32_e32 v65, v65, v45
    V_VOP2      VOP2_ADD_F32, 66, V(66), 46                      ; v_add_f32_e32 v66, v66, v46
    V_VOP2      VOP2_ADD_F32, 67, V(67), 47                      ; v_add_f32_e32 v67, v67, v47
    V_VOP2      VOP2_ADD_F32, 68, V(68), 48                      ; v_add_f32_e32 v68, v68, v48
    V_VOP2      VOP2_ADD_F32, 69, V(69), 49                      ; v_add_f32_e32 v69, v69, v49
    V_VOP2      VOP2_ADD_F32, 70, V(70), 50                      ; v_add_f32_e32 v70, v70, v50
    V_VOP2      VOP2_ADD_F32, 71, V(71), 51                      ; v_add_f32_e32 v71, v71, v51
    S_SOP2      SOP2_SUB_U32, 29, 29, IK(1)                      ; s_sub_u32 s29, s29, 1
    S_SOPC      SOPC_CMP_LG_U32, 29, IK(0)                       ; s_cmp_lg_u32 s29, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .sk_red                       ; s_cbranch_scc1 .Lsk_red
.epilogue_direct:
    S_SOP2      SOP2_ADD_U32, 35, 20, 35                         ; s_add_u32 s35, s20, s35
    V_VOP2      VOP2_ADD_NC_U32, 12, 35, 1                       ; v_add_nc_u32_e32 v12, s35, v1
    V_VOP3      VOP3_CMP_LT_U32, 106, V(12), 13, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v12, s13
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 36, R_VCC_LO              ; s_and_saveexec_b32 s36, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    S_SOP2      SOP2_ADD_U32, 34, 19, 34                         ; s_add_u32 s34, s19, s34
    V_VOP2      VOP2_ADD_NC_U32, 13, 34, 2                       ; v_add_nc_u32_e32 v13, s34, v2
    V_VOP3      VOP3_MUL_LO_U32, 14, V(13), 16, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v14, v13, s16
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(2), 12                  ; v_lshlrev_b32_e32 v15, 2, v12
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 15                   ; v_add_nc_u32_e32 v14, v14, v15
    S_SOP2      SOP2_LSHL_B32, 37, 16, IK(1)                     ; s_lshl_b32 s37, s16, 1
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 56, 8, 0                   ; global_store_b32 v14, v56, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 57, 8, 0                   ; global_store_b32 v14, v57, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 58, 8, 0                   ; global_store_b32 v14, v58, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 59, 8, 0                   ; global_store_b32 v14, v59, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 60, 8, 0                   ; global_store_b32 v14, v60, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 61, 8, 0                   ; global_store_b32 v14, v61, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 62, 8, 0                   ; global_store_b32 v14, v62, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 63, 8, 0                   ; global_store_b32 v14, v63, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 64, 8, 0                   ; global_store_b32 v14, v64, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 65, 8, 0                   ; global_store_b32 v14, v65, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 66, 8, 0                   ; global_store_b32 v14, v66, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 67, 8, 0                   ; global_store_b32 v14, v67, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 68, 8, 0                   ; global_store_b32 v14, v68, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 69, 8, 0                   ; global_store_b32 v14, v69, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 70, 8, 0                   ; global_store_b32 v14, v70, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 14, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s14
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 71, 8, 0                   ; global_store_b32 v14, v71, s[8:9]
.done:
    S_ENDPGM                                                     ; s_endpgm
amd_gemm_q8_wmma_code_end:
    S_CODE_END_PAD
amd_gemm_q8_wmma_end:
%define AMD_GEMM_Q8_WMMA_SIZE (amd_gemm_q8_wmma_end - amd_gemm_q8_wmma_kd)
