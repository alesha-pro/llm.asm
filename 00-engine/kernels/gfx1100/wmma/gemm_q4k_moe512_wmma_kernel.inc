; gemm_q4k_moe512_wmma_kernel.inc - RDNA3 (gfx1100) 16-token WMMA grouped MoE kernel.
;     tools/gen_moe_wmma.py q4k512
;   RDNA3 16-token WMMA grouped Q4_K Down projection (N=2048, K=512).
;   2 waves (64 threads)/WG: 32 output rows x 16 tokens; W_va==0 fast-zeros Y8.
;   Grid = n_groups * 64 * 64, wg = 64, lds = 1344 B, 128-byte group descriptor.
;   Kernarg (32 B): +0 desc_base, +8 x_base, +16 y_base, +24 K, +28 N.
; Generated from gemm_q4k_moe512_wmma_kernel.s by tools/gen_moe_wmma.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemm_q4k_moe512_wmma_kd, amd_gemm_q4k_moe512_wmma_code, 32, 1344, RSRC1_GFX11(64), RSRC2_KARG_TGIDX
amd_gemm_q4k_moe512_wmma_code:
    S_LOAD      SMEM_LOAD_B256, 4, 0, 0x0                        ; s_load_b256 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                    ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 12, V(1)                 ; v_readfirstlane_b32 s12, v1
    S_SOP2      SOP2_LSHR_B32, 13, 2, IK(6)                      ; s_lshr_b32 s13, s2, 6
    S_SOP2      SOP2_AND_B32, 14, 2, IK(63)                      ; s_and_b32 s14, s2, 63
    S_SOP2      SOP2_LSHL_B32, 14, 14, IK(5)                     ; s_lshl_b32 s14, s14, 5
    S_SOP2      SOP2_LSHL_B32, 15, 12, IK(4)                     ; s_lshl_b32 s15, s12, 4
    S_SOP2      SOP2_ADD_U32, 14, 14, 15                         ; s_add_u32 s14, s14, s15
    V_VOP2      VOP2_AND_B32, 1, IK(15), 0                       ; v_and_b32_e32 v1, 15, v0
    V_VOP3      VOP3_BFE_U32, 2, V(0), IK(4), IK(1), 0x0, 0x0    ; v_bfe_u32 v2, v0, 4, 1
    V_VOP2      VOP2_LSHRREV_B32, 20, IK(2), 0                   ; v_lshrrev_b32_e32 v20, 2, v0
    V_VOP2      VOP2_AND_B32, 21, IK(3), 0                       ; v_and_b32_e32 v21, 3, v0
    S_SOPK      SOPK_MOVK_I32, 38, 0x50                          ; s_movk_i32 s38, 0x50
    V_VOP2      VOP2_MUL_U32_U24, 7, 38, 20                      ; v_mul_u32_u24_e32 v7, s38, v20
    V_VOP2      VOP2_LSHLREV_B32, 22, IK(4), 21                  ; v_lshlrev_b32_e32 v22, 4, v21
    V_VOP2      VOP2_ADD_NC_U32, 7, V(7), 22                     ; v_add_nc_u32_e32 v7, v7, v22
    V_VOP2      VOP2_MUL_U32_U24, 12, 38, 1                      ; v_mul_u32_u24_e32 v12, s38, v1
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 20                   ; v_lshlrev_b32_e32 v8, 2, v20
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(2), 2                    ; v_lshlrev_b32_e32 v9, 2, v2
    V_VOP1      VOP1_MOV_B32, 10, V(21)                          ; v_mov_b32_e32 v10, v21
    V_VOP1      VOP1_MOV_B32, 56, IK(0)                          ; v_mov_b32_e32 v56, 0
    V_VOP1      VOP1_MOV_B32, 57, IK(0)                          ; v_mov_b32_e32 v57, 0
    V_VOP1      VOP1_MOV_B32, 58, IK(0)                          ; v_mov_b32_e32 v58, 0
    V_VOP1      VOP1_MOV_B32, 59, IK(0)                          ; v_mov_b32_e32 v59, 0
    V_VOP1      VOP1_MOV_B32, 60, IK(0)                          ; v_mov_b32_e32 v60, 0
    V_VOP1      VOP1_MOV_B32, 61, IK(0)                          ; v_mov_b32_e32 v61, 0
    V_VOP1      VOP1_MOV_B32, 62, IK(0)                          ; v_mov_b32_e32 v62, 0
    V_VOP1      VOP1_MOV_B32, 63, IK(0)                          ; v_mov_b32_e32 v63, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                            ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 30, LIT                            ; s_mov_b32 s30, 0xc800c800
    dd          0xC800C800
    S_SOPK      SOPK_MOVK_I32, 31, 0x80                          ; s_movk_i32 s31, 0x80
    S_SOP1      SOP1_MOV_B32, 44, LIT                            ; s_mov_b32 s44, 0x477fe000
    dd          0x477FE000
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 22, 13, IK(4)                     ; s_lshl_b32 s22, s13, 4
    S_SOP2      SOP2_LSHR_B32, 23, 13, IK(28)                    ; s_lshr_b32 s23, s13, 28
    S_SOP2      SOP2_ADD_U32, 22, 4, 22                          ; s_add_u32 s22, s4, s22
    S_SOP2      SOP2_ADDC_U32, 23, 5, 23                         ; s_addc_u32 s23, s5, s23
    S_LOAD      SMEM_LOAD_B128, 40, 22, 0x0                      ; s_load_b128 s[40:43], s[22:23], 0x0
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, 20, 42                             ; s_mov_b32 s20, s42
    S_SOP2      SOP2_SUB_U32, 22, 20, IK(1)                      ; s_sub_u32 s22, s20, 1
    V_VOP3      VOP3_MIN_U32, 3, V(20), 22, IK(0), 0x0, 0x0      ; v_min_u32_e64 v3, v20, s22
    V_VOP2      VOP2_ADD_NC_U32, 3, 43, 3                        ; v_add_nc_u32_e32 v3, s43, v3
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(11), 3                   ; v_lshlrev_b32_e32 v3, 11, v3
    V_VOP2      VOP2_LSHLREV_B32, 22, IK(5), 21                  ; v_lshlrev_b32_e32 v22, 5, v21
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 22                     ; v_add_nc_u32_e32 v3, v3, v22
    S_SOP1      SOP1_MOV_B64, 4, 40                              ; s_mov_b64 s[4:5], s[40:41]
    S_SOPC      SOPC_CMP_EQ_U64, 4, IK(0)                        ; s_cmp_eq_u64 s[4:5], 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .store                        ; s_cbranch_scc1 .Lstore
    S_SOP2      SOP2_MUL_I32, 24, 11, 10                         ; s_mul_i32 s24, s11, s10
    S_SOP2      SOP2_LSHR_B32, 25, 24, IK(1)                     ; s_lshr_b32 s25, s24, 1
    S_SOP2      SOP2_ADD_U32, 16, 4, 25                          ; s_add_u32 s16, s4, s25
    S_SOP2      SOP2_ADDC_U32, 17, 5, IK(0)                      ; s_addc_u32 s17, s5, 0
    S_SOP2      SOP2_LSHR_B32, 25, 24, IK(4)                     ; s_lshr_b32 s25, s24, 4
    S_SOP2      SOP2_ADD_U32, 18, 16, 25                         ; s_add_u32 s18, s16, s25
    S_SOP2      SOP2_ADDC_U32, 19, 17, IK(0)                     ; s_addc_u32 s19, s17, 0
    S_SOP2      SOP2_LSHR_B32, 32, 10, IK(1)                     ; s_lshr_b32 s32, s10, 1
    S_SOP2      SOP2_MUL_I32, 24, 14, 32                         ; s_mul_i32 s24, s14, s32
    S_SOP2      SOP2_ADD_U32, 4, 4, 24                           ; s_add_u32 s4, s4, s24
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                       ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_LSHR_B32, 33, 10, IK(4)                     ; s_lshr_b32 s33, s10, 4
    S_SOP2      SOP2_MUL_I32, 24, 14, 33                         ; s_mul_i32 s24, s14, s33
    S_SOP2      SOP2_ADD_U32, 16, 16, 24                         ; s_add_u32 s16, s16, s24
    S_SOP2      SOP2_ADDC_U32, 17, 17, IK(0)                     ; s_addc_u32 s17, s17, 0
    S_SOP2      SOP2_LSHR_B32, 34, 10, IK(6)                     ; s_lshr_b32 s34, s10, 6
    S_SOP2      SOP2_MUL_I32, 24, 14, 34                         ; s_mul_i32 s24, s14, s34
    S_SOP2      SOP2_ADD_U32, 18, 18, 24                         ; s_add_u32 s18, s18, s24
    S_SOP2      SOP2_ADDC_U32, 19, 19, IK(0)                     ; s_addc_u32 s19, s19, 0
    V_VOP3      VOP3_MUL_LO_U32, 4, V(1), 32, IK(0), 0x0, 0x0    ; v_mul_lo_u32 v4, v1, s32
    V_VOP3      VOP3_MUL_LO_U32, 5, V(1), 33, IK(0), 0x0, 0x0    ; v_mul_lo_u32 v5, v1, s33
    V_VOP3      VOP3_MUL_LO_U32, 6, V(1), 34, IK(0), 0x0, 0x0    ; v_mul_lo_u32 v6, v1, s34
    S_SOP1      SOP1_MOV_B32, 21, IK(0)                          ; s_mov_b32 s21, 0
    S_SOP2      SOP2_LSHR_B32, 35, 10, IK(5)                     ; s_lshr_b32 s35, s10, 5
.loop:
    S_SOP2      SOP2_LSHR_B32, 36, 21, IK(3)                     ; s_lshr_b32 s36, s21, 3
    S_SOP2      SOP2_LSHL_B32, 36, 36, IK(2)                     ; s_lshl_b32 s36, s36, 2
    V_VOP2      VOP2_ADD_NC_U32, 15, 36, 6                       ; v_add_nc_u32_e32 v15, s36, v6
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    G_LOADX     GLOBAL_LOAD_B128, 24, 4, 4, 0                    ; global_load_b128 v[24:27], v4, s[4:5]
    G_LOADX     GLOBAL_LOAD_U16, 13, 5, 16, 0                    ; global_load_u16 v13, v5, s[16:17]
    G_LOADX     GLOBAL_LOAD_B32, 14, 15, 18, 0                   ; global_load_b32 v14, v15, s[18:19]
    V_VOP2      VOP2_ADD_NC_U32, 3, 31, 3                        ; v_add_nc_u32_e32 v3, s31, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, IK(16), 4                    ; v_add_nc_u32_e32 v4, 16, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, IK(2), 5                     ; v_add_nc_u32_e32 v5, 2, v5
    S_WAITCNT   3, 7, 63                                         ; s_waitcnt vmcnt(3)
    V_VOP3      VOP3_MED3_F32, 16, V(16), 44, 44, 0x0, 0x8       ; v_med3_f32 v16, v16, -s44, s44
    V_VOP3      VOP3_MED3_F32, 17, V(17), 44, 44, 0x0, 0x8       ; v_med3_f32 v17, v17, -s44, s44
    V_VOP3      VOP3_MED3_F32, 18, V(18), 44, 44, 0x0, 0x8       ; v_med3_f32 v18, v18, -s44, s44
    V_VOP3      VOP3_MED3_F32, 19, V(19), 44, 44, 0x0, 0x8       ; v_med3_f32 v19, v19, -s44, s44
    V_VOP3      VOP3_MED3_F32, 20, V(20), 44, 44, 0x0, 0x8       ; v_med3_f32 v20, v20, -s44, s44
    V_VOP3      VOP3_MED3_F32, 21, V(21), 44, 44, 0x0, 0x8       ; v_med3_f32 v21, v21, -s44, s44
    V_VOP3      VOP3_MED3_F32, 22, V(22), 44, 44, 0x0, 0x8       ; v_med3_f32 v22, v22, -s44, s44
    V_VOP3      VOP3_MED3_F32, 23, V(23), 44, 44, 0x0, 0x8       ; v_med3_f32 v23, v23, -s44, s44
    V_VOP2      VOP2_ADD_F32, 28, V(16), 17                      ; v_add_f32_e32 v28, v16, v17
    V_VOP2      VOP2_ADD_F32, 29, V(18), 19                      ; v_add_f32_e32 v29, v18, v19
    V_VOP2      VOP2_ADD_F32, 30, V(20), 21                      ; v_add_f32_e32 v30, v20, v21
    V_VOP2      VOP2_ADD_F32, 31, V(22), 23                      ; v_add_f32_e32 v31, v22, v23
    V_VOP2      VOP2_ADD_F32, 28, V(28), 29                      ; v_add_f32_e32 v28, v28, v29
    V_VOP2      VOP2_ADD_F32, 30, V(30), 31                      ; v_add_f32_e32 v30, v30, v31
    V_VOP2      VOP2_ADD_F32, 28, V(28), 30                      ; v_add_f32_e32 v28, v28, v30
    DS_SWIZZLE  29, 28, 0x81f                                    ; ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 28, V(28), 29                      ; v_add_f32_e32 v28, v28, v29
    DS_SWIZZLE  29, 28, 0x41f                                    ; ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 28, V(28), 29                      ; v_add_f32_e32 v28, v28, v29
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
    DS_WRITE    DS_WRITE_B128, 7, 16, 0x0                        ; ds_store_b128 v7, v[16:19]
    V_VOPC      VOPC_EQ_U32, IK(0), 10                           ; v_cmp_eq_u32_e32 vcc_lo, 0, v10
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 37, R_VCC_LO              ; s_and_saveexec_b32 s37, vcc_lo
    DS_WRITE    DS_WRITE_B32, 8, 28, 0x500                       ; ds_store_b32 v8, v28 offset:1280
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 37                      ; s_mov_b32 exec_lo, s37
    S_WAITCNT   0, 7, 0                                          ; s_waitcnt vmcnt(0) lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 32, 12, 0x0                        ; ds_load_b128 v[32:35], v12
    DS_READ     DS_READ_B128, 36, 12, 0x10                       ; ds_load_b128 v[36:39], v12 offset:16
    V_VOP2      VOP2_AND_B32, 20, 27, 24                         ; v_and_b32_e32 v20, s27, v24
    V_VOP1      VOP1_CVT_F32_UBYTE0, 40, V(20)                   ; v_cvt_f32_ubyte0_e32 v40, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 40, V(40), 15           ; v_cvt_pk_rtz_f16_f32_e32 v40, v40, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 41, V(20)                   ; v_cvt_f32_ubyte2_e32 v41, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 41, V(41), 15           ; v_cvt_pk_rtz_f16_f32_e32 v41, v41, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 40, V(40), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v40, v40, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 41, V(41), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v41, v41, s30
    V_VOP2      VOP2_AND_B32, 20, 27, 25                         ; v_and_b32_e32 v20, s27, v25
    V_VOP1      VOP1_CVT_F32_UBYTE0, 42, V(20)                   ; v_cvt_f32_ubyte0_e32 v42, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 42, V(42), 15           ; v_cvt_pk_rtz_f16_f32_e32 v42, v42, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 43, V(20)                   ; v_cvt_f32_ubyte2_e32 v43, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 43, V(43), 15           ; v_cvt_pk_rtz_f16_f32_e32 v43, v43, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 42, V(42), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v42, v42, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 43, V(43), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v43, v43, s30
    V_VOP2      VOP2_AND_B32, 20, 27, 26                         ; v_and_b32_e32 v20, s27, v26
    V_VOP1      VOP1_CVT_F32_UBYTE0, 44, V(20)                   ; v_cvt_f32_ubyte0_e32 v44, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 44, V(44), 15           ; v_cvt_pk_rtz_f16_f32_e32 v44, v44, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 45, V(20)                   ; v_cvt_f32_ubyte2_e32 v45, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 45, V(45), 15           ; v_cvt_pk_rtz_f16_f32_e32 v45, v45, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 44, V(44), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v44, v44, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 45, V(45), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v45, v45, s30
    V_VOP2      VOP2_AND_B32, 20, 27, 27                         ; v_and_b32_e32 v20, s27, v27
    V_VOP1      VOP1_CVT_F32_UBYTE0, 46, V(20)                   ; v_cvt_f32_ubyte0_e32 v46, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 46, V(46), 15           ; v_cvt_pk_rtz_f16_f32_e32 v46, v46, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 47, V(20)                   ; v_cvt_f32_ubyte2_e32 v47, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 47, V(47), 15           ; v_cvt_pk_rtz_f16_f32_e32 v47, v47, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 46, V(46), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v46, v46, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 47, V(47), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v47, v47, s30
    V_VOP1      VOP1_MOV_B32, 48, IK(0)                          ; v_mov_b32_e32 v48, 0
    V_VOP1      VOP1_MOV_B32, 49, IK(0)                          ; v_mov_b32_e32 v49, 0
    V_VOP1      VOP1_MOV_B32, 50, IK(0)                          ; v_mov_b32_e32 v50, 0
    V_VOP1      VOP1_MOV_B32, 51, IK(0)                          ; v_mov_b32_e32 v51, 0
    V_VOP1      VOP1_MOV_B32, 52, IK(0)                          ; v_mov_b32_e32 v52, 0
    V_VOP1      VOP1_MOV_B32, 53, IK(0)                          ; v_mov_b32_e32 v53, 0
    V_VOP1      VOP1_MOV_B32, 54, IK(0)                          ; v_mov_b32_e32 v54, 0
    V_VOP1      VOP1_MOV_B32, 55, IK(0)                          ; v_mov_b32_e32 v55, 0
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    DS_READ     DS_READ_B128, 32, 12, 0x20                       ; ds_load_b128 v[32:35], v12 offset:32
    DS_READ     DS_READ_B128, 36, 12, 0x30                       ; ds_load_b128 v[36:39], v12 offset:48
    V_VOP2      VOP2_LSHRREV_B32, 20, IK(4), 24                  ; v_lshrrev_b32_e32 v20, 4, v24
    V_VOP2      VOP2_AND_B32, 20, 27, 20                         ; v_and_b32_e32 v20, s27, v20
    V_VOP1      VOP1_CVT_F32_UBYTE0, 40, V(20)                   ; v_cvt_f32_ubyte0_e32 v40, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 40, V(40), 15           ; v_cvt_pk_rtz_f16_f32_e32 v40, v40, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 41, V(20)                   ; v_cvt_f32_ubyte2_e32 v41, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 41, V(41), 15           ; v_cvt_pk_rtz_f16_f32_e32 v41, v41, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 40, V(40), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v40, v40, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 41, V(41), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v41, v41, s30
    V_VOP2      VOP2_LSHRREV_B32, 20, IK(4), 25                  ; v_lshrrev_b32_e32 v20, 4, v25
    V_VOP2      VOP2_AND_B32, 20, 27, 20                         ; v_and_b32_e32 v20, s27, v20
    V_VOP1      VOP1_CVT_F32_UBYTE0, 42, V(20)                   ; v_cvt_f32_ubyte0_e32 v42, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 42, V(42), 15           ; v_cvt_pk_rtz_f16_f32_e32 v42, v42, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 43, V(20)                   ; v_cvt_f32_ubyte2_e32 v43, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 43, V(43), 15           ; v_cvt_pk_rtz_f16_f32_e32 v43, v43, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 42, V(42), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v42, v42, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 43, V(43), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v43, v43, s30
    V_VOP2      VOP2_LSHRREV_B32, 20, IK(4), 26                  ; v_lshrrev_b32_e32 v20, 4, v26
    V_VOP2      VOP2_AND_B32, 20, 27, 20                         ; v_and_b32_e32 v20, s27, v20
    V_VOP1      VOP1_CVT_F32_UBYTE0, 44, V(20)                   ; v_cvt_f32_ubyte0_e32 v44, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 44, V(44), 15           ; v_cvt_pk_rtz_f16_f32_e32 v44, v44, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 45, V(20)                   ; v_cvt_f32_ubyte2_e32 v45, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 45, V(45), 15           ; v_cvt_pk_rtz_f16_f32_e32 v45, v45, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 44, V(44), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v44, v44, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 45, V(45), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v45, v45, s30
    V_VOP2      VOP2_LSHRREV_B32, 20, IK(4), 27                  ; v_lshrrev_b32_e32 v20, 4, v27
    V_VOP2      VOP2_AND_B32, 20, 27, 20                         ; v_and_b32_e32 v20, s27, v20
    V_VOP1      VOP1_CVT_F32_UBYTE0, 46, V(20)                   ; v_cvt_f32_ubyte0_e32 v46, v20
    V_VOP1      VOP1_CVT_F32_UBYTE1, 15, V(20)                   ; v_cvt_f32_ubyte1_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 46, V(46), 15           ; v_cvt_pk_rtz_f16_f32_e32 v46, v46, v15
    V_VOP1      VOP1_CVT_F32_UBYTE2, 47, V(20)                   ; v_cvt_f32_ubyte2_e32 v47, v20
    V_VOP1      VOP1_CVT_F32_UBYTE3, 15, V(20)                   ; v_cvt_f32_ubyte3_e32 v15, v20
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 47, V(47), 15           ; v_cvt_pk_rtz_f16_f32_e32 v47, v47, v15
    V_VOP3P     VOP3P_PK_ADD_F16, 46, V(46), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v46, v46, s30
    V_VOP3P     VOP3P_PK_ADD_F16, 47, V(47), 30, IK(0), 0x40, 0x3 ; v_pk_add_f16 v47, v47, s30
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), V(48), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]
    DS_READ     DS_READ_B32, 32, 9, 0x500                        ; ds_load_b32 v32, v9 offset:1280
    DS_READ     DS_READ_B32, 33, 9, 0x508                        ; ds_load_b32 v33, v9 offset:1288
    DS_READ     DS_READ_B32, 34, 9, 0x510                        ; ds_load_b32 v34, v9 offset:1296
    DS_READ     DS_READ_B32, 35, 9, 0x518                        ; ds_load_b32 v35, v9 offset:1304
    DS_READ     DS_READ_B32, 36, 9, 0x520                        ; ds_load_b32 v36, v9 offset:1312
    DS_READ     DS_READ_B32, 37, 9, 0x528                        ; ds_load_b32 v37, v9 offset:1320
    DS_READ     DS_READ_B32, 38, 9, 0x530                        ; ds_load_b32 v38, v9 offset:1328
    DS_READ     DS_READ_B32, 39, 9, 0x538                        ; ds_load_b32 v39, v9 offset:1336
    V_VOP1      VOP1_CVT_F32_F16, 15, V(14)                      ; v_cvt_f32_f16_e32 v15, v14
    V_VOP1      VOP1_CVT_F32_UBYTE0, 20, V(13)                   ; v_cvt_f32_ubyte0_e32 v20, v13
    V_VOP2      VOP2_MUL_F32, 15, V(15), 20                      ; v_mul_f32_e32 v15, v15, v20
    V_VOP2      VOP2_LSHRREV_B32, 21, IK(16), 14                 ; v_lshrrev_b32_e32 v21, 16, v14
    V_VOP1      VOP1_CVT_F32_F16, 21, V(21)                      ; v_cvt_f32_f16_e32 v21, v21
    V_VOP1      VOP1_CVT_F32_UBYTE1, 22, V(13)                   ; v_cvt_f32_ubyte1_e32 v22, v13
    V_VOP2      VOP2_MUL_F32, 21, V(21), 22                      ; v_mul_f32_e32 v21, v21, v22
    V_VOP2      VOP2_MUL_F32, 20, LIT, 15                        ; v_mul_f32_e32 v20, 0x41000000, v15
    dd          0x41000000
    V_VOP2      VOP2_SUB_F32, 20, V(20), 21                      ; v_sub_f32_e32 v20, v20, v21
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(15), 48                     ; v_fmac_f32_e32 v56, v15, v48
    V_VOP2      VOP2_FMAC_F32, 56, V(20), 32                     ; v_fmac_f32_e32 v56, v20, v32
    V_VOP2      VOP2_FMAC_F32, 57, V(15), 49                     ; v_fmac_f32_e32 v57, v15, v49
    V_VOP2      VOP2_FMAC_F32, 57, V(20), 33                     ; v_fmac_f32_e32 v57, v20, v33
    V_VOP2      VOP2_FMAC_F32, 58, V(15), 50                     ; v_fmac_f32_e32 v58, v15, v50
    V_VOP2      VOP2_FMAC_F32, 58, V(20), 34                     ; v_fmac_f32_e32 v58, v20, v34
    V_VOP2      VOP2_FMAC_F32, 59, V(15), 51                     ; v_fmac_f32_e32 v59, v15, v51
    V_VOP2      VOP2_FMAC_F32, 59, V(20), 35                     ; v_fmac_f32_e32 v59, v20, v35
    V_VOP2      VOP2_FMAC_F32, 60, V(15), 52                     ; v_fmac_f32_e32 v60, v15, v52
    V_VOP2      VOP2_FMAC_F32, 60, V(20), 36                     ; v_fmac_f32_e32 v60, v20, v36
    V_VOP2      VOP2_FMAC_F32, 61, V(15), 53                     ; v_fmac_f32_e32 v61, v15, v53
    V_VOP2      VOP2_FMAC_F32, 61, V(20), 37                     ; v_fmac_f32_e32 v61, v20, v37
    V_VOP2      VOP2_FMAC_F32, 62, V(15), 54                     ; v_fmac_f32_e32 v62, v15, v54
    V_VOP2      VOP2_FMAC_F32, 62, V(20), 38                     ; v_fmac_f32_e32 v62, v20, v38
    V_VOP2      VOP2_FMAC_F32, 63, V(15), 55                     ; v_fmac_f32_e32 v63, v15, v55
    V_VOP2      VOP2_FMAC_F32, 63, V(20), 39                     ; v_fmac_f32_e32 v63, v20, v39
    S_BARRIER                                                    ; s_barrier
    S_SOP2      SOP2_ADD_U32, 21, 21, IK(1)                      ; s_add_u32 s21, s21, 1
    S_SOPC      SOPC_CMP_LT_U32, 21, 35                          ; s_cmp_lt_u32 s21, s35
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                         ; s_cbranch_scc1 .Lloop
.store:
    V_VOP2      VOP2_ADD_NC_U32, 15, 14, 1                       ; v_add_nc_u32_e32 v15, s14, v1
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(2), 15                  ; v_lshlrev_b32_e32 v15, 2, v15
    V_VOP1      VOP1_MOV_B32, 20, V(2)                           ; v_mov_b32_e32 v20, v2
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 56, 8, 0                   ; global_store_b32 v21, v56, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 57, 8, 0                   ; global_store_b32 v21, v57, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 58, 8, 0                   ; global_store_b32 v21, v58, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 59, 8, 0                   ; global_store_b32 v21, v59, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 60, 8, 0                   ; global_store_b32 v21, v60, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 61, 8, 0                   ; global_store_b32 v21, v61, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 62, 8, 0                   ; global_store_b32 v21, v62, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 20, IK(2), 20                   ; v_add_nc_u32_e32 v20, 2, v20
    V_VOP3      VOP3_CMP_LT_U32, 106, V(20), 20, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v20, s20
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    V_VOP2      VOP2_ADD_NC_U32, 21, 43, 20                      ; v_add_nc_u32_e32 v21, s43, v20
    V_VOP2      VOP2_LSHLREV_B32, 21, IK(13), 21                 ; v_lshlrev_b32_e32 v21, 13, v21
    V_VOP2      VOP2_ADD_NC_U32, 21, V(15), 21                   ; v_add_nc_u32_e32 v21, v15, v21
    G_STOREX    GLOBAL_STORE_B32, 21, 63, 8, 0                   ; global_store_b32 v21, v63, s[8:9]
.done:
    S_ENDPGM                                                     ; s_endpgm
amd_gemm_q4k_moe512_wmma_code_end:
    S_CODE_END_PAD
amd_gemm_q4k_moe512_wmma_end:
%define AMD_GEMM_Q4K_MOE512_WMMA_SIZE (amd_gemm_q4k_moe512_wmma_end - amd_gemm_q4k_moe512_wmma_kd)
