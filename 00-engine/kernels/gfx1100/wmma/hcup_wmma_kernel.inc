; hcup_wmma_kernel.inc - RDNA3 (gfx1100) Matrix Core (WMMA) kernel.
;     tools/gen_wmma.py hcup
;   // doc: RDNA3 64x32 8-wave ping-pong software-pipelined Matrix Core hyper-connection up
;   (Q6_K, K=256, 4 streams fused, 4-weight/thread byte-parallel q6-32 unpack, exact f32 d*sc).
;     h_t[k] = silu(s_in * li_t[k]), k < 256 (staged once in H_lds[64][256] for all 4 streams)
;     g_{t,s}[i] = U[s*2048 + i] . h_t,  s < 4, i < 2048
;     out_t[i] = s_out * sum_s xn_t[s*2048 + i] * sigmoid(g_{t,s}[i])
;   // doc: Launch: workgroup 256, lds 40960, grid = (64 << m_shift) * 256, m_shift=ceil_log2(ceil(ntok/64)).
;   Kernarg (60 B): +0 U, +8 li, +16 xn, +24 out, +32 s_in, +36 s_out,
;                   +40 li_stride, +44 xn_stride, +48 out_stride, +52 ntok, +56 m_shift.
; Generated from hcup_wmma_kernel.s by tools/gen_wmma.py; verify_isa.sh checks the bytes.

AMD_KD amd_hcup_wmma_kd, amd_hcup_wmma_code, 64, 40960, RSRC1_GFX11(72), RSRC2_KARG_TGIDX
amd_hcup_wmma_code:
    S_LOAD      SMEM_LOAD_B256, 4, 0, 0x0                        ; s_load_b256 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_B128, 12, 0, 0x20                      ; s_load_b128 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_B128, 16, 0, 0x30                      ; s_load_b128 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                    ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 21, V(1)                 ; v_readfirstlane_b32 s21, v1
    S_SOP2      SOP2_LSHR_B32, 22, 21, IK(1)                     ; s_lshr_b32 s22, s21, 1
    S_SOP2      SOP2_AND_B32, 23, 21, IK(1)                      ; s_and_b32 s23, s21, 1
    V_VOP2      VOP2_AND_B32, 1, IK(15), 0                       ; v_and_b32_e32 v1, 15, v0
    V_VOP3      VOP3_BFE_U32, 2, V(0), IK(4), IK(1), 0x0, 0x0    ; v_bfe_u32 v2, v0, 4, 1
    V_VOP2      VOP2_LSHRREV_B32, 12, IK(2), 0                   ; v_lshrrev_b32_e32 v12, 2, v0
    V_VOP2      VOP2_AND_B32, 13, IK(3), 0                       ; v_and_b32_e32 v13, 3, v0
    V_VOP2      VOP2_LSHRREV_B32, 28, IK(3), 0                   ; v_lshrrev_b32_e32 v28, 3, v0
    V_VOP3      VOP3_BFE_U32, 29, V(0), IK(2), IK(1), 0x0, 0x0   ; v_bfe_u32 v29, v0, 2, 1
    V_VOP1      VOP1_MOV_B32, 56, IK(0)                          ; v_mov_b32_e32 v56, 0
    V_VOP1      VOP1_MOV_B32, 57, IK(0)                          ; v_mov_b32_e32 v57, 0
    V_VOP1      VOP1_MOV_B32, 58, IK(0)                          ; v_mov_b32_e32 v58, 0
    V_VOP1      VOP1_MOV_B32, 59, IK(0)                          ; v_mov_b32_e32 v59, 0
    V_VOP1      VOP1_MOV_B32, 60, IK(0)                          ; v_mov_b32_e32 v60, 0
    V_VOP1      VOP1_MOV_B32, 61, IK(0)                          ; v_mov_b32_e32 v61, 0
    V_VOP1      VOP1_MOV_B32, 62, IK(0)                          ; v_mov_b32_e32 v62, 0
    V_VOP1      VOP1_MOV_B32, 63, IK(0)                          ; v_mov_b32_e32 v63, 0
    S_SOPK      SOPK_MOVK_I32, 38, 0x210                         ; s_movk_i32 s38, 0x210
    V_VOP2      VOP2_MUL_U32_U24, 6, 38, 12                      ; v_mul_u32_u24_e32 v6, s38, v12
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(4), 13                  ; v_lshlrev_b32_e32 v14, 4, v13
    V_VOP2      VOP2_ADD_NC_U32, 6, V(6), 14                     ; v_add_nc_u32_e32 v6, v6, v14
    S_SOPK      SOPK_MOVK_I32, 39, 0x50                          ; s_movk_i32 s39, 0x50
    V_VOP2      VOP2_MUL_U32_U24, 7, 39, 28                      ; v_mul_u32_u24_e32 v7, s39, v28
    V_VOP2      VOP2_ADD_NC_U32, 7, V(7), 14                     ; v_add_nc_u32_e32 v7, v7, v14
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(3), 29                  ; v_lshlrev_b32_e32 v14, 3, v29
    V_VOP2      VOP2_ADD_NC_U32, 7, V(7), 14                     ; v_add_nc_u32_e32 v7, v7, v14
    S_SOP1      SOP1_MOV_B32, 40, LIT                            ; s_mov_b32 s40, 0x8400
    dd          0x00008400
    V_VOP2      VOP2_ADD_NC_U32, 7, 40, 7                        ; v_add_nc_u32_e32 v7, s40, v7
    V_VOP2      VOP2_AND_B32, 8, IK(31), 0                       ; v_and_b32_e32 v8, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 8, IK(2), 8                    ; v_lshlrev_b32_e32 v8, 2, v8
    S_SOP2      SOP2_LSHL_B32, 24, 21, IK(9)                     ; s_lshl_b32 s24, s21, 9
    V_VOP2      VOP2_ADD_NC_U32, 8, 24, 8                        ; v_add_nc_u32_e32 v8, s24, v8
    S_SOP2      SOP2_LSHL_B32, 34, 22, IK(4)                     ; s_lshl_b32 s34, s22, 4
    V_VOP2      VOP2_ADD_NC_U32, 9, 34, 1                        ; v_add_nc_u32_e32 v9, s34, v1
    V_VOP2      VOP2_MUL_U32_U24, 9, 38, 9                       ; v_mul_u32_u24_e32 v9, s38, v9
    S_SOP2      SOP2_LSHL_B32, 35, 23, IK(4)                     ; s_lshl_b32 s35, s23, 4
    V_VOP2      VOP2_ADD_NC_U32, 10, 35, 1                       ; v_add_nc_u32_e32 v10, s35, v1
    V_VOP2      VOP2_LSHLREV_B32, 11, IK(2), 10                  ; v_lshlrev_b32_e32 v11, 2, v10
    V_VOP2      VOP2_MUL_U32_U24, 10, 39, 10                     ; v_mul_u32_u24_e32 v10, s39, v10
    V_VOP2      VOP2_ADD_NC_U32, 10, 40, 10                      ; v_add_nc_u32_e32 v10, s40, v10
    S_SOP1      SOP1_MOV_B32, 30, LIT                            ; s_mov_b32 s30, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_SOPK      SOPK_MOVK_I32, 32, 0x80                          ; s_movk_i32 s32, 0x80
    S_SOPK      SOPK_MOVK_I32, 33, 0xe0                          ; s_movk_i32 s33, 0xe0
    S_SOP1      SOP1_MOV_B32, 45, LIT                            ; s_mov_b32 s45, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOP1      SOP1_MOV_B32, 46, LIT                            ; s_mov_b32 s46, 0x30303030
    dd          0x30303030
    S_SOP1      SOP1_MOV_B32, 47, LIT                            ; s_mov_b32 s47, 0xd000d000
    dd          0xD000D000
    S_SOP1      SOP1_MOV_B32, 62, LIT                            ; s_mov_b32 s62, 0x477fe000
    dd          0x477FE000
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 24, IK(1), 18                     ; s_lshl_b32 s24, 1, s18
    S_SOP2      SOP2_SUB_U32, 24, 24, IK(1)                      ; s_sub_u32 s24, s24, 1
    S_SOP2      SOP2_AND_B32, 19, 2, 24                          ; s_and_b32 s19, s2, s24
    S_SOP2      SOP2_LSHL_B32, 19, 19, IK(6)                     ; s_lshl_b32 s19, s19, 6
    S_SOPC      SOPC_CMP_LT_U32, 19, 17                          ; s_cmp_lt_u32 s19, s17
    S_CBRANCH   SOPP_CBRANCH_SCC0, .done                         ; s_cbranch_scc0 .Ldone
    S_SOP2      SOP2_LSHR_B32, 20, 2, 18                         ; s_lshr_b32 s20, s2, s18
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(5)                     ; s_lshl_b32 s20, s20, 5
    S_SOP2      SOP2_SUB_U32, 28, 17, IK(1)                      ; s_sub_u32 s28, s17, 1
    S_SOP2      SOP2_MUL_I32, 24, 20, 33                         ; s_mul_i32 s24, s20, s33
    S_SOP2      SOP2_ADD_U32, 4, 4, 24                           ; s_add_u32 s4, s4, s24
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                       ; s_addc_u32 s5, s5, 0
    V_VOP2      VOP2_ADD_NC_U32, 14, 19, 12                      ; v_add_nc_u32_e32 v14, s19, v12
    V_VOP2      VOP2_MIN_U32, 14, 28, 14                         ; v_min_u32_e32 v14, s28, v14
    V_VOP3      VOP3_MUL_LO_U32, 3, V(14), 14, IK(0), 0x0, 0x0   ; v_mul_lo_u32 v3, v14, s14
    V_VOP2      VOP2_LSHLREV_B32, 15, IK(5), 13                  ; v_lshlrev_b32_e32 v15, 5, v13
    V_VOP2      VOP2_ADD_NC_U32, 3, V(3), 15                     ; v_add_nc_u32_e32 v3, v3, v15
    G_LOADX     GLOBAL_LOAD_B128, 16, 3, 6, 0                    ; global_load_b128 v[16:19], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 20, 3, 6, 16                   ; global_load_b128 v[20:23], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 32, 3                        ; v_add_nc_u32_e32 v3, s32, v3
    S_SOP1      SOP1_MOV_B32, 29, IK(8)                          ; s_mov_b32 s29, 8
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
.pre_h:
    S_SOPC      SOPC_CMP_GT_U32, 29, IK(1)                       ; s_cmp_gt_u32 s29, 1
    S_CBRANCH   SOPP_CBRANCH_SCC0, .pre_h_nopf                   ; s_cbranch_scc0 .Lpre_h_nopf
    G_LOADX     GLOBAL_LOAD_B128, 24, 3, 6, 0                    ; global_load_b128 v[24:27], v3, s[6:7]
    G_LOADX     GLOBAL_LOAD_B128, 32, 3, 6, 16                   ; global_load_b128 v[32:35], v3, s[6:7] offset:16
    V_VOP2      VOP2_ADD_NC_U32, 3, 32, 3                        ; v_add_nc_u32_e32 v3, s32, v3
.pre_h_nopf:
    V_VOP2      VOP2_MUL_F32, 16, 12, 16                         ; v_mul_f32_e32 v16, s12, v16
    V_VOP2      VOP2_MUL_F32, 36, 30, 16                         ; v_mul_f32_e32 v36, s30, v16
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 16, V(16), 36                      ; v_mul_f32_e32 v16, v16, v36
    V_VOP2      VOP2_MUL_F32, 17, 12, 17                         ; v_mul_f32_e32 v17, s12, v17
    V_VOP2      VOP2_MUL_F32, 36, 30, 17                         ; v_mul_f32_e32 v36, s30, v17
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 17, V(17), 36                      ; v_mul_f32_e32 v17, v17, v36
    V_VOP2      VOP2_MUL_F32, 18, 12, 18                         ; v_mul_f32_e32 v18, s12, v18
    V_VOP2      VOP2_MUL_F32, 36, 30, 18                         ; v_mul_f32_e32 v36, s30, v18
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 18, V(18), 36                      ; v_mul_f32_e32 v18, v18, v36
    V_VOP2      VOP2_MUL_F32, 19, 12, 19                         ; v_mul_f32_e32 v19, s12, v19
    V_VOP2      VOP2_MUL_F32, 36, 30, 19                         ; v_mul_f32_e32 v36, s30, v19
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 19, V(19), 36                      ; v_mul_f32_e32 v19, v19, v36
    V_VOP2      VOP2_MUL_F32, 20, 12, 20                         ; v_mul_f32_e32 v20, s12, v20
    V_VOP2      VOP2_MUL_F32, 36, 30, 20                         ; v_mul_f32_e32 v36, s30, v20
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 20, V(20), 36                      ; v_mul_f32_e32 v20, v20, v36
    V_VOP2      VOP2_MUL_F32, 21, 12, 21                         ; v_mul_f32_e32 v21, s12, v21
    V_VOP2      VOP2_MUL_F32, 36, 30, 21                         ; v_mul_f32_e32 v36, s30, v21
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 21, V(21), 36                      ; v_mul_f32_e32 v21, v21, v36
    V_VOP2      VOP2_MUL_F32, 22, 12, 22                         ; v_mul_f32_e32 v22, s12, v22
    V_VOP2      VOP2_MUL_F32, 36, 30, 22                         ; v_mul_f32_e32 v36, s30, v22
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 22, V(22), 36                      ; v_mul_f32_e32 v22, v22, v36
    V_VOP2      VOP2_MUL_F32, 23, 12, 23                         ; v_mul_f32_e32 v23, s12, v23
    V_VOP2      VOP2_MUL_F32, 36, 30, 23                         ; v_mul_f32_e32 v36, s30, v23
    V_VOP1      VOP1_EXP_F32, 36, V(36)                          ; v_exp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 36, 242, 36                        ; v_add_f32_e32 v36, 1.0, v36
    V_VOP1      VOP1_RCP_F32, 36, V(36)                          ; v_rcp_f32_e32 v36, v36
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_MUL_F32, 23, V(23), 36                      ; v_mul_f32_e32 v23, v23, v36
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
    V_VOP2      VOP2_ADD_NC_U32, 6, IK(64), 6                    ; v_add_nc_u32_e32 v6, 64, v6
    S_SOP2      SOP2_SUB_U32, 29, 29, IK(1)                      ; s_sub_u32 s29, s29, 1
    S_SOPC      SOPC_CMP_EQ_U32, 29, IK(0)                       ; s_cmp_eq_u32 s29, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pre_h_done                   ; s_cbranch_scc1 .Lpre_h_done
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 16, V(24)                          ; v_mov_b32_e32 v16, v24
    V_VOP1      VOP1_MOV_B32, 20, V(32)                          ; v_mov_b32_e32 v20, v32
    V_VOP1      VOP1_MOV_B32, 17, V(25)                          ; v_mov_b32_e32 v17, v25
    V_VOP1      VOP1_MOV_B32, 21, V(33)                          ; v_mov_b32_e32 v21, v33
    V_VOP1      VOP1_MOV_B32, 18, V(26)                          ; v_mov_b32_e32 v18, v26
    V_VOP1      VOP1_MOV_B32, 22, V(34)                          ; v_mov_b32_e32 v22, v34
    V_VOP1      VOP1_MOV_B32, 19, V(27)                          ; v_mov_b32_e32 v19, v27
    V_VOP1      VOP1_MOV_B32, 23, V(35)                          ; v_mov_b32_e32 v23, v35
    S_CBRANCH   SOPP_BRANCH, .pre_h                              ; s_branch .Lpre_h
.pre_h_done:
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    V_VOP2      VOP2_MUL_U32_U24, 4, 33, 28                      ; v_mul_u32_u24_e32 v4, s33, v28
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(3), 13                  ; v_lshlrev_b32_e32 v14, 3, v13
    V_VOP2      VOP2_ADD_NC_U32, 4, V(4), 14                     ; v_add_nc_u32_e32 v4, v4, v14
    V_VOP2      VOP2_LSHLREV_B32, 14, IK(2), 29                  ; v_lshlrev_b32_e32 v14, 2, v29
    V_VOP2      VOP2_ADD_NC_U32, 4, V(4), 14                     ; v_add_nc_u32_e32 v4, v4, v14
    V_VOP2      VOP2_AND_B32, 14, IK(31), 0                      ; v_and_b32_e32 v14, 31, v0
    V_VOP2      VOP2_MUL_U32_U24, 12, 33, 14                     ; v_mul_u32_u24_e32 v12, s33, v14
    S_SOP2      SOP2_LSHL_B32, 24, 21, IK(2)                     ; s_lshl_b32 s24, s21, 2
    V_VOP2      VOP2_ADD_NC_U32, 5, 24, 12                       ; v_add_nc_u32_e32 v5, s24, v12
    S_SOP2      SOP2_ADD_U32, 42, 20, 35                         ; s_add_u32 s42, s20, s35
    V_VOP2      VOP2_ADD_NC_U32, 6, 42, 1                        ; v_add_nc_u32_e32 v6, s42, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 6                    ; v_lshlrev_b32_e32 v6, 2, v6
    S_SOP2      SOP2_ADD_U32, 36, 19, 34                         ; s_add_u32 s36, s19, s34
    S_SOP1      SOP1_MOV_B32, 43, LIT                            ; s_mov_b32 s43, 0x70000
    dd          0x00070000
    S_SOPK      SOPK_MOVK_I32, 44, 0x2000                        ; s_movk_i32 s44, 0x2000
    S_SOP1      SOP1_MOV_B32, 27, IK(0)                          ; s_mov_b32 s27, 0
.stream:
    G_LOADX     GLOBAL_LOAD_B32, 16, 4, 4, 0                     ; global_load_b32 v16, v4, s[4:5]
    G_LOADX     GLOBAL_LOAD_B32, 17, 4, 4, 32                    ; global_load_b32 v17, v4, s[4:5] offset:32
    G_LOADX     GLOBAL_LOAD_B32, 18, 4, 4, 128                   ; global_load_b32 v18, v4, s[4:5] offset:128
    S_SOPC      SOPC_CMP_LT_U32, 21, IK(4)                       ; s_cmp_lt_u32 s21, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_sc_ld                     ; s_cbranch_scc0 .Lno_sc_ld
    G_LOADX     GLOBAL_LOAD_B32, 19, 5, 4, 192                   ; global_load_b32 v19, v5, s[4:5] offset:192
    G_LOADX     GLOBAL_LOAD_U16, 20, 12, 4, 208                  ; global_load_u16 v20, v12, s[4:5] offset:208
.no_sc_ld:
    V_VOP1      VOP1_MOV_B32, 64, IK(0)                          ; v_mov_b32_e32 v64, 0
    V_VOP1      VOP1_MOV_B32, 65, IK(0)                          ; v_mov_b32_e32 v65, 0
    V_VOP1      VOP1_MOV_B32, 66, IK(0)                          ; v_mov_b32_e32 v66, 0
    V_VOP1      VOP1_MOV_B32, 67, IK(0)                          ; v_mov_b32_e32 v67, 0
    V_VOP1      VOP1_MOV_B32, 68, IK(0)                          ; v_mov_b32_e32 v68, 0
    V_VOP1      VOP1_MOV_B32, 69, IK(0)                          ; v_mov_b32_e32 v69, 0
    V_VOP1      VOP1_MOV_B32, 70, IK(0)                          ; v_mov_b32_e32 v70, 0
    V_VOP1      VOP1_MOV_B32, 71, IK(0)                          ; v_mov_b32_e32 v71, 0
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    S_SOPC      SOPC_CMP_LT_U32, 21, IK(4)                       ; s_cmp_lt_u32 s21, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .no_sc_st                     ; s_cbranch_scc0 .Lno_sc_st
    V_VOP1      VOP1_CVT_F32_F16, 20, V(20)                      ; v_cvt_f32_f16_e32 v20, v20
    V_VOP3      VOP3_BFE_I32, 21, V(19), IK(0), IK(8), 0x0, 0x0  ; v_bfe_i32 v21, v19, 0, 8
    V_VOP1      VOP1_CVT_F32_I32, 21, V(21)                      ; v_cvt_f32_i32_e32 v21, v21
    V_VOP2      VOP2_MUL_F32, 21, V(20), 21                      ; v_mul_f32_e32 v21, v20, v21
    DS_WRITE    DS_WRITE_B32, 8, 21, 0x9800                      ; ds_store_b32 v8, v21 offset:38912
    V_VOP3      VOP3_BFE_I32, 21, V(19), IK(8), IK(8), 0x0, 0x0  ; v_bfe_i32 v21, v19, 8, 8
    V_VOP1      VOP1_CVT_F32_I32, 21, V(21)                      ; v_cvt_f32_i32_e32 v21, v21
    V_VOP2      VOP2_MUL_F32, 21, V(20), 21                      ; v_mul_f32_e32 v21, v20, v21
    DS_WRITE    DS_WRITE_B32, 8, 21, 0x9880                      ; ds_store_b32 v8, v21 offset:39040
    V_VOP3      VOP3_BFE_I32, 21, V(19), IK(16), IK(8), 0x0, 0x0 ; v_bfe_i32 v21, v19, 16, 8
    V_VOP1      VOP1_CVT_F32_I32, 21, V(21)                      ; v_cvt_f32_i32_e32 v21, v21
    V_VOP2      VOP2_MUL_F32, 21, V(20), 21                      ; v_mul_f32_e32 v21, v20, v21
    DS_WRITE    DS_WRITE_B32, 8, 21, 0x9900                      ; ds_store_b32 v8, v21 offset:39168
    V_VOP3      VOP3_BFE_I32, 21, V(19), IK(24), IK(8), 0x0, 0x0 ; v_bfe_i32 v21, v19, 24, 8
    V_VOP1      VOP1_CVT_F32_I32, 21, V(21)                      ; v_cvt_f32_i32_e32 v21, v21
    V_VOP2      VOP2_MUL_F32, 21, V(20), 21                      ; v_mul_f32_e32 v21, v20, v21
    DS_WRITE    DS_WRITE_B32, 8, 21, 0x9980                      ; ds_store_b32 v8, v21 offset:39296
.no_sc_st:
    V_VOP2      VOP2_AND_B32, 22, 45, 16                         ; v_and_b32_e32 v22, s45, v16
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(4), 18                  ; v_lshlrev_b32_e32 v23, 4, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0x0                         ; ds_store_b64 v7, v[28:29]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x0                         ; ds_load_b128 v[32:35], v9
    DS_READ     DS_READ_B128, 36, 9, 0x10                        ; ds_load_b128 v[36:39], v9 offset:16
    DS_READ     DS_READ_B32, 14, 11, 0x9800                      ; ds_load_b32 v14, v11 offset:38912
    DS_READ     DS_READ_B32, 15, 11, 0x9880                      ; ds_load_b32 v15, v11 offset:39040
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0x20                        ; ds_load_b128 v[32:35], v9 offset:32
    DS_READ     DS_READ_B128, 36, 9, 0x30                        ; ds_load_b128 v[36:39], v9 offset:48
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_AND_B32, 22, 45, 17                         ; v_and_b32_e32 v22, s45, v17
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(2), 18                  ; v_lshlrev_b32_e32 v23, 2, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0xa00                       ; ds_store_b64 v7, v[28:29] offset:2560
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0xa00                      ; ds_load_b128 v[40:43], v10 offset:2560
    DS_READ     DS_READ_B128, 44, 10, 0xa10                      ; ds_load_b128 v[44:47], v10 offset:2576
    DS_READ     DS_READ_B128, 32, 9, 0x40                        ; ds_load_b128 v[32:35], v9 offset:64
    DS_READ     DS_READ_B128, 36, 9, 0x50                        ; ds_load_b128 v[36:39], v9 offset:80
    DS_READ     DS_READ_B32, 14, 11, 0x9900                      ; ds_load_b32 v14, v11 offset:39168
    DS_READ     DS_READ_B32, 15, 11, 0x9980                      ; ds_load_b32 v15, v11 offset:39296
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa20                      ; ds_load_b128 v[40:43], v10 offset:2592
    DS_READ     DS_READ_B128, 44, 10, 0xa30                      ; ds_load_b128 v[44:47], v10 offset:2608
    DS_READ     DS_READ_B128, 32, 9, 0x60                        ; ds_load_b128 v[32:35], v9 offset:96
    DS_READ     DS_READ_B128, 36, 9, 0x70                        ; ds_load_b128 v[36:39], v9 offset:112
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_LSHRREV_B32, 22, IK(4), 16                  ; v_lshrrev_b32_e32 v22, 4, v16
    V_VOP2      VOP2_AND_B32, 22, 45, 22                         ; v_and_b32_e32 v22, s45, v22
    V_VOP3      VOP3_AND_OR_B32, 22, V(18), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v18, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0x0                         ; ds_store_b64 v7, v[28:29]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x80                        ; ds_load_b128 v[32:35], v9 offset:128
    DS_READ     DS_READ_B128, 36, 9, 0x90                        ; ds_load_b128 v[36:39], v9 offset:144
    DS_READ     DS_READ_B32, 14, 11, 0x9a00                      ; ds_load_b32 v14, v11 offset:39424
    DS_READ     DS_READ_B32, 15, 11, 0x9a80                      ; ds_load_b32 v15, v11 offset:39552
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0xa0                        ; ds_load_b128 v[32:35], v9 offset:160
    DS_READ     DS_READ_B128, 36, 9, 0xb0                        ; ds_load_b128 v[36:39], v9 offset:176
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_LSHRREV_B32, 22, IK(4), 17                  ; v_lshrrev_b32_e32 v22, 4, v17
    V_VOP2      VOP2_AND_B32, 22, 45, 22                         ; v_and_b32_e32 v22, s45, v22
    V_VOP2      VOP2_LSHRREV_B32, 23, IK(2), 18                  ; v_lshrrev_b32_e32 v23, 2, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0xa00                       ; ds_store_b64 v7, v[28:29] offset:2560
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    G_LOADX     GLOBAL_LOAD_B32, 16, 4, 4, 64                    ; global_load_b32 v16, v4, s[4:5] offset:64
    G_LOADX     GLOBAL_LOAD_B32, 17, 4, 4, 96                    ; global_load_b32 v17, v4, s[4:5] offset:96
    G_LOADX     GLOBAL_LOAD_B32, 18, 4, 4, 160                   ; global_load_b32 v18, v4, s[4:5] offset:160
    DS_READ     DS_READ_B128, 40, 10, 0xa00                      ; ds_load_b128 v[40:43], v10 offset:2560
    DS_READ     DS_READ_B128, 44, 10, 0xa10                      ; ds_load_b128 v[44:47], v10 offset:2576
    DS_READ     DS_READ_B128, 32, 9, 0xc0                        ; ds_load_b128 v[32:35], v9 offset:192
    DS_READ     DS_READ_B128, 36, 9, 0xd0                        ; ds_load_b128 v[36:39], v9 offset:208
    DS_READ     DS_READ_B32, 14, 11, 0x9b00                      ; ds_load_b32 v14, v11 offset:39680
    DS_READ     DS_READ_B32, 15, 11, 0x9b80                      ; ds_load_b32 v15, v11 offset:39808
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa20                      ; ds_load_b128 v[40:43], v10 offset:2592
    DS_READ     DS_READ_B128, 44, 10, 0xa30                      ; ds_load_b128 v[44:47], v10 offset:2608
    DS_READ     DS_READ_B128, 32, 9, 0xe0                        ; ds_load_b128 v[32:35], v9 offset:224
    DS_READ     DS_READ_B128, 36, 9, 0xf0                        ; ds_load_b128 v[36:39], v9 offset:240
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_AND_B32, 22, 45, 16                         ; v_and_b32_e32 v22, s45, v16
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(4), 18                  ; v_lshlrev_b32_e32 v23, 4, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0x0                         ; ds_store_b64 v7, v[28:29]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x100                       ; ds_load_b128 v[32:35], v9 offset:256
    DS_READ     DS_READ_B128, 36, 9, 0x110                       ; ds_load_b128 v[36:39], v9 offset:272
    DS_READ     DS_READ_B32, 14, 11, 0x9c00                      ; ds_load_b32 v14, v11 offset:39936
    DS_READ     DS_READ_B32, 15, 11, 0x9c80                      ; ds_load_b32 v15, v11 offset:40064
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0x120                       ; ds_load_b128 v[32:35], v9 offset:288
    DS_READ     DS_READ_B128, 36, 9, 0x130                       ; ds_load_b128 v[36:39], v9 offset:304
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_AND_B32, 22, 45, 17                         ; v_and_b32_e32 v22, s45, v17
    V_VOP2      VOP2_LSHLREV_B32, 23, IK(2), 18                  ; v_lshlrev_b32_e32 v23, 2, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0xa00                       ; ds_store_b64 v7, v[28:29] offset:2560
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0xa00                      ; ds_load_b128 v[40:43], v10 offset:2560
    DS_READ     DS_READ_B128, 44, 10, 0xa10                      ; ds_load_b128 v[44:47], v10 offset:2576
    DS_READ     DS_READ_B128, 32, 9, 0x140                       ; ds_load_b128 v[32:35], v9 offset:320
    DS_READ     DS_READ_B128, 36, 9, 0x150                       ; ds_load_b128 v[36:39], v9 offset:336
    DS_READ     DS_READ_B32, 14, 11, 0x9d00                      ; ds_load_b32 v14, v11 offset:40192
    DS_READ     DS_READ_B32, 15, 11, 0x9d80                      ; ds_load_b32 v15, v11 offset:40320
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa20                      ; ds_load_b128 v[40:43], v10 offset:2592
    DS_READ     DS_READ_B128, 44, 10, 0xa30                      ; ds_load_b128 v[44:47], v10 offset:2608
    DS_READ     DS_READ_B128, 32, 9, 0x160                       ; ds_load_b128 v[32:35], v9 offset:352
    DS_READ     DS_READ_B128, 36, 9, 0x170                       ; ds_load_b128 v[36:39], v9 offset:368
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_LSHRREV_B32, 22, IK(4), 16                  ; v_lshrrev_b32_e32 v22, 4, v16
    V_VOP2      VOP2_AND_B32, 22, 45, 22                         ; v_and_b32_e32 v22, s45, v22
    V_VOP3      VOP3_AND_OR_B32, 22, V(18), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v18, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0x0                         ; ds_store_b64 v7, v[28:29]
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    DS_READ     DS_READ_B128, 40, 10, 0x0                        ; ds_load_b128 v[40:43], v10
    DS_READ     DS_READ_B128, 44, 10, 0x10                       ; ds_load_b128 v[44:47], v10 offset:16
    DS_READ     DS_READ_B128, 32, 9, 0x180                       ; ds_load_b128 v[32:35], v9 offset:384
    DS_READ     DS_READ_B128, 36, 9, 0x190                       ; ds_load_b128 v[36:39], v9 offset:400
    DS_READ     DS_READ_B32, 14, 11, 0x9e00                      ; ds_load_b32 v14, v11 offset:40448
    DS_READ     DS_READ_B32, 15, 11, 0x9e80                      ; ds_load_b32 v15, v11 offset:40576
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0x20                       ; ds_load_b128 v[40:43], v10 offset:32
    DS_READ     DS_READ_B128, 44, 10, 0x30                       ; ds_load_b128 v[44:47], v10 offset:48
    DS_READ     DS_READ_B128, 32, 9, 0x1a0                       ; ds_load_b128 v[32:35], v9 offset:416
    DS_READ     DS_READ_B128, 36, 9, 0x1b0                       ; ds_load_b128 v[36:39], v9 offset:432
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_LSHRREV_B32, 22, IK(4), 17                  ; v_lshrrev_b32_e32 v22, 4, v17
    V_VOP2      VOP2_AND_B32, 22, 45, 22                         ; v_and_b32_e32 v22, s45, v22
    V_VOP2      VOP2_LSHRREV_B32, 23, IK(2), 18                  ; v_lshrrev_b32_e32 v23, 2, v18
    V_VOP3      VOP3_AND_OR_B32, 22, V(23), 46, V(22), 0x0, 0x0  ; v_and_or_b32 v22, v23, s46, v22
    V_VOP1      VOP1_CVT_F32_UBYTE0, 28, V(22)                   ; v_cvt_f32_ubyte0_e32 v28, v22
    V_VOP1      VOP1_CVT_F32_UBYTE1, 29, V(22)                   ; v_cvt_f32_ubyte1_e32 v29, v22
    V_VOP1      VOP1_CVT_F32_UBYTE2, 24, V(22)                   ; v_cvt_f32_ubyte2_e32 v24, v22
    V_VOP1      VOP1_CVT_F32_UBYTE3, 25, V(22)                   ; v_cvt_f32_ubyte3_e32 v25, v22
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 28, V(28), 29           ; v_cvt_pk_rtz_f16_f32_e32 v28, v28, v29
    V_VOP2      VOP2_CVT_PK_RTZ_F16_F32, 29, V(24), 25           ; v_cvt_pk_rtz_f16_f32_e32 v29, v24, v25
    V_VOP3P     VOP3P_PK_ADD_F16, 28, V(28), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v28, v28, s47
    V_VOP3P     VOP3P_PK_ADD_F16, 29, V(29), 47, IK(0), 0x40, 0x3 ; v_pk_add_f16 v29, v29, s47
    DS_WRITE    DS_WRITE_B64, 7, 28, 0xa00                       ; ds_store_b64 v7, v[28:29] offset:2560
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                    ; s_barrier
    V_VOP2      VOP2_ADD_NC_U32, 3, 36, 2                        ; v_add_nc_u32_e32 v3, s36, v2
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 16, 32, 8, 0                    ; global_load_b32 v16, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 17, 32, 8, 0                    ; global_load_b32 v17, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 18, 32, 8, 0                    ; global_load_b32 v18, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 19, 32, 8, 0                    ; global_load_b32 v19, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 20, 32, 8, 0                    ; global_load_b32 v20, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 21, 32, 8, 0                    ; global_load_b32 v21, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 22, 32, 8, 0                    ; global_load_b32 v22, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 3, IK(2), 3                     ; v_add_nc_u32_e32 v3, 2, v3
    V_VOP2      VOP2_MIN_U32, 32, 28, 3                          ; v_min_u32_e32 v32, s28, v3
    V_VOP3      VOP3_MUL_LO_U32, 32, V(32), 15, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v32, v32, s15
    V_VOP2      VOP2_ADD_NC_U32, 32, V(32), 6                    ; v_add_nc_u32_e32 v32, v32, v6
    G_LOADX     GLOBAL_LOAD_B32, 23, 32, 8, 0                    ; global_load_b32 v23, v32, s[8:9]
    DS_READ     DS_READ_B128, 40, 10, 0xa00                      ; ds_load_b128 v[40:43], v10 offset:2560
    DS_READ     DS_READ_B128, 44, 10, 0xa10                      ; ds_load_b128 v[44:47], v10 offset:2576
    DS_READ     DS_READ_B128, 32, 9, 0x1c0                       ; ds_load_b128 v[32:35], v9 offset:448
    DS_READ     DS_READ_B128, 36, 9, 0x1d0                       ; ds_load_b128 v[36:39], v9 offset:464
    DS_READ     DS_READ_B32, 14, 11, 0x9f00                      ; ds_load_b32 v14, v11 offset:40704
    DS_READ     DS_READ_B32, 15, 11, 0x9f80                      ; ds_load_b32 v15, v11 offset:40832
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    DS_READ     DS_READ_B128, 40, 10, 0xa20                      ; ds_load_b128 v[40:43], v10 offset:2592
    DS_READ     DS_READ_B128, 44, 10, 0xa30                      ; ds_load_b128 v[44:47], v10 offset:2608
    DS_READ     DS_READ_B128, 32, 9, 0x1e0                       ; ds_load_b128 v[32:35], v9 offset:480
    DS_READ     DS_READ_B128, 36, 9, 0x1f0                       ; ds_load_b128 v[36:39], v9 offset:496
    V_VOP2      VOP2_FMAC_F32, 64, V(14), 48                     ; v_fmac_f32_e32 v64, v14, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(14), 49                     ; v_fmac_f32_e32 v65, v14, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(14), 50                     ; v_fmac_f32_e32 v66, v14, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(14), 51                     ; v_fmac_f32_e32 v67, v14, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(14), 52                     ; v_fmac_f32_e32 v68, v14, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(14), 53                     ; v_fmac_f32_e32 v69, v14, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(14), 54                     ; v_fmac_f32_e32 v70, v14, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(14), 55                     ; v_fmac_f32_e32 v71, v14, v55
    S_WAITCNT   63, 7, 0                                         ; s_waitcnt lgkmcnt(0)
    V_VOP3P     VOP3P_WMMA_F32_16X16X16_F16, 48, V(32), V(40), IK(0), 0x40, 0x3 ; v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0
    V_VOP2      VOP2_FMAC_F32, 64, V(15), 48                     ; v_fmac_f32_e32 v64, v15, v48
    V_VOP2      VOP2_FMAC_F32, 65, V(15), 49                     ; v_fmac_f32_e32 v65, v15, v49
    V_VOP2      VOP2_FMAC_F32, 66, V(15), 50                     ; v_fmac_f32_e32 v66, v15, v50
    V_VOP2      VOP2_FMAC_F32, 67, V(15), 51                     ; v_fmac_f32_e32 v67, v15, v51
    V_VOP2      VOP2_FMAC_F32, 68, V(15), 52                     ; v_fmac_f32_e32 v68, v15, v52
    V_VOP2      VOP2_FMAC_F32, 69, V(15), 53                     ; v_fmac_f32_e32 v69, v15, v53
    V_VOP2      VOP2_FMAC_F32, 70, V(15), 54                     ; v_fmac_f32_e32 v70, v15, v54
    V_VOP2      VOP2_FMAC_F32, 71, V(15), 55                     ; v_fmac_f32_e32 v71, v15, v55
    V_VOP2      VOP2_MUL_F32, 64, 30, 64                         ; v_mul_f32_e32 v64, s30, v64
    V_VOP2      VOP2_MUL_F32, 65, 30, 65                         ; v_mul_f32_e32 v65, s30, v65
    V_VOP2      VOP2_MUL_F32, 66, 30, 66                         ; v_mul_f32_e32 v66, s30, v66
    V_VOP2      VOP2_MUL_F32, 67, 30, 67                         ; v_mul_f32_e32 v67, s30, v67
    V_VOP2      VOP2_MUL_F32, 68, 30, 68                         ; v_mul_f32_e32 v68, s30, v68
    V_VOP2      VOP2_MUL_F32, 69, 30, 69                         ; v_mul_f32_e32 v69, s30, v69
    V_VOP2      VOP2_MUL_F32, 70, 30, 70                         ; v_mul_f32_e32 v70, s30, v70
    V_VOP2      VOP2_MUL_F32, 71, 30, 71                         ; v_mul_f32_e32 v71, s30, v71
    V_VOP1      VOP1_EXP_F32, 64, V(64)                          ; v_exp_f32_e32 v64, v64
    V_VOP1      VOP1_EXP_F32, 65, V(65)                          ; v_exp_f32_e32 v65, v65
    V_VOP1      VOP1_EXP_F32, 66, V(66)                          ; v_exp_f32_e32 v66, v66
    V_VOP1      VOP1_EXP_F32, 67, V(67)                          ; v_exp_f32_e32 v67, v67
    V_VOP1      VOP1_EXP_F32, 68, V(68)                          ; v_exp_f32_e32 v68, v68
    V_VOP1      VOP1_EXP_F32, 69, V(69)                          ; v_exp_f32_e32 v69, v69
    V_VOP1      VOP1_EXP_F32, 70, V(70)                          ; v_exp_f32_e32 v70, v70
    V_VOP1      VOP1_EXP_F32, 71, V(71)                          ; v_exp_f32_e32 v71, v71
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    V_VOP2      VOP2_ADD_F32, 64, 242, 64                        ; v_add_f32_e32 v64, 1.0, v64
    V_VOP2      VOP2_ADD_F32, 65, 242, 65                        ; v_add_f32_e32 v65, 1.0, v65
    V_VOP2      VOP2_ADD_F32, 66, 242, 66                        ; v_add_f32_e32 v66, 1.0, v66
    V_VOP2      VOP2_ADD_F32, 67, 242, 67                        ; v_add_f32_e32 v67, 1.0, v67
    V_VOP2      VOP2_ADD_F32, 68, 242, 68                        ; v_add_f32_e32 v68, 1.0, v68
    V_VOP2      VOP2_ADD_F32, 69, 242, 69                        ; v_add_f32_e32 v69, 1.0, v69
    V_VOP2      VOP2_ADD_F32, 70, 242, 70                        ; v_add_f32_e32 v70, 1.0, v70
    V_VOP2      VOP2_ADD_F32, 71, 242, 71                        ; v_add_f32_e32 v71, 1.0, v71
    V_VOP1      VOP1_RCP_F32, 64, V(64)                          ; v_rcp_f32_e32 v64, v64
    V_VOP1      VOP1_RCP_F32, 65, V(65)                          ; v_rcp_f32_e32 v65, v65
    V_VOP1      VOP1_RCP_F32, 66, V(66)                          ; v_rcp_f32_e32 v66, v66
    V_VOP1      VOP1_RCP_F32, 67, V(67)                          ; v_rcp_f32_e32 v67, v67
    V_VOP1      VOP1_RCP_F32, 68, V(68)                          ; v_rcp_f32_e32 v68, v68
    V_VOP1      VOP1_RCP_F32, 69, V(69)                          ; v_rcp_f32_e32 v69, v69
    V_VOP1      VOP1_RCP_F32, 70, V(70)                          ; v_rcp_f32_e32 v70, v70
    V_VOP1      VOP1_RCP_F32, 71, V(71)                          ; v_rcp_f32_e32 v71, v71
    S_SOPP      SOPP_WAITCNT_DEPCTR, 0xf9f                       ; s_waitcnt_depctr depctr_va_vdst(0)
    S_WAITCNT   0, 7, 63                                         ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_FMAC_F32, 56, V(16), 64                     ; v_fmac_f32_e32 v56, v16, v64
    V_VOP2      VOP2_FMAC_F32, 57, V(17), 65                     ; v_fmac_f32_e32 v57, v17, v65
    V_VOP2      VOP2_FMAC_F32, 58, V(18), 66                     ; v_fmac_f32_e32 v58, v18, v66
    V_VOP2      VOP2_FMAC_F32, 59, V(19), 67                     ; v_fmac_f32_e32 v59, v19, v67
    V_VOP2      VOP2_FMAC_F32, 60, V(20), 68                     ; v_fmac_f32_e32 v60, v20, v68
    V_VOP2      VOP2_FMAC_F32, 61, V(21), 69                     ; v_fmac_f32_e32 v61, v21, v69
    V_VOP2      VOP2_FMAC_F32, 62, V(22), 70                     ; v_fmac_f32_e32 v62, v22, v70
    V_VOP2      VOP2_FMAC_F32, 63, V(23), 71                     ; v_fmac_f32_e32 v63, v23, v71
    S_SOP2      SOP2_ADD_U32, 4, 4, 43                           ; s_add_u32 s4, s4, s43
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                       ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 44                           ; s_add_u32 s8, s8, s44
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                       ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_ADD_U32, 27, 27, IK(1)                      ; s_add_u32 s27, s27, 1
    S_SOPC      SOPC_CMP_LT_U32, 27, IK(4)                       ; s_cmp_lt_u32 s27, 4
    S_CBRANCH   SOPP_CBRANCH_SCC0, .phase3                       ; s_cbranch_scc0 .Lphase3
    S_BARRIER                                                    ; s_barrier
    S_CBRANCH   SOPP_BRANCH, .stream                             ; s_branch .Lstream
.phase3:
    V_VOP2      VOP2_MUL_F32, 56, 13, 56                         ; v_mul_f32_e32 v56, s13, v56
    V_VOP2      VOP2_MUL_F32, 57, 13, 57                         ; v_mul_f32_e32 v57, s13, v57
    V_VOP2      VOP2_MUL_F32, 58, 13, 58                         ; v_mul_f32_e32 v58, s13, v58
    V_VOP2      VOP2_MUL_F32, 59, 13, 59                         ; v_mul_f32_e32 v59, s13, v59
    V_VOP2      VOP2_MUL_F32, 60, 13, 60                         ; v_mul_f32_e32 v60, s13, v60
    V_VOP2      VOP2_MUL_F32, 61, 13, 61                         ; v_mul_f32_e32 v61, s13, v61
    V_VOP2      VOP2_MUL_F32, 62, 13, 62                         ; v_mul_f32_e32 v62, s13, v62
    V_VOP2      VOP2_MUL_F32, 63, 13, 63                         ; v_mul_f32_e32 v63, s13, v63
    V_VOP2      VOP2_ADD_NC_U32, 13, 36, 2                       ; v_add_nc_u32_e32 v13, s36, v2
    V_VOP3      VOP3_MUL_LO_U32, 14, V(13), 16, IK(0), 0x0, 0x0  ; v_mul_lo_u32 v14, v13, s16
    V_VOP2      VOP2_ADD_NC_U32, 14, V(14), 6                    ; v_add_nc_u32_e32 v14, v14, v6
    S_SOP2      SOP2_LSHL_B32, 37, 16, IK(1)                     ; s_lshl_b32 s37, s16, 1
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 56, 10, 0                  ; global_store_b32 v14, v56, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 57, 10, 0                  ; global_store_b32 v14, v57, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 58, 10, 0                  ; global_store_b32 v14, v58, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 59, 10, 0                  ; global_store_b32 v14, v59, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 60, 10, 0                  ; global_store_b32 v14, v60, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 61, 10, 0                  ; global_store_b32 v14, v61, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 62, 10, 0                  ; global_store_b32 v14, v62, s[10:11]
    V_VOP2      VOP2_ADD_NC_U32, 13, IK(2), 13                   ; v_add_nc_u32_e32 v13, 2, v13
    V_VOP2      VOP2_ADD_NC_U32, 14, 37, 14                      ; v_add_nc_u32_e32 v14, s37, v14
    V_VOP3      VOP3_CMP_LT_U32, 106, V(13), 17, IK(0), 0x0, 0x0 ; v_cmp_lt_u32_e64 vcc_lo, v13, s17
    S_SOP2      SOP2_AND_B32, R_EXEC_LO, R_EXEC_LO, R_VCC_LO     ; s_and_b32 exec_lo, exec_lo, vcc_lo
    S_CBRANCH   SOPP_CBRANCH_EXECZ, .done                        ; s_cbranch_execz .Ldone
    G_STOREX    GLOBAL_STORE_B32, 14, 63, 10, 0                  ; global_store_b32 v14, v63, s[10:11]
.done:
    S_ENDPGM                                                     ; s_endpgm
amd_hcup_wmma_code_end:
    S_CODE_END_PAD
amd_hcup_wmma_end:
%define AMD_HCUP_WMMA_SIZE (amd_hcup_wmma_end - amd_hcup_wmma_kd)
