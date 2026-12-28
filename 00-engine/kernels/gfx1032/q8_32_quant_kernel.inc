; q8_32_quant_kernel.inc - RDNA2 (gfx1032).
;   VRAM Q8_0 activation quantizer (32-element blocks, interleaved (d, bs) scales).
;   Preconditions: K % 512 == 0, WG=64, grid = ntok * 64. Output strides: xq=K, xd=K/4.
;   kernarg (32 B): +0 x (f32), +8 xq (i8), +16 xd (f32 d, bs pairs), +24 K, +28 xstr.
; Generated from q8_32_quant_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_q8_32_quant_kd, amd_q8_32_quant_code, 32, 0, RSRC1_GFX10(32), RSRC2_KARG_TGIDX
amd_q8_32_quant_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 0                  ; v_lshlrev_b32_e32 v2, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(3), 0                  ; v_lshlrev_b32_e32 v3, 3, v0
    V_VOP2      VOP2_LSHRREV_B32, 4, IK(2), 0                  ; v_lshrrev_b32_e32 v4, 2, v0
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(3), 4                  ; v_lshlrev_b32_e32 v4, 3, v4
    S_SOP1      SOP1_MOV_B32, 20, LIT                          ; s_mov_b32 s20, 0x7fffffff
    dd          0x7FFFFFFF
    S_SOP1      SOP1_MOV_B32, 21, LIT                          ; s_mov_b32 s21, 0xd800000
    dd          0x0D800000
    S_SOP1      SOP1_MOV_B32, 22, LIT                          ; s_mov_b32 s22, 0x42fe0000
    dd          0x42FE0000
    S_SOP1      SOP1_MOV_B32, 23, LIT                          ; s_mov_b32 s23, 0x3c010204
    dd          0x3C010204
    S_SOP1      SOP1_MOV_B32, 24, LIT                          ; s_mov_b32 s24, 0xc2fe0000
    dd          0xC2FE0000
    S_SOP1      SOP1_MOV_B32, 25, LIT                          ; s_mov_b32 s25, 0xff
    dd          0x000000FF
    S_SOPK      SOPK_MOVK_I32, 26, 0x800                       ; s_movk_i32 s26, 0x800
    S_SOPK      SOPK_MOVK_I32, 27, 0x200                       ; s_movk_i32 s27, 0x200
    S_SOPK      SOPK_MOVK_I32, 28, 0x80                        ; s_movk_i32 s28, 0x80
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_MUL_I32, 12, 2, 11                        ; s_mul_i32 s12, s2, s11
    S_SOP2      SOP2_ADD_U32, 4, 4, 12                         ; s_add_u32 s4, s4, s12
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_SOP2      SOP2_MUL_I32, 12, 2, 10                        ; s_mul_i32 s12, s2, s10
    S_SOP2      SOP2_ADD_U32, 6, 6, 12                         ; s_add_u32 s6, s6, s12
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_LSHR_B32, 12, 12, IK(2)                   ; s_lshr_b32 s12, s12, 2
    S_SOP2      SOP2_ADD_U32, 8, 8, 12                         ; s_add_u32 s8, s8, s12
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHR_B32, 18, 10, IK(9)                   ; s_lshr_b32 s18, s10, 9
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 4, 0                ; global_load_dwordx4 v[8:11], v2, s[4:5]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 4, 16              ; global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP2      VOP2_AND_B32, 16, 20, 8                        ; v_and_b32_e32 v16, s20, v8
    V_VOP2      VOP2_AND_B32, 17, 20, 9                        ; v_and_b32_e32 v17, s20, v9
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 10                       ; v_and_b32_e32 v17, s20, v10
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 11                       ; v_and_b32_e32 v17, s20, v11
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 12                       ; v_and_b32_e32 v17, s20, v12
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 13                       ; v_and_b32_e32 v17, s20, v13
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 14                       ; v_and_b32_e32 v17, s20, v14
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP2      VOP2_AND_B32, 17, 20, 15                       ; v_and_b32_e32 v17, s20, v15
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    DS_OP       DS_SWIZZLE_B32, 17, 16, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 16, V(16), 17                    ; v_max_f32_e32 v16, v16, v17
    V_VOP3      VOP3_MAX_F32, 16, V(16), 21, IK(0), 0x0, 0x0   ; v_max_f32_e64 v16, v16, s21
    V_VOP3      VOP3_MUL_F32, 18, V(16), 23, IK(0), 0x0, 0x0   ; v_mul_f32_e64 v18, v16, s23
    V_VOP1      VOP1_RCP_F32, 20, V(16)                        ; v_rcp_f32_e32 v20, v16
    V_VOP3      VOP3_MUL_F32, 20, V(20), 22, IK(0), 0x0, 0x0   ; v_mul_f32_e64 v20, v20, s22
    V_VOP1      VOP1_MOV_B32, 19, IK(0)                        ; v_mov_b32_e32 v19, 0
    V_VOP2      VOP2_MUL_F32, 8, V(8), 20                      ; v_mul_f32_e32 v8, v8, v20
    V_VOP3      VOP3_MAX_F32, 8, V(8), 24, IK(0), 0x0, 0x0     ; v_max_f32_e64 v8, v8, s24
    V_VOP3      VOP3_MIN_F32, 8, V(8), 22, IK(0), 0x0, 0x0     ; v_min_f32_e64 v8, v8, s22
    V_VOP1      VOP1_RNDNE_F32, 8, V(8)                        ; v_rndne_f32_e32 v8, v8
    V_VOP1      VOP1_CVT_I32_F32, 8, V(8)                      ; v_cvt_i32_f32_e32 v8, v8
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 8                  ; v_add_nc_u32_e32 v19, v19, v8
    V_VOP2      VOP2_MUL_F32, 9, V(9), 20                      ; v_mul_f32_e32 v9, v9, v20
    V_VOP3      VOP3_MAX_F32, 9, V(9), 24, IK(0), 0x0, 0x0     ; v_max_f32_e64 v9, v9, s24
    V_VOP3      VOP3_MIN_F32, 9, V(9), 22, IK(0), 0x0, 0x0     ; v_min_f32_e64 v9, v9, s22
    V_VOP1      VOP1_RNDNE_F32, 9, V(9)                        ; v_rndne_f32_e32 v9, v9
    V_VOP1      VOP1_CVT_I32_F32, 9, V(9)                      ; v_cvt_i32_f32_e32 v9, v9
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 9                  ; v_add_nc_u32_e32 v19, v19, v9
    V_VOP2      VOP2_MUL_F32, 10, V(10), 20                    ; v_mul_f32_e32 v10, v10, v20
    V_VOP3      VOP3_MAX_F32, 10, V(10), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v10, v10, s24
    V_VOP3      VOP3_MIN_F32, 10, V(10), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v10, v10, s22
    V_VOP1      VOP1_RNDNE_F32, 10, V(10)                      ; v_rndne_f32_e32 v10, v10
    V_VOP1      VOP1_CVT_I32_F32, 10, V(10)                    ; v_cvt_i32_f32_e32 v10, v10
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 10                 ; v_add_nc_u32_e32 v19, v19, v10
    V_VOP2      VOP2_MUL_F32, 11, V(11), 20                    ; v_mul_f32_e32 v11, v11, v20
    V_VOP3      VOP3_MAX_F32, 11, V(11), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v11, v11, s24
    V_VOP3      VOP3_MIN_F32, 11, V(11), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v11, v11, s22
    V_VOP1      VOP1_RNDNE_F32, 11, V(11)                      ; v_rndne_f32_e32 v11, v11
    V_VOP1      VOP1_CVT_I32_F32, 11, V(11)                    ; v_cvt_i32_f32_e32 v11, v11
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 11                 ; v_add_nc_u32_e32 v19, v19, v11
    V_VOP2      VOP2_MUL_F32, 12, V(12), 20                    ; v_mul_f32_e32 v12, v12, v20
    V_VOP3      VOP3_MAX_F32, 12, V(12), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v12, v12, s24
    V_VOP3      VOP3_MIN_F32, 12, V(12), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v12, v12, s22
    V_VOP1      VOP1_RNDNE_F32, 12, V(12)                      ; v_rndne_f32_e32 v12, v12
    V_VOP1      VOP1_CVT_I32_F32, 12, V(12)                    ; v_cvt_i32_f32_e32 v12, v12
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 12                 ; v_add_nc_u32_e32 v19, v19, v12
    V_VOP2      VOP2_MUL_F32, 13, V(13), 20                    ; v_mul_f32_e32 v13, v13, v20
    V_VOP3      VOP3_MAX_F32, 13, V(13), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v13, v13, s24
    V_VOP3      VOP3_MIN_F32, 13, V(13), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v13, v13, s22
    V_VOP1      VOP1_RNDNE_F32, 13, V(13)                      ; v_rndne_f32_e32 v13, v13
    V_VOP1      VOP1_CVT_I32_F32, 13, V(13)                    ; v_cvt_i32_f32_e32 v13, v13
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 13                 ; v_add_nc_u32_e32 v19, v19, v13
    V_VOP2      VOP2_MUL_F32, 14, V(14), 20                    ; v_mul_f32_e32 v14, v14, v20
    V_VOP3      VOP3_MAX_F32, 14, V(14), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v14, v14, s24
    V_VOP3      VOP3_MIN_F32, 14, V(14), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v14, v14, s22
    V_VOP1      VOP1_RNDNE_F32, 14, V(14)                      ; v_rndne_f32_e32 v14, v14
    V_VOP1      VOP1_CVT_I32_F32, 14, V(14)                    ; v_cvt_i32_f32_e32 v14, v14
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 14                 ; v_add_nc_u32_e32 v19, v19, v14
    V_VOP2      VOP2_MUL_F32, 15, V(15), 20                    ; v_mul_f32_e32 v15, v15, v20
    V_VOP3      VOP3_MAX_F32, 15, V(15), 24, IK(0), 0x0, 0x0   ; v_max_f32_e64 v15, v15, s24
    V_VOP3      VOP3_MIN_F32, 15, V(15), 22, IK(0), 0x0, 0x0   ; v_min_f32_e64 v15, v15, s22
    V_VOP1      VOP1_RNDNE_F32, 15, V(15)                      ; v_rndne_f32_e32 v15, v15
    V_VOP1      VOP1_CVT_I32_F32, 15, V(15)                    ; v_cvt_i32_f32_e32 v15, v15
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 15                 ; v_add_nc_u32_e32 v19, v19, v15
    V_VOP2      VOP2_AND_B32, 22, 25, 8                        ; v_and_b32_e32 v22, s25, v8
    V_VOP2      VOP2_AND_B32, 17, 25, 9                        ; v_and_b32_e32 v17, s25, v9
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(8), 17                ; v_lshlrev_b32_e32 v17, 8, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 10                       ; v_and_b32_e32 v17, s25, v10
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(16), 17               ; v_lshlrev_b32_e32 v17, 16, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 11                       ; v_and_b32_e32 v17, s25, v11
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(24), 17               ; v_lshlrev_b32_e32 v17, 24, v17
    V_VOP2      VOP2_OR_B32, 22, V(22), 17                     ; v_or_b32_e32 v22, v22, v17
    V_VOP2      VOP2_AND_B32, 23, 25, 12                       ; v_and_b32_e32 v23, s25, v12
    V_VOP2      VOP2_AND_B32, 17, 25, 13                       ; v_and_b32_e32 v17, s25, v13
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(8), 17                ; v_lshlrev_b32_e32 v17, 8, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 14                       ; v_and_b32_e32 v17, s25, v14
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(16), 17               ; v_lshlrev_b32_e32 v17, 16, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    V_VOP2      VOP2_AND_B32, 17, 25, 15                       ; v_and_b32_e32 v17, s25, v15
    V_VOP2      VOP2_LSHLREV_B32, 17, IK(24), 17               ; v_lshlrev_b32_e32 v17, 24, v17
    V_VOP2      VOP2_OR_B32, 23, V(23), 17                     ; v_or_b32_e32 v23, v23, v17
    G_STOREX    GLOBAL_STORE_DWORDX2, 3, 22, 6, 0              ; global_store_dwordx2 v3, v[22:23], s[6:7]
    DS_OP       DS_SWIZZLE_B32, 17, 19, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v19 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 17                 ; v_add_nc_u32_e32 v19, v19, v17
    DS_OP       DS_SWIZZLE_B32, 17, 19, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v19 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_NC_U32, 19, V(19), 17                 ; v_add_nc_u32_e32 v19, v19, v17
    V_VOP1      VOP1_CVT_F32_I32, 19, V(19)                    ; v_cvt_f32_i32_e32 v19, v19
    V_VOP2      VOP2_MUL_F32, 19, V(19), 18                    ; v_mul_f32_e32 v19, v19, v18
    S_SOP1      SOP1_MOV_B32, 29, R_EXEC_LO                    ; s_mov_b32 s29, exec_lo
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, LIT                   ; s_mov_b32 exec_lo, 0x11111111
    dd          0x11111111
    G_STOREX    GLOBAL_STORE_DWORDX2, 4, 18, 8, 0              ; global_store_dwordx2 v4, v[18:19], s[8:9]
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 29                    ; s_mov_b32 exec_lo, s29
    V_VOP2      VOP2_ADD_NC_U32, 2, 26, 2                      ; v_add_nc_u32_e32 v2, s26, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 27, 3                      ; v_add_nc_u32_e32 v3, s27, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 28, 4                      ; v_add_nc_u32_e32 v4, s28, v4
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    S_ENDPGM                                                   ; s_endpgm
amd_q8_32_quant_code_end:
    S_CODE_END_PAD
amd_q8_32_quant_end:
%define AMD_Q8_32_QUANT_SIZE (amd_q8_32_quant_end - amd_q8_32_quant_kd)
