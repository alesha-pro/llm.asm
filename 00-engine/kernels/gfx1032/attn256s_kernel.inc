; attn256s_kernel.inc - RDNA2 (gfx1032).
;   attn256s: group g = split * 16 + h (grid 16 * 17 * 256): q head h (dim 256, kv head h / 8)
;   against cells [split * 128, min(count, split * 128 + 128)) of the list (count at +0, cells
;   follow). Writes part[h * 17 + split] (1040 bytes): unnormalised softmax(q K^T scale) V (256
;   f32) relative to its max, then max and sum. Groups past the count exit at once.
;   attncomb: group h: combines the ceil(count / 128) parts, * sigmoid(gate),
;   gate = qg[h * 512 + 256 + t].
;   attn256s kernarg: +0 q [16][256], +8 K cache, +16 V cache ([kvh][max_seq][256] f16), +24 part,
;     +32 P, +40 u32 max_seq, +44 f32 scale, +48 qg, +56 cell list (same as attn256's).
;   attncomb kernarg: +0 part, +8 out [16][256], +16 qg, +24 cell list
; Generated from attn256s_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_attn256s_kd, amd_attn256s_code, 64, 1664, RSRC1_GFX10(72), RSRC2_KARG_TGIDX
amd_attn256s_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX4, 16, 0, 0x30                 ; s_load_dwordx4 s[16:19], s[0:1], 0x30
    V_VOP2      VOP2_LSHLREV_B32, 1, IK(2), 0                  ; v_lshlrev_b32_e32 v1, 2, v0
    V_VOP2      VOP2_LSHRREV_B32, 2, IK(5), 0                  ; v_lshrrev_b32_e32 v2, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 27, V(2)               ; v_readfirstlane_b32 s27, v2
    V_VOP2      VOP2_AND_B32, 2, IK(31), 0                     ; v_and_b32_e32 v2, 31, v0
    S_SOP2      SOP2_AND_B32, 30, 2, IK(15)                    ; s_and_b32 s30, s2, 15
    S_SOP2      SOP2_LSHR_B32, 31, 2, IK(4)                    ; s_lshr_b32 s31, s2, 4
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, 28, 18                           ; s_mov_b32 s28, s18
    S_SOP1      SOP1_MOV_B32, 29, 19                           ; s_mov_b32 s29, s19
    S_LOAD      SMEM_LOAD_DWORD, 19, 28, 0x0                   ; s_load_dword s19, s[28:29], 0x0
    S_SOP2      SOP2_MUL_I32, 33, 31, LIT                      ; s_mul_i32 s33, s31, 0x80
    dd          0x00000080
    S_SOP2      SOP2_LSHR_B32, 20, 30, IK(3)                   ; s_lshr_b32 s20, s30, 3
    S_SOP2      SOP2_MUL_I32, 20, 20, 14                       ; s_mul_i32 s20, s20, s14
    S_SOP2      SOP2_LSHL_B32, 20, 20, IK(9)                   ; s_lshl_b32 s20, s20, 9
    S_SOP2      SOP2_ADD_U32, 6, 6, 20                         ; s_add_u32 s6, s6, s20
    S_SOP2      SOP2_ADDC_U32, 7, 7, IK(0)                     ; s_addc_u32 s7, s7, 0
    S_SOP2      SOP2_ADD_U32, 8, 8, 20                         ; s_add_u32 s8, s8, s20
    S_SOP2      SOP2_ADDC_U32, 9, 9, IK(0)                     ; s_addc_u32 s9, s9, 0
    S_SOP2      SOP2_LSHL_B32, 21, 30, IK(10)                  ; s_lshl_b32 s21, s30, 10
    S_SOP2      SOP2_ADD_U32, 4, 4, 21                         ; s_add_u32 s4, s4, s21
    S_SOP2      SOP2_ADDC_U32, 5, 5, IK(0)                     ; s_addc_u32 s5, s5, 0
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOPC      SOPC_CMP_GE_U32, 33, 19                        ; s_cmp_ge_u32 s33, s19
    S_CBRANCH   SOPP_CBRANCH_SCC1, .end                        ; s_cbranch_scc1 .Lend
    S_SOP2      SOP2_SUB_U32, 34, 19, 33                       ; s_sub_u32 s34, s19, s33
    S_SOP2      SOP2_MIN_U32, 34, 34, LIT                      ; s_min_u32 s34, s34, 0x80
    dd          0x00000080
    G_LOADX     GLOBAL_LOAD_DWORD, 3, 1, 4, 0                  ; global_load_dword v3, v1, s[4:5]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    DS_OP       DS_WRITE_B32, 0, 1, 3, 0, 0x0                  ; ds_write_b32 v1, v3
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(5), 2                  ; v_lshlrev_b32_e32 v4, 5, v2
    V_VOP2      VOP2_LSHLREV_B32, 9, IK(4), 2                  ; v_lshlrev_b32_e32 v9, 4, v2
    V_VOP2      VOP2_LSHRREV_B32, 70, IK(1), 1                 ; v_lshrrev_b32_e32 v70, 1, v1
    DS_OP       DS_READ_B128, 20, 4, 0, 0, 0x0                 ; ds_read_b128 v[20:23], v4
    DS_OP       DS_READ_B128, 24, 4, 0, 0, 0x10                ; ds_read_b128 v[24:27], v4 offset:16
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHL_B32, 22, 27, IK(2)                   ; s_lshl_b32 s22, s27, 2
.score:
    S_SOPC      SOPC_CMP_GE_U32, 22, 34                        ; s_cmp_ge_u32 s22, s34
    S_CBRANCH   SOPP_CBRANCH_SCC1, .scored                     ; s_cbranch_scc1 .Lscored
    S_SOP2      SOP2_ADD_U32, 23, 22, 33                       ; s_add_u32 s23, s22, s33
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(2)                   ; s_lshl_b32 s23, s23, 2
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(4)                    ; s_add_u32 s23, s23, 4
    S_LOAD_SO   SMEM_LOAD_DWORDX4, 40, 28, 23, 0x0             ; s_load_dwordx4 s[40:43], s[28:29], s23
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(0)                    ; s_add_u32 s24, s22, 0
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 40, 40, IK(0)                ; s_cselect_b32 s40, s40, 0
    S_SOP2      SOP2_LSHL_B32, 40, 40, IK(9)                   ; s_lshl_b32 s40, s40, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(1)                    ; s_add_u32 s24, s22, 1
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 41, 41, IK(0)                ; s_cselect_b32 s41, s41, 0
    S_SOP2      SOP2_LSHL_B32, 41, 41, IK(9)                   ; s_lshl_b32 s41, s41, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(2)                    ; s_add_u32 s24, s22, 2
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 42, 42, IK(0)                ; s_cselect_b32 s42, s42, 0
    S_SOP2      SOP2_LSHL_B32, 42, 42, IK(9)                   ; s_lshl_b32 s42, s42, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(3)                    ; s_add_u32 s24, s22, 3
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 43, 43, IK(0)                ; s_cselect_b32 s43, s43, 0
    S_SOP2      SOP2_LSHL_B32, 43, 43, IK(9)                   ; s_lshl_b32 s43, s43, 9
    V_VOP2      VOP2_ADD_NC_U32, 5, 40, 9                      ; v_add_nc_u32_e32 v5, s40, v9
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 5, 6, 0               ; global_load_dwordx4 v[32:35], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 41, 9                      ; v_add_nc_u32_e32 v5, s41, v9
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 5, 6, 0               ; global_load_dwordx4 v[40:43], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 42, 9                      ; v_add_nc_u32_e32 v5, s42, v9
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 5, 6, 0               ; global_load_dwordx4 v[48:51], v5, s[6:7]
    V_VOP2      VOP2_ADD_NC_U32, 5, 43, 9                      ; v_add_nc_u32_e32 v5, s43, v9
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 5, 6, 0               ; global_load_dwordx4 v[56:59], v5, s[6:7]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 28, V(32)                    ; v_cvt_f32_f16_e32 v28, v32
    V_VOP2      VOP2_LSHRREV_B32, 29, IK(16), 32               ; v_lshrrev_b32_e32 v29, 16, v32
    V_VOP1      VOP1_CVT_F32_F16, 29, V(29)                    ; v_cvt_f32_f16_e32 v29, v29
    V_VOP1      VOP1_CVT_F32_F16, 30, V(33)                    ; v_cvt_f32_f16_e32 v30, v33
    V_VOP2      VOP2_LSHRREV_B32, 31, IK(16), 33               ; v_lshrrev_b32_e32 v31, 16, v33
    V_VOP1      VOP1_CVT_F32_F16, 31, V(31)                    ; v_cvt_f32_f16_e32 v31, v31
    V_VOP1      VOP1_CVT_F32_F16, 32, V(34)                    ; v_cvt_f32_f16_e32 v32, v34
    V_VOP2      VOP2_LSHRREV_B32, 33, IK(16), 34               ; v_lshrrev_b32_e32 v33, 16, v34
    V_VOP1      VOP1_CVT_F32_F16, 33, V(33)                    ; v_cvt_f32_f16_e32 v33, v33
    V_VOP1      VOP1_CVT_F32_F16, 34, V(35)                    ; v_cvt_f32_f16_e32 v34, v35
    V_VOP2      VOP2_LSHRREV_B32, 35, IK(16), 35               ; v_lshrrev_b32_e32 v35, 16, v35
    V_VOP1      VOP1_CVT_F32_F16, 35, V(35)                    ; v_cvt_f32_f16_e32 v35, v35
    V_VOP1      VOP1_CVT_F32_F16, 36, V(40)                    ; v_cvt_f32_f16_e32 v36, v40
    V_VOP2      VOP2_LSHRREV_B32, 37, IK(16), 40               ; v_lshrrev_b32_e32 v37, 16, v40
    V_VOP1      VOP1_CVT_F32_F16, 37, V(37)                    ; v_cvt_f32_f16_e32 v37, v37
    V_VOP1      VOP1_CVT_F32_F16, 38, V(41)                    ; v_cvt_f32_f16_e32 v38, v41
    V_VOP2      VOP2_LSHRREV_B32, 39, IK(16), 41               ; v_lshrrev_b32_e32 v39, 16, v41
    V_VOP1      VOP1_CVT_F32_F16, 39, V(39)                    ; v_cvt_f32_f16_e32 v39, v39
    V_VOP1      VOP1_CVT_F32_F16, 40, V(42)                    ; v_cvt_f32_f16_e32 v40, v42
    V_VOP2      VOP2_LSHRREV_B32, 41, IK(16), 42               ; v_lshrrev_b32_e32 v41, 16, v42
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(43)                    ; v_cvt_f32_f16_e32 v42, v43
    V_VOP2      VOP2_LSHRREV_B32, 43, IK(16), 43               ; v_lshrrev_b32_e32 v43, 16, v43
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP1      VOP1_CVT_F32_F16, 44, V(48)                    ; v_cvt_f32_f16_e32 v44, v48
    V_VOP2      VOP2_LSHRREV_B32, 45, IK(16), 48               ; v_lshrrev_b32_e32 v45, 16, v48
    V_VOP1      VOP1_CVT_F32_F16, 45, V(45)                    ; v_cvt_f32_f16_e32 v45, v45
    V_VOP1      VOP1_CVT_F32_F16, 46, V(49)                    ; v_cvt_f32_f16_e32 v46, v49
    V_VOP2      VOP2_LSHRREV_B32, 47, IK(16), 49               ; v_lshrrev_b32_e32 v47, 16, v49
    V_VOP1      VOP1_CVT_F32_F16, 47, V(47)                    ; v_cvt_f32_f16_e32 v47, v47
    V_VOP1      VOP1_CVT_F32_F16, 48, V(50)                    ; v_cvt_f32_f16_e32 v48, v50
    V_VOP2      VOP2_LSHRREV_B32, 49, IK(16), 50               ; v_lshrrev_b32_e32 v49, 16, v50
    V_VOP1      VOP1_CVT_F32_F16, 49, V(49)                    ; v_cvt_f32_f16_e32 v49, v49
    V_VOP1      VOP1_CVT_F32_F16, 50, V(51)                    ; v_cvt_f32_f16_e32 v50, v51
    V_VOP2      VOP2_LSHRREV_B32, 51, IK(16), 51               ; v_lshrrev_b32_e32 v51, 16, v51
    V_VOP1      VOP1_CVT_F32_F16, 51, V(51)                    ; v_cvt_f32_f16_e32 v51, v51
    V_VOP1      VOP1_CVT_F32_F16, 52, V(56)                    ; v_cvt_f32_f16_e32 v52, v56
    V_VOP2      VOP2_LSHRREV_B32, 53, IK(16), 56               ; v_lshrrev_b32_e32 v53, 16, v56
    V_VOP1      VOP1_CVT_F32_F16, 53, V(53)                    ; v_cvt_f32_f16_e32 v53, v53
    V_VOP1      VOP1_CVT_F32_F16, 54, V(57)                    ; v_cvt_f32_f16_e32 v54, v57
    V_VOP2      VOP2_LSHRREV_B32, 55, IK(16), 57               ; v_lshrrev_b32_e32 v55, 16, v57
    V_VOP1      VOP1_CVT_F32_F16, 55, V(55)                    ; v_cvt_f32_f16_e32 v55, v55
    V_VOP1      VOP1_CVT_F32_F16, 56, V(58)                    ; v_cvt_f32_f16_e32 v56, v58
    V_VOP2      VOP2_LSHRREV_B32, 57, IK(16), 58               ; v_lshrrev_b32_e32 v57, 16, v58
    V_VOP1      VOP1_CVT_F32_F16, 57, V(57)                    ; v_cvt_f32_f16_e32 v57, v57
    V_VOP1      VOP1_CVT_F32_F16, 58, V(59)                    ; v_cvt_f32_f16_e32 v58, v59
    V_VOP2      VOP2_LSHRREV_B32, 59, IK(16), 59               ; v_lshrrev_b32_e32 v59, 16, v59
    V_VOP1      VOP1_CVT_F32_F16, 59, V(59)                    ; v_cvt_f32_f16_e32 v59, v59
    V_VOP2      VOP2_MUL_F32, 60, V(28), 20                    ; v_mul_f32_e32 v60, v28, v20
    V_VOP2      VOP2_FMAC_F32, 60, V(29), 21                   ; v_fmac_f32_e32 v60, v29, v21
    V_VOP2      VOP2_FMAC_F32, 60, V(30), 22                   ; v_fmac_f32_e32 v60, v30, v22
    V_VOP2      VOP2_FMAC_F32, 60, V(31), 23                   ; v_fmac_f32_e32 v60, v31, v23
    V_VOP2      VOP2_FMAC_F32, 60, V(32), 24                   ; v_fmac_f32_e32 v60, v32, v24
    V_VOP2      VOP2_FMAC_F32, 60, V(33), 25                   ; v_fmac_f32_e32 v60, v33, v25
    V_VOP2      VOP2_FMAC_F32, 60, V(34), 26                   ; v_fmac_f32_e32 v60, v34, v26
    V_VOP2      VOP2_FMAC_F32, 60, V(35), 27                   ; v_fmac_f32_e32 v60, v35, v27
    V_VOP2      VOP2_MUL_F32, 61, V(36), 20                    ; v_mul_f32_e32 v61, v36, v20
    V_VOP2      VOP2_FMAC_F32, 61, V(37), 21                   ; v_fmac_f32_e32 v61, v37, v21
    V_VOP2      VOP2_FMAC_F32, 61, V(38), 22                   ; v_fmac_f32_e32 v61, v38, v22
    V_VOP2      VOP2_FMAC_F32, 61, V(39), 23                   ; v_fmac_f32_e32 v61, v39, v23
    V_VOP2      VOP2_FMAC_F32, 61, V(40), 24                   ; v_fmac_f32_e32 v61, v40, v24
    V_VOP2      VOP2_FMAC_F32, 61, V(41), 25                   ; v_fmac_f32_e32 v61, v41, v25
    V_VOP2      VOP2_FMAC_F32, 61, V(42), 26                   ; v_fmac_f32_e32 v61, v42, v26
    V_VOP2      VOP2_FMAC_F32, 61, V(43), 27                   ; v_fmac_f32_e32 v61, v43, v27
    V_VOP2      VOP2_MUL_F32, 62, V(44), 20                    ; v_mul_f32_e32 v62, v44, v20
    V_VOP2      VOP2_FMAC_F32, 62, V(45), 21                   ; v_fmac_f32_e32 v62, v45, v21
    V_VOP2      VOP2_FMAC_F32, 62, V(46), 22                   ; v_fmac_f32_e32 v62, v46, v22
    V_VOP2      VOP2_FMAC_F32, 62, V(47), 23                   ; v_fmac_f32_e32 v62, v47, v23
    V_VOP2      VOP2_FMAC_F32, 62, V(48), 24                   ; v_fmac_f32_e32 v62, v48, v24
    V_VOP2      VOP2_FMAC_F32, 62, V(49), 25                   ; v_fmac_f32_e32 v62, v49, v25
    V_VOP2      VOP2_FMAC_F32, 62, V(50), 26                   ; v_fmac_f32_e32 v62, v50, v26
    V_VOP2      VOP2_FMAC_F32, 62, V(51), 27                   ; v_fmac_f32_e32 v62, v51, v27
    V_VOP2      VOP2_MUL_F32, 63, V(52), 20                    ; v_mul_f32_e32 v63, v52, v20
    V_VOP2      VOP2_FMAC_F32, 63, V(53), 21                   ; v_fmac_f32_e32 v63, v53, v21
    V_VOP2      VOP2_FMAC_F32, 63, V(54), 22                   ; v_fmac_f32_e32 v63, v54, v22
    V_VOP2      VOP2_FMAC_F32, 63, V(55), 23                   ; v_fmac_f32_e32 v63, v55, v23
    V_VOP2      VOP2_FMAC_F32, 63, V(56), 24                   ; v_fmac_f32_e32 v63, v56, v24
    V_VOP2      VOP2_FMAC_F32, 63, V(57), 25                   ; v_fmac_f32_e32 v63, v57, v25
    V_VOP2      VOP2_FMAC_F32, 63, V(58), 26                   ; v_fmac_f32_e32 v63, v58, v26
    V_VOP2      VOP2_FMAC_F32, 63, V(59), 27                   ; v_fmac_f32_e32 v63, v59, v27
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x401f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x401f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x401f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x401f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x201f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x201f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x201f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x201f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x101f           ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x101f           ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x101f           ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x101f           ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x81f            ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x81f            ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x81f            ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x81f            ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    DS_OP       DS_SWIZZLE_B32, 64, 60, 0, 0, 0x41f            ; ds_swizzle_b32 v64, v60 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 65, 61, 0, 0, 0x41f            ; ds_swizzle_b32 v65, v61 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 66, 62, 0, 0, 0x41f            ; ds_swizzle_b32 v66, v62 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 67, 63, 0, 0, 0x41f            ; ds_swizzle_b32 v67, v63 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 60, V(60), 64                    ; v_add_f32_e32 v60, v60, v64
    V_VOP2      VOP2_ADD_F32, 61, V(61), 65                    ; v_add_f32_e32 v61, v61, v65
    V_VOP2      VOP2_ADD_F32, 62, V(62), 66                    ; v_add_f32_e32 v62, v62, v66
    V_VOP2      VOP2_ADD_F32, 63, V(63), 67                    ; v_add_f32_e32 v63, v63, v67
    S_SOP2      SOP2_LSHL_B32, 23, 22, IK(2)                   ; s_lshl_b32 s23, s22, 2
    V_VOP1      VOP1_MOV_B32, 7, 23                            ; v_mov_b32_e32 v7, s23
    V_VOP2      VOP2_MUL_F32, 60, 15, 60                       ; v_mul_f32_e32 v60, s15, v60
    DS_OP       DS_WRITE_B32, 0, 7, 60, 0, 0x400               ; ds_write_b32 v7, v60 offset:1024
    V_VOP2      VOP2_MUL_F32, 61, 15, 61                       ; v_mul_f32_e32 v61, s15, v61
    DS_OP       DS_WRITE_B32, 0, 7, 61, 0, 0x404               ; ds_write_b32 v7, v61 offset:1028
    V_VOP2      VOP2_MUL_F32, 62, 15, 62                       ; v_mul_f32_e32 v62, s15, v62
    DS_OP       DS_WRITE_B32, 0, 7, 62, 0, 0x408               ; ds_write_b32 v7, v62 offset:1032
    V_VOP2      VOP2_MUL_F32, 63, 15, 63                       ; v_mul_f32_e32 v63, s15, v63
    DS_OP       DS_WRITE_B32, 0, 7, 63, 0, 0x40c               ; ds_write_b32 v7, v63 offset:1036
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(32)                   ; s_add_u32 s22, s22, 32
    S_CBRANCH   SOPP_BRANCH, .score                            ; s_branch .Lscore
.scored:
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 6, LIT                           ; v_mov_b32_e32 v6, 0xff800000
    dd          0xFF800000
    V_VOPC      VOPC_GT_U32, 34, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s34, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    DS_OP       DS_READ_B32, 6, 1, 0, 0, 0x400                 ; ds_read_b32 v6, v1 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 6, V(6), 7                       ; v_max_f32_e32 v6, v6, v7
    V_VOP2      VOP2_LSHRREV_B32, 10, IK(5), 0                 ; v_lshrrev_b32_e32 v10, 5, v0
    V_VOP2      VOP2_LSHLREV_B32, 10, IK(2), 10                ; v_lshlrev_b32_e32 v10, 2, v10
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x640               ; ds_write_b32 v10, v6 offset:1600
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    V_VOP1      VOP1_MOV_B32, 11, IK(0)                        ; v_mov_b32_e32 v11, 0
    DS_OP       DS_READ_B128, 12, 11, 0, 0, 0x640              ; ds_read_b128 v[12:15], v11 offset:1600
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x650              ; ds_read_b128 v[16:19], v11 offset:1616
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_MAX_F32, 12, V(12), 13                    ; v_max_f32_e32 v12, v12, v13
    V_VOP2      VOP2_MAX_F32, 12, V(14), 12                    ; v_max_f32_e32 v12, v14, v12
    V_VOP2      VOP2_MAX_F32, 12, V(15), 12                    ; v_max_f32_e32 v12, v15, v12
    V_VOP2      VOP2_MAX_F32, 12, V(16), 12                    ; v_max_f32_e32 v12, v16, v12
    V_VOP2      VOP2_MAX_F32, 12, V(17), 12                    ; v_max_f32_e32 v12, v17, v12
    V_VOP2      VOP2_MAX_F32, 12, V(18), 12                    ; v_max_f32_e32 v12, v18, v12
    V_VOP2      VOP2_MAX_F32, 12, V(19), 12                    ; v_max_f32_e32 v12, v19, v12
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    V_VOPC      VOPC_GT_U32, 34, 0                             ; v_cmp_gt_u32_e32 vcc_lo, s34, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    DS_OP       DS_READ_B32, 8, 1, 0, 0, 0x400                 ; ds_read_b32 v8, v1 offset:1024
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_SUB_F32, 8, V(8), 12                      ; v_sub_f32_e32 v8, v8, v12
    V_VOP2      VOP2_MUL_F32, 8, LIT, 8                        ; v_mul_f32_e32 v8, 0x3fb8aa3b, v8
    dd          0x3FB8AA3B
    V_VOP1      VOP1_EXP_F32, 8, V(8)                          ; v_exp_f32_e32 v8, v8
    V_VOP1      VOP1_MOV_B32, 6, V(8)                          ; v_mov_b32_e32 v6, v8
    DS_OP       DS_WRITE_B32, 0, 1, 8, 0, 0x400                ; ds_write_b32 v1, v8 offset:1024
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    V_VOPC      VOPC_GT_U32, IK(8), 0                          ; v_cmp_gt_u32_e32 vcc_lo, 8, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    S_SOP2      SOP2_LSHL_B32, 23, 34, IK(2)                   ; s_lshl_b32 s23, s34, 2
    V_VOP2      VOP2_ADD_NC_U32, 9, 23, 1                      ; v_add_nc_u32_e32 v9, s23, v1
    V_VOP1      VOP1_MOV_B32, 8, IK(0)                         ; v_mov_b32_e32 v8, 0
    DS_OP       DS_WRITE_B32, 0, 9, 8, 0, 0x400                ; ds_write_b32 v9, v8 offset:1024
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, 24                    ; s_mov_b32 exec_lo, s24
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x401f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x201f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x101f             ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x81f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_SWIZZLE_B32, 7, 6, 0, 0, 0x41f              ; ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 6, V(6), 7                       ; v_add_f32_e32 v6, v6, v7
    DS_OP       DS_WRITE_B32, 0, 10, 6, 0, 0x660               ; ds_write_b32 v10, v6 offset:1632
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_BARRIER                                                  ; s_barrier
    DS_OP       DS_READ_B128, 16, 11, 0, 0, 0x660              ; ds_read_b128 v[16:19], v11 offset:1632
    DS_OP       DS_READ_B128, 60, 11, 0, 0, 0x670              ; ds_read_b128 v[60:63], v11 offset:1648
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 13, V(16), 17                    ; v_add_f32_e32 v13, v16, v17
    V_VOP2      VOP2_ADD_F32, 13, V(18), 13                    ; v_add_f32_e32 v13, v18, v13
    V_VOP2      VOP2_ADD_F32, 13, V(19), 13                    ; v_add_f32_e32 v13, v19, v13
    V_VOP2      VOP2_ADD_F32, 13, V(60), 13                    ; v_add_f32_e32 v13, v60, v13
    V_VOP2      VOP2_ADD_F32, 13, V(61), 13                    ; v_add_f32_e32 v13, v61, v13
    V_VOP2      VOP2_ADD_F32, 13, V(62), 13                    ; v_add_f32_e32 v13, v62, v13
    V_VOP2      VOP2_ADD_F32, 13, V(63), 13                    ; v_add_f32_e32 v13, v63, v13
    V_VOP1      VOP1_MOV_B32, 6, IK(0)                         ; v_mov_b32_e32 v6, 0
    S_SOP1      SOP1_MOV_B32, 22, IK(0)                        ; s_mov_b32 s22, 0
.pv:
    S_SOP2      SOP2_ADD_U32, 23, 22, 33                       ; s_add_u32 s23, s22, s33
    S_SOP2      SOP2_LSHL_B32, 23, 23, IK(2)                   ; s_lshl_b32 s23, s23, 2
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(4)                    ; s_add_u32 s23, s23, 4
    S_LOAD_SO   SMEM_LOAD_DWORDX8, 40, 28, 23, 0x0             ; s_load_dwordx8 s[40:47], s[28:29], s23
    S_SOP2      SOP2_LSHL_B32, 25, 22, IK(2)                   ; s_lshl_b32 s25, s22, 2
    V_VOP1      VOP1_MOV_B32, 7, 25                            ; v_mov_b32_e32 v7, s25
    DS_OP       DS_READ_B128, 50, 7, 0, 0, 0x400               ; ds_read_b128 v[50:53], v7 offset:1024
    DS_OP       DS_READ_B128, 54, 7, 0, 0, 0x410               ; ds_read_b128 v[54:57], v7 offset:1040
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(0)                    ; s_add_u32 s24, s22, 0
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 40, 40, IK(0)                ; s_cselect_b32 s40, s40, 0
    S_SOP2      SOP2_LSHL_B32, 40, 40, IK(9)                   ; s_lshl_b32 s40, s40, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(1)                    ; s_add_u32 s24, s22, 1
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 41, 41, IK(0)                ; s_cselect_b32 s41, s41, 0
    S_SOP2      SOP2_LSHL_B32, 41, 41, IK(9)                   ; s_lshl_b32 s41, s41, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(2)                    ; s_add_u32 s24, s22, 2
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 42, 42, IK(0)                ; s_cselect_b32 s42, s42, 0
    S_SOP2      SOP2_LSHL_B32, 42, 42, IK(9)                   ; s_lshl_b32 s42, s42, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(3)                    ; s_add_u32 s24, s22, 3
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 43, 43, IK(0)                ; s_cselect_b32 s43, s43, 0
    S_SOP2      SOP2_LSHL_B32, 43, 43, IK(9)                   ; s_lshl_b32 s43, s43, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(4)                    ; s_add_u32 s24, s22, 4
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 44, 44, IK(0)                ; s_cselect_b32 s44, s44, 0
    S_SOP2      SOP2_LSHL_B32, 44, 44, IK(9)                   ; s_lshl_b32 s44, s44, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(5)                    ; s_add_u32 s24, s22, 5
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 45, 45, IK(0)                ; s_cselect_b32 s45, s45, 0
    S_SOP2      SOP2_LSHL_B32, 45, 45, IK(9)                   ; s_lshl_b32 s45, s45, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(6)                    ; s_add_u32 s24, s22, 6
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 46, 46, IK(0)                ; s_cselect_b32 s46, s46, 0
    S_SOP2      SOP2_LSHL_B32, 46, 46, IK(9)                   ; s_lshl_b32 s46, s46, 9
    S_SOP2      SOP2_ADD_U32, 24, 22, IK(7)                    ; s_add_u32 s24, s22, 7
    S_SOPC      SOPC_CMP_LT_U32, 24, 34                        ; s_cmp_lt_u32 s24, s34
    S_SOP2      SOP2_CSELECT_B32, 47, 47, IK(0)                ; s_cselect_b32 s47, s47, 0
    S_SOP2      SOP2_LSHL_B32, 47, 47, IK(9)                   ; s_lshl_b32 s47, s47, 9
    V_VOP2      VOP2_ADD_NC_U32, 30, 40, 70                    ; v_add_nc_u32_e32 v30, s40, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 40, 30, 8, 0               ; global_load_ushort v40, v30, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 31, 41, 70                    ; v_add_nc_u32_e32 v31, s41, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 41, 31, 8, 0               ; global_load_ushort v41, v31, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 32, 42, 70                    ; v_add_nc_u32_e32 v32, s42, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 42, 32, 8, 0               ; global_load_ushort v42, v32, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 33, 43, 70                    ; v_add_nc_u32_e32 v33, s43, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 43, 33, 8, 0               ; global_load_ushort v43, v33, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 34, 44, 70                    ; v_add_nc_u32_e32 v34, s44, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 44, 34, 8, 0               ; global_load_ushort v44, v34, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 35, 45, 70                    ; v_add_nc_u32_e32 v35, s45, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 45, 35, 8, 0               ; global_load_ushort v45, v35, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 36, 46, 70                    ; v_add_nc_u32_e32 v36, s46, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 46, 36, 8, 0               ; global_load_ushort v46, v36, s[8:9]
    V_VOP2      VOP2_ADD_NC_U32, 37, 47, 70                    ; v_add_nc_u32_e32 v37, s47, v70
    G_LOADX     GLOBAL_LOAD_USHORT, 47, 37, 8, 0               ; global_load_ushort v47, v37, s[8:9]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_CVT_F32_F16, 40, V(40)                    ; v_cvt_f32_f16_e32 v40, v40
    V_VOP1      VOP1_CVT_F32_F16, 41, V(41)                    ; v_cvt_f32_f16_e32 v41, v41
    V_VOP1      VOP1_CVT_F32_F16, 42, V(42)                    ; v_cvt_f32_f16_e32 v42, v42
    V_VOP1      VOP1_CVT_F32_F16, 43, V(43)                    ; v_cvt_f32_f16_e32 v43, v43
    V_VOP1      VOP1_CVT_F32_F16, 44, V(44)                    ; v_cvt_f32_f16_e32 v44, v44
    V_VOP1      VOP1_CVT_F32_F16, 45, V(45)                    ; v_cvt_f32_f16_e32 v45, v45
    V_VOP1      VOP1_CVT_F32_F16, 46, V(46)                    ; v_cvt_f32_f16_e32 v46, v46
    V_VOP1      VOP1_CVT_F32_F16, 47, V(47)                    ; v_cvt_f32_f16_e32 v47, v47
    V_VOP2      VOP2_FMAC_F32, 6, V(50), 40                    ; v_fmac_f32_e32 v6, v50, v40
    V_VOP2      VOP2_FMAC_F32, 6, V(51), 41                    ; v_fmac_f32_e32 v6, v51, v41
    V_VOP2      VOP2_FMAC_F32, 6, V(52), 42                    ; v_fmac_f32_e32 v6, v52, v42
    V_VOP2      VOP2_FMAC_F32, 6, V(53), 43                    ; v_fmac_f32_e32 v6, v53, v43
    V_VOP2      VOP2_FMAC_F32, 6, V(54), 44                    ; v_fmac_f32_e32 v6, v54, v44
    V_VOP2      VOP2_FMAC_F32, 6, V(55), 45                    ; v_fmac_f32_e32 v6, v55, v45
    V_VOP2      VOP2_FMAC_F32, 6, V(56), 46                    ; v_fmac_f32_e32 v6, v56, v46
    V_VOP2      VOP2_FMAC_F32, 6, V(57), 47                    ; v_fmac_f32_e32 v6, v57, v47
    S_SOP2      SOP2_ADD_U32, 22, 22, IK(8)                    ; s_add_u32 s22, s22, 8
    S_SOPC      SOPC_CMP_LT_U32, 22, 34                        ; s_cmp_lt_u32 s22, s34
    S_CBRANCH   SOPP_CBRANCH_SCC1, .pv                         ; s_cbranch_scc1 .Lpv
    S_SOP2      SOP2_MUL_I32, 23, 30, LIT                      ; s_mul_i32 s23, s30, 0x4510
    dd          0x00004510
    S_SOP2      SOP2_MUL_I32, 25, 31, LIT                      ; s_mul_i32 s25, s31, 0x410
    dd          0x00000410
    S_SOP2      SOP2_ADD_U32, 23, 23, 25                       ; s_add_u32 s23, s23, s25
    S_SOP2      SOP2_ADD_U32, 10, 10, 23                       ; s_add_u32 s10, s10, s23
    S_SOP2      SOP2_ADDC_U32, 11, 11, IK(0)                   ; s_addc_u32 s11, s11, 0
    G_STOREX    GLOBAL_STORE_DWORD, 1, 6, 10, 0                ; global_store_dword v1, v6, s[10:11]
    V_VOPC      VOPC_EQ_U32, IK(0), 0                          ; v_cmp_eq_u32_e32 vcc_lo, 0, v0
    S_SOP1      SOP1_AND_SAVEEXEC_B32, 24, R_VCC_LO            ; s_and_saveexec_b32 s24, vcc_lo
    V_VOP1      VOP1_MOV_B32, 14, IK(0)                        ; v_mov_b32_e32 v14, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 14, 12, 10, 1024         ; global_store_dwordx2 v14, v[12:13], s[10:11] offset:1024
.end:
    S_ENDPGM                                                   ; s_endpgm
amd_attn256s_code_end:
    S_CODE_END_PAD
amd_attn256s_end:
%define AMD_ATTN256S_SIZE (amd_attn256s_end - amd_attn256s_kd)
