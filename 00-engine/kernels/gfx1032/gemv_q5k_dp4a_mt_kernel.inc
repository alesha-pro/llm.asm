; gemv_q5k_dp4a_mt_kernel.inc - RDNA2 (gfx1032).
;   RDNA2 DP4A (v_dot4_i32_i8) Q5_K multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).
;   Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xdbs stride K/4.
;   kernarg (64 B): +0 Q, +8 QH, +16 S, +24 D, +32 xq, +40 xdbs, +48 y, +56 K|(ntok<<16), +60 ystr.
; Generated from gemv_q5k_dp4a_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q5k_dp4a_mt_kd, amd_gemv_q5k_dp4a_mt_code, 64, 0, RSRC1_GFX10(128), RSRC2_KARG_TGIDX
amd_gemv_q5k_dp4a_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX8, 12, 0, 0x20                 ; s_load_dwordx8 s[12:19], s[0:1], 0x20
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 30, V(1)               ; v_readfirstlane_b32 s30, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 26, 2, IK(4)                    ; s_lshl_b32 s26, s2, 4
    S_SOP2      SOP2_LSHL_B32, 30, 30, IK(1)                   ; s_lshl_b32 s30, s30, 1
    S_SOP2      SOP2_ADD_U32, 30, 26, 30                       ; s_add_u32 s30, s26, s30
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(4), 1                  ; v_lshlrev_b32_e32 v3, 4, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(2), 1                  ; v_lshlrev_b32_e32 v4, 2, v1
    V_VOP2      VOP2_LSHLREV_B32, 5, IK(1), 1                  ; v_lshlrev_b32_e32 v5, 1, v1
    V_VOP2      VOP2_LSHRREV_B32, 6, IK(3), 1                  ; v_lshrrev_b32_e32 v6, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 6, IK(2), 6                  ; v_lshlrev_b32_e32 v6, 2, v6
    V_VOP2      VOP2_LSHLREV_B32, 7, IK(3), 1                  ; v_lshlrev_b32_e32 v7, 3, v1
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP1      VOP1_MOV_B32, 100, IK(0)                       ; v_mov_b32_e32 v100, 0
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP1      VOP1_MOV_B32, 102, IK(0)                       ; v_mov_b32_e32 v102, 0
    V_VOP1      VOP1_MOV_B32, 103, IK(0)                       ; v_mov_b32_e32 v103, 0
    S_SOP1      SOP1_MOV_B32, 27, LIT                          ; s_mov_b32 s27, 0xf0f0f0f
    dd          0x0F0F0F0F
    S_SOPK      SOPK_MOVK_I32, 20, 0x400                       ; s_movk_i32 s20, 0x400
    S_SOPK      SOPK_MOVK_I32, 21, 0x200                       ; s_movk_i32 s21, 0x200
    S_SOPK      SOPK_MOVK_I32, 22, 0x80                        ; s_movk_i32 s22, 0x80
    S_SOPK      SOPK_MOVK_I32, 23, 0x40                        ; s_movk_i32 s23, 0x40
    S_SOPK      SOPK_MOVK_I32, 24, 0x10                        ; s_movk_i32 s24, 0x10
    S_SOPK      SOPK_MOVK_I32, 25, 0x100                       ; s_movk_i32 s25, 0x100
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_AND_B32, 26, 18, LIT                      ; s_and_b32 s26, s18, 0xffff
    dd          0x0000FFFF
    S_SOP2      SOP2_LSHR_B32, 31, 18, IK(16)                  ; s_lshr_b32 s31, s18, 16
    S_SOP2      SOP2_LSHR_B32, 18, 26, IK(10)                  ; s_lshr_b32 s18, s26, 10
    S_SOP2      SOP2_LSHR_B32, 28, 26, IK(1)                   ; s_lshr_b32 s28, s26, 1
    S_SOP2      SOP2_MUL_I32, 2, 30, 28                        ; s_mul_i32 s2, s30, s28
    S_SOP2      SOP2_MUL_HI_U32, 29, 30, 28                    ; s_mul_hi_u32 s29, s30, s28
    S_SOP2      SOP2_ADD_U32, 80, 4, 2                         ; s_add_u32 s80, s4, s2
    S_SOP2      SOP2_ADDC_U32, 81, 5, 29                       ; s_addc_u32 s81, s5, s29
    S_SOP2      SOP2_ADD_U32, 82, 80, 28                       ; s_add_u32 s82, s80, s28
    S_SOP2      SOP2_ADDC_U32, 83, 81, IK(0)                   ; s_addc_u32 s83, s81, 0
    S_SOP2      SOP2_LSHR_B32, 28, 26, IK(3)                   ; s_lshr_b32 s28, s26, 3
    S_SOP2      SOP2_MUL_I32, 2, 30, 28                        ; s_mul_i32 s2, s30, s28
    S_SOP2      SOP2_MUL_HI_U32, 29, 30, 28                    ; s_mul_hi_u32 s29, s30, s28
    S_SOP2      SOP2_ADD_U32, 84, 6, 2                         ; s_add_u32 s84, s6, s2
    S_SOP2      SOP2_ADDC_U32, 85, 7, 29                       ; s_addc_u32 s85, s7, s29
    S_SOP2      SOP2_ADD_U32, 86, 84, 28                       ; s_add_u32 s86, s84, s28
    S_SOP2      SOP2_ADDC_U32, 87, 85, IK(0)                   ; s_addc_u32 s87, s85, 0
    S_SOP2      SOP2_LSHR_B32, 28, 26, IK(4)                   ; s_lshr_b32 s28, s26, 4
    S_SOP2      SOP2_MUL_I32, 2, 30, 28                        ; s_mul_i32 s2, s30, s28
    S_SOP2      SOP2_MUL_HI_U32, 29, 30, 28                    ; s_mul_hi_u32 s29, s30, s28
    S_SOP2      SOP2_ADD_U32, 88, 8, 2                         ; s_add_u32 s88, s8, s2
    S_SOP2      SOP2_ADDC_U32, 89, 9, 29                       ; s_addc_u32 s89, s9, s29
    S_SOP2      SOP2_ADD_U32, 90, 88, 28                       ; s_add_u32 s90, s88, s28
    S_SOP2      SOP2_ADDC_U32, 91, 89, IK(0)                   ; s_addc_u32 s91, s89, 0
    S_SOP2      SOP2_LSHR_B32, 28, 26, IK(6)                   ; s_lshr_b32 s28, s26, 6
    S_SOP2      SOP2_MUL_I32, 2, 30, 28                        ; s_mul_i32 s2, s30, s28
    S_SOP2      SOP2_MUL_HI_U32, 29, 30, 28                    ; s_mul_hi_u32 s29, s30, s28
    S_SOP2      SOP2_ADD_U32, 92, 10, 2                        ; s_add_u32 s92, s10, s2
    S_SOP2      SOP2_ADDC_U32, 93, 11, 29                      ; s_addc_u32 s93, s11, s29
    S_SOP2      SOP2_ADD_U32, 94, 92, 28                       ; s_add_u32 s94, s92, s28
    S_SOP2      SOP2_ADDC_U32, 95, 93, IK(0)                   ; s_addc_u32 s95, s93, 0
    S_SOP1      SOP1_MOV_B32, 29, LIT                          ; s_mov_b32 s29, 0x10101010
    dd          0x10101010
    S_SOP2      SOP2_LSHR_B32, 4, 26, IK(2)                    ; s_lshr_b32 s4, s26, 2
    S_SOP2      SOP2_SUB_U32, 5, 31, IK(1)                     ; s_sub_u32 s5, s31, 1
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(0)                      ; s_min_u32 s6, s5, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 32, 12, 7                        ; s_add_u32 s32, s12, s7
    S_SOP2      SOP2_ADDC_U32, 33, 13, IK(0)                   ; s_addc_u32 s33, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 48, 14, 7                        ; s_add_u32 s48, s14, s7
    S_SOP2      SOP2_ADDC_U32, 49, 15, IK(0)                   ; s_addc_u32 s49, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(0)                     ; s_mul_i32 s7, s19, 0
    S_SOP2      SOP2_ADD_U32, 64, 16, 7                        ; s_add_u32 s64, s16, s7
    S_SOP2      SOP2_ADDC_U32, 65, 17, IK(0)                   ; s_addc_u32 s65, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(1)                      ; s_min_u32 s6, s5, 1
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 34, 12, 7                        ; s_add_u32 s34, s12, s7
    S_SOP2      SOP2_ADDC_U32, 35, 13, IK(0)                   ; s_addc_u32 s35, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 50, 14, 7                        ; s_add_u32 s50, s14, s7
    S_SOP2      SOP2_ADDC_U32, 51, 15, IK(0)                   ; s_addc_u32 s51, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(1)                     ; s_mul_i32 s7, s19, 1
    S_SOP2      SOP2_ADD_U32, 66, 16, 7                        ; s_add_u32 s66, s16, s7
    S_SOP2      SOP2_ADDC_U32, 67, 17, IK(0)                   ; s_addc_u32 s67, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(2)                      ; s_min_u32 s6, s5, 2
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 36, 12, 7                        ; s_add_u32 s36, s12, s7
    S_SOP2      SOP2_ADDC_U32, 37, 13, IK(0)                   ; s_addc_u32 s37, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 52, 14, 7                        ; s_add_u32 s52, s14, s7
    S_SOP2      SOP2_ADDC_U32, 53, 15, IK(0)                   ; s_addc_u32 s53, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(2)                     ; s_mul_i32 s7, s19, 2
    S_SOP2      SOP2_ADD_U32, 68, 16, 7                        ; s_add_u32 s68, s16, s7
    S_SOP2      SOP2_ADDC_U32, 69, 17, IK(0)                   ; s_addc_u32 s69, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(3)                      ; s_min_u32 s6, s5, 3
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 38, 12, 7                        ; s_add_u32 s38, s12, s7
    S_SOP2      SOP2_ADDC_U32, 39, 13, IK(0)                   ; s_addc_u32 s39, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 54, 14, 7                        ; s_add_u32 s54, s14, s7
    S_SOP2      SOP2_ADDC_U32, 55, 15, IK(0)                   ; s_addc_u32 s55, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(3)                     ; s_mul_i32 s7, s19, 3
    S_SOP2      SOP2_ADD_U32, 70, 16, 7                        ; s_add_u32 s70, s16, s7
    S_SOP2      SOP2_ADDC_U32, 71, 17, IK(0)                   ; s_addc_u32 s71, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(4)                      ; s_min_u32 s6, s5, 4
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 40, 12, 7                        ; s_add_u32 s40, s12, s7
    S_SOP2      SOP2_ADDC_U32, 41, 13, IK(0)                   ; s_addc_u32 s41, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 56, 14, 7                        ; s_add_u32 s56, s14, s7
    S_SOP2      SOP2_ADDC_U32, 57, 15, IK(0)                   ; s_addc_u32 s57, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(4)                     ; s_mul_i32 s7, s19, 4
    S_SOP2      SOP2_ADD_U32, 72, 16, 7                        ; s_add_u32 s72, s16, s7
    S_SOP2      SOP2_ADDC_U32, 73, 17, IK(0)                   ; s_addc_u32 s73, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(5)                      ; s_min_u32 s6, s5, 5
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 42, 12, 7                        ; s_add_u32 s42, s12, s7
    S_SOP2      SOP2_ADDC_U32, 43, 13, IK(0)                   ; s_addc_u32 s43, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 58, 14, 7                        ; s_add_u32 s58, s14, s7
    S_SOP2      SOP2_ADDC_U32, 59, 15, IK(0)                   ; s_addc_u32 s59, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(5)                     ; s_mul_i32 s7, s19, 5
    S_SOP2      SOP2_ADD_U32, 74, 16, 7                        ; s_add_u32 s74, s16, s7
    S_SOP2      SOP2_ADDC_U32, 75, 17, IK(0)                   ; s_addc_u32 s75, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(6)                      ; s_min_u32 s6, s5, 6
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 44, 12, 7                        ; s_add_u32 s44, s12, s7
    S_SOP2      SOP2_ADDC_U32, 45, 13, IK(0)                   ; s_addc_u32 s45, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 60, 14, 7                        ; s_add_u32 s60, s14, s7
    S_SOP2      SOP2_ADDC_U32, 61, 15, IK(0)                   ; s_addc_u32 s61, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(6)                     ; s_mul_i32 s7, s19, 6
    S_SOP2      SOP2_ADD_U32, 76, 16, 7                        ; s_add_u32 s76, s16, s7
    S_SOP2      SOP2_ADDC_U32, 77, 17, IK(0)                   ; s_addc_u32 s77, s17, 0
    S_SOP2      SOP2_MIN_U32, 6, 5, IK(7)                      ; s_min_u32 s6, s5, 7
    S_SOP2      SOP2_MUL_I32, 7, 6, 26                         ; s_mul_i32 s7, s6, s26
    S_SOP2      SOP2_ADD_U32, 46, 12, 7                        ; s_add_u32 s46, s12, s7
    S_SOP2      SOP2_ADDC_U32, 47, 13, IK(0)                   ; s_addc_u32 s47, s13, 0
    S_SOP2      SOP2_MUL_I32, 7, 6, 4                          ; s_mul_i32 s7, s6, s4
    S_SOP2      SOP2_ADD_U32, 62, 14, 7                        ; s_add_u32 s62, s14, s7
    S_SOP2      SOP2_ADDC_U32, 63, 15, IK(0)                   ; s_addc_u32 s63, s15, 0
    S_SOP2      SOP2_MUL_I32, 7, 19, IK(7)                     ; s_mul_i32 s7, s19, 7
    S_SOP2      SOP2_ADD_U32, 78, 16, 7                        ; s_add_u32 s78, s16, s7
    S_SOP2      SOP2_ADDC_U32, 79, 17, IK(0)                   ; s_addc_u32 s79, s17, 0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 32, 0               ; global_load_dwordx4 v[8:11], v2, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 32, 16             ; global_load_dwordx4 v[12:15], v2, s[32:33] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 72, 7, 48, 0              ; global_load_dwordx2 v[72:73], v7, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 34, 0              ; global_load_dwordx4 v[16:19], v2, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 34, 16             ; global_load_dwordx4 v[20:23], v2, s[34:35] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 74, 7, 50, 0              ; global_load_dwordx2 v[74:75], v7, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 36, 0              ; global_load_dwordx4 v[24:27], v2, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 36, 16             ; global_load_dwordx4 v[28:31], v2, s[36:37] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 76, 7, 52, 0              ; global_load_dwordx2 v[76:77], v7, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 38, 0              ; global_load_dwordx4 v[32:35], v2, s[38:39]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 38, 16             ; global_load_dwordx4 v[36:39], v2, s[38:39] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 78, 7, 54, 0              ; global_load_dwordx2 v[78:79], v7, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 40, 0              ; global_load_dwordx4 v[40:43], v2, s[40:41]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 40, 16             ; global_load_dwordx4 v[44:47], v2, s[40:41] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 80, 7, 56, 0              ; global_load_dwordx2 v[80:81], v7, s[56:57]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 2, 42, 0              ; global_load_dwordx4 v[48:51], v2, s[42:43]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 2, 42, 16             ; global_load_dwordx4 v[52:55], v2, s[42:43] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 82, 7, 58, 0              ; global_load_dwordx2 v[82:83], v7, s[58:59]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 2, 44, 0              ; global_load_dwordx4 v[56:59], v2, s[44:45]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 60, 2, 44, 16             ; global_load_dwordx4 v[60:63], v2, s[44:45] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 84, 7, 60, 0              ; global_load_dwordx2 v[84:85], v7, s[60:61]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 2, 46, 0              ; global_load_dwordx4 v[64:67], v2, s[46:47]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 2, 46, 16             ; global_load_dwordx4 v[68:71], v2, s[46:47] offset:16
    G_LOADX     GLOBAL_LOAD_DWORDX2, 86, 7, 62, 0              ; global_load_dwordx2 v[86:87], v7, s[62:63]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 3, 80, 0             ; global_load_dwordx4 v[104:107], v3, s[80:81]
    G_LOADX     GLOBAL_LOAD_DWORD, 108, 4, 84, 0               ; global_load_dword v108, v4, s[84:85]
    G_LOADX     GLOBAL_LOAD_USHORT, 109, 5, 88, 0              ; global_load_ushort v109, v5, s[88:89]
    G_LOADX     GLOBAL_LOAD_DWORD, 110, 6, 92, 0               ; global_load_dword v110, v6, s[92:93]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 111, IK(0)                       ; v_mov_b32_e32 v111, 0
    V_VOP1      VOP1_MOV_B32, 112, IK(0)                       ; v_mov_b32_e32 v112, 0
    V_VOP1      VOP1_MOV_B32, 113, IK(0)                       ; v_mov_b32_e32 v113, 0
    V_VOP1      VOP1_MOV_B32, 114, IK(0)                       ; v_mov_b32_e32 v114, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP1      VOP1_MOV_B32, 116, IK(0)                       ; v_mov_b32_e32 v116, 0
    V_VOP1      VOP1_MOV_B32, 117, IK(0)                       ; v_mov_b32_e32 v117, 0
    V_VOP1      VOP1_MOV_B32, 118, IK(0)                       ; v_mov_b32_e32 v118, 0
    V_VOP2      VOP2_AND_B32, 120, 27, 104                     ; v_and_b32_e32 v120, s27, v104
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(4), 108              ; v_lshlrev_b32_e32 v121, 4, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(8), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v8, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(16), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v16, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(24), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v24, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(32), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v32, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(40), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v40, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(48), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v48, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(56), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v56, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(64), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v64, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 104              ; v_lshrrev_b32_e32 v120, 4, v104
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP3      VOP3_AND_OR_B32, 120, V(108), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v108, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(12), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v12, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(20), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v20, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(28), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v28, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(36), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v36, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(44), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v44, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(52), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v52, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(60), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v60, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(68), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v68, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 105                     ; v_and_b32_e32 v120, s27, v105
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(3), 108              ; v_lshlrev_b32_e32 v121, 3, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(9), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v9, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(17), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v17, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(25), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v25, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(33), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v33, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(41), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v41, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(49), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v49, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(57), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v57, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(65), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v65, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 105              ; v_lshrrev_b32_e32 v120, 4, v105
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(1), 108              ; v_lshrrev_b32_e32 v121, 1, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(13), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v13, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(21), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v21, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(29), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v29, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(37), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v37, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(45), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v45, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(53), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v53, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(61), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v61, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(69), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v69, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 106                     ; v_and_b32_e32 v120, s27, v106
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(2), 108              ; v_lshlrev_b32_e32 v121, 2, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(10), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v10, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(18), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v18, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(26), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v26, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(34), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v34, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(42), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v42, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(50), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v50, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(58), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v58, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(66), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v66, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 106              ; v_lshrrev_b32_e32 v120, 4, v106
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(2), 108              ; v_lshrrev_b32_e32 v121, 2, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(14), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v14, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(22), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v22, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(30), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v30, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(38), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v38, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(46), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v46, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(54), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v54, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(62), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v62, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(70), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v70, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 107                     ; v_and_b32_e32 v120, s27, v107
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(1), 108              ; v_lshlrev_b32_e32 v121, 1, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(11), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v11, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(19), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v19, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(27), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v27, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(35), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v35, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(43), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v43, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(51), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v51, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(59), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v59, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(67), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v67, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 107              ; v_lshrrev_b32_e32 v120, 4, v107
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(3), 108              ; v_lshrrev_b32_e32 v121, 3, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(15), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v15, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(23), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v23, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(31), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v31, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(39), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v39, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(47), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v47, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(55), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v55, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(63), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v63, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(71), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v71, v118
    V_VOP1      VOP1_CVT_F32_F16, 122, V(110)                  ; v_cvt_f32_f16_e32 v122, v110
    V_VOP1      VOP1_CVT_F32_UBYTE0, 119, V(109)               ; v_cvt_f32_ubyte0_e32 v119, v109
    V_VOP2      VOP2_MUL_F32, 122, V(122), 119                 ; v_mul_f32_e32 v122, v122, v119
    V_VOP2      VOP2_LSHRREV_B32, 123, IK(16), 110             ; v_lshrrev_b32_e32 v123, 16, v110
    V_VOP1      VOP1_CVT_F32_F16, 123, V(123)                  ; v_cvt_f32_f16_e32 v123, v123
    V_VOP1      VOP1_CVT_F32_UBYTE1, 119, V(109)               ; v_cvt_f32_ubyte1_e32 v119, v109
    V_VOP2      VOP2_MUL_F32, 123, V(123), 119                 ; v_mul_f32_e32 v123, v123, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(111)                  ; v_cvt_f32_i32_e32 v119, v111
    V_VOP2      VOP2_MUL_F32, 119, V(119), 72                  ; v_mul_f32_e32 v119, v119, v72
    V_VOP2      VOP2_FMAC_F32, 88, V(122), 119                 ; v_fmac_f32_e32 v88, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 73                  ; v_mul_f32_e32 v119, v123, v73
    V_VOP2      VOP2_SUB_F32, 88, V(88), 119                   ; v_sub_f32_e32 v88, v88, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(112)                  ; v_cvt_f32_i32_e32 v119, v112
    V_VOP2      VOP2_MUL_F32, 119, V(119), 74                  ; v_mul_f32_e32 v119, v119, v74
    V_VOP2      VOP2_FMAC_F32, 89, V(122), 119                 ; v_fmac_f32_e32 v89, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 75                  ; v_mul_f32_e32 v119, v123, v75
    V_VOP2      VOP2_SUB_F32, 89, V(89), 119                   ; v_sub_f32_e32 v89, v89, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(113)                  ; v_cvt_f32_i32_e32 v119, v113
    V_VOP2      VOP2_MUL_F32, 119, V(119), 76                  ; v_mul_f32_e32 v119, v119, v76
    V_VOP2      VOP2_FMAC_F32, 90, V(122), 119                 ; v_fmac_f32_e32 v90, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 77                  ; v_mul_f32_e32 v119, v123, v77
    V_VOP2      VOP2_SUB_F32, 90, V(90), 119                   ; v_sub_f32_e32 v90, v90, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(114)                  ; v_cvt_f32_i32_e32 v119, v114
    V_VOP2      VOP2_MUL_F32, 119, V(119), 78                  ; v_mul_f32_e32 v119, v119, v78
    V_VOP2      VOP2_FMAC_F32, 91, V(122), 119                 ; v_fmac_f32_e32 v91, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 79                  ; v_mul_f32_e32 v119, v123, v79
    V_VOP2      VOP2_SUB_F32, 91, V(91), 119                   ; v_sub_f32_e32 v91, v91, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(115)                  ; v_cvt_f32_i32_e32 v119, v115
    V_VOP2      VOP2_MUL_F32, 119, V(119), 80                  ; v_mul_f32_e32 v119, v119, v80
    V_VOP2      VOP2_FMAC_F32, 92, V(122), 119                 ; v_fmac_f32_e32 v92, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 81                  ; v_mul_f32_e32 v119, v123, v81
    V_VOP2      VOP2_SUB_F32, 92, V(92), 119                   ; v_sub_f32_e32 v92, v92, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(116)                  ; v_cvt_f32_i32_e32 v119, v116
    V_VOP2      VOP2_MUL_F32, 119, V(119), 82                  ; v_mul_f32_e32 v119, v119, v82
    V_VOP2      VOP2_FMAC_F32, 93, V(122), 119                 ; v_fmac_f32_e32 v93, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 83                  ; v_mul_f32_e32 v119, v123, v83
    V_VOP2      VOP2_SUB_F32, 93, V(93), 119                   ; v_sub_f32_e32 v93, v93, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(117)                  ; v_cvt_f32_i32_e32 v119, v117
    V_VOP2      VOP2_MUL_F32, 119, V(119), 84                  ; v_mul_f32_e32 v119, v119, v84
    V_VOP2      VOP2_FMAC_F32, 94, V(122), 119                 ; v_fmac_f32_e32 v94, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 85                  ; v_mul_f32_e32 v119, v123, v85
    V_VOP2      VOP2_SUB_F32, 94, V(94), 119                   ; v_sub_f32_e32 v94, v94, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(118)                  ; v_cvt_f32_i32_e32 v119, v118
    V_VOP2      VOP2_MUL_F32, 119, V(119), 86                  ; v_mul_f32_e32 v119, v119, v86
    V_VOP2      VOP2_FMAC_F32, 95, V(122), 119                 ; v_fmac_f32_e32 v95, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 87                  ; v_mul_f32_e32 v119, v123, v87
    V_VOP2      VOP2_SUB_F32, 95, V(95), 119                   ; v_sub_f32_e32 v95, v95, v119
    G_LOADX     GLOBAL_LOAD_DWORDX4, 104, 3, 82, 0             ; global_load_dwordx4 v[104:107], v3, s[82:83]
    G_LOADX     GLOBAL_LOAD_DWORD, 108, 4, 86, 0               ; global_load_dword v108, v4, s[86:87]
    G_LOADX     GLOBAL_LOAD_USHORT, 109, 5, 90, 0              ; global_load_ushort v109, v5, s[90:91]
    G_LOADX     GLOBAL_LOAD_DWORD, 110, 6, 94, 0               ; global_load_dword v110, v6, s[94:95]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 111, IK(0)                       ; v_mov_b32_e32 v111, 0
    V_VOP1      VOP1_MOV_B32, 112, IK(0)                       ; v_mov_b32_e32 v112, 0
    V_VOP1      VOP1_MOV_B32, 113, IK(0)                       ; v_mov_b32_e32 v113, 0
    V_VOP1      VOP1_MOV_B32, 114, IK(0)                       ; v_mov_b32_e32 v114, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP1      VOP1_MOV_B32, 116, IK(0)                       ; v_mov_b32_e32 v116, 0
    V_VOP1      VOP1_MOV_B32, 117, IK(0)                       ; v_mov_b32_e32 v117, 0
    V_VOP1      VOP1_MOV_B32, 118, IK(0)                       ; v_mov_b32_e32 v118, 0
    V_VOP2      VOP2_AND_B32, 120, 27, 104                     ; v_and_b32_e32 v120, s27, v104
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(4), 108              ; v_lshlrev_b32_e32 v121, 4, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(8), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v8, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(16), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v16, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(24), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v24, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(32), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v32, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(40), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v40, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(48), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v48, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(56), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v56, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(64), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v64, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 104              ; v_lshrrev_b32_e32 v120, 4, v104
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP3      VOP3_AND_OR_B32, 120, V(108), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v108, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(12), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v12, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(20), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v20, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(28), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v28, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(36), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v36, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(44), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v44, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(52), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v52, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(60), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v60, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(68), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v68, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 105                     ; v_and_b32_e32 v120, s27, v105
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(3), 108              ; v_lshlrev_b32_e32 v121, 3, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(9), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v9, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(17), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v17, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(25), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v25, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(33), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v33, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(41), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v41, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(49), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v49, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(57), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v57, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(65), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v65, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 105              ; v_lshrrev_b32_e32 v120, 4, v105
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(1), 108              ; v_lshrrev_b32_e32 v121, 1, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(13), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v13, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(21), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v21, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(29), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v29, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(37), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v37, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(45), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v45, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(53), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v53, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(61), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v61, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(69), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v69, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 106                     ; v_and_b32_e32 v120, s27, v106
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(2), 108              ; v_lshlrev_b32_e32 v121, 2, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(10), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v10, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(18), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v18, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(26), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v26, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(34), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v34, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(42), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v42, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(50), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v50, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(58), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v58, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(66), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v66, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 106              ; v_lshrrev_b32_e32 v120, 4, v106
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(2), 108              ; v_lshrrev_b32_e32 v121, 2, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(14), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v14, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(22), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v22, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(30), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v30, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(38), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v38, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(46), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v46, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(54), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v54, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(62), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v62, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(70), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v70, v118
    V_VOP2      VOP2_AND_B32, 120, 27, 107                     ; v_and_b32_e32 v120, s27, v107
    V_VOP2      VOP2_LSHLREV_B32, 121, IK(1), 108              ; v_lshlrev_b32_e32 v121, 1, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(11), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v11, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(19), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v19, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(27), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v27, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(35), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v35, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(43), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v43, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(51), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v51, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(59), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v59, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(67), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v67, v118
    V_VOP2      VOP2_LSHRREV_B32, 120, IK(4), 107              ; v_lshrrev_b32_e32 v120, 4, v107
    V_VOP2      VOP2_AND_B32, 120, 27, 120                     ; v_and_b32_e32 v120, s27, v120
    V_VOP2      VOP2_LSHRREV_B32, 121, IK(3), 108              ; v_lshrrev_b32_e32 v121, 3, v108
    V_VOP3      VOP3_AND_OR_B32, 120, V(121), 29, V(120), 0x0, 0x0 ; v_and_or_b32 v120, v121, s29, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 111, V(120), V(15), V(111), 0x40, 0x3 ; v_dot4_i32_i8 v111, v120, v15, v111
    V_VOP3P     VOP3P_DOT4_I32_I8, 112, V(120), V(23), V(112), 0x40, 0x3 ; v_dot4_i32_i8 v112, v120, v23, v112
    V_VOP3P     VOP3P_DOT4_I32_I8, 113, V(120), V(31), V(113), 0x40, 0x3 ; v_dot4_i32_i8 v113, v120, v31, v113
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(120), V(39), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v120, v39, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(120), V(47), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v120, v47, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(120), V(55), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v120, v55, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(120), V(63), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v120, v63, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(120), V(71), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v120, v71, v118
    V_VOP1      VOP1_CVT_F32_F16, 122, V(110)                  ; v_cvt_f32_f16_e32 v122, v110
    V_VOP1      VOP1_CVT_F32_UBYTE0, 119, V(109)               ; v_cvt_f32_ubyte0_e32 v119, v109
    V_VOP2      VOP2_MUL_F32, 122, V(122), 119                 ; v_mul_f32_e32 v122, v122, v119
    V_VOP2      VOP2_LSHRREV_B32, 123, IK(16), 110             ; v_lshrrev_b32_e32 v123, 16, v110
    V_VOP1      VOP1_CVT_F32_F16, 123, V(123)                  ; v_cvt_f32_f16_e32 v123, v123
    V_VOP1      VOP1_CVT_F32_UBYTE1, 119, V(109)               ; v_cvt_f32_ubyte1_e32 v119, v109
    V_VOP2      VOP2_MUL_F32, 123, V(123), 119                 ; v_mul_f32_e32 v123, v123, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(111)                  ; v_cvt_f32_i32_e32 v119, v111
    V_VOP2      VOP2_MUL_F32, 119, V(119), 72                  ; v_mul_f32_e32 v119, v119, v72
    V_VOP2      VOP2_FMAC_F32, 96, V(122), 119                 ; v_fmac_f32_e32 v96, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 73                  ; v_mul_f32_e32 v119, v123, v73
    V_VOP2      VOP2_SUB_F32, 96, V(96), 119                   ; v_sub_f32_e32 v96, v96, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(112)                  ; v_cvt_f32_i32_e32 v119, v112
    V_VOP2      VOP2_MUL_F32, 119, V(119), 74                  ; v_mul_f32_e32 v119, v119, v74
    V_VOP2      VOP2_FMAC_F32, 97, V(122), 119                 ; v_fmac_f32_e32 v97, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 75                  ; v_mul_f32_e32 v119, v123, v75
    V_VOP2      VOP2_SUB_F32, 97, V(97), 119                   ; v_sub_f32_e32 v97, v97, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(113)                  ; v_cvt_f32_i32_e32 v119, v113
    V_VOP2      VOP2_MUL_F32, 119, V(119), 76                  ; v_mul_f32_e32 v119, v119, v76
    V_VOP2      VOP2_FMAC_F32, 98, V(122), 119                 ; v_fmac_f32_e32 v98, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 77                  ; v_mul_f32_e32 v119, v123, v77
    V_VOP2      VOP2_SUB_F32, 98, V(98), 119                   ; v_sub_f32_e32 v98, v98, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(114)                  ; v_cvt_f32_i32_e32 v119, v114
    V_VOP2      VOP2_MUL_F32, 119, V(119), 78                  ; v_mul_f32_e32 v119, v119, v78
    V_VOP2      VOP2_FMAC_F32, 99, V(122), 119                 ; v_fmac_f32_e32 v99, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 79                  ; v_mul_f32_e32 v119, v123, v79
    V_VOP2      VOP2_SUB_F32, 99, V(99), 119                   ; v_sub_f32_e32 v99, v99, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(115)                  ; v_cvt_f32_i32_e32 v119, v115
    V_VOP2      VOP2_MUL_F32, 119, V(119), 80                  ; v_mul_f32_e32 v119, v119, v80
    V_VOP2      VOP2_FMAC_F32, 100, V(122), 119                ; v_fmac_f32_e32 v100, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 81                  ; v_mul_f32_e32 v119, v123, v81
    V_VOP2      VOP2_SUB_F32, 100, V(100), 119                 ; v_sub_f32_e32 v100, v100, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(116)                  ; v_cvt_f32_i32_e32 v119, v116
    V_VOP2      VOP2_MUL_F32, 119, V(119), 82                  ; v_mul_f32_e32 v119, v119, v82
    V_VOP2      VOP2_FMAC_F32, 101, V(122), 119                ; v_fmac_f32_e32 v101, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 83                  ; v_mul_f32_e32 v119, v123, v83
    V_VOP2      VOP2_SUB_F32, 101, V(101), 119                 ; v_sub_f32_e32 v101, v101, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(117)                  ; v_cvt_f32_i32_e32 v119, v117
    V_VOP2      VOP2_MUL_F32, 119, V(119), 84                  ; v_mul_f32_e32 v119, v119, v84
    V_VOP2      VOP2_FMAC_F32, 102, V(122), 119                ; v_fmac_f32_e32 v102, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 85                  ; v_mul_f32_e32 v119, v123, v85
    V_VOP2      VOP2_SUB_F32, 102, V(102), 119                 ; v_sub_f32_e32 v102, v102, v119
    V_VOP1      VOP1_CVT_F32_I32, 119, V(118)                  ; v_cvt_f32_i32_e32 v119, v118
    V_VOP2      VOP2_MUL_F32, 119, V(119), 86                  ; v_mul_f32_e32 v119, v119, v86
    V_VOP2      VOP2_FMAC_F32, 103, V(122), 119                ; v_fmac_f32_e32 v103, v122, v119
    V_VOP2      VOP2_MUL_F32, 119, V(123), 87                  ; v_mul_f32_e32 v119, v123, v87
    V_VOP2      VOP2_SUB_F32, 103, V(103), 119                 ; v_sub_f32_e32 v103, v103, v119
    V_VOP2      VOP2_ADD_NC_U32, 2, 20, 2                      ; v_add_nc_u32_e32 v2, s20, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 21, 3                      ; v_add_nc_u32_e32 v3, s21, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 22, 4                      ; v_add_nc_u32_e32 v4, s22, v4
    V_VOP2      VOP2_ADD_NC_U32, 5, 23, 5                      ; v_add_nc_u32_e32 v5, s23, v5
    V_VOP2      VOP2_ADD_NC_U32, 6, 24, 6                      ; v_add_nc_u32_e32 v6, s24, v6
    V_VOP2      VOP2_ADD_NC_U32, 7, 25, 7                      ; v_add_nc_u32_e32 v7, s25, v7
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 8, 88, 0, 0, 0x401f            ; ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 9, 89, 0, 0, 0x401f            ; ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 10, 90, 0, 0, 0x401f           ; ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 11, 91, 0, 0, 0x401f           ; ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 12, 92, 0, 0, 0x401f           ; ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 13, 93, 0, 0, 0x401f           ; ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 14, 94, 0, 0, 0x401f           ; ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 15, 95, 0, 0, 0x401f           ; ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 16, 96, 0, 0, 0x401f           ; ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 97, 0, 0, 0x401f           ; ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 98, 0, 0, 0x401f           ; ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 99, 0, 0, 0x401f           ; ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 100, 0, 0, 0x401f          ; ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 101, 0, 0, 0x401f          ; ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 102, 0, 0, 0x401f          ; ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 103, 0, 0, 0x401f          ; ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 8                     ; v_add_f32_e32 v88, v88, v8
    V_VOP2      VOP2_ADD_F32, 89, V(89), 9                     ; v_add_f32_e32 v89, v89, v9
    V_VOP2      VOP2_ADD_F32, 90, V(90), 10                    ; v_add_f32_e32 v90, v90, v10
    V_VOP2      VOP2_ADD_F32, 91, V(91), 11                    ; v_add_f32_e32 v91, v91, v11
    V_VOP2      VOP2_ADD_F32, 92, V(92), 12                    ; v_add_f32_e32 v92, v92, v12
    V_VOP2      VOP2_ADD_F32, 93, V(93), 13                    ; v_add_f32_e32 v93, v93, v13
    V_VOP2      VOP2_ADD_F32, 94, V(94), 14                    ; v_add_f32_e32 v94, v94, v14
    V_VOP2      VOP2_ADD_F32, 95, V(95), 15                    ; v_add_f32_e32 v95, v95, v15
    V_VOP2      VOP2_ADD_F32, 96, V(96), 16                    ; v_add_f32_e32 v96, v96, v16
    V_VOP2      VOP2_ADD_F32, 97, V(97), 17                    ; v_add_f32_e32 v97, v97, v17
    V_VOP2      VOP2_ADD_F32, 98, V(98), 18                    ; v_add_f32_e32 v98, v98, v18
    V_VOP2      VOP2_ADD_F32, 99, V(99), 19                    ; v_add_f32_e32 v99, v99, v19
    V_VOP2      VOP2_ADD_F32, 100, V(100), 20                  ; v_add_f32_e32 v100, v100, v20
    V_VOP2      VOP2_ADD_F32, 101, V(101), 21                  ; v_add_f32_e32 v101, v101, v21
    V_VOP2      VOP2_ADD_F32, 102, V(102), 22                  ; v_add_f32_e32 v102, v102, v22
    V_VOP2      VOP2_ADD_F32, 103, V(103), 23                  ; v_add_f32_e32 v103, v103, v23
    DS_OP       DS_SWIZZLE_B32, 8, 88, 0, 0, 0x201f            ; ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 9, 89, 0, 0, 0x201f            ; ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 10, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 11, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 12, 92, 0, 0, 0x201f           ; ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 13, 93, 0, 0, 0x201f           ; ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 14, 94, 0, 0, 0x201f           ; ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 15, 95, 0, 0, 0x201f           ; ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 16, 96, 0, 0, 0x201f           ; ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 97, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 98, 0, 0, 0x201f           ; ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 99, 0, 0, 0x201f           ; ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 100, 0, 0, 0x201f          ; ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 101, 0, 0, 0x201f          ; ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 102, 0, 0, 0x201f          ; ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 103, 0, 0, 0x201f          ; ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 8                     ; v_add_f32_e32 v88, v88, v8
    V_VOP2      VOP2_ADD_F32, 89, V(89), 9                     ; v_add_f32_e32 v89, v89, v9
    V_VOP2      VOP2_ADD_F32, 90, V(90), 10                    ; v_add_f32_e32 v90, v90, v10
    V_VOP2      VOP2_ADD_F32, 91, V(91), 11                    ; v_add_f32_e32 v91, v91, v11
    V_VOP2      VOP2_ADD_F32, 92, V(92), 12                    ; v_add_f32_e32 v92, v92, v12
    V_VOP2      VOP2_ADD_F32, 93, V(93), 13                    ; v_add_f32_e32 v93, v93, v13
    V_VOP2      VOP2_ADD_F32, 94, V(94), 14                    ; v_add_f32_e32 v94, v94, v14
    V_VOP2      VOP2_ADD_F32, 95, V(95), 15                    ; v_add_f32_e32 v95, v95, v15
    V_VOP2      VOP2_ADD_F32, 96, V(96), 16                    ; v_add_f32_e32 v96, v96, v16
    V_VOP2      VOP2_ADD_F32, 97, V(97), 17                    ; v_add_f32_e32 v97, v97, v17
    V_VOP2      VOP2_ADD_F32, 98, V(98), 18                    ; v_add_f32_e32 v98, v98, v18
    V_VOP2      VOP2_ADD_F32, 99, V(99), 19                    ; v_add_f32_e32 v99, v99, v19
    V_VOP2      VOP2_ADD_F32, 100, V(100), 20                  ; v_add_f32_e32 v100, v100, v20
    V_VOP2      VOP2_ADD_F32, 101, V(101), 21                  ; v_add_f32_e32 v101, v101, v21
    V_VOP2      VOP2_ADD_F32, 102, V(102), 22                  ; v_add_f32_e32 v102, v102, v22
    V_VOP2      VOP2_ADD_F32, 103, V(103), 23                  ; v_add_f32_e32 v103, v103, v23
    DS_OP       DS_SWIZZLE_B32, 8, 88, 0, 0, 0x101f            ; ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 9, 89, 0, 0, 0x101f            ; ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 10, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 11, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 12, 92, 0, 0, 0x101f           ; ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 13, 93, 0, 0, 0x101f           ; ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 14, 94, 0, 0, 0x101f           ; ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 15, 95, 0, 0, 0x101f           ; ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 16, 96, 0, 0, 0x101f           ; ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 97, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 98, 0, 0, 0x101f           ; ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 99, 0, 0, 0x101f           ; ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 100, 0, 0, 0x101f          ; ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 101, 0, 0, 0x101f          ; ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 102, 0, 0, 0x101f          ; ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 103, 0, 0, 0x101f          ; ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 8                     ; v_add_f32_e32 v88, v88, v8
    V_VOP2      VOP2_ADD_F32, 89, V(89), 9                     ; v_add_f32_e32 v89, v89, v9
    V_VOP2      VOP2_ADD_F32, 90, V(90), 10                    ; v_add_f32_e32 v90, v90, v10
    V_VOP2      VOP2_ADD_F32, 91, V(91), 11                    ; v_add_f32_e32 v91, v91, v11
    V_VOP2      VOP2_ADD_F32, 92, V(92), 12                    ; v_add_f32_e32 v92, v92, v12
    V_VOP2      VOP2_ADD_F32, 93, V(93), 13                    ; v_add_f32_e32 v93, v93, v13
    V_VOP2      VOP2_ADD_F32, 94, V(94), 14                    ; v_add_f32_e32 v94, v94, v14
    V_VOP2      VOP2_ADD_F32, 95, V(95), 15                    ; v_add_f32_e32 v95, v95, v15
    V_VOP2      VOP2_ADD_F32, 96, V(96), 16                    ; v_add_f32_e32 v96, v96, v16
    V_VOP2      VOP2_ADD_F32, 97, V(97), 17                    ; v_add_f32_e32 v97, v97, v17
    V_VOP2      VOP2_ADD_F32, 98, V(98), 18                    ; v_add_f32_e32 v98, v98, v18
    V_VOP2      VOP2_ADD_F32, 99, V(99), 19                    ; v_add_f32_e32 v99, v99, v19
    V_VOP2      VOP2_ADD_F32, 100, V(100), 20                  ; v_add_f32_e32 v100, v100, v20
    V_VOP2      VOP2_ADD_F32, 101, V(101), 21                  ; v_add_f32_e32 v101, v101, v21
    V_VOP2      VOP2_ADD_F32, 102, V(102), 22                  ; v_add_f32_e32 v102, v102, v22
    V_VOP2      VOP2_ADD_F32, 103, V(103), 23                  ; v_add_f32_e32 v103, v103, v23
    DS_OP       DS_SWIZZLE_B32, 8, 88, 0, 0, 0x81f             ; ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 9, 89, 0, 0, 0x81f             ; ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 10, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 11, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 12, 92, 0, 0, 0x81f            ; ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 13, 93, 0, 0, 0x81f            ; ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 14, 94, 0, 0, 0x81f            ; ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 15, 95, 0, 0, 0x81f            ; ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 16, 96, 0, 0, 0x81f            ; ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 97, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 98, 0, 0, 0x81f            ; ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 99, 0, 0, 0x81f            ; ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 100, 0, 0, 0x81f           ; ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 101, 0, 0, 0x81f           ; ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 102, 0, 0, 0x81f           ; ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 103, 0, 0, 0x81f           ; ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 8                     ; v_add_f32_e32 v88, v88, v8
    V_VOP2      VOP2_ADD_F32, 89, V(89), 9                     ; v_add_f32_e32 v89, v89, v9
    V_VOP2      VOP2_ADD_F32, 90, V(90), 10                    ; v_add_f32_e32 v90, v90, v10
    V_VOP2      VOP2_ADD_F32, 91, V(91), 11                    ; v_add_f32_e32 v91, v91, v11
    V_VOP2      VOP2_ADD_F32, 92, V(92), 12                    ; v_add_f32_e32 v92, v92, v12
    V_VOP2      VOP2_ADD_F32, 93, V(93), 13                    ; v_add_f32_e32 v93, v93, v13
    V_VOP2      VOP2_ADD_F32, 94, V(94), 14                    ; v_add_f32_e32 v94, v94, v14
    V_VOP2      VOP2_ADD_F32, 95, V(95), 15                    ; v_add_f32_e32 v95, v95, v15
    V_VOP2      VOP2_ADD_F32, 96, V(96), 16                    ; v_add_f32_e32 v96, v96, v16
    V_VOP2      VOP2_ADD_F32, 97, V(97), 17                    ; v_add_f32_e32 v97, v97, v17
    V_VOP2      VOP2_ADD_F32, 98, V(98), 18                    ; v_add_f32_e32 v98, v98, v18
    V_VOP2      VOP2_ADD_F32, 99, V(99), 19                    ; v_add_f32_e32 v99, v99, v19
    V_VOP2      VOP2_ADD_F32, 100, V(100), 20                  ; v_add_f32_e32 v100, v100, v20
    V_VOP2      VOP2_ADD_F32, 101, V(101), 21                  ; v_add_f32_e32 v101, v101, v21
    V_VOP2      VOP2_ADD_F32, 102, V(102), 22                  ; v_add_f32_e32 v102, v102, v22
    V_VOP2      VOP2_ADD_F32, 103, V(103), 23                  ; v_add_f32_e32 v103, v103, v23
    DS_OP       DS_SWIZZLE_B32, 8, 88, 0, 0, 0x41f             ; ds_swizzle_b32 v8, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 9, 89, 0, 0, 0x41f             ; ds_swizzle_b32 v9, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 10, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v10, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 11, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v11, v91 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 12, 92, 0, 0, 0x41f            ; ds_swizzle_b32 v12, v92 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 13, 93, 0, 0, 0x41f            ; ds_swizzle_b32 v13, v93 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 14, 94, 0, 0, 0x41f            ; ds_swizzle_b32 v14, v94 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 15, 95, 0, 0, 0x41f            ; ds_swizzle_b32 v15, v95 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 16, 96, 0, 0, 0x41f            ; ds_swizzle_b32 v16, v96 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 97, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v97 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 98, 0, 0, 0x41f            ; ds_swizzle_b32 v18, v98 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 99, 0, 0, 0x41f            ; ds_swizzle_b32 v19, v99 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 100, 0, 0, 0x41f           ; ds_swizzle_b32 v20, v100 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 101, 0, 0, 0x41f           ; ds_swizzle_b32 v21, v101 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 102, 0, 0, 0x41f           ; ds_swizzle_b32 v22, v102 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 103, 0, 0, 0x41f           ; ds_swizzle_b32 v23, v103 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 88, V(88), 8                     ; v_add_f32_e32 v88, v88, v8
    V_VOP2      VOP2_ADD_F32, 89, V(89), 9                     ; v_add_f32_e32 v89, v89, v9
    V_VOP2      VOP2_ADD_F32, 90, V(90), 10                    ; v_add_f32_e32 v90, v90, v10
    V_VOP2      VOP2_ADD_F32, 91, V(91), 11                    ; v_add_f32_e32 v91, v91, v11
    V_VOP2      VOP2_ADD_F32, 92, V(92), 12                    ; v_add_f32_e32 v92, v92, v12
    V_VOP2      VOP2_ADD_F32, 93, V(93), 13                    ; v_add_f32_e32 v93, v93, v13
    V_VOP2      VOP2_ADD_F32, 94, V(94), 14                    ; v_add_f32_e32 v94, v94, v14
    V_VOP2      VOP2_ADD_F32, 95, V(95), 15                    ; v_add_f32_e32 v95, v95, v15
    V_VOP2      VOP2_ADD_F32, 96, V(96), 16                    ; v_add_f32_e32 v96, v96, v16
    V_VOP2      VOP2_ADD_F32, 97, V(97), 17                    ; v_add_f32_e32 v97, v97, v17
    V_VOP2      VOP2_ADD_F32, 98, V(98), 18                    ; v_add_f32_e32 v98, v98, v18
    V_VOP2      VOP2_ADD_F32, 99, V(99), 19                    ; v_add_f32_e32 v99, v99, v19
    V_VOP2      VOP2_ADD_F32, 100, V(100), 20                  ; v_add_f32_e32 v100, v100, v20
    V_VOP2      VOP2_ADD_F32, 101, V(101), 21                  ; v_add_f32_e32 v101, v101, v21
    V_VOP2      VOP2_ADD_F32, 102, V(102), 22                  ; v_add_f32_e32 v102, v102, v22
    V_VOP2      VOP2_ADD_F32, 103, V(103), 23                  ; v_add_f32_e32 v103, v103, v23
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 30, IK(2)                   ; s_lshl_b32 s17, s30, 2
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(0)                     ; s_cmp_le_u32 s31, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(88)                         ; v_mov_b32_e32 v8, v88
    V_VOP1      VOP1_MOV_B32, 9, V(96)                         ; v_mov_b32_e32 v9, v96
    S_SOP2      SOP2_ADD_U32, 24, 64, 17                       ; s_add_u32 s24, s64, s17
    S_SOP2      SOP2_ADDC_U32, 25, 65, IK(0)                   ; s_addc_u32 s25, s65, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(1)                     ; s_cmp_le_u32 s31, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(89)                         ; v_mov_b32_e32 v8, v89
    V_VOP1      VOP1_MOV_B32, 9, V(97)                         ; v_mov_b32_e32 v9, v97
    S_SOP2      SOP2_ADD_U32, 24, 66, 17                       ; s_add_u32 s24, s66, s17
    S_SOP2      SOP2_ADDC_U32, 25, 67, IK(0)                   ; s_addc_u32 s25, s67, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(2)                     ; s_cmp_le_u32 s31, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(90)                         ; v_mov_b32_e32 v8, v90
    V_VOP1      VOP1_MOV_B32, 9, V(98)                         ; v_mov_b32_e32 v9, v98
    S_SOP2      SOP2_ADD_U32, 24, 68, 17                       ; s_add_u32 s24, s68, s17
    S_SOP2      SOP2_ADDC_U32, 25, 69, IK(0)                   ; s_addc_u32 s25, s69, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(3)                     ; s_cmp_le_u32 s31, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(91)                         ; v_mov_b32_e32 v8, v91
    V_VOP1      VOP1_MOV_B32, 9, V(99)                         ; v_mov_b32_e32 v9, v99
    S_SOP2      SOP2_ADD_U32, 24, 70, 17                       ; s_add_u32 s24, s70, s17
    S_SOP2      SOP2_ADDC_U32, 25, 71, IK(0)                   ; s_addc_u32 s25, s71, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(4)                     ; s_cmp_le_u32 s31, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(92)                         ; v_mov_b32_e32 v8, v92
    V_VOP1      VOP1_MOV_B32, 9, V(100)                        ; v_mov_b32_e32 v9, v100
    S_SOP2      SOP2_ADD_U32, 24, 72, 17                       ; s_add_u32 s24, s72, s17
    S_SOP2      SOP2_ADDC_U32, 25, 73, IK(0)                   ; s_addc_u32 s25, s73, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(5)                     ; s_cmp_le_u32 s31, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(93)                         ; v_mov_b32_e32 v8, v93
    V_VOP1      VOP1_MOV_B32, 9, V(101)                        ; v_mov_b32_e32 v9, v101
    S_SOP2      SOP2_ADD_U32, 24, 74, 17                       ; s_add_u32 s24, s74, s17
    S_SOP2      SOP2_ADDC_U32, 25, 75, IK(0)                   ; s_addc_u32 s25, s75, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(6)                     ; s_cmp_le_u32 s31, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(94)                         ; v_mov_b32_e32 v8, v94
    V_VOP1      VOP1_MOV_B32, 9, V(102)                        ; v_mov_b32_e32 v9, v102
    S_SOP2      SOP2_ADD_U32, 24, 76, 17                       ; s_add_u32 s24, s76, s17
    S_SOP2      SOP2_ADDC_U32, 25, 77, IK(0)                   ; s_addc_u32 s25, s77, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 31, IK(7)                     ; s_cmp_le_u32 s31, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(95)                         ; v_mov_b32_e32 v8, v95
    V_VOP1      VOP1_MOV_B32, 9, V(103)                        ; v_mov_b32_e32 v9, v103
    S_SOP2      SOP2_ADD_U32, 24, 78, 17                       ; s_add_u32 s24, s78, s17
    S_SOP2      SOP2_ADDC_U32, 25, 79, IK(0)                   ; s_addc_u32 s25, s79, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q5k_dp4a_mt_code_end:
    S_CODE_END_PAD
amd_gemv_q5k_dp4a_mt_end:
%define AMD_GEMV_Q5K_DP4A_MT_SIZE (amd_gemv_q5k_dp4a_mt_end - amd_gemv_q5k_dp4a_mt_kd)
