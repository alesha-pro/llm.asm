; gemv_q8_dp4a_mt_kernel.inc - RDNA2 (gfx1032).
;   RDNA2 DP4A (v_dot4_i32_i8) Q8_0 multi-token GEMV (NT=8, 128 VGPRs, 2 rows/wave).
;   Preconditions: K % 1024 == 0, K <= 8192, even N, ntok in 1..8, xq stride K, xd stride K/4.
;   kernarg (56 B): +0 W0, +8 W1, +16 xq, +24 xd, +32 y, +40 K, +44 ntok, +48 ystr.
; Generated from gemv_q8_dp4a_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_gemv_q8_dp4a_mt_kd, amd_gemv_q8_dp4a_mt_code, 56, 0, RSRC1_GFX10(128), RSRC2_KARG_TGIDX
amd_gemv_q8_dp4a_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORD, 31, 0, 0x30                   ; s_load_dword s31, s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 16, V(1)               ; v_readfirstlane_b32 s16, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    S_SOP2      SOP2_LSHL_B32, 17, 2, IK(4)                    ; s_lshl_b32 s17, s2, 4
    S_SOP2      SOP2_LSHL_B32, 16, 16, IK(1)                   ; s_lshl_b32 s16, s16, 1
    S_SOP2      SOP2_ADD_U32, 16, 17, 16                       ; s_add_u32 s16, s17, s16
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(5), 1                  ; v_lshlrev_b32_e32 v2, 5, v1
    V_VOP2      VOP2_LSHLREV_B32, 3, IK(3), 1                  ; v_lshlrev_b32_e32 v3, 3, v1
    V_VOP2      VOP2_LSHLREV_B32, 4, IK(1), 1                  ; v_lshlrev_b32_e32 v4, 1, v1
    V_VOP1      VOP1_MOV_B32, 80, IK(0)                        ; v_mov_b32_e32 v80, 0
    V_VOP1      VOP1_MOV_B32, 81, IK(0)                        ; v_mov_b32_e32 v81, 0
    V_VOP1      VOP1_MOV_B32, 82, IK(0)                        ; v_mov_b32_e32 v82, 0
    V_VOP1      VOP1_MOV_B32, 83, IK(0)                        ; v_mov_b32_e32 v83, 0
    V_VOP1      VOP1_MOV_B32, 84, IK(0)                        ; v_mov_b32_e32 v84, 0
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP1      VOP1_MOV_B32, 86, IK(0)                        ; v_mov_b32_e32 v86, 0
    V_VOP1      VOP1_MOV_B32, 87, IK(0)                        ; v_mov_b32_e32 v87, 0
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    S_SOPK      SOPK_MOVK_I32, 20, 0x400                       ; s_movk_i32 s20, 0x400
    S_SOPK      SOPK_MOVK_I32, 21, 0x100                       ; s_movk_i32 s21, 0x100
    S_SOPK      SOPK_MOVK_I32, 22, 0x40                        ; s_movk_i32 s22, 0x40
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_LSHR_B32, 18, 14, IK(10)                  ; s_lshr_b32 s18, s14, 10
    S_SOP2      SOP2_LSHR_B32, 23, 14, IK(2)                   ; s_lshr_b32 s23, s14, 2
    S_SOP2      SOP2_SUB_U32, 19, 15, IK(1)                    ; s_sub_u32 s19, s15, 1
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(0)                    ; s_min_u32 s17, s19, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 32, 8, 24                        ; s_add_u32 s32, s8, s24
    S_SOP2      SOP2_ADDC_U32, 33, 9, IK(0)                    ; s_addc_u32 s33, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 48, 10, 24                       ; s_add_u32 s48, s10, s24
    S_SOP2      SOP2_ADDC_U32, 49, 11, IK(0)                   ; s_addc_u32 s49, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(0)                    ; s_mul_i32 s24, s31, 0
    S_SOP2      SOP2_ADD_U32, 64, 12, 24                       ; s_add_u32 s64, s12, s24
    S_SOP2      SOP2_ADDC_U32, 65, 13, IK(0)                   ; s_addc_u32 s65, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(1)                    ; s_min_u32 s17, s19, 1
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 34, 8, 24                        ; s_add_u32 s34, s8, s24
    S_SOP2      SOP2_ADDC_U32, 35, 9, IK(0)                    ; s_addc_u32 s35, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 50, 10, 24                       ; s_add_u32 s50, s10, s24
    S_SOP2      SOP2_ADDC_U32, 51, 11, IK(0)                   ; s_addc_u32 s51, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(1)                    ; s_mul_i32 s24, s31, 1
    S_SOP2      SOP2_ADD_U32, 66, 12, 24                       ; s_add_u32 s66, s12, s24
    S_SOP2      SOP2_ADDC_U32, 67, 13, IK(0)                   ; s_addc_u32 s67, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(2)                    ; s_min_u32 s17, s19, 2
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 36, 8, 24                        ; s_add_u32 s36, s8, s24
    S_SOP2      SOP2_ADDC_U32, 37, 9, IK(0)                    ; s_addc_u32 s37, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 52, 10, 24                       ; s_add_u32 s52, s10, s24
    S_SOP2      SOP2_ADDC_U32, 53, 11, IK(0)                   ; s_addc_u32 s53, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(2)                    ; s_mul_i32 s24, s31, 2
    S_SOP2      SOP2_ADD_U32, 68, 12, 24                       ; s_add_u32 s68, s12, s24
    S_SOP2      SOP2_ADDC_U32, 69, 13, IK(0)                   ; s_addc_u32 s69, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(3)                    ; s_min_u32 s17, s19, 3
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 38, 8, 24                        ; s_add_u32 s38, s8, s24
    S_SOP2      SOP2_ADDC_U32, 39, 9, IK(0)                    ; s_addc_u32 s39, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 54, 10, 24                       ; s_add_u32 s54, s10, s24
    S_SOP2      SOP2_ADDC_U32, 55, 11, IK(0)                   ; s_addc_u32 s55, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(3)                    ; s_mul_i32 s24, s31, 3
    S_SOP2      SOP2_ADD_U32, 70, 12, 24                       ; s_add_u32 s70, s12, s24
    S_SOP2      SOP2_ADDC_U32, 71, 13, IK(0)                   ; s_addc_u32 s71, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(4)                    ; s_min_u32 s17, s19, 4
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 40, 8, 24                        ; s_add_u32 s40, s8, s24
    S_SOP2      SOP2_ADDC_U32, 41, 9, IK(0)                    ; s_addc_u32 s41, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 56, 10, 24                       ; s_add_u32 s56, s10, s24
    S_SOP2      SOP2_ADDC_U32, 57, 11, IK(0)                   ; s_addc_u32 s57, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(4)                    ; s_mul_i32 s24, s31, 4
    S_SOP2      SOP2_ADD_U32, 72, 12, 24                       ; s_add_u32 s72, s12, s24
    S_SOP2      SOP2_ADDC_U32, 73, 13, IK(0)                   ; s_addc_u32 s73, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(5)                    ; s_min_u32 s17, s19, 5
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 42, 8, 24                        ; s_add_u32 s42, s8, s24
    S_SOP2      SOP2_ADDC_U32, 43, 9, IK(0)                    ; s_addc_u32 s43, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 58, 10, 24                       ; s_add_u32 s58, s10, s24
    S_SOP2      SOP2_ADDC_U32, 59, 11, IK(0)                   ; s_addc_u32 s59, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(5)                    ; s_mul_i32 s24, s31, 5
    S_SOP2      SOP2_ADD_U32, 74, 12, 24                       ; s_add_u32 s74, s12, s24
    S_SOP2      SOP2_ADDC_U32, 75, 13, IK(0)                   ; s_addc_u32 s75, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(6)                    ; s_min_u32 s17, s19, 6
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 44, 8, 24                        ; s_add_u32 s44, s8, s24
    S_SOP2      SOP2_ADDC_U32, 45, 9, IK(0)                    ; s_addc_u32 s45, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 60, 10, 24                       ; s_add_u32 s60, s10, s24
    S_SOP2      SOP2_ADDC_U32, 61, 11, IK(0)                   ; s_addc_u32 s61, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(6)                    ; s_mul_i32 s24, s31, 6
    S_SOP2      SOP2_ADD_U32, 76, 12, 24                       ; s_add_u32 s76, s12, s24
    S_SOP2      SOP2_ADDC_U32, 77, 13, IK(0)                   ; s_addc_u32 s77, s13, 0
    S_SOP2      SOP2_MIN_U32, 17, 19, IK(7)                    ; s_min_u32 s17, s19, 7
    S_SOP2      SOP2_MUL_I32, 24, 17, 14                       ; s_mul_i32 s24, s17, s14
    S_SOP2      SOP2_ADD_U32, 46, 8, 24                        ; s_add_u32 s46, s8, s24
    S_SOP2      SOP2_ADDC_U32, 47, 9, IK(0)                    ; s_addc_u32 s47, s9, 0
    S_SOP2      SOP2_MUL_I32, 24, 17, 23                       ; s_mul_i32 s24, s17, s23
    S_SOP2      SOP2_ADD_U32, 62, 10, 24                       ; s_add_u32 s62, s10, s24
    S_SOP2      SOP2_ADDC_U32, 63, 11, IK(0)                   ; s_addc_u32 s63, s11, 0
    S_SOP2      SOP2_MUL_I32, 24, 31, IK(7)                    ; s_mul_i32 s24, s31, 7
    S_SOP2      SOP2_ADD_U32, 78, 12, 24                       ; s_add_u32 s78, s12, s24
    S_SOP2      SOP2_ADDC_U32, 79, 13, IK(0)                   ; s_addc_u32 s79, s13, 0
    S_SOP2      SOP2_MUL_I32, 24, 16, 14                       ; s_mul_i32 s24, s16, s14
    S_SOP2      SOP2_MUL_HI_U32, 25, 16, 14                    ; s_mul_hi_u32 s25, s16, s14
    S_SOP2      SOP2_ADD_U32, 80, 4, 24                        ; s_add_u32 s80, s4, s24
    S_SOP2      SOP2_ADDC_U32, 81, 5, 25                       ; s_addc_u32 s81, s5, s25
    S_SOP2      SOP2_ADD_U32, 82, 80, 14                       ; s_add_u32 s82, s80, s14
    S_SOP2      SOP2_ADDC_U32, 83, 81, IK(0)                   ; s_addc_u32 s83, s81, 0
    S_SOP2      SOP2_LSHR_B32, 26, 14, IK(4)                   ; s_lshr_b32 s26, s14, 4
    S_SOP2      SOP2_MUL_I32, 24, 16, 26                       ; s_mul_i32 s24, s16, s26
    S_SOP2      SOP2_MUL_HI_U32, 25, 16, 26                    ; s_mul_hi_u32 s25, s16, s26
    S_SOP2      SOP2_ADD_U32, 84, 6, 24                        ; s_add_u32 s84, s6, s24
    S_SOP2      SOP2_ADDC_U32, 85, 7, 25                       ; s_addc_u32 s85, s7, s25
    S_SOP2      SOP2_ADD_U32, 86, 84, 26                       ; s_add_u32 s86, s84, s26
    S_SOP2      SOP2_ADDC_U32, 87, 85, IK(0)                   ; s_addc_u32 s87, s85, 0
.loop:
    G_LOADX     GLOBAL_LOAD_DWORDX4, 8, 2, 32, 0               ; global_load_dwordx4 v[8:11], v2, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 12, 2, 32, 16             ; global_load_dwordx4 v[12:15], v2, s[32:33] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 72, 3, 48, 0                ; global_load_dword v72, v3, s[48:49]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 16, 2, 34, 0              ; global_load_dwordx4 v[16:19], v2, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 20, 2, 34, 16             ; global_load_dwordx4 v[20:23], v2, s[34:35] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 73, 3, 50, 0                ; global_load_dword v73, v3, s[50:51]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 24, 2, 36, 0              ; global_load_dwordx4 v[24:27], v2, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 28, 2, 36, 16             ; global_load_dwordx4 v[28:31], v2, s[36:37] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 74, 3, 52, 0                ; global_load_dword v74, v3, s[52:53]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 32, 2, 38, 0              ; global_load_dwordx4 v[32:35], v2, s[38:39]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 36, 2, 38, 16             ; global_load_dwordx4 v[36:39], v2, s[38:39] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 75, 3, 54, 0                ; global_load_dword v75, v3, s[54:55]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 40, 2, 40, 0              ; global_load_dwordx4 v[40:43], v2, s[40:41]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 44, 2, 40, 16             ; global_load_dwordx4 v[44:47], v2, s[40:41] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 76, 3, 56, 0                ; global_load_dword v76, v3, s[56:57]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 48, 2, 42, 0              ; global_load_dwordx4 v[48:51], v2, s[42:43]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 52, 2, 42, 16             ; global_load_dwordx4 v[52:55], v2, s[42:43] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 77, 3, 58, 0                ; global_load_dword v77, v3, s[58:59]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 56, 2, 44, 0              ; global_load_dwordx4 v[56:59], v2, s[44:45]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 60, 2, 44, 16             ; global_load_dwordx4 v[60:63], v2, s[44:45] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 78, 3, 60, 0                ; global_load_dword v78, v3, s[60:61]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 64, 2, 46, 0              ; global_load_dwordx4 v[64:67], v2, s[46:47]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 68, 2, 46, 16             ; global_load_dwordx4 v[68:71], v2, s[46:47] offset:16
    G_LOADX     GLOBAL_LOAD_DWORD, 79, 3, 62, 0                ; global_load_dword v79, v3, s[62:63]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 96, 2, 80, 0              ; global_load_dwordx4 v[96:99], v2, s[80:81]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 100, 2, 80, 16            ; global_load_dwordx4 v[100:103], v2, s[80:81] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 104, 4, 84, 0              ; global_load_ushort v104, v4, s[84:85]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 105, 2, 82, 0             ; global_load_dwordx4 v[105:108], v2, s[82:83]
    G_LOADX     GLOBAL_LOAD_DWORDX4, 109, 2, 82, 16            ; global_load_dwordx4 v[109:112], v2, s[82:83] offset:16
    G_LOADX     GLOBAL_LOAD_USHORT, 113, 4, 86, 0              ; global_load_ushort v113, v4, s[86:87]
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 114, IK(0)                       ; v_mov_b32_e32 v114, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP1      VOP1_MOV_B32, 116, IK(0)                       ; v_mov_b32_e32 v116, 0
    V_VOP1      VOP1_MOV_B32, 117, IK(0)                       ; v_mov_b32_e32 v117, 0
    V_VOP1      VOP1_MOV_B32, 118, IK(0)                       ; v_mov_b32_e32 v118, 0
    V_VOP1      VOP1_MOV_B32, 119, IK(0)                       ; v_mov_b32_e32 v119, 0
    V_VOP1      VOP1_MOV_B32, 120, IK(0)                       ; v_mov_b32_e32 v120, 0
    V_VOP1      VOP1_MOV_B32, 121, IK(0)                       ; v_mov_b32_e32 v121, 0
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(96), V(8), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v96, v8, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(96), V(16), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v96, v16, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(96), V(24), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v96, v24, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(96), V(32), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v96, v32, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(96), V(40), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v96, v40, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(96), V(48), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v96, v48, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(96), V(56), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v96, v56, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(96), V(64), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v96, v64, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(97), V(9), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v97, v9, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(97), V(17), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v97, v17, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(97), V(25), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v97, v25, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(97), V(33), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v97, v33, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(97), V(41), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v97, v41, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(97), V(49), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v97, v49, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(97), V(57), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v97, v57, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(97), V(65), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v97, v65, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(98), V(10), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v98, v10, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(98), V(18), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v98, v18, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(98), V(26), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v98, v26, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(98), V(34), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v98, v34, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(98), V(42), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v98, v42, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(98), V(50), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v98, v50, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(98), V(58), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v98, v58, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(98), V(66), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v98, v66, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(99), V(11), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v99, v11, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(99), V(19), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v99, v19, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(99), V(27), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v99, v27, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(99), V(35), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v99, v35, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(99), V(43), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v99, v43, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(99), V(51), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v99, v51, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(99), V(59), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v99, v59, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(99), V(67), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v99, v67, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(100), V(12), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v100, v12, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(100), V(20), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v100, v20, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(100), V(28), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v100, v28, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(100), V(36), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v100, v36, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(100), V(44), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v100, v44, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(100), V(52), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v100, v52, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(100), V(60), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v100, v60, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(100), V(68), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v100, v68, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(101), V(13), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v101, v13, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(101), V(21), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v101, v21, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(101), V(29), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v101, v29, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(101), V(37), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v101, v37, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(101), V(45), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v101, v45, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(101), V(53), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v101, v53, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(101), V(61), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v101, v61, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(101), V(69), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v101, v69, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(102), V(14), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v102, v14, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(102), V(22), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v102, v22, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(102), V(30), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v102, v30, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(102), V(38), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v102, v38, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(102), V(46), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v102, v46, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(102), V(54), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v102, v54, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(102), V(62), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v102, v62, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(102), V(70), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v102, v70, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(103), V(15), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v103, v15, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(103), V(23), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v103, v23, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(103), V(31), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v103, v31, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(103), V(39), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v103, v39, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(103), V(47), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v103, v47, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(103), V(55), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v103, v55, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(103), V(63), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v103, v63, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(103), V(71), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v103, v71, v121
    V_VOP1      VOP1_CVT_F32_F16, 123, V(104)                  ; v_cvt_f32_f16_e32 v123, v104
    V_VOP1      VOP1_CVT_F32_I32, 122, V(114)                  ; v_cvt_f32_i32_e32 v122, v114
    V_VOP2      VOP2_MUL_F32, 122, V(122), 72                  ; v_mul_f32_e32 v122, v122, v72
    V_VOP2      VOP2_FMAC_F32, 80, V(123), 122                 ; v_fmac_f32_e32 v80, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(115)                  ; v_cvt_f32_i32_e32 v122, v115
    V_VOP2      VOP2_MUL_F32, 122, V(122), 73                  ; v_mul_f32_e32 v122, v122, v73
    V_VOP2      VOP2_FMAC_F32, 81, V(123), 122                 ; v_fmac_f32_e32 v81, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(116)                  ; v_cvt_f32_i32_e32 v122, v116
    V_VOP2      VOP2_MUL_F32, 122, V(122), 74                  ; v_mul_f32_e32 v122, v122, v74
    V_VOP2      VOP2_FMAC_F32, 82, V(123), 122                 ; v_fmac_f32_e32 v82, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(117)                  ; v_cvt_f32_i32_e32 v122, v117
    V_VOP2      VOP2_MUL_F32, 122, V(122), 75                  ; v_mul_f32_e32 v122, v122, v75
    V_VOP2      VOP2_FMAC_F32, 83, V(123), 122                 ; v_fmac_f32_e32 v83, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(118)                  ; v_cvt_f32_i32_e32 v122, v118
    V_VOP2      VOP2_MUL_F32, 122, V(122), 76                  ; v_mul_f32_e32 v122, v122, v76
    V_VOP2      VOP2_FMAC_F32, 84, V(123), 122                 ; v_fmac_f32_e32 v84, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(119)                  ; v_cvt_f32_i32_e32 v122, v119
    V_VOP2      VOP2_MUL_F32, 122, V(122), 77                  ; v_mul_f32_e32 v122, v122, v77
    V_VOP2      VOP2_FMAC_F32, 85, V(123), 122                 ; v_fmac_f32_e32 v85, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(120)                  ; v_cvt_f32_i32_e32 v122, v120
    V_VOP2      VOP2_MUL_F32, 122, V(122), 78                  ; v_mul_f32_e32 v122, v122, v78
    V_VOP2      VOP2_FMAC_F32, 86, V(123), 122                 ; v_fmac_f32_e32 v86, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(121)                  ; v_cvt_f32_i32_e32 v122, v121
    V_VOP2      VOP2_MUL_F32, 122, V(122), 79                  ; v_mul_f32_e32 v122, v122, v79
    V_VOP2      VOP2_FMAC_F32, 87, V(123), 122                 ; v_fmac_f32_e32 v87, v123, v122
    V_VOP1      VOP1_MOV_B32, 114, IK(0)                       ; v_mov_b32_e32 v114, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP1      VOP1_MOV_B32, 116, IK(0)                       ; v_mov_b32_e32 v116, 0
    V_VOP1      VOP1_MOV_B32, 117, IK(0)                       ; v_mov_b32_e32 v117, 0
    V_VOP1      VOP1_MOV_B32, 118, IK(0)                       ; v_mov_b32_e32 v118, 0
    V_VOP1      VOP1_MOV_B32, 119, IK(0)                       ; v_mov_b32_e32 v119, 0
    V_VOP1      VOP1_MOV_B32, 120, IK(0)                       ; v_mov_b32_e32 v120, 0
    V_VOP1      VOP1_MOV_B32, 121, IK(0)                       ; v_mov_b32_e32 v121, 0
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(105), V(8), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v105, v8, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(105), V(16), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v105, v16, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(105), V(24), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v105, v24, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(105), V(32), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v105, v32, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(105), V(40), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v105, v40, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(105), V(48), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v105, v48, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(105), V(56), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v105, v56, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(105), V(64), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v105, v64, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(106), V(9), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v106, v9, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(106), V(17), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v106, v17, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(106), V(25), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v106, v25, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(106), V(33), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v106, v33, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(106), V(41), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v106, v41, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(106), V(49), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v106, v49, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(106), V(57), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v106, v57, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(106), V(65), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v106, v65, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(107), V(10), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v107, v10, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(107), V(18), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v107, v18, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(107), V(26), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v107, v26, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(107), V(34), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v107, v34, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(107), V(42), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v107, v42, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(107), V(50), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v107, v50, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(107), V(58), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v107, v58, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(107), V(66), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v107, v66, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(108), V(11), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v108, v11, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(108), V(19), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v108, v19, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(108), V(27), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v108, v27, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(108), V(35), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v108, v35, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(108), V(43), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v108, v43, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(108), V(51), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v108, v51, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(108), V(59), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v108, v59, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(108), V(67), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v108, v67, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(109), V(12), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v109, v12, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(109), V(20), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v109, v20, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(109), V(28), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v109, v28, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(109), V(36), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v109, v36, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(109), V(44), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v109, v44, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(109), V(52), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v109, v52, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(109), V(60), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v109, v60, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(109), V(68), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v109, v68, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(110), V(13), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v110, v13, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(110), V(21), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v110, v21, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(110), V(29), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v110, v29, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(110), V(37), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v110, v37, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(110), V(45), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v110, v45, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(110), V(53), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v110, v53, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(110), V(61), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v110, v61, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(110), V(69), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v110, v69, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(111), V(14), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v111, v14, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(111), V(22), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v111, v22, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(111), V(30), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v111, v30, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(111), V(38), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v111, v38, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(111), V(46), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v111, v46, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(111), V(54), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v111, v54, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(111), V(62), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v111, v62, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(111), V(70), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v111, v70, v121
    V_VOP3P     VOP3P_DOT4_I32_I8, 114, V(112), V(15), V(114), 0x40, 0x3 ; v_dot4_i32_i8 v114, v112, v15, v114
    V_VOP3P     VOP3P_DOT4_I32_I8, 115, V(112), V(23), V(115), 0x40, 0x3 ; v_dot4_i32_i8 v115, v112, v23, v115
    V_VOP3P     VOP3P_DOT4_I32_I8, 116, V(112), V(31), V(116), 0x40, 0x3 ; v_dot4_i32_i8 v116, v112, v31, v116
    V_VOP3P     VOP3P_DOT4_I32_I8, 117, V(112), V(39), V(117), 0x40, 0x3 ; v_dot4_i32_i8 v117, v112, v39, v117
    V_VOP3P     VOP3P_DOT4_I32_I8, 118, V(112), V(47), V(118), 0x40, 0x3 ; v_dot4_i32_i8 v118, v112, v47, v118
    V_VOP3P     VOP3P_DOT4_I32_I8, 119, V(112), V(55), V(119), 0x40, 0x3 ; v_dot4_i32_i8 v119, v112, v55, v119
    V_VOP3P     VOP3P_DOT4_I32_I8, 120, V(112), V(63), V(120), 0x40, 0x3 ; v_dot4_i32_i8 v120, v112, v63, v120
    V_VOP3P     VOP3P_DOT4_I32_I8, 121, V(112), V(71), V(121), 0x40, 0x3 ; v_dot4_i32_i8 v121, v112, v71, v121
    V_VOP1      VOP1_CVT_F32_F16, 123, V(113)                  ; v_cvt_f32_f16_e32 v123, v113
    V_VOP1      VOP1_CVT_F32_I32, 122, V(114)                  ; v_cvt_f32_i32_e32 v122, v114
    V_VOP2      VOP2_MUL_F32, 122, V(122), 72                  ; v_mul_f32_e32 v122, v122, v72
    V_VOP2      VOP2_FMAC_F32, 88, V(123), 122                 ; v_fmac_f32_e32 v88, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(115)                  ; v_cvt_f32_i32_e32 v122, v115
    V_VOP2      VOP2_MUL_F32, 122, V(122), 73                  ; v_mul_f32_e32 v122, v122, v73
    V_VOP2      VOP2_FMAC_F32, 89, V(123), 122                 ; v_fmac_f32_e32 v89, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(116)                  ; v_cvt_f32_i32_e32 v122, v116
    V_VOP2      VOP2_MUL_F32, 122, V(122), 74                  ; v_mul_f32_e32 v122, v122, v74
    V_VOP2      VOP2_FMAC_F32, 90, V(123), 122                 ; v_fmac_f32_e32 v90, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(117)                  ; v_cvt_f32_i32_e32 v122, v117
    V_VOP2      VOP2_MUL_F32, 122, V(122), 75                  ; v_mul_f32_e32 v122, v122, v75
    V_VOP2      VOP2_FMAC_F32, 91, V(123), 122                 ; v_fmac_f32_e32 v91, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(118)                  ; v_cvt_f32_i32_e32 v122, v118
    V_VOP2      VOP2_MUL_F32, 122, V(122), 76                  ; v_mul_f32_e32 v122, v122, v76
    V_VOP2      VOP2_FMAC_F32, 92, V(123), 122                 ; v_fmac_f32_e32 v92, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(119)                  ; v_cvt_f32_i32_e32 v122, v119
    V_VOP2      VOP2_MUL_F32, 122, V(122), 77                  ; v_mul_f32_e32 v122, v122, v77
    V_VOP2      VOP2_FMAC_F32, 93, V(123), 122                 ; v_fmac_f32_e32 v93, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(120)                  ; v_cvt_f32_i32_e32 v122, v120
    V_VOP2      VOP2_MUL_F32, 122, V(122), 78                  ; v_mul_f32_e32 v122, v122, v78
    V_VOP2      VOP2_FMAC_F32, 94, V(123), 122                 ; v_fmac_f32_e32 v94, v123, v122
    V_VOP1      VOP1_CVT_F32_I32, 122, V(121)                  ; v_cvt_f32_i32_e32 v122, v121
    V_VOP2      VOP2_MUL_F32, 122, V(122), 79                  ; v_mul_f32_e32 v122, v122, v79
    V_VOP2      VOP2_FMAC_F32, 95, V(123), 122                 ; v_fmac_f32_e32 v95, v123, v122
    V_VOP2      VOP2_ADD_NC_U32, 2, 20, 2                      ; v_add_nc_u32_e32 v2, s20, v2
    V_VOP2      VOP2_ADD_NC_U32, 3, 21, 3                      ; v_add_nc_u32_e32 v3, s21, v3
    V_VOP2      VOP2_ADD_NC_U32, 4, 22, 4                      ; v_add_nc_u32_e32 v4, s22, v4
    S_SOP2      SOP2_SUB_U32, 18, 18, IK(1)                    ; s_sub_u32 s18, s18, 1
    S_SOPC      SOPC_CMP_LG_U32, 18, IK(0)                     ; s_cmp_lg_u32 s18, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .loop                       ; s_cbranch_scc1 .Lloop
    DS_OP       DS_SWIZZLE_B32, 8, 80, 0, 0, 0x401f            ; ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 9, 81, 0, 0, 0x401f            ; ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 10, 82, 0, 0, 0x401f           ; ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 11, 83, 0, 0, 0x401f           ; ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 12, 84, 0, 0, 0x401f           ; ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 13, 85, 0, 0, 0x401f           ; ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 14, 86, 0, 0, 0x401f           ; ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 15, 87, 0, 0, 0x401f           ; ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 16, 88, 0, 0, 0x401f           ; ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 89, 0, 0, 0x401f           ; ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 90, 0, 0, 0x401f           ; ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 91, 0, 0, 0x401f           ; ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 92, 0, 0, 0x401f           ; ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 93, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 94, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 95, 0, 0, 0x401f           ; ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 8                     ; v_add_f32_e32 v80, v80, v8
    V_VOP2      VOP2_ADD_F32, 81, V(81), 9                     ; v_add_f32_e32 v81, v81, v9
    V_VOP2      VOP2_ADD_F32, 82, V(82), 10                    ; v_add_f32_e32 v82, v82, v10
    V_VOP2      VOP2_ADD_F32, 83, V(83), 11                    ; v_add_f32_e32 v83, v83, v11
    V_VOP2      VOP2_ADD_F32, 84, V(84), 12                    ; v_add_f32_e32 v84, v84, v12
    V_VOP2      VOP2_ADD_F32, 85, V(85), 13                    ; v_add_f32_e32 v85, v85, v13
    V_VOP2      VOP2_ADD_F32, 86, V(86), 14                    ; v_add_f32_e32 v86, v86, v14
    V_VOP2      VOP2_ADD_F32, 87, V(87), 15                    ; v_add_f32_e32 v87, v87, v15
    V_VOP2      VOP2_ADD_F32, 88, V(88), 16                    ; v_add_f32_e32 v88, v88, v16
    V_VOP2      VOP2_ADD_F32, 89, V(89), 17                    ; v_add_f32_e32 v89, v89, v17
    V_VOP2      VOP2_ADD_F32, 90, V(90), 18                    ; v_add_f32_e32 v90, v90, v18
    V_VOP2      VOP2_ADD_F32, 91, V(91), 19                    ; v_add_f32_e32 v91, v91, v19
    V_VOP2      VOP2_ADD_F32, 92, V(92), 20                    ; v_add_f32_e32 v92, v92, v20
    V_VOP2      VOP2_ADD_F32, 93, V(93), 21                    ; v_add_f32_e32 v93, v93, v21
    V_VOP2      VOP2_ADD_F32, 94, V(94), 22                    ; v_add_f32_e32 v94, v94, v22
    V_VOP2      VOP2_ADD_F32, 95, V(95), 23                    ; v_add_f32_e32 v95, v95, v23
    DS_OP       DS_SWIZZLE_B32, 8, 80, 0, 0, 0x201f            ; ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 9, 81, 0, 0, 0x201f            ; ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 10, 82, 0, 0, 0x201f           ; ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 11, 83, 0, 0, 0x201f           ; ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 12, 84, 0, 0, 0x201f           ; ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 13, 85, 0, 0, 0x201f           ; ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 14, 86, 0, 0, 0x201f           ; ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 15, 87, 0, 0, 0x201f           ; ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 16, 88, 0, 0, 0x201f           ; ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 89, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 92, 0, 0, 0x201f           ; ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 93, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 94, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 95, 0, 0, 0x201f           ; ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 8                     ; v_add_f32_e32 v80, v80, v8
    V_VOP2      VOP2_ADD_F32, 81, V(81), 9                     ; v_add_f32_e32 v81, v81, v9
    V_VOP2      VOP2_ADD_F32, 82, V(82), 10                    ; v_add_f32_e32 v82, v82, v10
    V_VOP2      VOP2_ADD_F32, 83, V(83), 11                    ; v_add_f32_e32 v83, v83, v11
    V_VOP2      VOP2_ADD_F32, 84, V(84), 12                    ; v_add_f32_e32 v84, v84, v12
    V_VOP2      VOP2_ADD_F32, 85, V(85), 13                    ; v_add_f32_e32 v85, v85, v13
    V_VOP2      VOP2_ADD_F32, 86, V(86), 14                    ; v_add_f32_e32 v86, v86, v14
    V_VOP2      VOP2_ADD_F32, 87, V(87), 15                    ; v_add_f32_e32 v87, v87, v15
    V_VOP2      VOP2_ADD_F32, 88, V(88), 16                    ; v_add_f32_e32 v88, v88, v16
    V_VOP2      VOP2_ADD_F32, 89, V(89), 17                    ; v_add_f32_e32 v89, v89, v17
    V_VOP2      VOP2_ADD_F32, 90, V(90), 18                    ; v_add_f32_e32 v90, v90, v18
    V_VOP2      VOP2_ADD_F32, 91, V(91), 19                    ; v_add_f32_e32 v91, v91, v19
    V_VOP2      VOP2_ADD_F32, 92, V(92), 20                    ; v_add_f32_e32 v92, v92, v20
    V_VOP2      VOP2_ADD_F32, 93, V(93), 21                    ; v_add_f32_e32 v93, v93, v21
    V_VOP2      VOP2_ADD_F32, 94, V(94), 22                    ; v_add_f32_e32 v94, v94, v22
    V_VOP2      VOP2_ADD_F32, 95, V(95), 23                    ; v_add_f32_e32 v95, v95, v23
    DS_OP       DS_SWIZZLE_B32, 8, 80, 0, 0, 0x101f            ; ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 9, 81, 0, 0, 0x101f            ; ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 10, 82, 0, 0, 0x101f           ; ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 11, 83, 0, 0, 0x101f           ; ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 12, 84, 0, 0, 0x101f           ; ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 13, 85, 0, 0, 0x101f           ; ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 14, 86, 0, 0, 0x101f           ; ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 15, 87, 0, 0, 0x101f           ; ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 16, 88, 0, 0, 0x101f           ; ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 89, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 92, 0, 0, 0x101f           ; ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 93, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 94, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 95, 0, 0, 0x101f           ; ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 8                     ; v_add_f32_e32 v80, v80, v8
    V_VOP2      VOP2_ADD_F32, 81, V(81), 9                     ; v_add_f32_e32 v81, v81, v9
    V_VOP2      VOP2_ADD_F32, 82, V(82), 10                    ; v_add_f32_e32 v82, v82, v10
    V_VOP2      VOP2_ADD_F32, 83, V(83), 11                    ; v_add_f32_e32 v83, v83, v11
    V_VOP2      VOP2_ADD_F32, 84, V(84), 12                    ; v_add_f32_e32 v84, v84, v12
    V_VOP2      VOP2_ADD_F32, 85, V(85), 13                    ; v_add_f32_e32 v85, v85, v13
    V_VOP2      VOP2_ADD_F32, 86, V(86), 14                    ; v_add_f32_e32 v86, v86, v14
    V_VOP2      VOP2_ADD_F32, 87, V(87), 15                    ; v_add_f32_e32 v87, v87, v15
    V_VOP2      VOP2_ADD_F32, 88, V(88), 16                    ; v_add_f32_e32 v88, v88, v16
    V_VOP2      VOP2_ADD_F32, 89, V(89), 17                    ; v_add_f32_e32 v89, v89, v17
    V_VOP2      VOP2_ADD_F32, 90, V(90), 18                    ; v_add_f32_e32 v90, v90, v18
    V_VOP2      VOP2_ADD_F32, 91, V(91), 19                    ; v_add_f32_e32 v91, v91, v19
    V_VOP2      VOP2_ADD_F32, 92, V(92), 20                    ; v_add_f32_e32 v92, v92, v20
    V_VOP2      VOP2_ADD_F32, 93, V(93), 21                    ; v_add_f32_e32 v93, v93, v21
    V_VOP2      VOP2_ADD_F32, 94, V(94), 22                    ; v_add_f32_e32 v94, v94, v22
    V_VOP2      VOP2_ADD_F32, 95, V(95), 23                    ; v_add_f32_e32 v95, v95, v23
    DS_OP       DS_SWIZZLE_B32, 8, 80, 0, 0, 0x81f             ; ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 9, 81, 0, 0, 0x81f             ; ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 10, 82, 0, 0, 0x81f            ; ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 11, 83, 0, 0, 0x81f            ; ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 12, 84, 0, 0, 0x81f            ; ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 13, 85, 0, 0, 0x81f            ; ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 14, 86, 0, 0, 0x81f            ; ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 15, 87, 0, 0, 0x81f            ; ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 16, 88, 0, 0, 0x81f            ; ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 89, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 92, 0, 0, 0x81f            ; ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 93, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 94, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 95, 0, 0, 0x81f            ; ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 8                     ; v_add_f32_e32 v80, v80, v8
    V_VOP2      VOP2_ADD_F32, 81, V(81), 9                     ; v_add_f32_e32 v81, v81, v9
    V_VOP2      VOP2_ADD_F32, 82, V(82), 10                    ; v_add_f32_e32 v82, v82, v10
    V_VOP2      VOP2_ADD_F32, 83, V(83), 11                    ; v_add_f32_e32 v83, v83, v11
    V_VOP2      VOP2_ADD_F32, 84, V(84), 12                    ; v_add_f32_e32 v84, v84, v12
    V_VOP2      VOP2_ADD_F32, 85, V(85), 13                    ; v_add_f32_e32 v85, v85, v13
    V_VOP2      VOP2_ADD_F32, 86, V(86), 14                    ; v_add_f32_e32 v86, v86, v14
    V_VOP2      VOP2_ADD_F32, 87, V(87), 15                    ; v_add_f32_e32 v87, v87, v15
    V_VOP2      VOP2_ADD_F32, 88, V(88), 16                    ; v_add_f32_e32 v88, v88, v16
    V_VOP2      VOP2_ADD_F32, 89, V(89), 17                    ; v_add_f32_e32 v89, v89, v17
    V_VOP2      VOP2_ADD_F32, 90, V(90), 18                    ; v_add_f32_e32 v90, v90, v18
    V_VOP2      VOP2_ADD_F32, 91, V(91), 19                    ; v_add_f32_e32 v91, v91, v19
    V_VOP2      VOP2_ADD_F32, 92, V(92), 20                    ; v_add_f32_e32 v92, v92, v20
    V_VOP2      VOP2_ADD_F32, 93, V(93), 21                    ; v_add_f32_e32 v93, v93, v21
    V_VOP2      VOP2_ADD_F32, 94, V(94), 22                    ; v_add_f32_e32 v94, v94, v22
    V_VOP2      VOP2_ADD_F32, 95, V(95), 23                    ; v_add_f32_e32 v95, v95, v23
    DS_OP       DS_SWIZZLE_B32, 8, 80, 0, 0, 0x41f             ; ds_swizzle_b32 v8, v80 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 9, 81, 0, 0, 0x41f             ; ds_swizzle_b32 v9, v81 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 10, 82, 0, 0, 0x41f            ; ds_swizzle_b32 v10, v82 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 11, 83, 0, 0, 0x41f            ; ds_swizzle_b32 v11, v83 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 12, 84, 0, 0, 0x41f            ; ds_swizzle_b32 v12, v84 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 13, 85, 0, 0, 0x41f            ; ds_swizzle_b32 v13, v85 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 14, 86, 0, 0, 0x41f            ; ds_swizzle_b32 v14, v86 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 15, 87, 0, 0, 0x41f            ; ds_swizzle_b32 v15, v87 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 16, 88, 0, 0, 0x41f            ; ds_swizzle_b32 v16, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 89, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v18, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v19, v91 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 92, 0, 0, 0x41f            ; ds_swizzle_b32 v20, v92 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 93, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v93 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 94, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v94 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 95, 0, 0, 0x41f            ; ds_swizzle_b32 v23, v95 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 80, V(80), 8                     ; v_add_f32_e32 v80, v80, v8
    V_VOP2      VOP2_ADD_F32, 81, V(81), 9                     ; v_add_f32_e32 v81, v81, v9
    V_VOP2      VOP2_ADD_F32, 82, V(82), 10                    ; v_add_f32_e32 v82, v82, v10
    V_VOP2      VOP2_ADD_F32, 83, V(83), 11                    ; v_add_f32_e32 v83, v83, v11
    V_VOP2      VOP2_ADD_F32, 84, V(84), 12                    ; v_add_f32_e32 v84, v84, v12
    V_VOP2      VOP2_ADD_F32, 85, V(85), 13                    ; v_add_f32_e32 v85, v85, v13
    V_VOP2      VOP2_ADD_F32, 86, V(86), 14                    ; v_add_f32_e32 v86, v86, v14
    V_VOP2      VOP2_ADD_F32, 87, V(87), 15                    ; v_add_f32_e32 v87, v87, v15
    V_VOP2      VOP2_ADD_F32, 88, V(88), 16                    ; v_add_f32_e32 v88, v88, v16
    V_VOP2      VOP2_ADD_F32, 89, V(89), 17                    ; v_add_f32_e32 v89, v89, v17
    V_VOP2      VOP2_ADD_F32, 90, V(90), 18                    ; v_add_f32_e32 v90, v90, v18
    V_VOP2      VOP2_ADD_F32, 91, V(91), 19                    ; v_add_f32_e32 v91, v91, v19
    V_VOP2      VOP2_ADD_F32, 92, V(92), 20                    ; v_add_f32_e32 v92, v92, v20
    V_VOP2      VOP2_ADD_F32, 93, V(93), 21                    ; v_add_f32_e32 v93, v93, v21
    V_VOP2      VOP2_ADD_F32, 94, V(94), 22                    ; v_add_f32_e32 v94, v94, v22
    V_VOP2      VOP2_ADD_F32, 95, V(95), 23                    ; v_add_f32_e32 v95, v95, v23
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    V_VOP1      VOP1_MOV_B32, 2, IK(0)                         ; v_mov_b32_e32 v2, 0
    S_SOP2      SOP2_LSHL_B32, 17, 16, IK(2)                   ; s_lshl_b32 s17, s16, 2
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(0)                     ; s_cmp_le_u32 s15, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(80)                         ; v_mov_b32_e32 v8, v80
    V_VOP1      VOP1_MOV_B32, 9, V(88)                         ; v_mov_b32_e32 v9, v88
    S_SOP2      SOP2_ADD_U32, 24, 64, 17                       ; s_add_u32 s24, s64, s17
    S_SOP2      SOP2_ADDC_U32, 25, 65, IK(0)                   ; s_addc_u32 s25, s65, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(1)                     ; s_cmp_le_u32 s15, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(81)                         ; v_mov_b32_e32 v8, v81
    V_VOP1      VOP1_MOV_B32, 9, V(89)                         ; v_mov_b32_e32 v9, v89
    S_SOP2      SOP2_ADD_U32, 24, 66, 17                       ; s_add_u32 s24, s66, s17
    S_SOP2      SOP2_ADDC_U32, 25, 67, IK(0)                   ; s_addc_u32 s25, s67, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(2)                     ; s_cmp_le_u32 s15, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(82)                         ; v_mov_b32_e32 v8, v82
    V_VOP1      VOP1_MOV_B32, 9, V(90)                         ; v_mov_b32_e32 v9, v90
    S_SOP2      SOP2_ADD_U32, 24, 68, 17                       ; s_add_u32 s24, s68, s17
    S_SOP2      SOP2_ADDC_U32, 25, 69, IK(0)                   ; s_addc_u32 s25, s69, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(3)                     ; s_cmp_le_u32 s15, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(83)                         ; v_mov_b32_e32 v8, v83
    V_VOP1      VOP1_MOV_B32, 9, V(91)                         ; v_mov_b32_e32 v9, v91
    S_SOP2      SOP2_ADD_U32, 24, 70, 17                       ; s_add_u32 s24, s70, s17
    S_SOP2      SOP2_ADDC_U32, 25, 71, IK(0)                   ; s_addc_u32 s25, s71, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(4)                     ; s_cmp_le_u32 s15, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(84)                         ; v_mov_b32_e32 v8, v84
    V_VOP1      VOP1_MOV_B32, 9, V(92)                         ; v_mov_b32_e32 v9, v92
    S_SOP2      SOP2_ADD_U32, 24, 72, 17                       ; s_add_u32 s24, s72, s17
    S_SOP2      SOP2_ADDC_U32, 25, 73, IK(0)                   ; s_addc_u32 s25, s73, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(5)                     ; s_cmp_le_u32 s15, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(85)                         ; v_mov_b32_e32 v8, v85
    V_VOP1      VOP1_MOV_B32, 9, V(93)                         ; v_mov_b32_e32 v9, v93
    S_SOP2      SOP2_ADD_U32, 24, 74, 17                       ; s_add_u32 s24, s74, s17
    S_SOP2      SOP2_ADDC_U32, 25, 75, IK(0)                   ; s_addc_u32 s25, s75, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(6)                     ; s_cmp_le_u32 s15, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(86)                         ; v_mov_b32_e32 v8, v86
    V_VOP1      VOP1_MOV_B32, 9, V(94)                         ; v_mov_b32_e32 v9, v94
    S_SOP2      SOP2_ADD_U32, 24, 76, 17                       ; s_add_u32 s24, s76, s17
    S_SOP2      SOP2_ADDC_U32, 25, 77, IK(0)                   ; s_addc_u32 s25, s77, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
    S_SOPC      SOPC_CMP_LE_U32, 15, IK(7)                     ; s_cmp_le_u32 s15, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP1      VOP1_MOV_B32, 8, V(87)                         ; v_mov_b32_e32 v8, v87
    V_VOP1      VOP1_MOV_B32, 9, V(95)                         ; v_mov_b32_e32 v9, v95
    S_SOP2      SOP2_ADD_U32, 24, 78, 17                       ; s_add_u32 s24, s78, s17
    S_SOP2      SOP2_ADDC_U32, 25, 79, IK(0)                   ; s_addc_u32 s25, s79, 0
    G_STOREX    GLOBAL_STORE_DWORDX2, 2, 8, 24, 0              ; global_store_dwordx2 v2, v[8:9], s[24:25]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_gemv_q8_dp4a_mt_code_end:
    S_CODE_END_PAD
amd_gemv_q8_dp4a_mt_end:
%define AMD_GEMV_Q8_DP4A_MT_SIZE (amd_gemv_q8_dp4a_mt_end - amd_gemv_q8_dp4a_mt_kd)
