; hcup_mt_kernel.inc - RDNA2 (gfx1032).
;   One wave per output i < 2048 (grid 2048 * 32). Each Q6_K up row is decoded
;   once per stream s=0..3 and multiplied across up to 8 tokens:
;     h_t = silu(s_in * li_t), g_{t,s} = U[s * 2048 + i] . h_t (s < 4 streams)
;     out_t[i] = s_out * sum_s xn_t[s * 2048 + i] * sigmoid(g_{t,s})
;   kernarg: +0 U, +8 li, +16 xn, +24 out, +32 f32 s_in, +36 f32 s_out,
;            +40 u32 li stride, +44 u32 xn stride, +48 u32 out stride, +52 u32 ntok (1..8)
; Generated from hcup_mt_kernel.s by tools/s2inc.py; verify_isa.sh checks the bytes.

AMD_KD amd_hcup_mt_kd, amd_hcup_mt_code, 56, 0, RSRC1_GFX10(128), RSRC2_KARG_TGIDX
amd_hcup_mt_code:
    S_LOAD      SMEM_LOAD_DWORDX8, 4, 0, 0x0                   ; s_load_dwordx8 s[4:11], s[0:1], 0x0
    S_LOAD      SMEM_LOAD_DWORDX4, 12, 0, 0x20                 ; s_load_dwordx4 s[12:15], s[0:1], 0x20
    S_LOAD      SMEM_LOAD_DWORDX2, 16, 0, 0x30                 ; s_load_dwordx2 s[16:17], s[0:1], 0x30
    V_VOP2      VOP2_LSHRREV_B32, 1, IK(5), 0                  ; v_lshrrev_b32_e32 v1, 5, v0
    V_VOP1      VOP1_READFIRSTLANE_B32, 18, V(1)               ; v_readfirstlane_b32 s18, v1
    V_VOP2      VOP2_AND_B32, 1, IK(31), 0                     ; v_and_b32_e32 v1, 31, v0
    V_VOP2      VOP2_LSHLREV_B32, 2, IK(2), 1                  ; v_lshlrev_b32_e32 v2, 2, v1
    S_SOP2      SOP2_LSHL_B32, 19, 2, IK(3)                    ; s_lshl_b32 s19, s2, 3
    S_SOP2      SOP2_ADD_U32, 19, 19, 18                       ; s_add_u32 s19, s19, s18
    S_SOP2      SOP2_LSHL_B32, 21, 19, IK(2)                   ; s_lshl_b32 s21, s19, 2
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    S_SOP2      SOP2_SUB_U32, 22, 17, IK(1)                    ; s_sub_u32 s22, s17, 1
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(0)                    ; s_min_u32 s20, s22, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 26, 6, 23                        ; s_add_u32 s26, s6, s23
    S_SOP2      SOP2_ADDC_U32, 27, 7, IK(0)                    ; s_addc_u32 s27, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(0)                    ; s_mul_i32 s23, s16, 0
    S_SOP2      SOP2_ADD_U32, 42, 10, 23                       ; s_add_u32 s42, s10, s23
    S_SOP2      SOP2_ADDC_U32, 43, 11, IK(0)                   ; s_addc_u32 s43, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(1)                    ; s_min_u32 s20, s22, 1
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 28, 6, 23                        ; s_add_u32 s28, s6, s23
    S_SOP2      SOP2_ADDC_U32, 29, 7, IK(0)                    ; s_addc_u32 s29, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(1)                    ; s_mul_i32 s23, s16, 1
    S_SOP2      SOP2_ADD_U32, 44, 10, 23                       ; s_add_u32 s44, s10, s23
    S_SOP2      SOP2_ADDC_U32, 45, 11, IK(0)                   ; s_addc_u32 s45, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(2)                    ; s_min_u32 s20, s22, 2
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 30, 6, 23                        ; s_add_u32 s30, s6, s23
    S_SOP2      SOP2_ADDC_U32, 31, 7, IK(0)                    ; s_addc_u32 s31, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(2)                    ; s_mul_i32 s23, s16, 2
    S_SOP2      SOP2_ADD_U32, 46, 10, 23                       ; s_add_u32 s46, s10, s23
    S_SOP2      SOP2_ADDC_U32, 47, 11, IK(0)                   ; s_addc_u32 s47, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(3)                    ; s_min_u32 s20, s22, 3
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 32, 6, 23                        ; s_add_u32 s32, s6, s23
    S_SOP2      SOP2_ADDC_U32, 33, 7, IK(0)                    ; s_addc_u32 s33, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(3)                    ; s_mul_i32 s23, s16, 3
    S_SOP2      SOP2_ADD_U32, 48, 10, 23                       ; s_add_u32 s48, s10, s23
    S_SOP2      SOP2_ADDC_U32, 49, 11, IK(0)                   ; s_addc_u32 s49, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(4)                    ; s_min_u32 s20, s22, 4
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 34, 6, 23                        ; s_add_u32 s34, s6, s23
    S_SOP2      SOP2_ADDC_U32, 35, 7, IK(0)                    ; s_addc_u32 s35, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(4)                    ; s_mul_i32 s23, s16, 4
    S_SOP2      SOP2_ADD_U32, 50, 10, 23                       ; s_add_u32 s50, s10, s23
    S_SOP2      SOP2_ADDC_U32, 51, 11, IK(0)                   ; s_addc_u32 s51, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(5)                    ; s_min_u32 s20, s22, 5
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 36, 6, 23                        ; s_add_u32 s36, s6, s23
    S_SOP2      SOP2_ADDC_U32, 37, 7, IK(0)                    ; s_addc_u32 s37, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(5)                    ; s_mul_i32 s23, s16, 5
    S_SOP2      SOP2_ADD_U32, 52, 10, 23                       ; s_add_u32 s52, s10, s23
    S_SOP2      SOP2_ADDC_U32, 53, 11, IK(0)                   ; s_addc_u32 s53, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(6)                    ; s_min_u32 s20, s22, 6
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 38, 6, 23                        ; s_add_u32 s38, s6, s23
    S_SOP2      SOP2_ADDC_U32, 39, 7, IK(0)                    ; s_addc_u32 s39, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(6)                    ; s_mul_i32 s23, s16, 6
    S_SOP2      SOP2_ADD_U32, 54, 10, 23                       ; s_add_u32 s54, s10, s23
    S_SOP2      SOP2_ADDC_U32, 55, 11, IK(0)                   ; s_addc_u32 s55, s11, 0
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(7)                    ; s_min_u32 s20, s22, 7
    S_SOP2      SOP2_MUL_I32, 23, 20, 14                       ; s_mul_i32 s23, s20, s14
    S_SOP2      SOP2_ADD_U32, 40, 6, 23                        ; s_add_u32 s40, s6, s23
    S_SOP2      SOP2_ADDC_U32, 41, 7, IK(0)                    ; s_addc_u32 s41, s7, 0
    S_SOP2      SOP2_MUL_I32, 23, 16, IK(7)                    ; s_mul_i32 s23, s16, 7
    S_SOP2      SOP2_ADD_U32, 56, 10, 23                       ; s_add_u32 s56, s10, s23
    S_SOP2      SOP2_ADDC_U32, 57, 11, IK(0)                   ; s_addc_u32 s57, s11, 0
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 2, 26, 0                 ; global_load_dword v8, v2, s[26:27]
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 2, 26, 128               ; global_load_dword v9, v2, s[26:27] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 2, 26, 256              ; global_load_dword v10, v2, s[26:27] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 2, 26, 384              ; global_load_dword v11, v2, s[26:27] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 2, 26, 512              ; global_load_dword v12, v2, s[26:27] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 2, 26, 640              ; global_load_dword v13, v2, s[26:27] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 2, 26, 768              ; global_load_dword v14, v2, s[26:27] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 2, 26, 896              ; global_load_dword v15, v2, s[26:27] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 2, 28, 0                ; global_load_dword v16, v2, s[28:29]
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 2, 28, 128              ; global_load_dword v17, v2, s[28:29] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 18, 2, 28, 256              ; global_load_dword v18, v2, s[28:29] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 19, 2, 28, 384              ; global_load_dword v19, v2, s[28:29] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 20, 2, 28, 512              ; global_load_dword v20, v2, s[28:29] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 21, 2, 28, 640              ; global_load_dword v21, v2, s[28:29] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 22, 2, 28, 768              ; global_load_dword v22, v2, s[28:29] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 23, 2, 28, 896              ; global_load_dword v23, v2, s[28:29] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 24, 2, 30, 0                ; global_load_dword v24, v2, s[30:31]
    G_LOADX     GLOBAL_LOAD_DWORD, 25, 2, 30, 128              ; global_load_dword v25, v2, s[30:31] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 26, 2, 30, 256              ; global_load_dword v26, v2, s[30:31] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 27, 2, 30, 384              ; global_load_dword v27, v2, s[30:31] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 2, 30, 512              ; global_load_dword v28, v2, s[30:31] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 2, 30, 640              ; global_load_dword v29, v2, s[30:31] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 2, 30, 768              ; global_load_dword v30, v2, s[30:31] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 2, 30, 896              ; global_load_dword v31, v2, s[30:31] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 2, 32, 0                ; global_load_dword v32, v2, s[32:33]
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 2, 32, 128              ; global_load_dword v33, v2, s[32:33] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 2, 32, 256              ; global_load_dword v34, v2, s[32:33] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 2, 32, 384              ; global_load_dword v35, v2, s[32:33] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 2, 32, 512              ; global_load_dword v36, v2, s[32:33] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 2, 32, 640              ; global_load_dword v37, v2, s[32:33] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 2, 32, 768              ; global_load_dword v38, v2, s[32:33] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 2, 32, 896              ; global_load_dword v39, v2, s[32:33] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 40, 2, 34, 0                ; global_load_dword v40, v2, s[34:35]
    G_LOADX     GLOBAL_LOAD_DWORD, 41, 2, 34, 128              ; global_load_dword v41, v2, s[34:35] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 42, 2, 34, 256              ; global_load_dword v42, v2, s[34:35] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 43, 2, 34, 384              ; global_load_dword v43, v2, s[34:35] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 44, 2, 34, 512              ; global_load_dword v44, v2, s[34:35] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 45, 2, 34, 640              ; global_load_dword v45, v2, s[34:35] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 46, 2, 34, 768              ; global_load_dword v46, v2, s[34:35] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 47, 2, 34, 896              ; global_load_dword v47, v2, s[34:35] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 48, 2, 36, 0                ; global_load_dword v48, v2, s[36:37]
    G_LOADX     GLOBAL_LOAD_DWORD, 49, 2, 36, 128              ; global_load_dword v49, v2, s[36:37] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 50, 2, 36, 256              ; global_load_dword v50, v2, s[36:37] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 51, 2, 36, 384              ; global_load_dword v51, v2, s[36:37] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 52, 2, 36, 512              ; global_load_dword v52, v2, s[36:37] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 53, 2, 36, 640              ; global_load_dword v53, v2, s[36:37] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 54, 2, 36, 768              ; global_load_dword v54, v2, s[36:37] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 55, 2, 36, 896              ; global_load_dword v55, v2, s[36:37] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 56, 2, 38, 0                ; global_load_dword v56, v2, s[38:39]
    G_LOADX     GLOBAL_LOAD_DWORD, 57, 2, 38, 128              ; global_load_dword v57, v2, s[38:39] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 58, 2, 38, 256              ; global_load_dword v58, v2, s[38:39] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 59, 2, 38, 384              ; global_load_dword v59, v2, s[38:39] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 60, 2, 38, 512              ; global_load_dword v60, v2, s[38:39] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 61, 2, 38, 640              ; global_load_dword v61, v2, s[38:39] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 62, 2, 38, 768              ; global_load_dword v62, v2, s[38:39] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 63, 2, 38, 896              ; global_load_dword v63, v2, s[38:39] offset:896
    G_LOADX     GLOBAL_LOAD_DWORD, 64, 2, 40, 0                ; global_load_dword v64, v2, s[40:41]
    G_LOADX     GLOBAL_LOAD_DWORD, 65, 2, 40, 128              ; global_load_dword v65, v2, s[40:41] offset:128
    G_LOADX     GLOBAL_LOAD_DWORD, 66, 2, 40, 256              ; global_load_dword v66, v2, s[40:41] offset:256
    G_LOADX     GLOBAL_LOAD_DWORD, 67, 2, 40, 384              ; global_load_dword v67, v2, s[40:41] offset:384
    G_LOADX     GLOBAL_LOAD_DWORD, 68, 2, 40, 512              ; global_load_dword v68, v2, s[40:41] offset:512
    G_LOADX     GLOBAL_LOAD_DWORD, 69, 2, 40, 640              ; global_load_dword v69, v2, s[40:41] offset:640
    G_LOADX     GLOBAL_LOAD_DWORD, 70, 2, 40, 768              ; global_load_dword v70, v2, s[40:41] offset:768
    G_LOADX     GLOBAL_LOAD_DWORD, 71, 2, 40, 896              ; global_load_dword v71, v2, s[40:41] offset:896
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, IK(0)                    ; s_add_u32 s23, s23, 0
    S_SOP2      SOP2_ADD_U32, 66, 4, 23                        ; s_add_u32 s66, s4, s23
    S_SOP2      SOP2_ADDC_U32, 67, 5, IK(0)                    ; s_addc_u32 s67, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 60, 66, 0xc0                ; s_load_dwordx4 s[60:63], s[66:67], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 64, 66, 0xd0                  ; s_load_dword s64, s[66:67], 0xd0
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0x70000
    dd          0x00070000
    S_SOP2      SOP2_ADD_U32, 74, 4, 23                        ; s_add_u32 s74, s4, s23
    S_SOP2      SOP2_ADDC_U32, 75, 5, IK(0)                    ; s_addc_u32 s75, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 68, 74, 0xc0                ; s_load_dwordx4 s[68:71], s[74:75], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 72, 74, 0xd0                  ; s_load_dword s72, s[74:75], 0xd0
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0xe0000
    dd          0x000E0000
    S_SOP2      SOP2_ADD_U32, 82, 4, 23                        ; s_add_u32 s82, s4, s23
    S_SOP2      SOP2_ADDC_U32, 83, 5, IK(0)                    ; s_addc_u32 s83, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 76, 82, 0xc0                ; s_load_dwordx4 s[76:79], s[82:83], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 80, 82, 0xd0                  ; s_load_dword s80, s[82:83], 0xd0
    S_SOP2      SOP2_MUL_I32, 23, 19, LIT                      ; s_mul_i32 s23, s19, 0xe0
    dd          0x000000E0
    S_SOP2      SOP2_ADD_U32, 23, 23, LIT                      ; s_add_u32 s23, s23, 0x150000
    dd          0x00150000
    S_SOP2      SOP2_ADD_U32, 90, 4, 23                        ; s_add_u32 s90, s4, s23
    S_SOP2      SOP2_ADDC_U32, 91, 5, IK(0)                    ; s_addc_u32 s91, s5, 0
    S_LOAD      SMEM_LOAD_DWORDX4, 84, 90, 0xc0                ; s_load_dwordx4 s[84:87], s[90:91], 0xc0
    S_LOAD      SMEM_LOAD_DWORD, 88, 90, 0xd0                  ; s_load_dword s88, s[90:91], 0xd0
    V_VOP3      VOP3_CMP_LE_U32, 92, IK(16), V(1), IK(0), 0x0, 0x0 ; v_cmp_le_u32_e64 s92, 16, v1
    S_SOP1      SOP1_MOV_B32, 93, LIT                          ; s_mov_b32 s93, 0xbfb8aa3b
    dd          0xBFB8AA3B
    S_WAITCNT   0, 7, 0                                        ; s_waitcnt vmcnt(0) lgkmcnt(0)
    V_VOP2      VOP2_MUL_F32, 8, 12, 8                         ; v_mul_f32_e32 v8, s12, v8
    V_VOP2      VOP2_MUL_F32, 110, 93, 8                       ; v_mul_f32_e32 v110, s93, v8
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 8, V(8), 110                     ; v_mul_f32_e32 v8, v8, v110
    V_VOP2      VOP2_MUL_F32, 9, 12, 9                         ; v_mul_f32_e32 v9, s12, v9
    V_VOP2      VOP2_MUL_F32, 110, 93, 9                       ; v_mul_f32_e32 v110, s93, v9
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 9, V(9), 110                     ; v_mul_f32_e32 v9, v9, v110
    V_VOP2      VOP2_MUL_F32, 10, 12, 10                       ; v_mul_f32_e32 v10, s12, v10
    V_VOP2      VOP2_MUL_F32, 110, 93, 10                      ; v_mul_f32_e32 v110, s93, v10
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 10, V(10), 110                   ; v_mul_f32_e32 v10, v10, v110
    V_VOP2      VOP2_MUL_F32, 11, 12, 11                       ; v_mul_f32_e32 v11, s12, v11
    V_VOP2      VOP2_MUL_F32, 110, 93, 11                      ; v_mul_f32_e32 v110, s93, v11
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 11, V(11), 110                   ; v_mul_f32_e32 v11, v11, v110
    V_VOP2      VOP2_MUL_F32, 12, 12, 12                       ; v_mul_f32_e32 v12, s12, v12
    V_VOP2      VOP2_MUL_F32, 110, 93, 12                      ; v_mul_f32_e32 v110, s93, v12
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 12, V(12), 110                   ; v_mul_f32_e32 v12, v12, v110
    V_VOP2      VOP2_MUL_F32, 13, 12, 13                       ; v_mul_f32_e32 v13, s12, v13
    V_VOP2      VOP2_MUL_F32, 110, 93, 13                      ; v_mul_f32_e32 v110, s93, v13
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 13, V(13), 110                   ; v_mul_f32_e32 v13, v13, v110
    V_VOP2      VOP2_MUL_F32, 14, 12, 14                       ; v_mul_f32_e32 v14, s12, v14
    V_VOP2      VOP2_MUL_F32, 110, 93, 14                      ; v_mul_f32_e32 v110, s93, v14
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 14, V(14), 110                   ; v_mul_f32_e32 v14, v14, v110
    V_VOP2      VOP2_MUL_F32, 15, 12, 15                       ; v_mul_f32_e32 v15, s12, v15
    V_VOP2      VOP2_MUL_F32, 110, 93, 15                      ; v_mul_f32_e32 v110, s93, v15
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 15, V(15), 110                   ; v_mul_f32_e32 v15, v15, v110
    V_VOP2      VOP2_MUL_F32, 16, 12, 16                       ; v_mul_f32_e32 v16, s12, v16
    V_VOP2      VOP2_MUL_F32, 110, 93, 16                      ; v_mul_f32_e32 v110, s93, v16
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 16, V(16), 110                   ; v_mul_f32_e32 v16, v16, v110
    V_VOP2      VOP2_MUL_F32, 17, 12, 17                       ; v_mul_f32_e32 v17, s12, v17
    V_VOP2      VOP2_MUL_F32, 110, 93, 17                      ; v_mul_f32_e32 v110, s93, v17
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 17, V(17), 110                   ; v_mul_f32_e32 v17, v17, v110
    V_VOP2      VOP2_MUL_F32, 18, 12, 18                       ; v_mul_f32_e32 v18, s12, v18
    V_VOP2      VOP2_MUL_F32, 110, 93, 18                      ; v_mul_f32_e32 v110, s93, v18
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 18, V(18), 110                   ; v_mul_f32_e32 v18, v18, v110
    V_VOP2      VOP2_MUL_F32, 19, 12, 19                       ; v_mul_f32_e32 v19, s12, v19
    V_VOP2      VOP2_MUL_F32, 110, 93, 19                      ; v_mul_f32_e32 v110, s93, v19
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 19, V(19), 110                   ; v_mul_f32_e32 v19, v19, v110
    V_VOP2      VOP2_MUL_F32, 20, 12, 20                       ; v_mul_f32_e32 v20, s12, v20
    V_VOP2      VOP2_MUL_F32, 110, 93, 20                      ; v_mul_f32_e32 v110, s93, v20
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 20, V(20), 110                   ; v_mul_f32_e32 v20, v20, v110
    V_VOP2      VOP2_MUL_F32, 21, 12, 21                       ; v_mul_f32_e32 v21, s12, v21
    V_VOP2      VOP2_MUL_F32, 110, 93, 21                      ; v_mul_f32_e32 v110, s93, v21
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 21, V(21), 110                   ; v_mul_f32_e32 v21, v21, v110
    V_VOP2      VOP2_MUL_F32, 22, 12, 22                       ; v_mul_f32_e32 v22, s12, v22
    V_VOP2      VOP2_MUL_F32, 110, 93, 22                      ; v_mul_f32_e32 v110, s93, v22
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 22, V(22), 110                   ; v_mul_f32_e32 v22, v22, v110
    V_VOP2      VOP2_MUL_F32, 23, 12, 23                       ; v_mul_f32_e32 v23, s12, v23
    V_VOP2      VOP2_MUL_F32, 110, 93, 23                      ; v_mul_f32_e32 v110, s93, v23
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 23, V(23), 110                   ; v_mul_f32_e32 v23, v23, v110
    V_VOP2      VOP2_MUL_F32, 24, 12, 24                       ; v_mul_f32_e32 v24, s12, v24
    V_VOP2      VOP2_MUL_F32, 110, 93, 24                      ; v_mul_f32_e32 v110, s93, v24
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 24, V(24), 110                   ; v_mul_f32_e32 v24, v24, v110
    V_VOP2      VOP2_MUL_F32, 25, 12, 25                       ; v_mul_f32_e32 v25, s12, v25
    V_VOP2      VOP2_MUL_F32, 110, 93, 25                      ; v_mul_f32_e32 v110, s93, v25
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 25, V(25), 110                   ; v_mul_f32_e32 v25, v25, v110
    V_VOP2      VOP2_MUL_F32, 26, 12, 26                       ; v_mul_f32_e32 v26, s12, v26
    V_VOP2      VOP2_MUL_F32, 110, 93, 26                      ; v_mul_f32_e32 v110, s93, v26
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 26, V(26), 110                   ; v_mul_f32_e32 v26, v26, v110
    V_VOP2      VOP2_MUL_F32, 27, 12, 27                       ; v_mul_f32_e32 v27, s12, v27
    V_VOP2      VOP2_MUL_F32, 110, 93, 27                      ; v_mul_f32_e32 v110, s93, v27
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 27, V(27), 110                   ; v_mul_f32_e32 v27, v27, v110
    V_VOP2      VOP2_MUL_F32, 28, 12, 28                       ; v_mul_f32_e32 v28, s12, v28
    V_VOP2      VOP2_MUL_F32, 110, 93, 28                      ; v_mul_f32_e32 v110, s93, v28
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 28, V(28), 110                   ; v_mul_f32_e32 v28, v28, v110
    V_VOP2      VOP2_MUL_F32, 29, 12, 29                       ; v_mul_f32_e32 v29, s12, v29
    V_VOP2      VOP2_MUL_F32, 110, 93, 29                      ; v_mul_f32_e32 v110, s93, v29
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 29, V(29), 110                   ; v_mul_f32_e32 v29, v29, v110
    V_VOP2      VOP2_MUL_F32, 30, 12, 30                       ; v_mul_f32_e32 v30, s12, v30
    V_VOP2      VOP2_MUL_F32, 110, 93, 30                      ; v_mul_f32_e32 v110, s93, v30
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 30, V(30), 110                   ; v_mul_f32_e32 v30, v30, v110
    V_VOP2      VOP2_MUL_F32, 31, 12, 31                       ; v_mul_f32_e32 v31, s12, v31
    V_VOP2      VOP2_MUL_F32, 110, 93, 31                      ; v_mul_f32_e32 v110, s93, v31
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 31, V(31), 110                   ; v_mul_f32_e32 v31, v31, v110
    V_VOP2      VOP2_MUL_F32, 32, 12, 32                       ; v_mul_f32_e32 v32, s12, v32
    V_VOP2      VOP2_MUL_F32, 110, 93, 32                      ; v_mul_f32_e32 v110, s93, v32
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 32, V(32), 110                   ; v_mul_f32_e32 v32, v32, v110
    V_VOP2      VOP2_MUL_F32, 33, 12, 33                       ; v_mul_f32_e32 v33, s12, v33
    V_VOP2      VOP2_MUL_F32, 110, 93, 33                      ; v_mul_f32_e32 v110, s93, v33
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 33, V(33), 110                   ; v_mul_f32_e32 v33, v33, v110
    V_VOP2      VOP2_MUL_F32, 34, 12, 34                       ; v_mul_f32_e32 v34, s12, v34
    V_VOP2      VOP2_MUL_F32, 110, 93, 34                      ; v_mul_f32_e32 v110, s93, v34
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 34, V(34), 110                   ; v_mul_f32_e32 v34, v34, v110
    V_VOP2      VOP2_MUL_F32, 35, 12, 35                       ; v_mul_f32_e32 v35, s12, v35
    V_VOP2      VOP2_MUL_F32, 110, 93, 35                      ; v_mul_f32_e32 v110, s93, v35
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 35, V(35), 110                   ; v_mul_f32_e32 v35, v35, v110
    V_VOP2      VOP2_MUL_F32, 36, 12, 36                       ; v_mul_f32_e32 v36, s12, v36
    V_VOP2      VOP2_MUL_F32, 110, 93, 36                      ; v_mul_f32_e32 v110, s93, v36
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 36, V(36), 110                   ; v_mul_f32_e32 v36, v36, v110
    V_VOP2      VOP2_MUL_F32, 37, 12, 37                       ; v_mul_f32_e32 v37, s12, v37
    V_VOP2      VOP2_MUL_F32, 110, 93, 37                      ; v_mul_f32_e32 v110, s93, v37
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 37, V(37), 110                   ; v_mul_f32_e32 v37, v37, v110
    V_VOP2      VOP2_MUL_F32, 38, 12, 38                       ; v_mul_f32_e32 v38, s12, v38
    V_VOP2      VOP2_MUL_F32, 110, 93, 38                      ; v_mul_f32_e32 v110, s93, v38
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 38, V(38), 110                   ; v_mul_f32_e32 v38, v38, v110
    V_VOP2      VOP2_MUL_F32, 39, 12, 39                       ; v_mul_f32_e32 v39, s12, v39
    V_VOP2      VOP2_MUL_F32, 110, 93, 39                      ; v_mul_f32_e32 v110, s93, v39
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 39, V(39), 110                   ; v_mul_f32_e32 v39, v39, v110
    V_VOP2      VOP2_MUL_F32, 40, 12, 40                       ; v_mul_f32_e32 v40, s12, v40
    V_VOP2      VOP2_MUL_F32, 110, 93, 40                      ; v_mul_f32_e32 v110, s93, v40
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 40, V(40), 110                   ; v_mul_f32_e32 v40, v40, v110
    V_VOP2      VOP2_MUL_F32, 41, 12, 41                       ; v_mul_f32_e32 v41, s12, v41
    V_VOP2      VOP2_MUL_F32, 110, 93, 41                      ; v_mul_f32_e32 v110, s93, v41
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 41, V(41), 110                   ; v_mul_f32_e32 v41, v41, v110
    V_VOP2      VOP2_MUL_F32, 42, 12, 42                       ; v_mul_f32_e32 v42, s12, v42
    V_VOP2      VOP2_MUL_F32, 110, 93, 42                      ; v_mul_f32_e32 v110, s93, v42
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 42, V(42), 110                   ; v_mul_f32_e32 v42, v42, v110
    V_VOP2      VOP2_MUL_F32, 43, 12, 43                       ; v_mul_f32_e32 v43, s12, v43
    V_VOP2      VOP2_MUL_F32, 110, 93, 43                      ; v_mul_f32_e32 v110, s93, v43
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 43, V(43), 110                   ; v_mul_f32_e32 v43, v43, v110
    V_VOP2      VOP2_MUL_F32, 44, 12, 44                       ; v_mul_f32_e32 v44, s12, v44
    V_VOP2      VOP2_MUL_F32, 110, 93, 44                      ; v_mul_f32_e32 v110, s93, v44
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 44, V(44), 110                   ; v_mul_f32_e32 v44, v44, v110
    V_VOP2      VOP2_MUL_F32, 45, 12, 45                       ; v_mul_f32_e32 v45, s12, v45
    V_VOP2      VOP2_MUL_F32, 110, 93, 45                      ; v_mul_f32_e32 v110, s93, v45
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 45, V(45), 110                   ; v_mul_f32_e32 v45, v45, v110
    V_VOP2      VOP2_MUL_F32, 46, 12, 46                       ; v_mul_f32_e32 v46, s12, v46
    V_VOP2      VOP2_MUL_F32, 110, 93, 46                      ; v_mul_f32_e32 v110, s93, v46
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 46, V(46), 110                   ; v_mul_f32_e32 v46, v46, v110
    V_VOP2      VOP2_MUL_F32, 47, 12, 47                       ; v_mul_f32_e32 v47, s12, v47
    V_VOP2      VOP2_MUL_F32, 110, 93, 47                      ; v_mul_f32_e32 v110, s93, v47
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 47, V(47), 110                   ; v_mul_f32_e32 v47, v47, v110
    V_VOP2      VOP2_MUL_F32, 48, 12, 48                       ; v_mul_f32_e32 v48, s12, v48
    V_VOP2      VOP2_MUL_F32, 110, 93, 48                      ; v_mul_f32_e32 v110, s93, v48
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 48, V(48), 110                   ; v_mul_f32_e32 v48, v48, v110
    V_VOP2      VOP2_MUL_F32, 49, 12, 49                       ; v_mul_f32_e32 v49, s12, v49
    V_VOP2      VOP2_MUL_F32, 110, 93, 49                      ; v_mul_f32_e32 v110, s93, v49
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 49, V(49), 110                   ; v_mul_f32_e32 v49, v49, v110
    V_VOP2      VOP2_MUL_F32, 50, 12, 50                       ; v_mul_f32_e32 v50, s12, v50
    V_VOP2      VOP2_MUL_F32, 110, 93, 50                      ; v_mul_f32_e32 v110, s93, v50
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 50, V(50), 110                   ; v_mul_f32_e32 v50, v50, v110
    V_VOP2      VOP2_MUL_F32, 51, 12, 51                       ; v_mul_f32_e32 v51, s12, v51
    V_VOP2      VOP2_MUL_F32, 110, 93, 51                      ; v_mul_f32_e32 v110, s93, v51
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 51, V(51), 110                   ; v_mul_f32_e32 v51, v51, v110
    V_VOP2      VOP2_MUL_F32, 52, 12, 52                       ; v_mul_f32_e32 v52, s12, v52
    V_VOP2      VOP2_MUL_F32, 110, 93, 52                      ; v_mul_f32_e32 v110, s93, v52
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 52, V(52), 110                   ; v_mul_f32_e32 v52, v52, v110
    V_VOP2      VOP2_MUL_F32, 53, 12, 53                       ; v_mul_f32_e32 v53, s12, v53
    V_VOP2      VOP2_MUL_F32, 110, 93, 53                      ; v_mul_f32_e32 v110, s93, v53
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 53, V(53), 110                   ; v_mul_f32_e32 v53, v53, v110
    V_VOP2      VOP2_MUL_F32, 54, 12, 54                       ; v_mul_f32_e32 v54, s12, v54
    V_VOP2      VOP2_MUL_F32, 110, 93, 54                      ; v_mul_f32_e32 v110, s93, v54
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 54, V(54), 110                   ; v_mul_f32_e32 v54, v54, v110
    V_VOP2      VOP2_MUL_F32, 55, 12, 55                       ; v_mul_f32_e32 v55, s12, v55
    V_VOP2      VOP2_MUL_F32, 110, 93, 55                      ; v_mul_f32_e32 v110, s93, v55
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 55, V(55), 110                   ; v_mul_f32_e32 v55, v55, v110
    V_VOP2      VOP2_MUL_F32, 56, 12, 56                       ; v_mul_f32_e32 v56, s12, v56
    V_VOP2      VOP2_MUL_F32, 110, 93, 56                      ; v_mul_f32_e32 v110, s93, v56
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 56, V(56), 110                   ; v_mul_f32_e32 v56, v56, v110
    V_VOP2      VOP2_MUL_F32, 57, 12, 57                       ; v_mul_f32_e32 v57, s12, v57
    V_VOP2      VOP2_MUL_F32, 110, 93, 57                      ; v_mul_f32_e32 v110, s93, v57
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 57, V(57), 110                   ; v_mul_f32_e32 v57, v57, v110
    V_VOP2      VOP2_MUL_F32, 58, 12, 58                       ; v_mul_f32_e32 v58, s12, v58
    V_VOP2      VOP2_MUL_F32, 110, 93, 58                      ; v_mul_f32_e32 v110, s93, v58
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 58, V(58), 110                   ; v_mul_f32_e32 v58, v58, v110
    V_VOP2      VOP2_MUL_F32, 59, 12, 59                       ; v_mul_f32_e32 v59, s12, v59
    V_VOP2      VOP2_MUL_F32, 110, 93, 59                      ; v_mul_f32_e32 v110, s93, v59
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 59, V(59), 110                   ; v_mul_f32_e32 v59, v59, v110
    V_VOP2      VOP2_MUL_F32, 60, 12, 60                       ; v_mul_f32_e32 v60, s12, v60
    V_VOP2      VOP2_MUL_F32, 110, 93, 60                      ; v_mul_f32_e32 v110, s93, v60
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 60, V(60), 110                   ; v_mul_f32_e32 v60, v60, v110
    V_VOP2      VOP2_MUL_F32, 61, 12, 61                       ; v_mul_f32_e32 v61, s12, v61
    V_VOP2      VOP2_MUL_F32, 110, 93, 61                      ; v_mul_f32_e32 v110, s93, v61
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 61, V(61), 110                   ; v_mul_f32_e32 v61, v61, v110
    V_VOP2      VOP2_MUL_F32, 62, 12, 62                       ; v_mul_f32_e32 v62, s12, v62
    V_VOP2      VOP2_MUL_F32, 110, 93, 62                      ; v_mul_f32_e32 v110, s93, v62
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 62, V(62), 110                   ; v_mul_f32_e32 v62, v62, v110
    V_VOP2      VOP2_MUL_F32, 63, 12, 63                       ; v_mul_f32_e32 v63, s12, v63
    V_VOP2      VOP2_MUL_F32, 110, 93, 63                      ; v_mul_f32_e32 v110, s93, v63
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 63, V(63), 110                   ; v_mul_f32_e32 v63, v63, v110
    V_VOP2      VOP2_MUL_F32, 64, 12, 64                       ; v_mul_f32_e32 v64, s12, v64
    V_VOP2      VOP2_MUL_F32, 110, 93, 64                      ; v_mul_f32_e32 v110, s93, v64
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 64, V(64), 110                   ; v_mul_f32_e32 v64, v64, v110
    V_VOP2      VOP2_MUL_F32, 65, 12, 65                       ; v_mul_f32_e32 v65, s12, v65
    V_VOP2      VOP2_MUL_F32, 110, 93, 65                      ; v_mul_f32_e32 v110, s93, v65
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 65, V(65), 110                   ; v_mul_f32_e32 v65, v65, v110
    V_VOP2      VOP2_MUL_F32, 66, 12, 66                       ; v_mul_f32_e32 v66, s12, v66
    V_VOP2      VOP2_MUL_F32, 110, 93, 66                      ; v_mul_f32_e32 v110, s93, v66
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 66, V(66), 110                   ; v_mul_f32_e32 v66, v66, v110
    V_VOP2      VOP2_MUL_F32, 67, 12, 67                       ; v_mul_f32_e32 v67, s12, v67
    V_VOP2      VOP2_MUL_F32, 110, 93, 67                      ; v_mul_f32_e32 v110, s93, v67
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 67, V(67), 110                   ; v_mul_f32_e32 v67, v67, v110
    V_VOP2      VOP2_MUL_F32, 68, 12, 68                       ; v_mul_f32_e32 v68, s12, v68
    V_VOP2      VOP2_MUL_F32, 110, 93, 68                      ; v_mul_f32_e32 v110, s93, v68
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 68, V(68), 110                   ; v_mul_f32_e32 v68, v68, v110
    V_VOP2      VOP2_MUL_F32, 69, 12, 69                       ; v_mul_f32_e32 v69, s12, v69
    V_VOP2      VOP2_MUL_F32, 110, 93, 69                      ; v_mul_f32_e32 v110, s93, v69
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 69, V(69), 110                   ; v_mul_f32_e32 v69, v69, v110
    V_VOP2      VOP2_MUL_F32, 70, 12, 70                       ; v_mul_f32_e32 v70, s12, v70
    V_VOP2      VOP2_MUL_F32, 110, 93, 70                      ; v_mul_f32_e32 v110, s93, v70
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 70, V(70), 110                   ; v_mul_f32_e32 v70, v70, v110
    V_VOP2      VOP2_MUL_F32, 71, 12, 71                       ; v_mul_f32_e32 v71, s12, v71
    V_VOP2      VOP2_MUL_F32, 110, 93, 71                      ; v_mul_f32_e32 v110, s93, v71
    V_VOP1      VOP1_EXP_F32, 110, V(110)                      ; v_exp_f32_e32 v110, v110
    V_VOP2      VOP2_ADD_F32, 110, 242, 110                    ; v_add_f32_e32 v110, 1.0, v110
    V_VOP1      VOP1_RCP_F32, 110, V(110)                      ; v_rcp_f32_e32 v110, v110
    V_VOP2      VOP2_MUL_F32, 71, V(71), 110                   ; v_mul_f32_e32 v71, v71, v110
    G_LOADX     GLOBAL_LOAD_UBYTE, 104, 1, 66, 0               ; global_load_ubyte v104, v1, s[66:67]
    G_LOADX     GLOBAL_LOAD_UBYTE, 105, 1, 66, 32              ; global_load_ubyte v105, v1, s[66:67] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 106, 1, 66, 128             ; global_load_ubyte v106, v1, s[66:67] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 107, 1, 66, 64              ; global_load_ubyte v107, v1, s[66:67] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 108, 1, 66, 96              ; global_load_ubyte v108, v1, s[66:67] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 109, 1, 66, 160             ; global_load_ubyte v109, v1, s[66:67] offset:160
    V_VOP1      VOP1_MOV_B32, 72, IK(0)                        ; v_mov_b32_e32 v72, 0
    V_VOP1      VOP1_MOV_B32, 73, IK(0)                        ; v_mov_b32_e32 v73, 0
    V_VOP1      VOP1_MOV_B32, 74, IK(0)                        ; v_mov_b32_e32 v74, 0
    V_VOP1      VOP1_MOV_B32, 75, IK(0)                        ; v_mov_b32_e32 v75, 0
    V_VOP1      VOP1_MOV_B32, 76, IK(0)                        ; v_mov_b32_e32 v76, 0
    V_VOP1      VOP1_MOV_B32, 77, IK(0)                        ; v_mov_b32_e32 v77, 0
    V_VOP1      VOP1_MOV_B32, 78, IK(0)                        ; v_mov_b32_e32 v78, 0
    V_VOP1      VOP1_MOV_B32, 79, IK(0)                        ; v_mov_b32_e32 v79, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 8                   ; v_fmac_f32_e32 v72, v112, v8
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 16                  ; v_fmac_f32_e32 v73, v112, v16
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 24                  ; v_fmac_f32_e32 v74, v112, v24
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 32                  ; v_fmac_f32_e32 v75, v112, v32
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 40                  ; v_fmac_f32_e32 v76, v112, v40
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 48                  ; v_fmac_f32_e32 v77, v112, v48
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 56                  ; v_fmac_f32_e32 v78, v112, v56
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 64                  ; v_fmac_f32_e32 v79, v112, v64
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 60, LIT                      ; s_bfe_i32 s23, s60, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 9                   ; v_fmac_f32_e32 v72, v112, v9
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 17                  ; v_fmac_f32_e32 v73, v112, v17
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 25                  ; v_fmac_f32_e32 v74, v112, v25
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 33                  ; v_fmac_f32_e32 v75, v112, v33
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 41                  ; v_fmac_f32_e32 v76, v112, v41
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 49                  ; v_fmac_f32_e32 v77, v112, v49
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 57                  ; v_fmac_f32_e32 v78, v112, v57
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 65                  ; v_fmac_f32_e32 v79, v112, v65
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 10                  ; v_fmac_f32_e32 v72, v112, v10
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 18                  ; v_fmac_f32_e32 v73, v112, v18
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 26                  ; v_fmac_f32_e32 v74, v112, v26
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 34                  ; v_fmac_f32_e32 v75, v112, v34
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 42                  ; v_fmac_f32_e32 v76, v112, v42
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 50                  ; v_fmac_f32_e32 v77, v112, v50
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 58                  ; v_fmac_f32_e32 v78, v112, v58
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 66                  ; v_fmac_f32_e32 v79, v112, v66
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 61, LIT                      ; s_bfe_i32 s23, s61, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 11                  ; v_fmac_f32_e32 v72, v112, v11
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 19                  ; v_fmac_f32_e32 v73, v112, v19
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 27                  ; v_fmac_f32_e32 v74, v112, v27
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 35                  ; v_fmac_f32_e32 v75, v112, v35
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 43                  ; v_fmac_f32_e32 v76, v112, v43
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 51                  ; v_fmac_f32_e32 v77, v112, v51
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 59                  ; v_fmac_f32_e32 v78, v112, v59
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 67                  ; v_fmac_f32_e32 v79, v112, v67
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 12                  ; v_fmac_f32_e32 v72, v112, v12
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 20                  ; v_fmac_f32_e32 v73, v112, v20
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 28                  ; v_fmac_f32_e32 v74, v112, v28
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 36                  ; v_fmac_f32_e32 v75, v112, v36
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 44                  ; v_fmac_f32_e32 v76, v112, v44
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 52                  ; v_fmac_f32_e32 v77, v112, v52
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 60                  ; v_fmac_f32_e32 v78, v112, v60
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 68                  ; v_fmac_f32_e32 v79, v112, v68
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 62, LIT                      ; s_bfe_i32 s23, s62, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 13                  ; v_fmac_f32_e32 v72, v112, v13
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 21                  ; v_fmac_f32_e32 v73, v112, v21
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 29                  ; v_fmac_f32_e32 v74, v112, v29
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 37                  ; v_fmac_f32_e32 v75, v112, v37
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 45                  ; v_fmac_f32_e32 v76, v112, v45
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 53                  ; v_fmac_f32_e32 v77, v112, v53
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 61                  ; v_fmac_f32_e32 v78, v112, v61
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 69                  ; v_fmac_f32_e32 v79, v112, v69
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 14                  ; v_fmac_f32_e32 v72, v112, v14
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 22                  ; v_fmac_f32_e32 v73, v112, v22
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 30                  ; v_fmac_f32_e32 v74, v112, v30
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 38                  ; v_fmac_f32_e32 v75, v112, v38
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 46                  ; v_fmac_f32_e32 v76, v112, v46
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 54                  ; v_fmac_f32_e32 v77, v112, v54
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 62                  ; v_fmac_f32_e32 v78, v112, v62
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 70                  ; v_fmac_f32_e32 v79, v112, v70
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 63, LIT                      ; s_bfe_i32 s23, s63, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 72, V(112), 15                  ; v_fmac_f32_e32 v72, v112, v15
    V_VOP2      VOP2_FMAC_F32, 73, V(112), 23                  ; v_fmac_f32_e32 v73, v112, v23
    V_VOP2      VOP2_FMAC_F32, 74, V(112), 31                  ; v_fmac_f32_e32 v74, v112, v31
    V_VOP2      VOP2_FMAC_F32, 75, V(112), 39                  ; v_fmac_f32_e32 v75, v112, v39
    V_VOP2      VOP2_FMAC_F32, 76, V(112), 47                  ; v_fmac_f32_e32 v76, v112, v47
    V_VOP2      VOP2_FMAC_F32, 77, V(112), 55                  ; v_fmac_f32_e32 v77, v112, v55
    V_VOP2      VOP2_FMAC_F32, 78, V(112), 63                  ; v_fmac_f32_e32 v78, v112, v63
    V_VOP2      VOP2_FMAC_F32, 79, V(112), 71                  ; v_fmac_f32_e32 v79, v112, v71
    G_LOADX     GLOBAL_LOAD_UBYTE, 104, 1, 74, 0               ; global_load_ubyte v104, v1, s[74:75]
    G_LOADX     GLOBAL_LOAD_UBYTE, 105, 1, 74, 32              ; global_load_ubyte v105, v1, s[74:75] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 106, 1, 74, 128             ; global_load_ubyte v106, v1, s[74:75] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 107, 1, 74, 64              ; global_load_ubyte v107, v1, s[74:75] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 108, 1, 74, 96              ; global_load_ubyte v108, v1, s[74:75] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 109, 1, 74, 160             ; global_load_ubyte v109, v1, s[74:75] offset:160
    V_VOP1      VOP1_MOV_B32, 80, IK(0)                        ; v_mov_b32_e32 v80, 0
    V_VOP1      VOP1_MOV_B32, 81, IK(0)                        ; v_mov_b32_e32 v81, 0
    V_VOP1      VOP1_MOV_B32, 82, IK(0)                        ; v_mov_b32_e32 v82, 0
    V_VOP1      VOP1_MOV_B32, 83, IK(0)                        ; v_mov_b32_e32 v83, 0
    V_VOP1      VOP1_MOV_B32, 84, IK(0)                        ; v_mov_b32_e32 v84, 0
    V_VOP1      VOP1_MOV_B32, 85, IK(0)                        ; v_mov_b32_e32 v85, 0
    V_VOP1      VOP1_MOV_B32, 86, IK(0)                        ; v_mov_b32_e32 v86, 0
    V_VOP1      VOP1_MOV_B32, 87, IK(0)                        ; v_mov_b32_e32 v87, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 8                   ; v_fmac_f32_e32 v80, v112, v8
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 16                  ; v_fmac_f32_e32 v81, v112, v16
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 24                  ; v_fmac_f32_e32 v82, v112, v24
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 32                  ; v_fmac_f32_e32 v83, v112, v32
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 40                  ; v_fmac_f32_e32 v84, v112, v40
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 48                  ; v_fmac_f32_e32 v85, v112, v48
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 56                  ; v_fmac_f32_e32 v86, v112, v56
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 64                  ; v_fmac_f32_e32 v87, v112, v64
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 68, LIT                      ; s_bfe_i32 s23, s68, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 9                   ; v_fmac_f32_e32 v80, v112, v9
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 17                  ; v_fmac_f32_e32 v81, v112, v17
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 25                  ; v_fmac_f32_e32 v82, v112, v25
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 33                  ; v_fmac_f32_e32 v83, v112, v33
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 41                  ; v_fmac_f32_e32 v84, v112, v41
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 49                  ; v_fmac_f32_e32 v85, v112, v49
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 57                  ; v_fmac_f32_e32 v86, v112, v57
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 65                  ; v_fmac_f32_e32 v87, v112, v65
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 10                  ; v_fmac_f32_e32 v80, v112, v10
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 18                  ; v_fmac_f32_e32 v81, v112, v18
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 26                  ; v_fmac_f32_e32 v82, v112, v26
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 34                  ; v_fmac_f32_e32 v83, v112, v34
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 42                  ; v_fmac_f32_e32 v84, v112, v42
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 50                  ; v_fmac_f32_e32 v85, v112, v50
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 58                  ; v_fmac_f32_e32 v86, v112, v58
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 66                  ; v_fmac_f32_e32 v87, v112, v66
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 69, LIT                      ; s_bfe_i32 s23, s69, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 11                  ; v_fmac_f32_e32 v80, v112, v11
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 19                  ; v_fmac_f32_e32 v81, v112, v19
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 27                  ; v_fmac_f32_e32 v82, v112, v27
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 35                  ; v_fmac_f32_e32 v83, v112, v35
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 43                  ; v_fmac_f32_e32 v84, v112, v43
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 51                  ; v_fmac_f32_e32 v85, v112, v51
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 59                  ; v_fmac_f32_e32 v86, v112, v59
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 67                  ; v_fmac_f32_e32 v87, v112, v67
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 12                  ; v_fmac_f32_e32 v80, v112, v12
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 20                  ; v_fmac_f32_e32 v81, v112, v20
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 28                  ; v_fmac_f32_e32 v82, v112, v28
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 36                  ; v_fmac_f32_e32 v83, v112, v36
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 44                  ; v_fmac_f32_e32 v84, v112, v44
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 52                  ; v_fmac_f32_e32 v85, v112, v52
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 60                  ; v_fmac_f32_e32 v86, v112, v60
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 68                  ; v_fmac_f32_e32 v87, v112, v68
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 70, LIT                      ; s_bfe_i32 s23, s70, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 13                  ; v_fmac_f32_e32 v80, v112, v13
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 21                  ; v_fmac_f32_e32 v81, v112, v21
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 29                  ; v_fmac_f32_e32 v82, v112, v29
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 37                  ; v_fmac_f32_e32 v83, v112, v37
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 45                  ; v_fmac_f32_e32 v84, v112, v45
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 53                  ; v_fmac_f32_e32 v85, v112, v53
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 61                  ; v_fmac_f32_e32 v86, v112, v61
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 69                  ; v_fmac_f32_e32 v87, v112, v69
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 14                  ; v_fmac_f32_e32 v80, v112, v14
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 22                  ; v_fmac_f32_e32 v81, v112, v22
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 30                  ; v_fmac_f32_e32 v82, v112, v30
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 38                  ; v_fmac_f32_e32 v83, v112, v38
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 46                  ; v_fmac_f32_e32 v84, v112, v46
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 54                  ; v_fmac_f32_e32 v85, v112, v54
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 62                  ; v_fmac_f32_e32 v86, v112, v62
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 70                  ; v_fmac_f32_e32 v87, v112, v70
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 71, LIT                      ; s_bfe_i32 s23, s71, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 80, V(112), 15                  ; v_fmac_f32_e32 v80, v112, v15
    V_VOP2      VOP2_FMAC_F32, 81, V(112), 23                  ; v_fmac_f32_e32 v81, v112, v23
    V_VOP2      VOP2_FMAC_F32, 82, V(112), 31                  ; v_fmac_f32_e32 v82, v112, v31
    V_VOP2      VOP2_FMAC_F32, 83, V(112), 39                  ; v_fmac_f32_e32 v83, v112, v39
    V_VOP2      VOP2_FMAC_F32, 84, V(112), 47                  ; v_fmac_f32_e32 v84, v112, v47
    V_VOP2      VOP2_FMAC_F32, 85, V(112), 55                  ; v_fmac_f32_e32 v85, v112, v55
    V_VOP2      VOP2_FMAC_F32, 86, V(112), 63                  ; v_fmac_f32_e32 v86, v112, v63
    V_VOP2      VOP2_FMAC_F32, 87, V(112), 71                  ; v_fmac_f32_e32 v87, v112, v71
    G_LOADX     GLOBAL_LOAD_UBYTE, 104, 1, 82, 0               ; global_load_ubyte v104, v1, s[82:83]
    G_LOADX     GLOBAL_LOAD_UBYTE, 105, 1, 82, 32              ; global_load_ubyte v105, v1, s[82:83] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 106, 1, 82, 128             ; global_load_ubyte v106, v1, s[82:83] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 107, 1, 82, 64              ; global_load_ubyte v107, v1, s[82:83] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 108, 1, 82, 96              ; global_load_ubyte v108, v1, s[82:83] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 109, 1, 82, 160             ; global_load_ubyte v109, v1, s[82:83] offset:160
    V_VOP1      VOP1_MOV_B32, 88, IK(0)                        ; v_mov_b32_e32 v88, 0
    V_VOP1      VOP1_MOV_B32, 89, IK(0)                        ; v_mov_b32_e32 v89, 0
    V_VOP1      VOP1_MOV_B32, 90, IK(0)                        ; v_mov_b32_e32 v90, 0
    V_VOP1      VOP1_MOV_B32, 91, IK(0)                        ; v_mov_b32_e32 v91, 0
    V_VOP1      VOP1_MOV_B32, 92, IK(0)                        ; v_mov_b32_e32 v92, 0
    V_VOP1      VOP1_MOV_B32, 93, IK(0)                        ; v_mov_b32_e32 v93, 0
    V_VOP1      VOP1_MOV_B32, 94, IK(0)                        ; v_mov_b32_e32 v94, 0
    V_VOP1      VOP1_MOV_B32, 95, IK(0)                        ; v_mov_b32_e32 v95, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 8                   ; v_fmac_f32_e32 v88, v112, v8
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 16                  ; v_fmac_f32_e32 v89, v112, v16
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 24                  ; v_fmac_f32_e32 v90, v112, v24
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 32                  ; v_fmac_f32_e32 v91, v112, v32
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 40                  ; v_fmac_f32_e32 v92, v112, v40
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 48                  ; v_fmac_f32_e32 v93, v112, v48
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 56                  ; v_fmac_f32_e32 v94, v112, v56
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 64                  ; v_fmac_f32_e32 v95, v112, v64
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 76, LIT                      ; s_bfe_i32 s23, s76, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 9                   ; v_fmac_f32_e32 v88, v112, v9
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 17                  ; v_fmac_f32_e32 v89, v112, v17
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 25                  ; v_fmac_f32_e32 v90, v112, v25
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 33                  ; v_fmac_f32_e32 v91, v112, v33
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 41                  ; v_fmac_f32_e32 v92, v112, v41
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 49                  ; v_fmac_f32_e32 v93, v112, v49
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 57                  ; v_fmac_f32_e32 v94, v112, v57
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 65                  ; v_fmac_f32_e32 v95, v112, v65
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 10                  ; v_fmac_f32_e32 v88, v112, v10
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 18                  ; v_fmac_f32_e32 v89, v112, v18
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 26                  ; v_fmac_f32_e32 v90, v112, v26
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 34                  ; v_fmac_f32_e32 v91, v112, v34
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 42                  ; v_fmac_f32_e32 v92, v112, v42
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 50                  ; v_fmac_f32_e32 v93, v112, v50
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 58                  ; v_fmac_f32_e32 v94, v112, v58
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 66                  ; v_fmac_f32_e32 v95, v112, v66
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 77, LIT                      ; s_bfe_i32 s23, s77, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 11                  ; v_fmac_f32_e32 v88, v112, v11
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 19                  ; v_fmac_f32_e32 v89, v112, v19
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 27                  ; v_fmac_f32_e32 v90, v112, v27
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 35                  ; v_fmac_f32_e32 v91, v112, v35
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 43                  ; v_fmac_f32_e32 v92, v112, v43
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 51                  ; v_fmac_f32_e32 v93, v112, v51
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 59                  ; v_fmac_f32_e32 v94, v112, v59
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 67                  ; v_fmac_f32_e32 v95, v112, v67
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 12                  ; v_fmac_f32_e32 v88, v112, v12
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 20                  ; v_fmac_f32_e32 v89, v112, v20
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 28                  ; v_fmac_f32_e32 v90, v112, v28
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 36                  ; v_fmac_f32_e32 v91, v112, v36
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 44                  ; v_fmac_f32_e32 v92, v112, v44
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 52                  ; v_fmac_f32_e32 v93, v112, v52
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 60                  ; v_fmac_f32_e32 v94, v112, v60
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 68                  ; v_fmac_f32_e32 v95, v112, v68
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 78, LIT                      ; s_bfe_i32 s23, s78, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 13                  ; v_fmac_f32_e32 v88, v112, v13
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 21                  ; v_fmac_f32_e32 v89, v112, v21
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 29                  ; v_fmac_f32_e32 v90, v112, v29
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 37                  ; v_fmac_f32_e32 v91, v112, v37
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 45                  ; v_fmac_f32_e32 v92, v112, v45
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 53                  ; v_fmac_f32_e32 v93, v112, v53
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 61                  ; v_fmac_f32_e32 v94, v112, v61
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 69                  ; v_fmac_f32_e32 v95, v112, v69
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 14                  ; v_fmac_f32_e32 v88, v112, v14
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 22                  ; v_fmac_f32_e32 v89, v112, v22
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 30                  ; v_fmac_f32_e32 v90, v112, v30
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 38                  ; v_fmac_f32_e32 v91, v112, v38
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 46                  ; v_fmac_f32_e32 v92, v112, v46
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 54                  ; v_fmac_f32_e32 v93, v112, v54
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 62                  ; v_fmac_f32_e32 v94, v112, v62
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 70                  ; v_fmac_f32_e32 v95, v112, v70
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 79, LIT                      ; s_bfe_i32 s23, s79, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 88, V(112), 15                  ; v_fmac_f32_e32 v88, v112, v15
    V_VOP2      VOP2_FMAC_F32, 89, V(112), 23                  ; v_fmac_f32_e32 v89, v112, v23
    V_VOP2      VOP2_FMAC_F32, 90, V(112), 31                  ; v_fmac_f32_e32 v90, v112, v31
    V_VOP2      VOP2_FMAC_F32, 91, V(112), 39                  ; v_fmac_f32_e32 v91, v112, v39
    V_VOP2      VOP2_FMAC_F32, 92, V(112), 47                  ; v_fmac_f32_e32 v92, v112, v47
    V_VOP2      VOP2_FMAC_F32, 93, V(112), 55                  ; v_fmac_f32_e32 v93, v112, v55
    V_VOP2      VOP2_FMAC_F32, 94, V(112), 63                  ; v_fmac_f32_e32 v94, v112, v63
    V_VOP2      VOP2_FMAC_F32, 95, V(112), 71                  ; v_fmac_f32_e32 v95, v112, v71
    G_LOADX     GLOBAL_LOAD_UBYTE, 104, 1, 90, 0               ; global_load_ubyte v104, v1, s[90:91]
    G_LOADX     GLOBAL_LOAD_UBYTE, 105, 1, 90, 32              ; global_load_ubyte v105, v1, s[90:91] offset:32
    G_LOADX     GLOBAL_LOAD_UBYTE, 106, 1, 90, 128             ; global_load_ubyte v106, v1, s[90:91] offset:128
    G_LOADX     GLOBAL_LOAD_UBYTE, 107, 1, 90, 64              ; global_load_ubyte v107, v1, s[90:91] offset:64
    G_LOADX     GLOBAL_LOAD_UBYTE, 108, 1, 90, 96              ; global_load_ubyte v108, v1, s[90:91] offset:96
    G_LOADX     GLOBAL_LOAD_UBYTE, 109, 1, 90, 160             ; global_load_ubyte v109, v1, s[90:91] offset:160
    V_VOP1      VOP1_MOV_B32, 96, IK(0)                        ; v_mov_b32_e32 v96, 0
    V_VOP1      VOP1_MOV_B32, 97, IK(0)                        ; v_mov_b32_e32 v97, 0
    V_VOP1      VOP1_MOV_B32, 98, IK(0)                        ; v_mov_b32_e32 v98, 0
    V_VOP1      VOP1_MOV_B32, 99, IK(0)                        ; v_mov_b32_e32 v99, 0
    V_VOP1      VOP1_MOV_B32, 100, IK(0)                       ; v_mov_b32_e32 v100, 0
    V_VOP1      VOP1_MOV_B32, 101, IK(0)                       ; v_mov_b32_e32 v101, 0
    V_VOP1      VOP1_MOV_B32, 102, IK(0)                       ; v_mov_b32_e32 v102, 0
    V_VOP1      VOP1_MOV_B32, 103, IK(0)                       ; v_mov_b32_e32 v103, 0
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 8                   ; v_fmac_f32_e32 v96, v112, v8
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 16                  ; v_fmac_f32_e32 v97, v112, v16
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 24                  ; v_fmac_f32_e32 v98, v112, v24
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 32                  ; v_fmac_f32_e32 v99, v112, v32
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 40                 ; v_fmac_f32_e32 v100, v112, v40
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 48                 ; v_fmac_f32_e32 v101, v112, v48
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 56                 ; v_fmac_f32_e32 v102, v112, v56
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 64                 ; v_fmac_f32_e32 v103, v112, v64
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 84, LIT                      ; s_bfe_i32 s23, s84, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 9                   ; v_fmac_f32_e32 v96, v112, v9
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 17                  ; v_fmac_f32_e32 v97, v112, v17
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 25                  ; v_fmac_f32_e32 v98, v112, v25
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 33                  ; v_fmac_f32_e32 v99, v112, v33
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 41                 ; v_fmac_f32_e32 v100, v112, v41
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 49                 ; v_fmac_f32_e32 v101, v112, v49
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 57                 ; v_fmac_f32_e32 v102, v112, v57
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 65                 ; v_fmac_f32_e32 v103, v112, v65
    V_VOP3      VOP3_BFE_U32, 110, V(104), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v104, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 10                  ; v_fmac_f32_e32 v96, v112, v10
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 18                  ; v_fmac_f32_e32 v97, v112, v18
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 26                  ; v_fmac_f32_e32 v98, v112, v26
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 34                  ; v_fmac_f32_e32 v99, v112, v34
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 42                 ; v_fmac_f32_e32 v100, v112, v42
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 50                 ; v_fmac_f32_e32 v101, v112, v50
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 58                 ; v_fmac_f32_e32 v102, v112, v58
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 66                 ; v_fmac_f32_e32 v103, v112, v66
    V_VOP3      VOP3_BFE_U32, 110, V(105), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v105, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(106), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v106, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 85, LIT                      ; s_bfe_i32 s23, s85, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 11                  ; v_fmac_f32_e32 v96, v112, v11
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 19                  ; v_fmac_f32_e32 v97, v112, v19
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 27                  ; v_fmac_f32_e32 v98, v112, v27
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 35                  ; v_fmac_f32_e32 v99, v112, v35
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 43                 ; v_fmac_f32_e32 v100, v112, v43
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 51                 ; v_fmac_f32_e32 v101, v112, v51
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 59                 ; v_fmac_f32_e32 v102, v112, v59
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 67                 ; v_fmac_f32_e32 v103, v112, v67
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(0), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 0, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 12                  ; v_fmac_f32_e32 v96, v112, v12
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 20                  ; v_fmac_f32_e32 v97, v112, v20
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 28                  ; v_fmac_f32_e32 v98, v112, v28
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 36                  ; v_fmac_f32_e32 v99, v112, v36
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 44                 ; v_fmac_f32_e32 v100, v112, v44
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 52                 ; v_fmac_f32_e32 v101, v112, v52
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 60                 ; v_fmac_f32_e32 v102, v112, v60
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 68                 ; v_fmac_f32_e32 v103, v112, v68
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(0), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 0, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(2), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 2, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 86, LIT                      ; s_bfe_i32 s23, s86, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 13                  ; v_fmac_f32_e32 v96, v112, v13
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 21                  ; v_fmac_f32_e32 v97, v112, v21
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 29                  ; v_fmac_f32_e32 v98, v112, v29
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 37                  ; v_fmac_f32_e32 v99, v112, v37
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 45                 ; v_fmac_f32_e32 v100, v112, v45
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 53                 ; v_fmac_f32_e32 v101, v112, v53
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 61                 ; v_fmac_f32_e32 v102, v112, v61
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 69                 ; v_fmac_f32_e32 v103, v112, v69
    V_VOP3      VOP3_BFE_U32, 110, V(107), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v107, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(4), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 4, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80000
    dd          0x00080000
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80008
    dd          0x00080008
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 14                  ; v_fmac_f32_e32 v96, v112, v14
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 22                  ; v_fmac_f32_e32 v97, v112, v22
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 30                  ; v_fmac_f32_e32 v98, v112, v30
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 38                  ; v_fmac_f32_e32 v99, v112, v38
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 46                 ; v_fmac_f32_e32 v100, v112, v46
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 54                 ; v_fmac_f32_e32 v101, v112, v54
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 62                 ; v_fmac_f32_e32 v102, v112, v62
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 70                 ; v_fmac_f32_e32 v103, v112, v70
    V_VOP3      VOP3_BFE_U32, 110, V(108), IK(4), IK(4), 0x0, 0x0 ; v_bfe_u32 v110, v108, 4, 4
    V_VOP3      VOP3_BFE_U32, 111, V(109), IK(6), IK(2), 0x0, 0x0 ; v_bfe_u32 v111, v109, 6, 2
    V_VOP3      VOP3_LSHL_OR_B32, 110, V(111), IK(4), V(110), 0x0, 0x0 ; v_lshl_or_b32 v110, v111, 4, v110
    V_VOP2      VOP2_SUBREV_NC_U32, 110, IK(32), 110           ; v_subrev_nc_u32_e32 v110, 32, v110
    V_VOP1      VOP1_CVT_F32_I32, 110, V(110)                  ; v_cvt_f32_i32_e32 v110, v110
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80010
    dd          0x00080010
    V_VOP1      VOP1_CVT_F32_I32, 113, 23                      ; v_cvt_f32_i32_e32 v113, s23
    S_SOP2      SOP2_BFE_I32, 23, 87, LIT                      ; s_bfe_i32 s23, s87, 0x80018
    dd          0x00080018
    V_VOP1      VOP1_CVT_F32_I32, 114, 23                      ; v_cvt_f32_i32_e32 v114, s23
    V_VOP3      VOP3_CNDMASK_B32, 113, V(113), V(114), 92, 0x0, 0x0 ; v_cndmask_b32_e64 v113, v113, v114, s92
    V_VOP2      VOP2_MUL_F32, 112, V(110), 113                 ; v_mul_f32_e32 v112, v110, v113
    V_VOP2      VOP2_FMAC_F32, 96, V(112), 15                  ; v_fmac_f32_e32 v96, v112, v15
    V_VOP2      VOP2_FMAC_F32, 97, V(112), 23                  ; v_fmac_f32_e32 v97, v112, v23
    V_VOP2      VOP2_FMAC_F32, 98, V(112), 31                  ; v_fmac_f32_e32 v98, v112, v31
    V_VOP2      VOP2_FMAC_F32, 99, V(112), 39                  ; v_fmac_f32_e32 v99, v112, v39
    V_VOP2      VOP2_FMAC_F32, 100, V(112), 47                 ; v_fmac_f32_e32 v100, v112, v47
    V_VOP2      VOP2_FMAC_F32, 101, V(112), 55                 ; v_fmac_f32_e32 v101, v112, v55
    V_VOP2      VOP2_FMAC_F32, 102, V(112), 63                 ; v_fmac_f32_e32 v102, v112, v63
    V_VOP2      VOP2_FMAC_F32, 103, V(112), 71                 ; v_fmac_f32_e32 v103, v112, v71
    DS_OP       DS_SWIZZLE_B32, 8, 72, 0, 0, 0x401f            ; ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 9, 73, 0, 0, 0x401f            ; ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 10, 74, 0, 0, 0x401f           ; ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 11, 75, 0, 0, 0x401f           ; ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 12, 76, 0, 0, 0x401f           ; ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 13, 77, 0, 0, 0x401f           ; ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 14, 78, 0, 0, 0x401f           ; ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 15, 79, 0, 0, 0x401f           ; ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x401f           ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x401f           ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x401f           ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x401f           ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x401f           ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x401f           ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x401f           ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x401f           ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x401f           ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x401f           ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x401f           ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x401f           ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x401f           ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x401f           ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x401f           ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x401f           ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 32, 96, 0, 0, 0x401f           ; ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 33, 97, 0, 0, 0x401f           ; ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 34, 98, 0, 0, 0x401f           ; ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 35, 99, 0, 0, 0x401f           ; ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 36, 100, 0, 0, 0x401f          ; ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 37, 101, 0, 0, 0x401f          ; ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 38, 102, 0, 0, 0x401f          ; ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,16)
    DS_OP       DS_SWIZZLE_B32, 39, 103, 0, 0, 0x401f          ; ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,16)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 72, V(72), 8                     ; v_add_f32_e32 v72, v72, v8
    V_VOP2      VOP2_ADD_F32, 73, V(73), 9                     ; v_add_f32_e32 v73, v73, v9
    V_VOP2      VOP2_ADD_F32, 74, V(74), 10                    ; v_add_f32_e32 v74, v74, v10
    V_VOP2      VOP2_ADD_F32, 75, V(75), 11                    ; v_add_f32_e32 v75, v75, v11
    V_VOP2      VOP2_ADD_F32, 76, V(76), 12                    ; v_add_f32_e32 v76, v76, v12
    V_VOP2      VOP2_ADD_F32, 77, V(77), 13                    ; v_add_f32_e32 v77, v77, v13
    V_VOP2      VOP2_ADD_F32, 78, V(78), 14                    ; v_add_f32_e32 v78, v78, v14
    V_VOP2      VOP2_ADD_F32, 79, V(79), 15                    ; v_add_f32_e32 v79, v79, v15
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    V_VOP2      VOP2_ADD_F32, 96, V(96), 32                    ; v_add_f32_e32 v96, v96, v32
    V_VOP2      VOP2_ADD_F32, 97, V(97), 33                    ; v_add_f32_e32 v97, v97, v33
    V_VOP2      VOP2_ADD_F32, 98, V(98), 34                    ; v_add_f32_e32 v98, v98, v34
    V_VOP2      VOP2_ADD_F32, 99, V(99), 35                    ; v_add_f32_e32 v99, v99, v35
    V_VOP2      VOP2_ADD_F32, 100, V(100), 36                  ; v_add_f32_e32 v100, v100, v36
    V_VOP2      VOP2_ADD_F32, 101, V(101), 37                  ; v_add_f32_e32 v101, v101, v37
    V_VOP2      VOP2_ADD_F32, 102, V(102), 38                  ; v_add_f32_e32 v102, v102, v38
    V_VOP2      VOP2_ADD_F32, 103, V(103), 39                  ; v_add_f32_e32 v103, v103, v39
    DS_OP       DS_SWIZZLE_B32, 8, 72, 0, 0, 0x201f            ; ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 9, 73, 0, 0, 0x201f            ; ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 10, 74, 0, 0, 0x201f           ; ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 11, 75, 0, 0, 0x201f           ; ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 12, 76, 0, 0, 0x201f           ; ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 13, 77, 0, 0, 0x201f           ; ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 14, 78, 0, 0, 0x201f           ; ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 15, 79, 0, 0, 0x201f           ; ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x201f           ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x201f           ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x201f           ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x201f           ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x201f           ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x201f           ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x201f           ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x201f           ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x201f           ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x201f           ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x201f           ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x201f           ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x201f           ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x201f           ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x201f           ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x201f           ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 32, 96, 0, 0, 0x201f           ; ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 33, 97, 0, 0, 0x201f           ; ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 34, 98, 0, 0, 0x201f           ; ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 35, 99, 0, 0, 0x201f           ; ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 36, 100, 0, 0, 0x201f          ; ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 37, 101, 0, 0, 0x201f          ; ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 38, 102, 0, 0, 0x201f          ; ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,8)
    DS_OP       DS_SWIZZLE_B32, 39, 103, 0, 0, 0x201f          ; ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,8)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 72, V(72), 8                     ; v_add_f32_e32 v72, v72, v8
    V_VOP2      VOP2_ADD_F32, 73, V(73), 9                     ; v_add_f32_e32 v73, v73, v9
    V_VOP2      VOP2_ADD_F32, 74, V(74), 10                    ; v_add_f32_e32 v74, v74, v10
    V_VOP2      VOP2_ADD_F32, 75, V(75), 11                    ; v_add_f32_e32 v75, v75, v11
    V_VOP2      VOP2_ADD_F32, 76, V(76), 12                    ; v_add_f32_e32 v76, v76, v12
    V_VOP2      VOP2_ADD_F32, 77, V(77), 13                    ; v_add_f32_e32 v77, v77, v13
    V_VOP2      VOP2_ADD_F32, 78, V(78), 14                    ; v_add_f32_e32 v78, v78, v14
    V_VOP2      VOP2_ADD_F32, 79, V(79), 15                    ; v_add_f32_e32 v79, v79, v15
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    V_VOP2      VOP2_ADD_F32, 96, V(96), 32                    ; v_add_f32_e32 v96, v96, v32
    V_VOP2      VOP2_ADD_F32, 97, V(97), 33                    ; v_add_f32_e32 v97, v97, v33
    V_VOP2      VOP2_ADD_F32, 98, V(98), 34                    ; v_add_f32_e32 v98, v98, v34
    V_VOP2      VOP2_ADD_F32, 99, V(99), 35                    ; v_add_f32_e32 v99, v99, v35
    V_VOP2      VOP2_ADD_F32, 100, V(100), 36                  ; v_add_f32_e32 v100, v100, v36
    V_VOP2      VOP2_ADD_F32, 101, V(101), 37                  ; v_add_f32_e32 v101, v101, v37
    V_VOP2      VOP2_ADD_F32, 102, V(102), 38                  ; v_add_f32_e32 v102, v102, v38
    V_VOP2      VOP2_ADD_F32, 103, V(103), 39                  ; v_add_f32_e32 v103, v103, v39
    DS_OP       DS_SWIZZLE_B32, 8, 72, 0, 0, 0x101f            ; ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 9, 73, 0, 0, 0x101f            ; ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 10, 74, 0, 0, 0x101f           ; ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 11, 75, 0, 0, 0x101f           ; ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 12, 76, 0, 0, 0x101f           ; ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 13, 77, 0, 0, 0x101f           ; ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 14, 78, 0, 0, 0x101f           ; ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 15, 79, 0, 0, 0x101f           ; ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x101f           ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x101f           ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x101f           ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x101f           ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x101f           ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x101f           ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x101f           ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x101f           ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x101f           ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x101f           ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x101f           ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x101f           ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x101f           ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x101f           ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x101f           ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x101f           ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 32, 96, 0, 0, 0x101f           ; ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 33, 97, 0, 0, 0x101f           ; ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 34, 98, 0, 0, 0x101f           ; ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 35, 99, 0, 0, 0x101f           ; ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 36, 100, 0, 0, 0x101f          ; ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 37, 101, 0, 0, 0x101f          ; ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 38, 102, 0, 0, 0x101f          ; ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,4)
    DS_OP       DS_SWIZZLE_B32, 39, 103, 0, 0, 0x101f          ; ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,4)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 72, V(72), 8                     ; v_add_f32_e32 v72, v72, v8
    V_VOP2      VOP2_ADD_F32, 73, V(73), 9                     ; v_add_f32_e32 v73, v73, v9
    V_VOP2      VOP2_ADD_F32, 74, V(74), 10                    ; v_add_f32_e32 v74, v74, v10
    V_VOP2      VOP2_ADD_F32, 75, V(75), 11                    ; v_add_f32_e32 v75, v75, v11
    V_VOP2      VOP2_ADD_F32, 76, V(76), 12                    ; v_add_f32_e32 v76, v76, v12
    V_VOP2      VOP2_ADD_F32, 77, V(77), 13                    ; v_add_f32_e32 v77, v77, v13
    V_VOP2      VOP2_ADD_F32, 78, V(78), 14                    ; v_add_f32_e32 v78, v78, v14
    V_VOP2      VOP2_ADD_F32, 79, V(79), 15                    ; v_add_f32_e32 v79, v79, v15
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    V_VOP2      VOP2_ADD_F32, 96, V(96), 32                    ; v_add_f32_e32 v96, v96, v32
    V_VOP2      VOP2_ADD_F32, 97, V(97), 33                    ; v_add_f32_e32 v97, v97, v33
    V_VOP2      VOP2_ADD_F32, 98, V(98), 34                    ; v_add_f32_e32 v98, v98, v34
    V_VOP2      VOP2_ADD_F32, 99, V(99), 35                    ; v_add_f32_e32 v99, v99, v35
    V_VOP2      VOP2_ADD_F32, 100, V(100), 36                  ; v_add_f32_e32 v100, v100, v36
    V_VOP2      VOP2_ADD_F32, 101, V(101), 37                  ; v_add_f32_e32 v101, v101, v37
    V_VOP2      VOP2_ADD_F32, 102, V(102), 38                  ; v_add_f32_e32 v102, v102, v38
    V_VOP2      VOP2_ADD_F32, 103, V(103), 39                  ; v_add_f32_e32 v103, v103, v39
    DS_OP       DS_SWIZZLE_B32, 8, 72, 0, 0, 0x81f             ; ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 9, 73, 0, 0, 0x81f             ; ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 10, 74, 0, 0, 0x81f            ; ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 11, 75, 0, 0, 0x81f            ; ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 12, 76, 0, 0, 0x81f            ; ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 13, 77, 0, 0, 0x81f            ; ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 14, 78, 0, 0, 0x81f            ; ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 15, 79, 0, 0, 0x81f            ; ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x81f            ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x81f            ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x81f            ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x81f            ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x81f            ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x81f            ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x81f            ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x81f            ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x81f            ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x81f            ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x81f            ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x81f            ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x81f            ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x81f            ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x81f            ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x81f            ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 32, 96, 0, 0, 0x81f            ; ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 33, 97, 0, 0, 0x81f            ; ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 34, 98, 0, 0, 0x81f            ; ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 35, 99, 0, 0, 0x81f            ; ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 36, 100, 0, 0, 0x81f           ; ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 37, 101, 0, 0, 0x81f           ; ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 38, 102, 0, 0, 0x81f           ; ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,2)
    DS_OP       DS_SWIZZLE_B32, 39, 103, 0, 0, 0x81f           ; ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,2)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 72, V(72), 8                     ; v_add_f32_e32 v72, v72, v8
    V_VOP2      VOP2_ADD_F32, 73, V(73), 9                     ; v_add_f32_e32 v73, v73, v9
    V_VOP2      VOP2_ADD_F32, 74, V(74), 10                    ; v_add_f32_e32 v74, v74, v10
    V_VOP2      VOP2_ADD_F32, 75, V(75), 11                    ; v_add_f32_e32 v75, v75, v11
    V_VOP2      VOP2_ADD_F32, 76, V(76), 12                    ; v_add_f32_e32 v76, v76, v12
    V_VOP2      VOP2_ADD_F32, 77, V(77), 13                    ; v_add_f32_e32 v77, v77, v13
    V_VOP2      VOP2_ADD_F32, 78, V(78), 14                    ; v_add_f32_e32 v78, v78, v14
    V_VOP2      VOP2_ADD_F32, 79, V(79), 15                    ; v_add_f32_e32 v79, v79, v15
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    V_VOP2      VOP2_ADD_F32, 96, V(96), 32                    ; v_add_f32_e32 v96, v96, v32
    V_VOP2      VOP2_ADD_F32, 97, V(97), 33                    ; v_add_f32_e32 v97, v97, v33
    V_VOP2      VOP2_ADD_F32, 98, V(98), 34                    ; v_add_f32_e32 v98, v98, v34
    V_VOP2      VOP2_ADD_F32, 99, V(99), 35                    ; v_add_f32_e32 v99, v99, v35
    V_VOP2      VOP2_ADD_F32, 100, V(100), 36                  ; v_add_f32_e32 v100, v100, v36
    V_VOP2      VOP2_ADD_F32, 101, V(101), 37                  ; v_add_f32_e32 v101, v101, v37
    V_VOP2      VOP2_ADD_F32, 102, V(102), 38                  ; v_add_f32_e32 v102, v102, v38
    V_VOP2      VOP2_ADD_F32, 103, V(103), 39                  ; v_add_f32_e32 v103, v103, v39
    DS_OP       DS_SWIZZLE_B32, 8, 72, 0, 0, 0x41f             ; ds_swizzle_b32 v8, v72 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 9, 73, 0, 0, 0x41f             ; ds_swizzle_b32 v9, v73 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 10, 74, 0, 0, 0x41f            ; ds_swizzle_b32 v10, v74 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 11, 75, 0, 0, 0x41f            ; ds_swizzle_b32 v11, v75 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 12, 76, 0, 0, 0x41f            ; ds_swizzle_b32 v12, v76 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 13, 77, 0, 0, 0x41f            ; ds_swizzle_b32 v13, v77 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 14, 78, 0, 0, 0x41f            ; ds_swizzle_b32 v14, v78 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 15, 79, 0, 0, 0x41f            ; ds_swizzle_b32 v15, v79 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 16, 80, 0, 0, 0x41f            ; ds_swizzle_b32 v16, v80 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 17, 81, 0, 0, 0x41f            ; ds_swizzle_b32 v17, v81 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 18, 82, 0, 0, 0x41f            ; ds_swizzle_b32 v18, v82 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 19, 83, 0, 0, 0x41f            ; ds_swizzle_b32 v19, v83 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 20, 84, 0, 0, 0x41f            ; ds_swizzle_b32 v20, v84 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 21, 85, 0, 0, 0x41f            ; ds_swizzle_b32 v21, v85 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 22, 86, 0, 0, 0x41f            ; ds_swizzle_b32 v22, v86 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 23, 87, 0, 0, 0x41f            ; ds_swizzle_b32 v23, v87 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 24, 88, 0, 0, 0x41f            ; ds_swizzle_b32 v24, v88 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 25, 89, 0, 0, 0x41f            ; ds_swizzle_b32 v25, v89 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 26, 90, 0, 0, 0x41f            ; ds_swizzle_b32 v26, v90 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 27, 91, 0, 0, 0x41f            ; ds_swizzle_b32 v27, v91 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 28, 92, 0, 0, 0x41f            ; ds_swizzle_b32 v28, v92 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 29, 93, 0, 0, 0x41f            ; ds_swizzle_b32 v29, v93 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 30, 94, 0, 0, 0x41f            ; ds_swizzle_b32 v30, v94 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 31, 95, 0, 0, 0x41f            ; ds_swizzle_b32 v31, v95 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 32, 96, 0, 0, 0x41f            ; ds_swizzle_b32 v32, v96 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 33, 97, 0, 0, 0x41f            ; ds_swizzle_b32 v33, v97 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 34, 98, 0, 0, 0x41f            ; ds_swizzle_b32 v34, v98 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 35, 99, 0, 0, 0x41f            ; ds_swizzle_b32 v35, v99 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 36, 100, 0, 0, 0x41f           ; ds_swizzle_b32 v36, v100 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 37, 101, 0, 0, 0x41f           ; ds_swizzle_b32 v37, v101 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 38, 102, 0, 0, 0x41f           ; ds_swizzle_b32 v38, v102 offset:swizzle(SWAP,1)
    DS_OP       DS_SWIZZLE_B32, 39, 103, 0, 0, 0x41f           ; ds_swizzle_b32 v39, v103 offset:swizzle(SWAP,1)
    S_WAITCNT   63, 7, 0                                       ; s_waitcnt lgkmcnt(0)
    V_VOP2      VOP2_ADD_F32, 72, V(72), 8                     ; v_add_f32_e32 v72, v72, v8
    V_VOP2      VOP2_ADD_F32, 73, V(73), 9                     ; v_add_f32_e32 v73, v73, v9
    V_VOP2      VOP2_ADD_F32, 74, V(74), 10                    ; v_add_f32_e32 v74, v74, v10
    V_VOP2      VOP2_ADD_F32, 75, V(75), 11                    ; v_add_f32_e32 v75, v75, v11
    V_VOP2      VOP2_ADD_F32, 76, V(76), 12                    ; v_add_f32_e32 v76, v76, v12
    V_VOP2      VOP2_ADD_F32, 77, V(77), 13                    ; v_add_f32_e32 v77, v77, v13
    V_VOP2      VOP2_ADD_F32, 78, V(78), 14                    ; v_add_f32_e32 v78, v78, v14
    V_VOP2      VOP2_ADD_F32, 79, V(79), 15                    ; v_add_f32_e32 v79, v79, v15
    V_VOP2      VOP2_ADD_F32, 80, V(80), 16                    ; v_add_f32_e32 v80, v80, v16
    V_VOP2      VOP2_ADD_F32, 81, V(81), 17                    ; v_add_f32_e32 v81, v81, v17
    V_VOP2      VOP2_ADD_F32, 82, V(82), 18                    ; v_add_f32_e32 v82, v82, v18
    V_VOP2      VOP2_ADD_F32, 83, V(83), 19                    ; v_add_f32_e32 v83, v83, v19
    V_VOP2      VOP2_ADD_F32, 84, V(84), 20                    ; v_add_f32_e32 v84, v84, v20
    V_VOP2      VOP2_ADD_F32, 85, V(85), 21                    ; v_add_f32_e32 v85, v85, v21
    V_VOP2      VOP2_ADD_F32, 86, V(86), 22                    ; v_add_f32_e32 v86, v86, v22
    V_VOP2      VOP2_ADD_F32, 87, V(87), 23                    ; v_add_f32_e32 v87, v87, v23
    V_VOP2      VOP2_ADD_F32, 88, V(88), 24                    ; v_add_f32_e32 v88, v88, v24
    V_VOP2      VOP2_ADD_F32, 89, V(89), 25                    ; v_add_f32_e32 v89, v89, v25
    V_VOP2      VOP2_ADD_F32, 90, V(90), 26                    ; v_add_f32_e32 v90, v90, v26
    V_VOP2      VOP2_ADD_F32, 91, V(91), 27                    ; v_add_f32_e32 v91, v91, v27
    V_VOP2      VOP2_ADD_F32, 92, V(92), 28                    ; v_add_f32_e32 v92, v92, v28
    V_VOP2      VOP2_ADD_F32, 93, V(93), 29                    ; v_add_f32_e32 v93, v93, v29
    V_VOP2      VOP2_ADD_F32, 94, V(94), 30                    ; v_add_f32_e32 v94, v94, v30
    V_VOP2      VOP2_ADD_F32, 95, V(95), 31                    ; v_add_f32_e32 v95, v95, v31
    V_VOP2      VOP2_ADD_F32, 96, V(96), 32                    ; v_add_f32_e32 v96, v96, v32
    V_VOP2      VOP2_ADD_F32, 97, V(97), 33                    ; v_add_f32_e32 v97, v97, v33
    V_VOP2      VOP2_ADD_F32, 98, V(98), 34                    ; v_add_f32_e32 v98, v98, v34
    V_VOP2      VOP2_ADD_F32, 99, V(99), 35                    ; v_add_f32_e32 v99, v99, v35
    V_VOP2      VOP2_ADD_F32, 100, V(100), 36                  ; v_add_f32_e32 v100, v100, v36
    V_VOP2      VOP2_ADD_F32, 101, V(101), 37                  ; v_add_f32_e32 v101, v101, v37
    V_VOP2      VOP2_ADD_F32, 102, V(102), 38                  ; v_add_f32_e32 v102, v102, v38
    V_VOP2      VOP2_ADD_F32, 103, V(103), 39                  ; v_add_f32_e32 v103, v103, v39
    S_SOP1      SOP1_MOV_B32, R_EXEC_LO, IK(1)                 ; s_mov_b32 exec_lo, 1
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(0)                    ; s_min_u32 s20, s22, 0
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 8, 115, 24, 0               ; global_load_dword v8, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 9, 115, 24, 0               ; global_load_dword v9, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 10, 115, 24, 0              ; global_load_dword v10, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 11, 115, 24, 0              ; global_load_dword v11, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(1)                    ; s_min_u32 s20, s22, 1
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 12, 115, 24, 0              ; global_load_dword v12, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 13, 115, 24, 0              ; global_load_dword v13, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 14, 115, 24, 0              ; global_load_dword v14, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 15, 115, 24, 0              ; global_load_dword v15, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(2)                    ; s_min_u32 s20, s22, 2
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 16, 115, 24, 0              ; global_load_dword v16, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 17, 115, 24, 0              ; global_load_dword v17, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 18, 115, 24, 0              ; global_load_dword v18, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 19, 115, 24, 0              ; global_load_dword v19, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(3)                    ; s_min_u32 s20, s22, 3
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 20, 115, 24, 0              ; global_load_dword v20, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 21, 115, 24, 0              ; global_load_dword v21, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 22, 115, 24, 0              ; global_load_dword v22, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 23, 115, 24, 0              ; global_load_dword v23, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(4)                    ; s_min_u32 s20, s22, 4
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 24, 115, 24, 0              ; global_load_dword v24, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 25, 115, 24, 0              ; global_load_dword v25, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 26, 115, 24, 0              ; global_load_dword v26, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 27, 115, 24, 0              ; global_load_dword v27, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(5)                    ; s_min_u32 s20, s22, 5
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 28, 115, 24, 0              ; global_load_dword v28, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 29, 115, 24, 0              ; global_load_dword v29, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 30, 115, 24, 0              ; global_load_dword v30, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 31, 115, 24, 0              ; global_load_dword v31, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(6)                    ; s_min_u32 s20, s22, 6
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 32, 115, 24, 0              ; global_load_dword v32, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 33, 115, 24, 0              ; global_load_dword v33, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 34, 115, 24, 0              ; global_load_dword v34, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 35, 115, 24, 0              ; global_load_dword v35, v115, s[24:25]
    S_SOP2      SOP2_MIN_U32, 20, 22, IK(7)                    ; s_min_u32 s20, s22, 7
    S_SOP2      SOP2_MUL_I32, 23, 20, 15                       ; s_mul_i32 s23, s20, s15
    S_SOP2      SOP2_ADD_U32, 24, 8, 23                        ; s_add_u32 s24, s8, s23
    S_SOP2      SOP2_ADDC_U32, 25, 9, IK(0)                    ; s_addc_u32 s25, s9, 0
    V_VOP1      VOP1_MOV_B32, 115, IK(0)                       ; v_mov_b32_e32 v115, 0
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 36, 115, 24, 0              ; global_load_dword v36, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x2000
    dd          0x00002000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 37, 115, 24, 0              ; global_load_dword v37, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x4000
    dd          0x00004000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 38, 115, 24, 0              ; global_load_dword v38, v115, s[24:25]
    V_VOP1      VOP1_MOV_B32, 115, LIT                         ; v_mov_b32_e32 v115, 0x6000
    dd          0x00006000
    V_VOP2      VOP2_ADD_NC_U32, 115, 21, 115                  ; v_add_nc_u32_e32 v115, s21, v115
    G_LOADX     GLOBAL_LOAD_DWORD, 39, 115, 24, 0              ; global_load_dword v39, v115, s[24:25]
    V_VOP1      VOP1_CVT_F32_F16, 110, 64                      ; v_cvt_f32_f16_e32 v110, s64
    V_VOP2      VOP2_MUL_F32, 72, V(72), 110                   ; v_mul_f32_e32 v72, v72, v110
    V_VOP2      VOP2_MUL_F32, 72, 93, 72                       ; v_mul_f32_e32 v72, s93, v72
    V_VOP1      VOP1_EXP_F32, 72, V(72)                        ; v_exp_f32_e32 v72, v72
    V_VOP2      VOP2_ADD_F32, 72, 242, 72                      ; v_add_f32_e32 v72, 1.0, v72
    V_VOP1      VOP1_RCP_F32, 72, V(72)                        ; v_rcp_f32_e32 v72, v72
    V_VOP2      VOP2_MUL_F32, 73, V(73), 110                   ; v_mul_f32_e32 v73, v73, v110
    V_VOP2      VOP2_MUL_F32, 73, 93, 73                       ; v_mul_f32_e32 v73, s93, v73
    V_VOP1      VOP1_EXP_F32, 73, V(73)                        ; v_exp_f32_e32 v73, v73
    V_VOP2      VOP2_ADD_F32, 73, 242, 73                      ; v_add_f32_e32 v73, 1.0, v73
    V_VOP1      VOP1_RCP_F32, 73, V(73)                        ; v_rcp_f32_e32 v73, v73
    V_VOP2      VOP2_MUL_F32, 74, V(74), 110                   ; v_mul_f32_e32 v74, v74, v110
    V_VOP2      VOP2_MUL_F32, 74, 93, 74                       ; v_mul_f32_e32 v74, s93, v74
    V_VOP1      VOP1_EXP_F32, 74, V(74)                        ; v_exp_f32_e32 v74, v74
    V_VOP2      VOP2_ADD_F32, 74, 242, 74                      ; v_add_f32_e32 v74, 1.0, v74
    V_VOP1      VOP1_RCP_F32, 74, V(74)                        ; v_rcp_f32_e32 v74, v74
    V_VOP2      VOP2_MUL_F32, 75, V(75), 110                   ; v_mul_f32_e32 v75, v75, v110
    V_VOP2      VOP2_MUL_F32, 75, 93, 75                       ; v_mul_f32_e32 v75, s93, v75
    V_VOP1      VOP1_EXP_F32, 75, V(75)                        ; v_exp_f32_e32 v75, v75
    V_VOP2      VOP2_ADD_F32, 75, 242, 75                      ; v_add_f32_e32 v75, 1.0, v75
    V_VOP1      VOP1_RCP_F32, 75, V(75)                        ; v_rcp_f32_e32 v75, v75
    V_VOP2      VOP2_MUL_F32, 76, V(76), 110                   ; v_mul_f32_e32 v76, v76, v110
    V_VOP2      VOP2_MUL_F32, 76, 93, 76                       ; v_mul_f32_e32 v76, s93, v76
    V_VOP1      VOP1_EXP_F32, 76, V(76)                        ; v_exp_f32_e32 v76, v76
    V_VOP2      VOP2_ADD_F32, 76, 242, 76                      ; v_add_f32_e32 v76, 1.0, v76
    V_VOP1      VOP1_RCP_F32, 76, V(76)                        ; v_rcp_f32_e32 v76, v76
    V_VOP2      VOP2_MUL_F32, 77, V(77), 110                   ; v_mul_f32_e32 v77, v77, v110
    V_VOP2      VOP2_MUL_F32, 77, 93, 77                       ; v_mul_f32_e32 v77, s93, v77
    V_VOP1      VOP1_EXP_F32, 77, V(77)                        ; v_exp_f32_e32 v77, v77
    V_VOP2      VOP2_ADD_F32, 77, 242, 77                      ; v_add_f32_e32 v77, 1.0, v77
    V_VOP1      VOP1_RCP_F32, 77, V(77)                        ; v_rcp_f32_e32 v77, v77
    V_VOP2      VOP2_MUL_F32, 78, V(78), 110                   ; v_mul_f32_e32 v78, v78, v110
    V_VOP2      VOP2_MUL_F32, 78, 93, 78                       ; v_mul_f32_e32 v78, s93, v78
    V_VOP1      VOP1_EXP_F32, 78, V(78)                        ; v_exp_f32_e32 v78, v78
    V_VOP2      VOP2_ADD_F32, 78, 242, 78                      ; v_add_f32_e32 v78, 1.0, v78
    V_VOP1      VOP1_RCP_F32, 78, V(78)                        ; v_rcp_f32_e32 v78, v78
    V_VOP2      VOP2_MUL_F32, 79, V(79), 110                   ; v_mul_f32_e32 v79, v79, v110
    V_VOP2      VOP2_MUL_F32, 79, 93, 79                       ; v_mul_f32_e32 v79, s93, v79
    V_VOP1      VOP1_EXP_F32, 79, V(79)                        ; v_exp_f32_e32 v79, v79
    V_VOP2      VOP2_ADD_F32, 79, 242, 79                      ; v_add_f32_e32 v79, 1.0, v79
    V_VOP1      VOP1_RCP_F32, 79, V(79)                        ; v_rcp_f32_e32 v79, v79
    V_VOP1      VOP1_CVT_F32_F16, 110, 72                      ; v_cvt_f32_f16_e32 v110, s72
    V_VOP2      VOP2_MUL_F32, 80, V(80), 110                   ; v_mul_f32_e32 v80, v80, v110
    V_VOP2      VOP2_MUL_F32, 80, 93, 80                       ; v_mul_f32_e32 v80, s93, v80
    V_VOP1      VOP1_EXP_F32, 80, V(80)                        ; v_exp_f32_e32 v80, v80
    V_VOP2      VOP2_ADD_F32, 80, 242, 80                      ; v_add_f32_e32 v80, 1.0, v80
    V_VOP1      VOP1_RCP_F32, 80, V(80)                        ; v_rcp_f32_e32 v80, v80
    V_VOP2      VOP2_MUL_F32, 81, V(81), 110                   ; v_mul_f32_e32 v81, v81, v110
    V_VOP2      VOP2_MUL_F32, 81, 93, 81                       ; v_mul_f32_e32 v81, s93, v81
    V_VOP1      VOP1_EXP_F32, 81, V(81)                        ; v_exp_f32_e32 v81, v81
    V_VOP2      VOP2_ADD_F32, 81, 242, 81                      ; v_add_f32_e32 v81, 1.0, v81
    V_VOP1      VOP1_RCP_F32, 81, V(81)                        ; v_rcp_f32_e32 v81, v81
    V_VOP2      VOP2_MUL_F32, 82, V(82), 110                   ; v_mul_f32_e32 v82, v82, v110
    V_VOP2      VOP2_MUL_F32, 82, 93, 82                       ; v_mul_f32_e32 v82, s93, v82
    V_VOP1      VOP1_EXP_F32, 82, V(82)                        ; v_exp_f32_e32 v82, v82
    V_VOP2      VOP2_ADD_F32, 82, 242, 82                      ; v_add_f32_e32 v82, 1.0, v82
    V_VOP1      VOP1_RCP_F32, 82, V(82)                        ; v_rcp_f32_e32 v82, v82
    V_VOP2      VOP2_MUL_F32, 83, V(83), 110                   ; v_mul_f32_e32 v83, v83, v110
    V_VOP2      VOP2_MUL_F32, 83, 93, 83                       ; v_mul_f32_e32 v83, s93, v83
    V_VOP1      VOP1_EXP_F32, 83, V(83)                        ; v_exp_f32_e32 v83, v83
    V_VOP2      VOP2_ADD_F32, 83, 242, 83                      ; v_add_f32_e32 v83, 1.0, v83
    V_VOP1      VOP1_RCP_F32, 83, V(83)                        ; v_rcp_f32_e32 v83, v83
    V_VOP2      VOP2_MUL_F32, 84, V(84), 110                   ; v_mul_f32_e32 v84, v84, v110
    V_VOP2      VOP2_MUL_F32, 84, 93, 84                       ; v_mul_f32_e32 v84, s93, v84
    V_VOP1      VOP1_EXP_F32, 84, V(84)                        ; v_exp_f32_e32 v84, v84
    V_VOP2      VOP2_ADD_F32, 84, 242, 84                      ; v_add_f32_e32 v84, 1.0, v84
    V_VOP1      VOP1_RCP_F32, 84, V(84)                        ; v_rcp_f32_e32 v84, v84
    V_VOP2      VOP2_MUL_F32, 85, V(85), 110                   ; v_mul_f32_e32 v85, v85, v110
    V_VOP2      VOP2_MUL_F32, 85, 93, 85                       ; v_mul_f32_e32 v85, s93, v85
    V_VOP1      VOP1_EXP_F32, 85, V(85)                        ; v_exp_f32_e32 v85, v85
    V_VOP2      VOP2_ADD_F32, 85, 242, 85                      ; v_add_f32_e32 v85, 1.0, v85
    V_VOP1      VOP1_RCP_F32, 85, V(85)                        ; v_rcp_f32_e32 v85, v85
    V_VOP2      VOP2_MUL_F32, 86, V(86), 110                   ; v_mul_f32_e32 v86, v86, v110
    V_VOP2      VOP2_MUL_F32, 86, 93, 86                       ; v_mul_f32_e32 v86, s93, v86
    V_VOP1      VOP1_EXP_F32, 86, V(86)                        ; v_exp_f32_e32 v86, v86
    V_VOP2      VOP2_ADD_F32, 86, 242, 86                      ; v_add_f32_e32 v86, 1.0, v86
    V_VOP1      VOP1_RCP_F32, 86, V(86)                        ; v_rcp_f32_e32 v86, v86
    V_VOP2      VOP2_MUL_F32, 87, V(87), 110                   ; v_mul_f32_e32 v87, v87, v110
    V_VOP2      VOP2_MUL_F32, 87, 93, 87                       ; v_mul_f32_e32 v87, s93, v87
    V_VOP1      VOP1_EXP_F32, 87, V(87)                        ; v_exp_f32_e32 v87, v87
    V_VOP2      VOP2_ADD_F32, 87, 242, 87                      ; v_add_f32_e32 v87, 1.0, v87
    V_VOP1      VOP1_RCP_F32, 87, V(87)                        ; v_rcp_f32_e32 v87, v87
    V_VOP1      VOP1_CVT_F32_F16, 110, 80                      ; v_cvt_f32_f16_e32 v110, s80
    V_VOP2      VOP2_MUL_F32, 88, V(88), 110                   ; v_mul_f32_e32 v88, v88, v110
    V_VOP2      VOP2_MUL_F32, 88, 93, 88                       ; v_mul_f32_e32 v88, s93, v88
    V_VOP1      VOP1_EXP_F32, 88, V(88)                        ; v_exp_f32_e32 v88, v88
    V_VOP2      VOP2_ADD_F32, 88, 242, 88                      ; v_add_f32_e32 v88, 1.0, v88
    V_VOP1      VOP1_RCP_F32, 88, V(88)                        ; v_rcp_f32_e32 v88, v88
    V_VOP2      VOP2_MUL_F32, 89, V(89), 110                   ; v_mul_f32_e32 v89, v89, v110
    V_VOP2      VOP2_MUL_F32, 89, 93, 89                       ; v_mul_f32_e32 v89, s93, v89
    V_VOP1      VOP1_EXP_F32, 89, V(89)                        ; v_exp_f32_e32 v89, v89
    V_VOP2      VOP2_ADD_F32, 89, 242, 89                      ; v_add_f32_e32 v89, 1.0, v89
    V_VOP1      VOP1_RCP_F32, 89, V(89)                        ; v_rcp_f32_e32 v89, v89
    V_VOP2      VOP2_MUL_F32, 90, V(90), 110                   ; v_mul_f32_e32 v90, v90, v110
    V_VOP2      VOP2_MUL_F32, 90, 93, 90                       ; v_mul_f32_e32 v90, s93, v90
    V_VOP1      VOP1_EXP_F32, 90, V(90)                        ; v_exp_f32_e32 v90, v90
    V_VOP2      VOP2_ADD_F32, 90, 242, 90                      ; v_add_f32_e32 v90, 1.0, v90
    V_VOP1      VOP1_RCP_F32, 90, V(90)                        ; v_rcp_f32_e32 v90, v90
    V_VOP2      VOP2_MUL_F32, 91, V(91), 110                   ; v_mul_f32_e32 v91, v91, v110
    V_VOP2      VOP2_MUL_F32, 91, 93, 91                       ; v_mul_f32_e32 v91, s93, v91
    V_VOP1      VOP1_EXP_F32, 91, V(91)                        ; v_exp_f32_e32 v91, v91
    V_VOP2      VOP2_ADD_F32, 91, 242, 91                      ; v_add_f32_e32 v91, 1.0, v91
    V_VOP1      VOP1_RCP_F32, 91, V(91)                        ; v_rcp_f32_e32 v91, v91
    V_VOP2      VOP2_MUL_F32, 92, V(92), 110                   ; v_mul_f32_e32 v92, v92, v110
    V_VOP2      VOP2_MUL_F32, 92, 93, 92                       ; v_mul_f32_e32 v92, s93, v92
    V_VOP1      VOP1_EXP_F32, 92, V(92)                        ; v_exp_f32_e32 v92, v92
    V_VOP2      VOP2_ADD_F32, 92, 242, 92                      ; v_add_f32_e32 v92, 1.0, v92
    V_VOP1      VOP1_RCP_F32, 92, V(92)                        ; v_rcp_f32_e32 v92, v92
    V_VOP2      VOP2_MUL_F32, 93, V(93), 110                   ; v_mul_f32_e32 v93, v93, v110
    V_VOP2      VOP2_MUL_F32, 93, 93, 93                       ; v_mul_f32_e32 v93, s93, v93
    V_VOP1      VOP1_EXP_F32, 93, V(93)                        ; v_exp_f32_e32 v93, v93
    V_VOP2      VOP2_ADD_F32, 93, 242, 93                      ; v_add_f32_e32 v93, 1.0, v93
    V_VOP1      VOP1_RCP_F32, 93, V(93)                        ; v_rcp_f32_e32 v93, v93
    V_VOP2      VOP2_MUL_F32, 94, V(94), 110                   ; v_mul_f32_e32 v94, v94, v110
    V_VOP2      VOP2_MUL_F32, 94, 93, 94                       ; v_mul_f32_e32 v94, s93, v94
    V_VOP1      VOP1_EXP_F32, 94, V(94)                        ; v_exp_f32_e32 v94, v94
    V_VOP2      VOP2_ADD_F32, 94, 242, 94                      ; v_add_f32_e32 v94, 1.0, v94
    V_VOP1      VOP1_RCP_F32, 94, V(94)                        ; v_rcp_f32_e32 v94, v94
    V_VOP2      VOP2_MUL_F32, 95, V(95), 110                   ; v_mul_f32_e32 v95, v95, v110
    V_VOP2      VOP2_MUL_F32, 95, 93, 95                       ; v_mul_f32_e32 v95, s93, v95
    V_VOP1      VOP1_EXP_F32, 95, V(95)                        ; v_exp_f32_e32 v95, v95
    V_VOP2      VOP2_ADD_F32, 95, 242, 95                      ; v_add_f32_e32 v95, 1.0, v95
    V_VOP1      VOP1_RCP_F32, 95, V(95)                        ; v_rcp_f32_e32 v95, v95
    V_VOP1      VOP1_CVT_F32_F16, 110, 88                      ; v_cvt_f32_f16_e32 v110, s88
    V_VOP2      VOP2_MUL_F32, 96, V(96), 110                   ; v_mul_f32_e32 v96, v96, v110
    V_VOP2      VOP2_MUL_F32, 96, 93, 96                       ; v_mul_f32_e32 v96, s93, v96
    V_VOP1      VOP1_EXP_F32, 96, V(96)                        ; v_exp_f32_e32 v96, v96
    V_VOP2      VOP2_ADD_F32, 96, 242, 96                      ; v_add_f32_e32 v96, 1.0, v96
    V_VOP1      VOP1_RCP_F32, 96, V(96)                        ; v_rcp_f32_e32 v96, v96
    V_VOP2      VOP2_MUL_F32, 97, V(97), 110                   ; v_mul_f32_e32 v97, v97, v110
    V_VOP2      VOP2_MUL_F32, 97, 93, 97                       ; v_mul_f32_e32 v97, s93, v97
    V_VOP1      VOP1_EXP_F32, 97, V(97)                        ; v_exp_f32_e32 v97, v97
    V_VOP2      VOP2_ADD_F32, 97, 242, 97                      ; v_add_f32_e32 v97, 1.0, v97
    V_VOP1      VOP1_RCP_F32, 97, V(97)                        ; v_rcp_f32_e32 v97, v97
    V_VOP2      VOP2_MUL_F32, 98, V(98), 110                   ; v_mul_f32_e32 v98, v98, v110
    V_VOP2      VOP2_MUL_F32, 98, 93, 98                       ; v_mul_f32_e32 v98, s93, v98
    V_VOP1      VOP1_EXP_F32, 98, V(98)                        ; v_exp_f32_e32 v98, v98
    V_VOP2      VOP2_ADD_F32, 98, 242, 98                      ; v_add_f32_e32 v98, 1.0, v98
    V_VOP1      VOP1_RCP_F32, 98, V(98)                        ; v_rcp_f32_e32 v98, v98
    V_VOP2      VOP2_MUL_F32, 99, V(99), 110                   ; v_mul_f32_e32 v99, v99, v110
    V_VOP2      VOP2_MUL_F32, 99, 93, 99                       ; v_mul_f32_e32 v99, s93, v99
    V_VOP1      VOP1_EXP_F32, 99, V(99)                        ; v_exp_f32_e32 v99, v99
    V_VOP2      VOP2_ADD_F32, 99, 242, 99                      ; v_add_f32_e32 v99, 1.0, v99
    V_VOP1      VOP1_RCP_F32, 99, V(99)                        ; v_rcp_f32_e32 v99, v99
    V_VOP2      VOP2_MUL_F32, 100, V(100), 110                 ; v_mul_f32_e32 v100, v100, v110
    V_VOP2      VOP2_MUL_F32, 100, 93, 100                     ; v_mul_f32_e32 v100, s93, v100
    V_VOP1      VOP1_EXP_F32, 100, V(100)                      ; v_exp_f32_e32 v100, v100
    V_VOP2      VOP2_ADD_F32, 100, 242, 100                    ; v_add_f32_e32 v100, 1.0, v100
    V_VOP1      VOP1_RCP_F32, 100, V(100)                      ; v_rcp_f32_e32 v100, v100
    V_VOP2      VOP2_MUL_F32, 101, V(101), 110                 ; v_mul_f32_e32 v101, v101, v110
    V_VOP2      VOP2_MUL_F32, 101, 93, 101                     ; v_mul_f32_e32 v101, s93, v101
    V_VOP1      VOP1_EXP_F32, 101, V(101)                      ; v_exp_f32_e32 v101, v101
    V_VOP2      VOP2_ADD_F32, 101, 242, 101                    ; v_add_f32_e32 v101, 1.0, v101
    V_VOP1      VOP1_RCP_F32, 101, V(101)                      ; v_rcp_f32_e32 v101, v101
    V_VOP2      VOP2_MUL_F32, 102, V(102), 110                 ; v_mul_f32_e32 v102, v102, v110
    V_VOP2      VOP2_MUL_F32, 102, 93, 102                     ; v_mul_f32_e32 v102, s93, v102
    V_VOP1      VOP1_EXP_F32, 102, V(102)                      ; v_exp_f32_e32 v102, v102
    V_VOP2      VOP2_ADD_F32, 102, 242, 102                    ; v_add_f32_e32 v102, 1.0, v102
    V_VOP1      VOP1_RCP_F32, 102, V(102)                      ; v_rcp_f32_e32 v102, v102
    V_VOP2      VOP2_MUL_F32, 103, V(103), 110                 ; v_mul_f32_e32 v103, v103, v110
    V_VOP2      VOP2_MUL_F32, 103, 93, 103                     ; v_mul_f32_e32 v103, s93, v103
    V_VOP1      VOP1_EXP_F32, 103, V(103)                      ; v_exp_f32_e32 v103, v103
    V_VOP2      VOP2_ADD_F32, 103, 242, 103                    ; v_add_f32_e32 v103, 1.0, v103
    V_VOP1      VOP1_RCP_F32, 103, V(103)                      ; v_rcp_f32_e32 v103, v103
    S_WAITCNT   0, 7, 63                                       ; s_waitcnt vmcnt(0)
    V_VOP1      VOP1_MOV_B32, 115, 21                          ; v_mov_b32_e32 v115, s21
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(0)                     ; s_cmp_le_u32 s17, 0
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(8), 72                    ; v_mul_f32_e32 v112, v8, v72
    V_VOP2      VOP2_FMAC_F32, 112, V(9), 80                   ; v_fmac_f32_e32 v112, v9, v80
    V_VOP2      VOP2_FMAC_F32, 112, V(10), 88                  ; v_fmac_f32_e32 v112, v10, v88
    V_VOP2      VOP2_FMAC_F32, 112, V(11), 96                  ; v_fmac_f32_e32 v112, v11, v96
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 42, 0            ; global_store_dword v115, v112, s[42:43]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(1)                     ; s_cmp_le_u32 s17, 1
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(12), 73                   ; v_mul_f32_e32 v112, v12, v73
    V_VOP2      VOP2_FMAC_F32, 112, V(13), 81                  ; v_fmac_f32_e32 v112, v13, v81
    V_VOP2      VOP2_FMAC_F32, 112, V(14), 89                  ; v_fmac_f32_e32 v112, v14, v89
    V_VOP2      VOP2_FMAC_F32, 112, V(15), 97                  ; v_fmac_f32_e32 v112, v15, v97
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 44, 0            ; global_store_dword v115, v112, s[44:45]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(2)                     ; s_cmp_le_u32 s17, 2
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(16), 74                   ; v_mul_f32_e32 v112, v16, v74
    V_VOP2      VOP2_FMAC_F32, 112, V(17), 82                  ; v_fmac_f32_e32 v112, v17, v82
    V_VOP2      VOP2_FMAC_F32, 112, V(18), 90                  ; v_fmac_f32_e32 v112, v18, v90
    V_VOP2      VOP2_FMAC_F32, 112, V(19), 98                  ; v_fmac_f32_e32 v112, v19, v98
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 46, 0            ; global_store_dword v115, v112, s[46:47]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(3)                     ; s_cmp_le_u32 s17, 3
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(20), 75                   ; v_mul_f32_e32 v112, v20, v75
    V_VOP2      VOP2_FMAC_F32, 112, V(21), 83                  ; v_fmac_f32_e32 v112, v21, v83
    V_VOP2      VOP2_FMAC_F32, 112, V(22), 91                  ; v_fmac_f32_e32 v112, v22, v91
    V_VOP2      VOP2_FMAC_F32, 112, V(23), 99                  ; v_fmac_f32_e32 v112, v23, v99
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 48, 0            ; global_store_dword v115, v112, s[48:49]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(4)                     ; s_cmp_le_u32 s17, 4
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(24), 76                   ; v_mul_f32_e32 v112, v24, v76
    V_VOP2      VOP2_FMAC_F32, 112, V(25), 84                  ; v_fmac_f32_e32 v112, v25, v84
    V_VOP2      VOP2_FMAC_F32, 112, V(26), 92                  ; v_fmac_f32_e32 v112, v26, v92
    V_VOP2      VOP2_FMAC_F32, 112, V(27), 100                 ; v_fmac_f32_e32 v112, v27, v100
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 50, 0            ; global_store_dword v115, v112, s[50:51]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(5)                     ; s_cmp_le_u32 s17, 5
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(28), 77                   ; v_mul_f32_e32 v112, v28, v77
    V_VOP2      VOP2_FMAC_F32, 112, V(29), 85                  ; v_fmac_f32_e32 v112, v29, v85
    V_VOP2      VOP2_FMAC_F32, 112, V(30), 93                  ; v_fmac_f32_e32 v112, v30, v93
    V_VOP2      VOP2_FMAC_F32, 112, V(31), 101                 ; v_fmac_f32_e32 v112, v31, v101
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 52, 0            ; global_store_dword v115, v112, s[52:53]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(6)                     ; s_cmp_le_u32 s17, 6
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(32), 78                   ; v_mul_f32_e32 v112, v32, v78
    V_VOP2      VOP2_FMAC_F32, 112, V(33), 86                  ; v_fmac_f32_e32 v112, v33, v86
    V_VOP2      VOP2_FMAC_F32, 112, V(34), 94                  ; v_fmac_f32_e32 v112, v34, v94
    V_VOP2      VOP2_FMAC_F32, 112, V(35), 102                 ; v_fmac_f32_e32 v112, v35, v102
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 54, 0            ; global_store_dword v115, v112, s[54:55]
    S_SOPC      SOPC_CMP_LE_U32, 17, IK(7)                     ; s_cmp_le_u32 s17, 7
    S_CBRANCH   SOPP_CBRANCH_SCC1, .done                       ; s_cbranch_scc1 .Ldone
    V_VOP2      VOP2_MUL_F32, 112, V(36), 79                   ; v_mul_f32_e32 v112, v36, v79
    V_VOP2      VOP2_FMAC_F32, 112, V(37), 87                  ; v_fmac_f32_e32 v112, v37, v87
    V_VOP2      VOP2_FMAC_F32, 112, V(38), 95                  ; v_fmac_f32_e32 v112, v38, v95
    V_VOP2      VOP2_FMAC_F32, 112, V(39), 103                 ; v_fmac_f32_e32 v112, v39, v103
    V_VOP2      VOP2_MUL_F32, 112, 13, 112                     ; v_mul_f32_e32 v112, s13, v112
    G_STOREX    GLOBAL_STORE_DWORD, 115, 112, 56, 0            ; global_store_dword v115, v112, s[56:57]
.done:
    S_ENDPGM                                                   ; s_endpgm
amd_hcup_mt_code_end:
    S_CODE_END_PAD
amd_hcup_mt_end:
%define AMD_HCUP_MT_SIZE (amd_hcup_mt_end - amd_hcup_mt_kd)
