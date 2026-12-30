; Routed Q4_K Gate/Up for one token, with a Q8_1 input shared by all ranks.
; Grid Y selects a rank. The router writes its expert ID at c0[0x198].
%macro Q4_GATE_UP_ROWS 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(4)          ; acc_u

    S_MOV_C0            R48, 0x198, CTRL_ALU(1)
    S_MOV_C0            R49, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_WAIT(4, 6)
    S_LDG_E             R47, R48, 0, CTRL_WR(2, 1)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_WAIT(3, 2)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_R            R47, R47, R2, R1, CTRL_WAIT(4, 6)
    S_IMAD_R            R1, R46, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6,  R47, R4, R6,  CTRL_ALU(1)       ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R47, R4, R14, CTRL_ALU(6)       ; up_blk
    S_IMAD_I            R5, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R22, R5, 1, R14, CTRL_ALU(2)        ; up_qs

    S_SHF_R_U32_I       R5,  R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R16, R0, 7, LOP3_AND, CTRL_ALU(6)   ; sub
    S_SHL_I             R16, R16, 2, CTRL_ALU(6)
    S_IMAD_I            R16, R5, 64, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R5, 16, R12, CTRL_ALU(2)

    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(6)

    ; Prologue: load Block 0 (Gate -> bar 1, Up -> bar 2, X -> bar 3, Xds -> bar 4)
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)

.q4sw8_lp:
    ; Compute Gate[k], then immediately prefetch Gate[k+1] while Up[k] computes!
    EMIT_Q4K_DP4A_COMPUTE 16, 20, 2, R29
    S_LDG_E_128         R16, R6,  0,  CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R20, R10, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 2), PRED_P1

    EMIT_Q4K_DP4A_COMPUTE 24, 28, 4, R44
    S_BRA               .q4sw8_done, PRED_NP1, CTRL_ALU(5)

    S_LDG_E_128         R24, R14, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R28, R22, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R30, R8,  0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E             R31, R8,  32, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R32, R12, 0,  CTRL_WR_RD_WAIT(4, 0, 0, 2)

    S_IMAD_WIDE_U32_I   R6,  R21, Q4K_BLOCK_BYTES, R6,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R10, R21, Q4K_BLOCK_BYTES, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R21, Q4K_BLOCK_BYTES, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R21, Q4K_BLOCK_BYTES, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R21, 256,             R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R21, 64,              R12, CTRL_ALU(1)
    S_IADD3_I           R3,  R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q4sw8_lp, PRED_PT, CTRL_ALU(5)

.q4sw8_done:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

KERNEL k_moe_gate_up_dp4a_softmax
    ; One warp normalizes the ranked logits while the other warps compute
    ; the expert activations. Down consumes both in the next QMD.
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    ; The next instruction waits on barrier 2. Give S2R time to set it.
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 2)
    S_LOP3_R R1, R1, R2, LOP3_OR, CTRL_WAIT(7, 6)
    S_ISETP_U32_I CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA .project, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_GE, P0, R0, 32, CTRL_WAIT_YLD(1, 13)
    S_BRA .project, PRED_P0, CTRL_ALU(5)
    S_MOV_C0 R8, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R12, 0x1a8, CTRL_ALU(1)
    S_LOP3_I R2, R0, 7, LOP3_AND, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E R13, R8, 0, CTRL_WR(0, 4)
    S_SHFL_IDX R14, R13, 0, CTRL_WR_WAIT(1, 1, 4)
    S_FSUB_R R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R13, R13, CTRL_WR(2, 4)
    S_MOV_R R15, R13, CTRL_WAIT(4, 6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R14, R15, _d, CTRL_WR(0, 4)
        S_FADD_R R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_MUFU MUFU_RCP, R15, R15, CTRL_WR(2, 4)
    S_FMUL_R R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STG_E R8, 0, R13, CTRL_RD(5, 2), PRED_P0
    S_BRA .project, PRED_PT, CTRL_WAIT(32, 5)
    KERNEL_ALIGN
.project:
    Q4_GATE_UP_ROWS

KERNEL k_moe_gate_up_dp4a
    Q4_GATE_UP_ROWS


; Eight warps independently rank eight expert IDs against all 256 scores.
; The lower ID wins equal logits. Each winning warp owns a unique output slot.
KERNEL k_router_rank256
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R6, 0x168, CTRL_ALU(1)
    S_MOV_C0 R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)
    S_MOV_C0 R9, 0x174, CTRL_ALU(1)
    S_SHF_R_U32_I R2, R0, 5, CTRL_WAIT(1, 1)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R2, R1, 8, R2, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I R10, R2, 4, R4, CTRL_ALU(6)
    S_LDG_E R13, R10, 0, CTRL_WR(5, 1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    %assign _i 0
    %rep 8
        S_LDG_E (24+_i), R4, (_i*128), CTRL_WR((_i/2), 1)
        %assign _i _i+1
    %endrep
    S_MOV_I R18, 0, CTRL_ALU(1)
    S_NOP CTRL_WAIT(47, 1)
    %assign _i 0
    %rep 8
        S_IADD3_I R14, R0, (_i*32), RZ, CTRL_ALU(6)
        S_ISETP_U32_R CMP_LT, P1, R14, R2, CTRL_YLD(13)
        S_FSETP_R CMP_GT, P0, (24+_i), R13, CTRL_YLD(13)
        S_FSETP_R CMP_GE, P0, (24+_i), R13, CTRL_YLD(13), PRED_P1
        S_VOTE_ANY R16, P2, P0, CTRL_YLD(13)
        S_POPC R17, R16, CTRL_WR(4, 4)
        S_IADD3_R R18, R18, R17, RZ, CTRL_WAIT(16, PAD120(4, 1))
        %assign _i _i+1
    %endrep
    S_ISETP_U32_I CMP_GE, P0, R18, 8, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R6, R18, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R18, 4, R8, CTRL_ALU(6)
    S_STG_E R6, 0, R2, CTRL_ALU(1)
    S_STG_E R8, 0, R13, CTRL_ALU(4)
    FINISH


; Decode router with K=2048. A CTA streams one row and holds eight values per lane.
KERNEL k_router_gemv2048
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x168, CTRL_ALU(1)
    S_MOV_C0 R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(6)
    S_ISETP_U32_R CMP_EQ, P3, R1, R2, CTRL_WAIT_YLD(2, 13)
    S_IMAD_WIDE_U32_I R4, R1, 8192, R4, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1), PRED_NP3
    S_MOV_C0 R4, 0x188, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R5, 0x18c, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R10, 0x190, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R11, 0x194, CTRL_ALU(6), PRED_P3
    S_IMAD_WIDE_U32_I R4, R0, 8, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I R8, R0, 8, R8, CTRL_ALU(6)
    S_LDG_E_64 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R4, 2048, CTRL_WR(0, 1)
    S_LDG_E_64 R20, R4, 4096, CTRL_WR(1, 1)
    S_LDG_E_64 R22, R4, 6144, CTRL_WR(1, 1)
    S_LDG_E_64 R24, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_64 R26, R8, 2048, CTRL_WR(2, 1)
    S_LDG_E_64 R28, R8, 4096, CTRL_WR(3, 1)
    S_LDG_E_64 R30, R8, 6144, CTRL_WR(3, 1)
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R3, R3, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_FMUL_R R12, R16, R24, CTRL_WAIT(5, 6)
    S_FFMA_R R12, R17, R25, R12, CTRL_ALU(6)
    S_FFMA_R R12, R18, R26, R12, CTRL_ALU(6)
    S_FFMA_R R12, R19, R27, R12, CTRL_ALU(6)
    S_FFMA_R R12, R20, R28, R12, CTRL_WAIT(10, 6)
    S_FFMA_R R12, R21, R29, R12, CTRL_ALU(6)
    S_FFMA_R R12, R22, R30, R12, CTRL_ALU(6)
    S_FFMA_R R12, R23, R31, R12, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0, R12, CTRL_RD(3, 4), PRED_P0
    S_BAR_SYNC CTRL_WAIT(8, 6)
    S_ISETP_U32_I CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_LT, P1, R0, 8, CTRL_YLD(13)
    S_SHL_I R14, R0, 2, CTRL_ALU(6)
    S_MOV_I R12, F32_ZERO, CTRL_ALU(4)
    S_LDS R12, R14, 0, CTRL_WR(0, 4), PRED_P1
    S_NOP CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_STG_E R10, 0, R12, CTRL_ALU(4)
    FINISH

; Exact bitwise match to llama.cpp mmvf.cu mul_mat_vec_f<nv_bfloat16, float, 1, 256> (K=2048).
; grid = (M, 1, 1), block = 256, regs = 40, shmem = 1024.
; c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va.
KERNEL k_mv_bf16_mmvf
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x168, CTRL_ALU(1)
    S_MOV_C0 R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I R4, R1, 4096, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I R8, R0, 8, R8, CTRL_ALU(6)
    S_LDG_E R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E R17, R4, 1024, CTRL_WR(0, 1)
    S_LDG_E R18, R4, 2048, CTRL_WR(1, 1)
    S_LDG_E R19, R4, 3072, CTRL_WR(1, 1)
    S_LDG_E_64 R20, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_64 R22, R8, 2048, CTRL_WR(2, 1)
    S_LDG_E_64 R24, R8, 4096, CTRL_WR(3, 1)
    S_LDG_E_64 R26, R8, 6144, CTRL_WR(3, 1)
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R3, R3, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I R28, R16, 16, CTRL_WAIT(5, 1)
    S_LOP3_I R29, R16, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FFMA_R R12, R28, R20, RZ, CTRL_ALU(6)
    S_FFMA_R R12, R29, R21, R12, CTRL_ALU(1)
    S_SHL_I R28, R17, 16, CTRL_ALU(1)
    S_LOP3_I R29, R17, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FFMA_R R12, R28, R22, R12, CTRL_ALU(6)
    S_FFMA_R R12, R29, R23, R12, CTRL_ALU(1)
    S_SHL_I R28, R18, 16, CTRL_WAIT(10, 1)
    S_LOP3_I R29, R18, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FFMA_R R12, R28, R24, R12, CTRL_ALU(6)
    S_FFMA_R R12, R29, R25, R12, CTRL_ALU(1)
    S_SHL_I R28, R19, 16, CTRL_ALU(1)
    S_LOP3_I R29, R19, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FFMA_R R12, R28, R26, R12, CTRL_ALU(6)
    S_FFMA_R R12, R29, R27, R12, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0, R12, CTRL_RD(3, 4), PRED_P0
    S_BAR_SYNC CTRL_WAIT(8, 6)
    S_ISETP_U32_I CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I CMP_LT, P1, R0, 8, CTRL_YLD(13)
    S_SHL_I R14, R0, 2, CTRL_ALU(6)
    S_MOV_I R12, F32_ZERO, CTRL_ALU(4)
    S_LDS R12, R14, 0, CTRL_WR(0, 4), PRED_P1
    S_NOP CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_STG_E R10, 0, R12, CTRL_ALU(4)
    FINISH

; Generalized bitwise match to llama.cpp mmvf.cu BF16 single-column GEMV:
; mul_mat_vec_f<nv_bfloat16, float, 1, 256> (K>=512, K%512==0, nwarps=8, niter=K/512)
; and mul_mat_vec_f_bf16_warp_rows<nw> (128<=K<=512, K%64==0, nwarps=K/64, niter=1).
; grid = (M, 1, 1), block = nwarps*32, regs = 40, shmem = 1024.
; c0[0x160] u64 w_va, c0[0x168] u64 x_va, c0[0x170] u64 y_va,
; c0[0x178] u32 row_bytes (K*2), c0[0x17c] u32 niter, c0[0x180] u32 nwarps.
KERNEL k_mv_bf16_mmvf_k
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x168, CTRL_ALU(1)
    S_MOV_C0 R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R6, 0x178, CTRL_ALU(1)
    S_MOV_C0 R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R15, 0x180, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R R4, R1, R6, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I R8, R0, 8, R8, CTRL_ALU(6)
    S_MOV_I R12, F32_ZERO, CTRL_ALU(1)
    S_MOV_I R13, 0, CTRL_ALU(1)
    S_MOV_I R22, 1024, CTRL_ALU(1)
    S_MOV_I R23, 2048, CTRL_ALU(4)
.mv_bf16_k_lp:
    S_LDG_E R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R20, R8, 0, CTRL_WR(1, 4)
    S_IADD3_I R13, R13, 1, RZ, CTRL_ALU(4)
    S_SHL_I R28, R16, 16, CTRL_WAIT(3, 1)
    S_LOP3_I R29, R16, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FFMA_R R12, R28, R20, R12, CTRL_ALU(6)
    S_FFMA_R R12, R29, R21, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R22, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R23, 1, R8, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P0, R13, R7, CTRL_YLD(13)
    S_BRA .mv_bf16_k_lp, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R3, R3, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0, R12, CTRL_RD(3, 4), PRED_P0
    S_BAR_SYNC CTRL_WAIT(8, 6)
    S_ISETP_U32_I CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R CMP_LT, P1, R0, R15, CTRL_YLD(13)
    S_SHL_I R14, R0, 2, CTRL_ALU(6)
    S_MOV_I R12, F32_ZERO, CTRL_ALU(4)
    S_LDS R12, R14, 0, CTRL_WR(0, 4), PRED_P1
    S_NOP CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_STG_E R10, 0, R12, CTRL_ALU(4)
    FINISH

; Shared Q8 gate and up, K=2048. Four warps cover a whole pair of rows.
KERNEL k_shared_gu_q8_dp4a
%ifdef GSQ_MMQ
    ; Exact bitwise match to llama.cpp mmvq.cu Q8_0 (VDR=2, nwarps=4, K=2048):
    ; tid=0..127 -> warp=tid>>5, lane=tid&31, blk0=tid>>2, byte_off=tid<<3.
    ; Two trips (+0, +1024), 4-warp SMEM reduction ((w0+w1)+w2)+w3, warp_reduce_sum<32>.
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R6, 0x188, CTRL_ALU(1)
    S_MOV_C0 R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R10, 0x1d8, CTRL_ALU(1)
    S_MOV_C0 R11, 0x1dc, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R1, 2176, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I R6, R1, 2176, R6, CTRL_ALU(1)
    S_SHF_R_U32_I R12, R0, 2, CTRL_WAIT(1, 1)          ; blk0 = tid >> 2 (0..31)
    S_SHL_I R13, R0, 3, CTRL_ALU(1)                    ; byte_off = tid * 8
    S_SHF_R_U32_I R2, R0, 5, CTRL_ALU(1)               ; warp (0..3)
    S_LOP3_I R3, R0, 31, LOP3_AND, CTRL_ALU(6)         ; lane (0..31)
    S_IMAD_WIDE_U32_I R36, R12, 2, R4, CTRL_ALU(1)     ; wg_sc - 2048
    S_IMAD_WIDE_U32_I R38, R12, 2, R6, CTRL_ALU(1)     ; wu_sc - 2048
    S_IMAD_WIDE_U32_I R4, R13, 1, R4, CTRL_ALU(1)      ; wg_q
    S_IMAD_WIDE_U32_I R6, R13, 1, R6, CTRL_ALU(1)      ; wu_q
    S_IMAD_WIDE_U32_I R8, R13, 1, R8, CTRL_ALU(1)      ; x_q
    S_IMAD_WIDE_U32_I R10, R12, 8, R10, CTRL_ALU(6)    ; x_sc
    ; Trip 0: blocks 0..31 (+0)
    S_LDG_E_64 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R6, 0, CTRL_WR(1, 1)
    S_LDG_E_64 R20, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_U16 R28, R36, 2048, CTRL_WR(3, 1)
    S_LDG_E_U16 R29, R38, 2048, CTRL_WR(4, 1)
    S_LDG_E R30, R10, 0, CTRL_WR(5, 1)
    S_IDP4A_S8 R32, R16, R20, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8 R33, R18, R20, RZ, CTRL_WAIT(2, 6)
    S_IDP4A_S8 R32, R17, R21, R32, CTRL_ALU(1)
    S_IDP4A_S8 R33, R19, R21, R33, CTRL_ALU(6)
    S_I2F_S32 R32, R32, CTRL_ALU(1)
    S_I2F_S32 R33, R33, CTRL_ALU(6)
    S_F16_TO_F32_H0 R28, R28, CTRL_WAIT(8, 1)
    S_F16_TO_F32_H0 R29, R29, CTRL_WAIT(16, 6)
    S_FMUL_R R28, R28, R30, CTRL_WAIT(32, 1)
    S_FMUL_R R29, R29, R30, CTRL_ALU(6)
    S_FMUL_R R32, R28, R32, CTRL_ALU(1)
    S_FMUL_R R33, R29, R33, CTRL_ALU(6)
    ; Trip 1: blocks 32..63 (+1024, +64, +256)
    S_LDG_E_64 R16, R4, 1024, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R6, 1024, CTRL_WR(1, 1)
    S_LDG_E_64 R20, R8, 1024, CTRL_WR(2, 1)
    S_LDG_E_U16 R28, R36, 2112, CTRL_WR(3, 1)
    S_LDG_E_U16 R29, R38, 2112, CTRL_WR(4, 1)
    S_LDG_E R30, R10, 256, CTRL_WR(5, 1)
    S_IDP4A_S8 R34, R16, R20, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8 R35, R18, R20, RZ, CTRL_WAIT(2, 6)
    S_IDP4A_S8 R34, R17, R21, R34, CTRL_ALU(1)
    S_IDP4A_S8 R35, R19, R21, R35, CTRL_ALU(6)
    S_I2F_S32 R34, R34, CTRL_ALU(1)
    S_I2F_S32 R35, R35, CTRL_ALU(6)
    S_F16_TO_F32_H0 R28, R28, CTRL_WAIT(8, 1)
    S_F16_TO_F32_H0 R29, R29, CTRL_WAIT(16, 6)
    S_FMUL_R R28, R28, R30, CTRL_WAIT(32, 1)
    S_FMUL_R R29, R29, R30, CTRL_ALU(6)
    S_FFMA_R R32, R28, R34, R32, CTRL_ALU(1)
    S_FFMA_R R33, R29, R35, R33, CTRL_ALU(6)
    ; 4-warp SMEM reduction matching mmvq.cu:989-1027 (768 B SMEM)
    S_ISETP_U32_I CMP_GT, P0, R2, 0, CTRL_YLD(13)
    S_IADD3_I R12, R2, -1, RZ, CTRL_ALU(6)
    S_SHL_I R12, R12, 7, CTRL_ALU(1)
    S_SHL_I R13, R3, 2, CTRL_ALU(6)
    S_IADD3_R R12, R12, R13, RZ, CTRL_ALU(6)
    S_STS R12, 0, R32, CTRL_RD(0, 1), PRED_P0
    S_STS R12, 384, R33, CTRL_RD(0, 4), PRED_P0
    S_BAR_SYNC CTRL_WAIT(1, 6)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_LDS R16, R13, 0, CTRL_WR(0, 1)
    S_LDS R17, R13, 128, CTRL_WR(1, 1)
    S_LDS R18, R13, 256, CTRL_WR(2, 1)
    S_LDS R20, R13, 384, CTRL_WR(3, 1)
    S_LDS R21, R13, 512, CTRL_WR(4, 1)
    S_LDS R22, R13, 640, CTRL_WR(5, 4)
    S_FADD_R R32, R32, R16, CTRL_WAIT(1, 6)
    S_FADD_R R32, R32, R17, CTRL_WAIT(2, 6)
    S_FADD_R R32, R32, R18, CTRL_WAIT(4, 6)
    S_FADD_R R33, R33, R20, CTRL_WAIT(8, 6)
    S_FADD_R R33, R33, R21, CTRL_WAIT(16, 6)
    S_FADD_R R33, R33, R22, CTRL_WAIT(32, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R34, R32, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY R35, R33, _d, CTRL_WR(1, 4)
        S_FADD_R R32, R32, R34, CTRL_WAIT(1, 1)
        S_FADD_R R33, R33, R35, CTRL_WAIT(2, 6)
        %assign _d (_d>>1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1)
    S_FMUL_I R24, R32, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(0, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(0, 4)
    S_FMUL_R R32, R32, R24, CTRL_WAIT(1, 6)
    S_FMUL_R R32, R32, R33, CTRL_ALU(6)
    S_STG_E R10, 0, R32, CTRL_ALU(4)
    FINISH
%else
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R6, 0x188, CTRL_ALU(1)
    S_MOV_C0 R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R10, 0x1d8, CTRL_ALU(1)
    S_MOV_C0 R11, 0x1dc, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R1, 2176, R4, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I R6, R1, 2176, R6, CTRL_ALU(1)
    S_SHF_R_U32_I R2, R0, 1, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I R12, R2, 2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R14, R2, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R0, 16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R0, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R2, 8, R10, CTRL_ALU(6)
    S_LDG_E_128 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_128 R20, R6, 0, CTRL_WR(1, 1)
    S_LDG_E_128 R24, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_U16 R28, R12, 2048, CTRL_WR(3, 1)
    S_LDG_E_U16 R29, R14, 2048, CTRL_WR(4, 1)
    S_LDG_E R30, R10, 0, CTRL_WR(5, 1)
    S_SHF_R_U32_I R2, R0, 5, CTRL_ALU(1)
    S_LOP3_I R3, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IDP4A_S8 R32, R16, R24, RZ, CTRL_WAIT(5, 1)
    S_IDP4A_S8 R33, R20, R24, RZ, CTRL_WAIT(2, 4)
    %assign _i 1
    %rep 3
        S_IDP4A_S8 R32, (16+_i), (24+_i), R32, CTRL_ALU(1)
        S_IDP4A_S8 R33, (20+_i), (24+_i), R33, CTRL_ALU(4)
        %assign _i _i+1
    %endrep
    S_I2F_S32 R32, R32, CTRL_WR(0, 1)
    S_I2F_S32 R33, R33, CTRL_WR(1, 1)
    S_F16_TO_F32_H0 R28, R28, CTRL_WAIT(8, 1)
    S_F16_TO_F32_H0 R29, R29, CTRL_WAIT(16, 4)
    S_FMUL_R R28, R28, R30, CTRL_WAIT(32, 1)
    S_FMUL_R R29, R29, R30, CTRL_ALU(4)
    S_FMUL_R R32, R32, R28, CTRL_WAIT(1, 1)
    S_FMUL_R R33, R33, R29, CTRL_WAIT(2, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R34, R32, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY R35, R33, _d, CTRL_WR(1, 4)
        S_FADD_R R32, R32, R34, CTRL_WAIT(1, 1)
        S_FADD_R R33, R33, R35, CTRL_WAIT(2, 6)
        %assign _d (_d>>1)
    %endrep
    S_SHL_I R2, R2, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P0, R3, 0, CTRL_YLD(13)
    S_STS R2, 0, R32, CTRL_ALU(1), PRED_P0
    S_STS R2, 16, R33, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_LDS_128 R16, RZ, 0, CTRL_WR(0, 1)
    S_LDS_128 R20, RZ, 16, CTRL_WR(1, 1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1)
    S_FADD_R R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R R18, R18, R19, CTRL_ALU(1)
    S_FADD_R R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R R22, R22, R23, CTRL_ALU(4)
    S_FADD_R R16, R16, R18, CTRL_ALU(1)
    S_FADD_R R20, R20, R22, CTRL_ALU(4)
    S_FMUL_I R24, R16, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(0, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(0, 4)
    S_FMUL_R R16, R16, R24, CTRL_WAIT(1, 4)
    S_FMUL_R R16, R16, R20, CTRL_ALU(6)
    S_STG_E R10, 0, R16, CTRL_ALU(4)
    FINISH
%endif

%ifdef GSQ_MMQ
; Planar Q8_0 x Q8_1 DP4A GEMV matching llama.cpp mmvq.cu (VDR=2, nwarps=4, batch=1).
; 1 CTA (128 threads) = 1 row; K multiple of 1024; regs = 32, shmem = 1024.
; %1 = 0 for decode, 2..4 for batched verify.
%macro GSQ_Q8_MMVQ 1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(1)                    ; N
    S_MOV_C0 R3, 0x17c, CTRL_ALU(1)                    ; K
    S_MOV_C0 R4, 0x180, CTRL_ALU(1)                    ; row_stride
    S_MOV_C0 R6, 0x160, CTRL_ALU(1)                    ; w_va
    S_MOV_C0 R7, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)                    ; xq_va
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R24, 0x170, CTRL_ALU(1)                   ; y_va
    S_MOV_C0 R25, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x1d8, CTRL_ALU(1)                   ; xsc_va
    S_MOV_C0 R27, 0x1dc, CTRL_ALU(1)
    S_MOV_I R28, 1, CTRL_ALU(1)
    S_MOV_I R29, F32_ZERO, CTRL_WAIT(2, 4)
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R5, R0, 5, CTRL_WAIT(1, 1)           ; warp (0..3)
    S_LOP3_I R12, R0, 31, LOP3_AND, CTRL_ALU(1)        ; lane (0..31)
    S_SHF_R_U32_I R13, R0, 2, CTRL_ALU(1)              ; blk0 (0..31)
    S_SHL_I R15, R0, 3, CTRL_ALU(6)                    ; byte_off = tid * 8
    S_IMAD_WIDE_U32_R R6, R1, R4, R6, CTRL_ALU(6)      ; row_base
    S_IMAD_I R14, R13, 2, R3, CTRL_ALU(6)              ; K + blk0*2
    S_IMAD_WIDE_U32_I R10, R14, 1, R6, CTRL_ALU(1)     ; w_sc_ptr
    S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(1)      ; w_q_ptr
    S_IMAD_WIDE_U32_I R8, R15, 1, R8, CTRL_ALU(1)      ; x_q_ptr
    S_IMAD_WIDE_U32_I R26, R13, 8, R26, CTRL_ALU(1)    ; x_sc_ptr
%if %1
    VERIFY_Q8 %1
%else
    S_SHF_R_U32_I R3, R3, 10, CTRL_ALU(6)              ; n_iters = K / 1024
.q8m_lp:
    S_LDG_E_64 R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R8, 0, CTRL_WR(1, 1)
    S_LDG_E_U16 R20, R10, 0, CTRL_WR(2, 1)
    S_LDG_E R21, R26, 0, CTRL_WR(3, 1)
    S_IDP4A_S8 R22, R16, R18, RZ, CTRL_WAIT(3, 6)
    S_IDP4A_S8 R22, R17, R19, R22, CTRL_ALU(6)
    S_I2F_S32 R22, R22, CTRL_ALU(6)
    S_F16_TO_F32_H0 R20, R20, CTRL_WAIT(4, 6)
    S_FMUL_R R20, R20, R21, CTRL_WAIT(8, 6)
    S_FFMA_R R29, R20, R22, R29, CTRL_ALU(1)
    S_IADD3_I R3, R3, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R28, 1024, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R28, 1024, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R28, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R28, 256, R26, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA .q8m_lp, PRED_P1, CTRL_ALU(5)
    ; 4-warp SMEM reduction matching mmvq.cu:989-1027 (384 B SMEM)
    S_ISETP_U32_I CMP_GT, P2, R5, 0, CTRL_YLD(13)
    S_IADD3_I R13, R5, -1, RZ, CTRL_ALU(6)
    S_SHL_I R13, R13, 7, CTRL_ALU(1)
    S_SHL_I R14, R12, 2, CTRL_ALU(6)
    S_IADD3_R R13, R13, R14, RZ, CTRL_ALU(6)
    S_STS R13, 0, R29, CTRL_RD(0, 4), PRED_P2
    S_BAR_SYNC CTRL_WAIT(1, 6)
    S_EXIT PRED_P2, CTRL_ALU(5)
    S_LDS R20, R14, 0, CTRL_WR(0, 1)
    S_LDS R21, R14, 128, CTRL_WR(1, 1)
    S_LDS R22, R14, 256, CTRL_WR(2, 4)
    S_FADD_R R29, R29, R20, CTRL_WAIT(1, 6)
    S_FADD_R R29, R29, R21, CTRL_WAIT(2, 6)
    S_FADD_R R29, R29, R22, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R24, R1, 4, R24, CTRL_ALU(1)
    S_MOV_C0 R12, 0x184, CTRL_ALU(6)                   ; flags
    S_LOP3_I R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA .q8m_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0 R14, 0x188, CTRL_ALU(1)
    S_MOV_C0 R15, 0x18c, CTRL_ALU(6)
    S_LDG_E R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R R29, R29, R16, CTRL_WAIT(4, 6)
.q8m_chk_res:
    S_LOP3_I R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA .q8m_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E R20, R24, 0, CTRL_WR(1, 4)
    S_FADD_R R29, R29, R20, CTRL_WAIT(2, 6)
.q8m_store:
    S_STG_E R24, 0, R29, CTRL_ALU(6)
    FINISH
%endif
%endmacro
KERNEL k_gemv_q8_mmvq
    GSQ_Q8_MMVQ 0

; Planar Q8_0 x Q8_1 DP4A GEMV for K=256 or K=512 (VDR=2, 4 rows/CTA, 0 BAR.SYNC).
; Bit-exact to llama.cpp mmvq.cu (nwarps=4): K=256 uses w0 only; K=512 computes w0 + w1.
; grid = ((N+3)/4, 1, 1), block = 128, regs = 32, shmem = 1024.
KERNEL k_gemv_q8_mmvq_small
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(1)                    ; N
    S_MOV_C0 R3, 0x17c, CTRL_ALU(1)                    ; K (256 or 512)
    S_MOV_C0 R4, 0x180, CTRL_ALU(1)                    ; row_stride
    S_MOV_C0 R6, 0x160, CTRL_ALU(1)                    ; w_va
    S_MOV_C0 R7, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x1d0, CTRL_ALU(1)                    ; xq_va
    S_MOV_C0 R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0 R24, 0x170, CTRL_ALU(1)                   ; y_va
    S_MOV_C0 R25, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x1d8, CTRL_ALU(1)                   ; xsc_va
    S_MOV_C0 R27, 0x1dc, CTRL_ALU(4)
    S_SHF_R_U32_I R5, R0, 5, CTRL_WAIT(3, 1)           ; warp (0..3)
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)         ; lane (0..31)
    S_IMAD_I R1, R1, 4, R5, CTRL_ALU(6)                ; row = ctaid*4 + warp
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R13, R0, 2, CTRL_ALU(1)              ; blk0 = lane >> 2 (0..7)
    S_SHL_I R15, R0, 3, CTRL_ALU(1)                    ; byte_off = lane * 8
    S_ISETP_U32_I CMP_GT, P4, R3, 256, CTRL_ALU(6)     ; P4 = (K == 512)
    S_IMAD_WIDE_U32_R R6, R1, R4, R6, CTRL_ALU(6)      ; row_base
    S_IMAD_I R14, R13, 2, R3, CTRL_ALU(6)              ; K + blk0*2
    S_IMAD_WIDE_U32_I R10, R14, 1, R6, CTRL_ALU(1)     ; w_sc_ptr
    S_IMAD_WIDE_U32_I R6, R15, 1, R6, CTRL_ALU(1)      ; w_q_ptr
    S_IMAD_WIDE_U32_I R8, R15, 1, R8, CTRL_ALU(1)      ; x_q_ptr
    S_IMAD_WIDE_U32_I R26, R13, 8, R26, CTRL_ALU(6)    ; x_sc_ptr
    ; Trip 0: blocks 0..7 (exact warp 0 in mmvq.cu)
    S_LDG_E_64 R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R8, 0, CTRL_WR(1, 1)
    S_LDG_E_U16 R20, R10, 0, CTRL_WR(2, 1)
    S_LDG_E R21, R26, 0, CTRL_WR(3, 1)
    S_IDP4A_S8 R22, R16, R18, RZ, CTRL_WAIT(3, 6)
    S_IDP4A_S8 R22, R17, R19, R22, CTRL_ALU(6)
    S_I2F_S32 R22, R22, CTRL_ALU(6)
    S_F16_TO_F32_H0 R20, R20, CTRL_WAIT(4, 6)
    S_FMUL_R R20, R20, R21, CTRL_WAIT(8, 6)
    S_FMUL_R R29, R20, R22, CTRL_ALU(6)
    S_BRA .q8s_red, PRED_NP4, CTRL_ALU(5)
    ; Trip 1 (K==512): blocks 8..15 (exact warp 1 in mmvq.cu), then w0 + w1 via FADD
    S_LDG_E_64 R16, R6, 256, CTRL_WR(0, 1)
    S_LDG_E_64 R18, R8, 256, CTRL_WR(1, 1)
    S_LDG_E_U16 R20, R10, 16, CTRL_WR(2, 1)
    S_LDG_E R21, R26, 64, CTRL_WR(3, 1)
    S_IDP4A_S8 R22, R16, R18, RZ, CTRL_WAIT(3, 6)
    S_IDP4A_S8 R22, R17, R19, R22, CTRL_ALU(6)
    S_I2F_S32 R22, R22, CTRL_ALU(6)
    S_F16_TO_F32_H0 R20, R20, CTRL_WAIT(4, 6)
    S_FMUL_R R20, R20, R21, CTRL_WAIT(8, 6)
    S_FMUL_R R20, R20, R22, CTRL_ALU(6)
    S_FADD_R R29, R29, R20, CTRL_ALU(6)
.q8s_red:
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R24, R1, 4, R24, CTRL_ALU(1)
    S_MOV_C0 R12, 0x184, CTRL_ALU(6)                   ; flags
    S_LOP3_I R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA .q8s_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0 R14, 0x188, CTRL_ALU(1)
    S_MOV_C0 R15, 0x18c, CTRL_ALU(6)
    S_LDG_E R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R R29, R29, R16, CTRL_WAIT(4, 6)
.q8s_chk_res:
    S_LOP3_I R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA .q8s_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E R20, R24, 0, CTRL_WR(1, 4)
    S_FADD_R R29, R29, R20, CTRL_WAIT(2, 6)
.q8s_store:
    S_STG_E R24, 0, R29, CTRL_ALU(6)
    FINISH
%endif

%ifdef GSQ_MMQ
    %define GB_EMIT_MMVQ 1
%endif
%ifdef GB_MMVQ
    %ifndef GB_EMIT_MMVQ
        %define GB_EMIT_MMVQ 1
    %endif
%endif
%ifdef GB_EMIT_MMVQ

; =============================================================================
; k_gemv_iq4xs_mmvq — IQ4_XS x Q8_1 DP4A GEMV
;   Upstream path (no GB_GATHER4) is bit-exact to llama.cpp mmvq.cu:
;   VDR=4, QI/VDR=8, nwarps=4, block_x=128, grid_x=N, regs=48, shmem=1024;
;   SMEM[0..383]: 4-warp reduction (3 * 32 * 4B).
;   GB10 split path (GB_GATHER4 defined): one warp per row, grid_x=N/4,
;   block_x=128, shape/stride require K multiple of 1024 and cover the new
;   one-warp geometry for K=2048/4096; SMEM[512..1023] holds the LUT.
;   kvalues_iq4nl pair LUT copied from iq_va + 33920.
;   Args (c0):
;     0x160: w_va (raw GGUF block_iq4_xs), 0x168: xq_va (imma_q),
;     0x170: xsc_va (imma_sc), 0x178: y_va, 0x180: iq_va,
;     0x188: N, 0x18c: K (% 256 == 0), 0x190: row_stride, 0x194: flags (bit0=add_res)
; =============================================================================
%macro GSQ_XS_MMVQ 1
    %assign %%pair 0
%if %1 == 2
    %ifmacro GB_GATHER4 3
        %assign %%pair 1
    %endif
%endif
    %assign %%lut 512
    %if %1 > 1
        %if %%pair == 0
            ; Leave room for all four 384-byte warp reduction slices.
            %assign %%lut 1536
        %endif
    %endif
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
%ifmacro GB_BF16_PREFIX 0
    %if %%pair
        GB_BF16_PREFIX_TILE 1
    %else
        GB_BF16_PREFIX
    %endif
%endif
    S_MOV_C0 R2, 0x188, CTRL_ALU(1)                    ; N
    S_MOV_C0 R3, 0x18c, CTRL_ALU(1)                    ; K
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)                    ; w_va lo
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)                    ; w_va hi
    S_MOV_C0 R6, 0x168, CTRL_ALU(1)                    ; xq_va lo
    S_MOV_C0 R7, 0x16c, CTRL_ALU(1)                    ; xq_va hi
    S_MOV_C0 R8, 0x170, CTRL_ALU(1)                    ; xsc_va lo
    S_MOV_C0 R9, 0x174, CTRL_ALU(1)                    ; xsc_va hi
    S_MOV_C0 R10, 0x178, CTRL_ALU(1)                   ; y_va lo
    S_MOV_C0 R11, 0x17c, CTRL_ALU(1)                   ; y_va hi
    S_MOV_C0 R12, 0x180, CTRL_ALU(1)                   ; iq_va lo
    S_MOV_C0 R13, 0x184, CTRL_ALU(1)                   ; iq_va hi
    S_MOV_C0 R14, 0x190, CTRL_ALU(1)                   ; row_stride
    S_MOV_C0 R15, 0x194, CTRL_WAIT(3, 6)               ; flags (wait R0, R1)
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
%if %%pair
    ; Token pair p: R46 = token1 (0,2,4,6). Shift Xq/Xsc/Y bases to
    ; token1; token2 is +0x80000 in the same buffers. Weights shared.
    S_SHL_I R46, R46, 19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6, R46, 1, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R46, 1, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R46, 1, R10, CTRL_ALU(6)
%endif

    ; Load 512B kvalues_iq4nl pair LUT (iq_va + 33920) into SMEM[512..1023]
    S_MOV_I R16, 33920, CTRL_ALU(6)
    S_IMAD_I R16, R0, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R18, R16, 1, R12, CTRL_ALU(6)
    S_LDG_E R20, R18, 0, CTRL_WR(0, 4)
    S_SHL_I R17, R0, 2, CTRL_WAIT(1, 6)
    S_STS R17, %%lut, R20, CTRL_RD(0, 4)
    S_BAR_SYNC CTRL_WAIT(1, 6)

%ifmacro GB_GATHER4 3
    ; GB10 shape/stride: grid_x=N/4 (requires N multiple of 4), block_x=128
    ; (4 warps); warp w owns row 4*CTAID_X+w (W stride row_stride bytes,
    ; Y stride 4 B). Within a warp
    ; blk=(tid>>3)&3 and s=tid&7 split lanes into four block groups; each
    ; iteration covers 4 blocks (1024 values) and advances blk by 4. Thus
    ; K=2048 runs 2 full iterations, K=4096 runs 4, K=8192 runs 8.
    S_SHF_R_U32_I R16, R0, 3, CTRL_ALU(1)              ; blk = tid >> 3
    S_SHF_R_U32_I R12, R0, 5, CTRL_ALU(1)              ; warp = tid >> 5 (0..3)
    S_LOP3_I R13, R0, 31, LOP3_AND, CTRL_ALU(1)        ; lane = tid & 31
    S_SHF_R_U32_I R18, R3, 8, CTRL_ALU(1)              ; nblks = K >> 8
    S_LOP3_I R17, R0, 7, LOP3_AND, CTRL_ALU(1)         ; s = tid & 7 (0..7)
    S_MOV_R R44, RZ, CTRL_ALU(3)                       ; acc = 0.0f
%if %%pair
    S_MOV_R R58, RZ, CTRL_ALU(3)                       ; acc2 = 0.0f
%endif
    S_LOP3_I R16, R16, 3, LOP3_AND, CTRL_ALU(1)        ; blk = (tid >> 3) & 3
    S_IMAD_I R1, R1, 4, R12, CTRL_ALU(6)               ; row = CTAID_X*4 + warp
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R R4, R1, R14, R4, CTRL_ALU(1)     ; row_base = w_va + row*row_stride
    S_MOV_I R2, 4, CTRL_ALU(1)                         ; R2 (M) dead -> blk stride 4
    S_ISETP_U32_R CMP_GE, P1, R16, R18, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_BRA %%iq4xs_red, PRED_P1, CTRL_ALU(5)
%else
    ; Thread mapping matching mmvq.cu (VDR=4, QI/VDR=8, nwarps=4); R12:R13 (iq_va) dead now -> reuse
    S_SHF_R_U32_I R12, R0, 5, CTRL_ALU(1)              ; warp = tid >> 5 (0..3)
    S_LOP3_I R13, R0, 31, LOP3_AND, CTRL_ALU(1)        ; lane = tid & 31
    S_SHF_R_U32_I R16, R0, 3, CTRL_ALU(1)              ; blk = tid >> 3 (0..15)
    S_LOP3_I R17, R0, 7, LOP3_AND, CTRL_ALU(1)         ; s = tid & 7 (0..7)
    S_SHF_R_U32_I R18, R3, 8, CTRL_ALU(1)              ; nblks = K >> 8
    S_MOV_R R44, RZ, CTRL_ALU(1)                       ; acc = 0.0f
    S_IMAD_WIDE_U32_R R4, R1, R14, R4, CTRL_ALU(6)     ; row_base = w_va + row*row_stride
    S_LOP3_I R19, R15, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE, P3, R19, 0, CTRL_YLD(13)     ; P3 = (flags & 4): nwarps=2 (B=5)
    S_MOV_I R2, 16, CTRL_ALU(1)                        ; R2 (M) dead after bounds check -> blk stride
    %assign %%b 1
    %rep %1-1
        S_MOV_R (R44+%%b),RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_BRA %%iq4xs_nw4, PRED_NP3, CTRL_ALU(5)
    S_MOV_I R2, 8, CTRL_ALU(1)
    S_ISETP_U32_I CMP_GE, P1, R12, 2, CTRL_YLD(13)
    S_BRA %%iq4xs_red, PRED_P1, CTRL_ALU(5)
%%iq4xs_nw4:
    S_ISETP_U32_R CMP_GE, P1, R16, R18, CTRL_YLD(13)
    S_BRA %%iq4xs_red, PRED_P1, CTRL_ALU(5)
%endif

%%iq4xs_loop:
    S_IMAD_WIDE_U32_I R20, R16, 136, R4, CTRL_ALU(1)   ; blk_ptr = row_base + blk*136
    S_SHL_I R19, R17, 4, CTRL_ALU(1)                   ; s * 16
    S_SHL_I R30, R16, 3, CTRL_ALU(6)                   ; blk * 8
    S_IMAD_WIDE_U32_I R22, R19, 1, R20, CTRL_ALU(1)    ; qs_ptr = blk_ptr + s*16
    S_IADD3_R R30, R30, R17, RZ, CTRL_ALU(6)           ; q8_blk = blk*8 + s
    S_IMAD_WIDE_U32_I R32, R30, 32, R6, CTRL_ALU(1)    ; x_ptr = xq_va + q8_blk*32
    S_IMAD_WIDE_U32_I R34, R30, 8, R8, CTRL_ALU(6)     ; xsc_ptr = xsc_va + q8_blk*8

%if %%pair == 0
    %assign %%b 1
    %rep %1-1
        %assign %%p (R44+4*%%b)
        S_IMAD_WIDE_U32_I %%p,R3,%%b,R32,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I (%%p+2),R18,(64*%%b),R34,ALU
        S_LDG_E_128 (R52+8*%%b),%%p,0,CTRL_WR(2,1)
        S_LDG_E_128 (R56+8*%%b),%%p,16,CTRL_WR(2,1)
        S_LDG_E (R83+%%b),(%%p+2),0,CTRL_WR(3,1)
        S_MOV_R (R86+%%b),RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
%endif
    ; Issue all global loads (8B aligned for block_iq4_xs, 16B aligned for xq)
    S_LDG_E_64 R28, R20, 0, CTRL_WR(0, 1)              ; R28 = d|(scales_h<<16), R29 = scales_l
    S_LDG_E_64 R24, R22, 8, CTRL_WR(1, 1)              ; q[0], q[1]
    S_LDG_E_64 R26, R22, 16, CTRL_WR(1, 1)             ; q[2], q[3]
    S_LDG_E_128 R36, R32, 0, CTRL_WR(2, 1)             ; u0[0..3]
    S_LDG_E_128 R40, R32, 16, CTRL_WR(2, 1)            ; u1[0..3]
%if %%pair
    S_LDG_E_128 R48, R32, 0x80000, CTRL_WR(2, 1)       ; token2 u0[0..3]
    S_LDG_E_128 R52, R32, 0x80010, CTRL_WR(2, 1)       ; token2 u1[0..3]
%endif
    S_LDG_E R31, R34, 0, CTRL_WR(3, 4)                 ; d_x
%if %%pair
    S_LDG_E R56, R34, 0x80000, CTRL_WR(3, 4)           ; token2 d_x
%endif

    S_MOV_R R30, RZ, CTRL_WAIT(15, 6)                  ; sumi = 0; wait all loads
%if %%pair
    S_MOV_R R57, RZ, CTRL_ALU(1)                       ; sumi2 = 0
%endif

    %assign _j 0
    %rep 4
        S_SHL_I R19, (R24+_j), 1, CTRL_ALU(1)
        S_SHF_R_U32_I R20, (R24+_j), 7, CTRL_ALU(1)
        S_SHF_R_U32_I R21, (R24+_j), 15, CTRL_ALU(1)
        S_SHF_R_U32_I R22, (R24+_j), 23, CTRL_ALU(6)
        S_LOP3_I R19, R19, 0x1fe, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I R20, R20, 0x1fe, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I R21, R21, 0x1fe, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I R22, R22, 0x1fe, LOP3_AND, CTRL_ALU(6)
        S_LDS_U16 R32, R19, %%lut, CTRL_WR(4, 1)
        S_LDS_U16 R33, R20, %%lut, CTRL_WR(4, 1)
        S_LDS_U16 R34, R21, %%lut, CTRL_WR(4, 1)
        S_LDS_U16 R35, R22, %%lut, CTRL_WR(4, 4)
        S_PRMT_I R19, R32, 0x5410, R33, CTRL_WAIT(16, 1)
        S_PRMT_I R20, R34, 0x5410, R35, CTRL_ALU(6)
        S_PRMT_I R21, R19, 0x6420, R20, CTRL_ALU(1)    ; v.x (low nibbles)
        S_PRMT_I R22, R19, 0x7531, R20, CTRL_ALU(6)    ; v.y (high nibbles)
%if %%pair
        S_IDP4A_S8 R30, R21, (R36+_j), R30, CTRL_ALU(3)
        S_IDP4A_S8 R57, R21, (R48+_j), R57, CTRL_ALU(3)
        S_IDP4A_S8 R30, R22, (R40+_j), R30, CTRL_ALU(6)
        S_IDP4A_S8 R57, R22, (R52+_j), R57, CTRL_ALU(6)
%else
        S_IDP4A_S8 R30, R21, (R36+_j), R30, CTRL_ALU(6)
        S_IDP4A_S8 R30, R22, (R40+_j), R30, CTRL_ALU(6)
        %assign %%b 1
        %rep %1-1
            S_IDP4A_S8 (R86+%%b),R21,(R52+8*%%b+_j),(R86+%%b),ALU
            S_IDP4A_S8 (R86+%%b),R22,(R56+8*%%b+_j),(R86+%%b),ALU
            %assign %%b %%b+1
        %endrep
%endif
        %assign _j (_j + 1)
    %endrep

    ; Exact vec_dot_iq4_xs_q8_1 scale & accumulation
    S_SHL_I R19, R17, 2, CTRL_ALU(1)                   ; s * 4
    S_SHL_I R20, R17, 1, CTRL_ALU(1)                   ; s * 2
    S_F16_TO_F32_H0 R21, R28, CTRL_ALU(6)              ; d_w = half2float(bq4->d)
    S_IADD3_I R20, R20, 12, RZ, CTRL_ALU(6)            ; 12 + 2*s
    S_SHF_R_U32_R R19, R29, R19, CTRL_ALU(1)           ; scales_l >> (4*s)
    S_SHF_R_U32_R R20, R28, R20, CTRL_ALU(6)           ; hdr >> (12 + 2*s)
    S_LOP3_I R19, R19, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R20, R20, 48, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I R19, R19, -32, R20, CTRL_ALU(6)          ; ls - 32
%if %%pair
    S_IMAD_R R30, R30, R19, RZ, CTRL_ALU(6)            ; sumi1 * (ls - 32)
    S_IMAD_R R57, R57, R19, RZ, CTRL_ALU(6)            ; sumi2 * (ls - 32)
    S_I2F_S32 R30, R30, CTRL_ALU(6)                    ; float(sumi1 * (ls - 32))
    S_I2F_S32 R57, R57, CTRL_ALU(6)                    ; float(sumi2 * (ls - 32))
    S_FMUL_R R45, R21, R31, CTRL_ALU(6)                ; d1 = d_w * d_x1
    S_FMUL_R R46, R21, R56, CTRL_ALU(6)                ; d2 = d_w * d_x2
    ; GB10 split FMUL then FADD per token (never a fused FFMA chain).
    S_FMUL_R R47, R45, R30, CTRL_ALU(6)                ; tmp1 = d1 * sumf1
    S_FADD_R R44, R44, R47, CTRL_ALU(6)                ; acc1 += tmp1
    S_FMUL_R R47, R46, R57, CTRL_ALU(6)                ; tmp2 = d2 * sumf2
    S_FADD_R R58, R58, R47, CTRL_ALU(6)                ; acc2 += tmp2
%else
    %assign %%b 1
    %rep %1-1
        S_IMAD_R (R86+%%b),(R86+%%b),R19,RZ,CTRL_ALU(1)
        S_FMUL_R (R83+%%b),R21,(R83+%%b),ALU
        S_I2F_S32 (R86+%%b),(R86+%%b),ALU
        S_FFMA_R (R44+%%b),(R83+%%b),(R86+%%b),(R44+%%b),CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_IMAD_R R30, R30, R19, RZ, CTRL_ALU(6)            ; sumi * (ls - 32)
    S_I2F_S32 R30, R30, CTRL_ALU(6)                    ; float(sumi * (ls - 32))
    S_FMUL_R R21, R21, R31, CTRL_ALU(6)                ; d = d_w * d_x
%ifmacro GB_GATHER4 3
    ; GB10 one-warp/row path on K=2048/4096 accumulates several blocks per
    ; lane. Keep the split FMUL then FADD so each block product is rounded
    ; before the FP32 add (matching the reference per-block product plus
    ; reduction adds) instead of folding into a fused FFMA chain.
    S_FMUL_R R45, R21, R30, CTRL_ALU(6)                ; tmp = d * sumf
    S_FADD_R R44, R44, R45, CTRL_ALU(6)                ; acc += tmp
%else
    S_FFMA_R R44, R21, R30, R44, CTRL_ALU(6)           ; acc += d * sumf
%endif
%endif

    S_IADD3_R R16, R16, R2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P1, R16, R18, CTRL_YLD(13)
    S_BRA %%iq4xs_loop, PRED_P1, CTRL_ALU(5)

%%iq4xs_red:
%if %%pair
    ; Independent per-token butterflies (same 16..1 order); then lane 0 of
    ; each warp stores its row for token1 and token2. Scalar stores keep
    ; both row results bit-identical to the single-token kernel.
    REDUCE_FP32_PAIR R44, R58, R20, R21
    S_ISETP_U32_I CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_STG_E R10, 0, R44, CTRL_ALU(6)
    S_STG_E R10, 0x80000, R58, CTRL_ALU(6)
    FINISH
%else
%if %1 > 1
    VERIFY_REDUCE %1,R44,R12,R13,R10,0x188
%else
%ifnmacro GB_GATHER4 3
    ; Exact mmvq.cu nwarps=4 / nwarps=2 reduction in SMEM[0..383]
    S_ISETP_U32_I CMP_GT, P2, R12, 0, CTRL_YLD(13)
    S_IADD3_I R19, R12, -1, RZ, CTRL_ALU(6)
    S_SHL_I R19, R19, 7, CTRL_ALU(1)                   ; (warp - 1) * 128
    S_SHL_I R23, R13, 2, CTRL_ALU(6)                   ; lane * 4
    S_IADD3_R R19, R19, R23, RZ, CTRL_ALU(6)
    S_STS R19, 0, R44, CTRL_RD(0, 4), PRED_P2
    S_BAR_SYNC CTRL_WAIT(1, 6)
    S_EXIT PRED_P2, CTRL_ALU(5)
    S_LDS R20, R23, 0, CTRL_WR(0, 1)                   ; w1
    S_LDS R21, R23, 128, CTRL_WR(1, 1)                 ; w2 (0.0f when nwarps=2)
    S_LDS R22, R23, 256, CTRL_WR(2, 4)                 ; w3 (0.0f when nwarps=2)
    S_FADD_R R44, R44, R20, CTRL_WAIT(1, 6)
    S_FADD_R R44, R44, R21, CTRL_WAIT(2, 6)
    S_FADD_R R44, R44, R22, CTRL_WAIT(4, 6)
%endif
    ; Shared final butterfly. Under GB_MMVQ each warp already owns one full
    ; row; the non-GB path has relayed warp partials through SMEM[0..383] so
    ; every warp now holds its R44 result with R1=row, R13=lane, R10:R11=Y.
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R44, _d, CTRL_WR(1, 4)
        S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
%ifmacro GB_GATHER4 3
    ; GB10: CTA owns rows 4*CTA+{0..3} (requires N multiple of 4) and
    ; add_res is disabled. Four-row store relay; warp0 lane0 then emits one
    ; STG.128 for the whole CTA.
    GB_GATHER4 R1, R13, R44
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_STG_E_128 R10, 0, R16, CTRL_ALU(6)
    FINISH
%else
    S_ISETP_U32_I CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_LOP3_I R19, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R19, 0, CTRL_YLD(13)
    S_BRA %%iq4xs_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E R20, R10, 0, CTRL_WR(1, 4)
    S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
%%iq4xs_store:
    S_STG_E R10, 0, R44, CTRL_ALU(6)
    FINISH
%endif
%endif
%endif
%endmacro
KERNEL k_gemv_iq4xs_mmvq
    GSQ_XS_MMVQ 1
%ifmacro GB_GATHER4 3
; ID26 resident-only eight-token tile kernel: pair token reuse of decoded
; IQ4_XS weights. Same args as ID23; gx = (M/4)*4 + 8*head_ctas, 128 threads,
; 1 KiB SMEM, <= R61. Prefix CTAs cover 8*head_ctas token/head rows; main
; CTAs handle token pairs p=0..3 for rows 4*row_cta+{0..3}.
KERNEL k_gb_iq4xs_tile
    GSQ_XS_MMVQ 2
%endif

; =============================================================================
; EMIT_MV_Q45K_MMVQ %1 (4=Q4_K, 5=Q5_K) — Bit-exact llama.cpp mmvq.cu DP4A GEMV
;   VDR=2, QI/VDR=16, nwarps=4, block_x=128, grid_x=N, regs=48 (max R44), shmem=1024
;   Args (c0, matches kq_mv_gguf):
;     0x160: y_va, 0x168: w_va, 0x170: xq_va, 0x178: xsc_va,
;     0x180: M (N), 0x184: nblks (K/256), 0x188: row_stride, 0x18c: add_res
; =============================================================================
%macro EMIT_MV_Q45K_MMVQ 1-2 1
%if %1 == 4
    %assign _BLK_B 144
    %assign _QS_OFF 16
%else
    %assign _BLK_B 176
    %assign _QS_OFF 48
%endif
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)                   ; y_va lo
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)                   ; y_va hi
    S_MOV_C0 R4, 0x168, CTRL_ALU(1)                    ; w_va lo
    S_MOV_C0 R5, 0x16c, CTRL_ALU(1)                    ; w_va hi
    S_MOV_C0 R6, 0x170, CTRL_ALU(1)                    ; xq_va lo
    S_MOV_C0 R7, 0x174, CTRL_ALU(1)                    ; xq_va hi
    S_MOV_C0 R8, 0x178, CTRL_ALU(1)                    ; xsc_va lo
    S_MOV_C0 R9, 0x17c, CTRL_ALU(1)                    ; xsc_va hi
    S_MOV_C0 R2, 0x180, CTRL_ALU(1)                    ; N
    S_MOV_C0 R3, 0x184, CTRL_ALU(1)                    ; nblks (K/256)
    S_MOV_C0 R14, 0x188, CTRL_ALU(1)                   ; row_stride
    S_MOV_C0 R15, 0x18c, CTRL_WAIT(3, 6)               ; add_res (wait R0, R1)
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)

    ; Thread mapping matching mmvq.cu (QI/VDR=16, nwarps=4 -> 8 blocks/iter)
    S_IMAD_WIDE_U32_R R4, R1, R14, R4, CTRL_ALU(1)     ; row_base = w_va + row*row_stride
    S_SHF_R_U32_I R12, R0, 5, CTRL_ALU(1)              ; warp (0..3)
    S_LOP3_I R13, R0, 31, LOP3_AND, CTRL_ALU(1)        ; lane (0..31)
    S_SHF_R_U32_I R16, R0, 4, CTRL_ALU(1)              ; blk (0..7)
    S_LOP3_I R20, R0, 15, LOP3_AND, CTRL_ALU(6)        ; t = tid & 15
    S_SHF_R_U32_I R14, R20, 2, CTRL_ALU(1)             ; j = t >> 2 (0..3)
    S_LOP3_I R17, R20, 3, LOP3_AND, CTRL_ALU(6)        ; c = t & 3 (0..3)
    S_SHL_I R18, R14, 5, CTRL_ALU(1)                   ; j * 32
    S_SHL_I R21, R17, 2, CTRL_ALU(1)                   ; c * 4
    S_LOP3_I R19, R14, 1, LOP3_AND, CTRL_ALU(6)        ; jm = j & 1
    S_IADD3_R R18, R18, R21, RZ, CTRL_ALU(1)           ; j*32 + c*4
    S_SHL_I R19, R19, 1, CTRL_ALU(1)                   ; jm * 2 (0 or 2)
    S_MOV_I R43, 0x01010101, CTRL_ALU(1)
    S_MOV_R R44, RZ, CTRL_ALU(6)                       ; acc = 0.0f
    %assign %%b 1
    %rep %2-1
        S_MOV_R (R44+%%b),RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_ISETP_U32_I CMP_GE, P3, R14, 2, CTRL_YLD(13)     ; P3 = (j >= 2)
    S_ISETP_U32_R CMP_GE, P1, R16, R3, CTRL_YLD(13)
    S_BRA .q45_red_%1, PRED_P1, CTRL_ALU(5)

.q45_lp_%1:
    S_IMAD_WIDE_U32_I R20, R16, _BLK_B, R4, CTRL_ALU(6) ; blk_ptr
    S_SHL_I R26, R16, 3, CTRL_ALU(1)                   ; blk * 8
    S_SHL_I R27, R14, 1, CTRL_ALU(1)                   ; 2 * j
    S_IMAD_WIDE_U32_I R22, R18, 1, R20, CTRL_ALU(1)    ; qs_ptr = blk_ptr + j*32 + c*4
    S_IMAD_WIDE_U32_I R24, R19, 1, R20, CTRL_ALU(6)    ; sc_ptr = blk_ptr + jm*2
    S_IADD3_R R26, R26, R27, RZ, CTRL_ALU(6)           ; q8_blk = blk*8 + 2*j
    S_SHL_I R27, R17, 2, CTRL_ALU(1)                   ; c * 4
    S_IMAD_WIDE_U32_I R28, R26, 32, R6, CTRL_ALU(1)    ; xq_va + q8_blk*32
    S_IMAD_WIDE_U32_I R30, R26, 8, R8, CTRL_ALU(6)     ; xsc_ptr = xsc_va + q8_blk*8
    S_IMAD_WIDE_U32_I R28, R27, 1, R28, CTRL_ALU(1)    ; xq_ptr = + c*4
%if %1 == 5
    S_IMAD_WIDE_U32_I R26, R27, 1, R20, CTRL_ALU(6)    ; qh_ptr = blk_ptr + c*4
%else
    S_NOP CTRL_ALU(6)
%endif

%if %2 > 1
    VERIFY_K_X %2,%1
%endif
    ; Global loads (zero reg overlap with R20..R31)
    S_LDG_E R32, R20, 0, CTRL_WR(0, 1)                 ; dm (d | dmin<<16)
    S_LDG_E_U16 R33, R24, 4, CTRL_WR(0, 1)             ; s0
    S_LDG_E_U16 R34, R24, 8, CTRL_WR(0, 1)             ; s2
    S_LDG_E_U16 R35, R24, 12, CTRL_WR(0, 1)            ; s4
    S_LDG_E R36, R22, _QS_OFF, CTRL_WR(1, 1)           ; vl0
    S_LDG_E R37, R22, (_QS_OFF+16), CTRL_WR(1, 1)      ; vl1
    S_LDG_E R38, R28, 0, CTRL_WR(2, 1)                 ; u0
    S_LDG_E R39, R28, 16, CTRL_WR(2, 1)                ; u1
    S_LDG_E R40, R28, 32, CTRL_WR(2, 1)                ; u2
    S_LDG_E R41, R28, 48, CTRL_WR(2, 1)                ; u3
    S_LDG_E R42, R30, 0, CTRL_WR(3, 1)                 ; d8_0
    S_LDG_E R0, R30, 8, CTRL_WR(3, 4)                  ; d8_1
%if %1 == 5
    S_NOP CTRL_WAIT(1, 1)                              ; wait b0 so R20:21 free
    S_LDG_E R2, R26, 16, CTRL_WR(4, 1)                 ; qh0
    S_LDG_E R20, R26, 32, CTRL_WR(4, 4)                ; qh1
    S_NOP CTRL_WAIT(30, 6)                             ; wait b1|b2|b3|b4
    S_SHL_I R21, R14, 1, CTRL_ALU(6)                   ; 2 * j
    S_SHF_R_U32_R R2, R2, R21, CTRL_ALU(1)             ; vh0 = qh0 >> (2*j)
    S_SHF_R_U32_R R21, R20, R21, CTRL_ALU(6)           ; vh1 = qh1 >> (2*j) -> keep in R21, R2!
%else
    S_NOP CTRL_WAIT(15, 6)                             ; wait b0|b1|b2|b3
%endif

    ; Decode scales (sc0=R24, sc1=R25, m0=R26, m1=R27) — exact vecdotq.cuh:1184-1185
    ; Note: for Q5_K, preserve R2 (vh0) and R21 (vh1)!
    S_LOP3_I R22, R33, 0x3f3f, LOP3_AND, CTRL_ALU(1)   ; s0_lo
    S_LOP3_I R23, R33, 0xc0c0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R24, R35, 0x0f0f, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I R23, R23, 2, CTRL_ALU(6)
    S_LOP3_R R23, R24, R23, LOP3_OR, CTRL_ALU(6)       ; s0_hi
    S_SEL_R R20, R23, R22, P3, CTRL_ALU(6)             ; aux0
    S_LOP3_I R22, R34, 0x3f3f, LOP3_AND, CTRL_ALU(1)   ; s2_lo
    S_LOP3_I R23, R34, 0xc0c0, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I R24, R35, 4, CTRL_ALU(6)
    S_SHF_R_U32_I R23, R23, 2, CTRL_ALU(1)
    S_LOP3_I R24, R24, 0x0f0f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R23, R24, R23, LOP3_OR, CTRL_ALU(6)       ; s2_hi
    S_SEL_R R22, R23, R22, P3, CTRL_ALU(6)             ; aux1
    S_LOP3_I R24, R20, 0xff, LOP3_AND, CTRL_ALU(1)     ; sc0
    S_SHF_R_U32_I R25, R20, 8, CTRL_ALU(1)             ; sc1
    S_LOP3_I R26, R22, 0xff, LOP3_AND, CTRL_ALU(1)     ; m0
    S_SHF_R_U32_I R27, R22, 8, CTRL_ALU(6)             ; m1

    ; i = 0
    S_LOP3_I R28, R36, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R29, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
%if %1 == 5
    S_SHL_I R22, R2, 4, CTRL_ALU(1)
    S_SHL_I R23, R21, 4, CTRL_ALU(6)
    S_LOP3_I R22, R22, 0x10101010, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R23, R23, 0x10101010, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R28, R28, R22, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R R29, R29, R23, LOP3_OR, CTRL_ALU(6)
%endif
%if %2 > 1
    VERIFY_Q45_DOT %2,0
%else
    S_IDP4A_S8 R28, R28, R38, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R28, R29, R39, R28, CTRL_ALU(6)         ; dot1_0
    S_IDP4A_S8 R29, R43, R38, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R29, R43, R39, R29, CTRL_ALU(6)         ; dot2_0
    S_IMAD_R R28, R28, R24, RZ, CTRL_ALU(1)            ; dot1_0 * sc0
    S_IMAD_R R29, R29, R26, RZ, CTRL_ALU(6)            ; dot2_0 * m0
    S_I2F_S32 R28, R28, CTRL_ALU(1)
    S_I2F_S32 R29, R29, CTRL_ALU(6)
    S_FMUL_R R30, R42, R28, CTRL_ALU(1)                ; sumf_d = d8_0 * (dot1_0*sc0)
    S_FMUL_R R31, R42, R29, CTRL_ALU(6)                ; sumf_m = d8_0 * (dot2_0*m0)
%endif

    ; i = 1
    S_SHF_R_U32_I R28, R36, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R29, R37, 4, CTRL_ALU(6)
    S_LOP3_I R28, R28, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R29, R29, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
%if %1 == 5
    S_SHL_I R22, R2, 3, CTRL_ALU(1)
    S_SHL_I R23, R21, 3, CTRL_ALU(6)
    S_LOP3_I R22, R22, 0x10101010, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R23, R23, 0x10101010, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R28, R28, R22, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R R29, R29, R23, LOP3_OR, CTRL_ALU(6)
%endif
%if %2 > 1
    VERIFY_Q45_DOT %2,1
    S_F16_TO_F32_H0 R28,R32,CTRL_ALU(1)
    S_F16_TO_F32_H1 R29,R32,ALU
    %assign %%b 0
    %rep %2
        S_FMUL_R (R49+2*%%b),R29,(R81+2*%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %2
        S_FFMA_NEGC_R (R48+2*%%b),R28,(R80+2*%%b),(R49+2*%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %2
        S_FADD_R (R44+%%b),(R44+%%b),(R48+2*%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
%else
    S_IDP4A_S8 R28, R28, R40, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R28, R29, R41, R28, CTRL_ALU(6)         ; dot1_1
    S_IDP4A_S8 R29, R43, R40, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R29, R43, R41, R29, CTRL_ALU(6)         ; dot2_1
    S_IMAD_R R28, R28, R25, RZ, CTRL_ALU(1)            ; dot1_1 * sc1
    S_IMAD_R R29, R29, R27, RZ, CTRL_ALU(6)            ; dot2_1 * m1
    S_I2F_S32 R28, R28, CTRL_ALU(1)
    S_I2F_S32 R29, R29, CTRL_ALU(6)
    S_FFMA_R R30, R0, R28, R30, CTRL_ALU(1)            ; sumf_d += d8_1 * (dot1_1*sc1)
    S_FFMA_R R31, R0, R29, R31, CTRL_ALU(6)            ; sumf_m += d8_1 * (dot2_1*m1)

    ; dm.x * sumf_d - dm.y * sumf_m -> acc += res (exact nvcc SM86 order: FMUL dmin*sumf_m, FFMA d*sumf_d - t)
    S_F16_TO_F32_H0 R28, R32, CTRL_ALU(1)              ; d
    S_F16_TO_F32_H1 R29, R32, CTRL_ALU(6)              ; dmin
    S_FMUL_R R29, R29, R31, CTRL_ALU(6)                ; dmin * sumf_m
    S_FFMA_NEGC_R R28, R28, R30, R29, CTRL_ALU(6)      ; d*sumf_d - (dmin*sumf_m)
    S_FADD_R R44, R44, R28, CTRL_ALU(6)
%endif

    S_IADD3_I R16, R16, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P1, R16, R3, CTRL_YLD(13)
    S_BRA .q45_lp_%1, PRED_P1, CTRL_ALU(5)

.q45_red_%1:
%if %2 > 1
    VERIFY_REDUCE %2,R44,R12,R13,R10,0x180
%else
    ; Exact mmvq.cu nwarps=4 reduction in SMEM[0..383]
    S_ISETP_U32_I CMP_GT, P2, R12, 0, CTRL_YLD(13)
    S_IADD3_I R19, R12, -1, RZ, CTRL_ALU(6)
    S_SHL_I R19, R19, 7, CTRL_ALU(1)
    S_SHL_I R23, R13, 2, CTRL_ALU(6)
    S_IADD3_R R19, R19, R23, RZ, CTRL_ALU(6)
    S_STS R19, 0, R44, CTRL_RD(0, 4), PRED_P2
    S_BAR_SYNC CTRL_WAIT(1, 6)
    S_EXIT PRED_P2, CTRL_ALU(5)
    S_LDS R20, R23, 0, CTRL_WR(0, 1)
    S_LDS R21, R23, 128, CTRL_WR(1, 1)
    S_LDS R22, R23, 256, CTRL_WR(2, 4)
    S_FADD_R R44, R44, R20, CTRL_WAIT(1, 6)
    S_FADD_R R44, R44, R21, CTRL_WAIT(2, 6)
    S_FADD_R R44, R44, R22, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R44, _d, CTRL_WR(1, 4)
        S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_LOP3_I R19, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R19, 0, CTRL_YLD(13)
    S_BRA .q45_st_%1, PRED_P2, CTRL_ALU(5)
    S_LDG_E R20, R10, 0, CTRL_WR(1, 4)
    S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
.q45_st_%1:
    S_STG_E R10, 0, R44, CTRL_ALU(6)
    FINISH
%endif
%endmacro

KERNEL k_mv_q4k_mmvq
    EMIT_MV_Q45K_MMVQ 4

KERNEL k_mv_q5k_mmvq
    EMIT_MV_Q45K_MMVQ 5

; =============================================================================
; k_mv_q6k_mmvq — Bit-exact llama.cpp mmvq.cu Q6_K x Q8_1 DP4A GEMV
;   VDR=2, QI/VDR=16, nwarps=4, block_x=128, grid_x=N, regs=48 (max R44), shmem=1024
;   2B-aligned loads for block_q6_K (210 B). Same c0 ABI as k_mv_q4k_mmvq.
; =============================================================================
; %1 = 0 for decode, 2..4 for batched verify.
%macro GSQ_Q6_MMVQ 1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)                   ; y_va lo
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)                   ; y_va hi
    S_MOV_C0 R4, 0x168, CTRL_ALU(1)                    ; w_va lo
    S_MOV_C0 R5, 0x16c, CTRL_ALU(1)                    ; w_va hi
    S_MOV_C0 R6, 0x170, CTRL_ALU(1)                    ; xq_va lo
    S_MOV_C0 R7, 0x174, CTRL_ALU(1)                    ; xq_va hi
    S_MOV_C0 R8, 0x178, CTRL_ALU(1)                    ; xsc_va lo
    S_MOV_C0 R9, 0x17c, CTRL_ALU(1)                    ; xsc_va hi
    S_MOV_C0 R2, 0x180, CTRL_ALU(1)                    ; N
    S_MOV_C0 R3, 0x184, CTRL_ALU(1)                    ; nblks (K/256)
    S_MOV_C0 R14, 0x188, CTRL_ALU(1)                   ; row_stride
    S_MOV_C0 R15, 0x18c, CTRL_WAIT(3, 6)               ; add_res
    S_ISETP_U32_R CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R R4, R1, R14, R4, CTRL_ALU(1)     ; row_base = w_va + row*row_stride
    S_SHF_R_U32_I R12, R0, 5, CTRL_ALU(1)              ; warp (0..3)
    S_LOP3_I R13, R0, 31, LOP3_AND, CTRL_ALU(1)        ; lane (0..31)
    S_SHF_R_U32_I R16, R0, 4, CTRL_ALU(1)              ; blk (0..7)
    S_LOP3_I R20, R0, 15, LOP3_AND, CTRL_ALU(6)        ; t = tid & 15
    S_SHF_R_U32_I R21, R20, 3, CTRL_ALU(1)             ; half = t >> 3 (0 or 1)
    S_SHF_R_U32_I R22, R20, 2, CTRL_ALU(1)
    S_LOP3_I R23, R20, 7, LOP3_AND, CTRL_ALU(1)        ; t & 7
    S_LOP3_I R24, R20, 3, LOP3_AND, CTRL_ALU(6)        ; t & 3
    S_LOP3_I R22, R22, 1, LOP3_AND, CTRL_ALU(1)        ; q_in_half = (t>>2)&1
    S_SHF_R_U32_I R23, R23, 1, CTRL_ALU(1)             ; (t&7)>>1
    S_SHL_I R19, R20, 3, CTRL_ALU(1)                   ; ql_off = t * 8
    S_SHL_I R43, R24, 3, CTRL_ALU(6)                   ; xq_in = (t&3) * 8
    S_SHL_I R14, R21, 2, CTRL_ALU(1)                   ; half * 4
    S_SHL_I R17, R21, 3, CTRL_ALU(1)                   ; half * 8
    S_SHL_I R18, R22, 1, CTRL_ALU(1)                   ; vh_shift = q_in_half * 2
    S_SHL_I R42, R21, 5, CTRL_ALU(6)                   ; half * 32
    S_IADD3_R R14, R14, R22, RZ, CTRL_ALU(1)           ; bq8_off = half*4 + q_in_half
    S_IADD3_R R17, R17, R23, RZ, CTRL_ALU(1)           ; sc_off = half*8 + ((t&7)>>1)
    S_IADD3_R R42, R42, R43, RZ, CTRL_ALU(1)           ; qh_off = half*32 + (t&3)*8
    S_MOV_I R41, 0xe0e0e0e0, CTRL_ALU(1)               ; -32 packed x4
    S_MOV_R R44, RZ, CTRL_ALU(6)                       ; acc = 0.0f
%if %1
    %assign %%b 1
    %rep %1-1
        S_MOV_R (R44+%%b),RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
%endif
    S_ISETP_U32_R CMP_GE, P1, R16, R3, CTRL_YLD(13)
    S_BRA .q6k_red, PRED_P1, CTRL_ALU(5)

.q6k_lp:
    S_IMAD_WIDE_U32_I R20, R16, 210, R4, CTRL_ALU(6)   ; blk_ptr (2B aligned)
    S_SHL_I R28, R16, 3, CTRL_ALU(1)                   ; blk * 8
    S_IMAD_WIDE_U32_I R22, R19, 1, R20, CTRL_ALU(1)    ; ql_ptr = blk_ptr + ql_off
    S_IMAD_WIDE_U32_I R24, R42, 1, R20, CTRL_ALU(1)    ; qh_ptr = blk_ptr + qh_off
    S_IMAD_WIDE_U32_I R26, R17, 1, R20, CTRL_ALU(6)    ; sc_ptr = blk_ptr + sc_off
    S_IADD3_R R28, R28, R14, RZ, CTRL_ALU(6)           ; q8_blk = blk*8 + bq8_off
    S_IMAD_WIDE_U32_I R30, R28, 8, R8, CTRL_ALU(1)     ; xsc_ptr = xsc_va + q8_blk*8
    S_IMAD_WIDE_U32_I R28, R28, 32, R6, CTRL_ALU(6)    ; xq_va + q8_blk*32
    S_IMAD_WIDE_U32_I R28, R43, 1, R28, CTRL_ALU(6)    ; xq_ptr = + xq_in

    ; Wave 1: 2B-aligned block_q6_K loads (R0, R2, R32..R40 — zero overlap with R20..R31)
    S_LDG_E_U16 R0, R20, 208, CTRL_WR(0, 1)            ; d_f16
    S_LDG_E_S8 R2, R26, 192, CTRL_WR(0, 1)             ; sc0 (signed int8 -> int32)
    S_LDG_E_S8 R32, R26, 196, CTRL_WR(0, 1)            ; sc1
    S_LDG_E_U16 R33, R22, 0, CTRL_WR(1, 1)             ; ql0_lo
    S_LDG_E_U16 R34, R22, 2, CTRL_WR(1, 1)             ; ql0_hi
    S_LDG_E_U16 R35, R22, 4, CTRL_WR(1, 1)             ; ql1_lo
    S_LDG_E_U16 R36, R22, 6, CTRL_WR(1, 1)             ; ql1_hi
    S_LDG_E_U16 R37, R24, 128, CTRL_WR(2, 1)           ; qh0_lo
    S_LDG_E_U16 R38, R24, 130, CTRL_WR(2, 1)           ; qh0_hi
    S_LDG_E_U16 R39, R24, 132, CTRL_WR(2, 1)           ; qh1_lo
    S_LDG_E_U16 R40, R24, 134, CTRL_WR(2, 4)           ; qh1_hi

    ; Wait b0|b1|b2 so R20..R27 are 100% free, then issue X loads into R20..R25
    S_NOP CTRL_WAIT(7, 1)
    S_LDG_E_64 R20, R28, 0, CTRL_WR(3, 1)              ; u0, u1
    S_LDG_E_64 R22, R28, 64, CTRL_WR(3, 1)             ; u2, u3
    S_LDG_E R24, R30, 0, CTRL_WR(4, 1)                 ; d8_0
    S_LDG_E R25, R30, 16, CTRL_WR(4, 4)                ; d8_1
%if %1
    VERIFY_K_X %1,6
%endif
    S_NOP CTRL_WAIT(24, 6)

    ; Pack vl0(R33), vl1(R35), vh0(R37), vh1(R39)
    S_PRMT_I R33, R33, 0x5410, R34, CTRL_ALU(1)        ; vl0
    S_PRMT_I R35, R35, 0x5410, R36, CTRL_ALU(1)        ; vl1
    S_PRMT_I R37, R37, 0x5410, R38, CTRL_ALU(1)        ; qh0
    S_PRMT_I R39, R39, 0x5410, R40, CTRL_ALU(6)        ; qh1
    S_SHF_R_U32_R R37, R37, R18, CTRL_ALU(1)           ; vh0 = qh0 >> vh_shift
    S_SHF_R_U32_R R39, R39, R18, CTRL_ALU(6)           ; vh1 = qh1 >> vh_shift

    ; i = 0
    S_LOP3_I R26, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R27, R37, 4, CTRL_ALU(1)
    S_LOP3_I R28, R35, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R29, R39, 4, CTRL_ALU(6)
    S_LOP3_I R27, R27, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R29, R29, 0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R26, R26, R27, LOP3_OR, CTRL_ALU(1)       ; v0_0
    S_LOP3_R R28, R28, R29, LOP3_OR, CTRL_ALU(6)       ; v1_0
%if %1
    VERIFY_Q6_DOT %1,0
%else
    S_IDP4A_S8 R30, R26, R20, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R30, R41, R20, R30, CTRL_ALU(6)
    S_IDP4A_S8 R30, R28, R21, R30, CTRL_ALU(6)
    S_IDP4A_S8 R30, R41, R21, R30, CTRL_ALU(6)         ; sumi_0
    S_IMAD_R R30, R30, R2, RZ, CTRL_ALU(6)             ; sumi_0 * sc0
    S_I2F_S32 R30, R30, CTRL_ALU(6)
    S_FMUL_R R34, R24, R30, CTRL_ALU(6)                ; sumf = d8_0 * (sumi_0*sc0)
%endif

    ; i = 1
    S_SHF_R_U32_I R26, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R28, R35, 4, CTRL_ALU(6)
    S_LOP3_I R26, R26, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R27, R37, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R28, R28, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R29, R39, 0x30303030, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R R26, R26, R27, LOP3_OR, CTRL_ALU(1)       ; v0_1
    S_LOP3_R R28, R28, R29, LOP3_OR, CTRL_ALU(6)       ; v1_1
%if %1
    VERIFY_Q6_DOT %1,1
    S_F16_TO_F32_H0 R36,R0,ALU
    %assign %%b 0
    %rep %1
        S_FFMA_R (R44+%%b),R36,(R52+%%b),(R44+%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
%else
    S_IDP4A_S8 R30, R26, R22, RZ, CTRL_ALU(6)
    S_IDP4A_S8 R30, R41, R22, R30, CTRL_ALU(6)
    S_IDP4A_S8 R30, R28, R23, R30, CTRL_ALU(6)
    S_IDP4A_S8 R30, R41, R23, R30, CTRL_ALU(6)         ; sumi_1
    S_IMAD_R R30, R30, R32, RZ, CTRL_ALU(6)            ; sumi_1 * sc1
    S_I2F_S32 R30, R30, CTRL_ALU(6)
    S_FFMA_R R34, R25, R30, R34, CTRL_ALU(1)           ; sumf += d8_1 * (sumi_1*sc1)
    S_F16_TO_F32_H0 R36, R0, CTRL_ALU(6)               ; d
    S_FFMA_R R44, R36, R34, R44, CTRL_ALU(6)           ; acc += d * sumf
%endif

    S_IADD3_I R16, R16, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT, P1, R16, R3, CTRL_YLD(13)
    S_BRA .q6k_lp, PRED_P1, CTRL_ALU(5)

.q6k_red:
%if %1
    VERIFY_REDUCE %1,R44,R12,R13,R10,0x180
%else
    ; Exact mmvq.cu nwarps=4 reduction in SMEM[0..383]
    S_ISETP_U32_I CMP_GT, P2, R12, 0, CTRL_YLD(13)
    S_IADD3_I R19, R12, -1, RZ, CTRL_ALU(6)
    S_SHL_I R19, R19, 7, CTRL_ALU(1)
    S_SHL_I R23, R13, 2, CTRL_ALU(6)
    S_IADD3_R R19, R19, R23, RZ, CTRL_ALU(6)
    S_STS R19, 0, R44, CTRL_RD(0, 4), PRED_P2
    S_BAR_SYNC CTRL_WAIT(1, 6)
    S_EXIT PRED_P2, CTRL_ALU(5)
    S_LDS R20, R23, 0, CTRL_WR(0, 1)
    S_LDS R21, R23, 128, CTRL_WR(1, 1)
    S_LDS R22, R23, 256, CTRL_WR(2, 4)
    S_FADD_R R44, R44, R20, CTRL_WAIT(1, 6)
    S_FADD_R R44, R44, R21, CTRL_WAIT(2, 6)
    S_FADD_R R44, R44, R22, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R44, _d, CTRL_WR(1, 4)
        S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(6)
    S_LOP3_I R19, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ, P2, R19, 0, CTRL_YLD(13)
    S_BRA .q6k_st, PRED_P2, CTRL_ALU(5)
    S_LDG_E R20, R10, 0, CTRL_WR(1, 4)
    S_FADD_R R44, R44, R20, CTRL_WAIT(2, 6)
.q6k_st:
    S_STG_E R10, 0, R44, CTRL_ALU(6)
    FINISH
%endif
%endmacro
KERNEL k_mv_q6k_mmvq
    GSQ_Q6_MMVQ 0
%endif
