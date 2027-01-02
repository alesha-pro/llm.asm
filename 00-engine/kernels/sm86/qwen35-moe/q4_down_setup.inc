; Common routed Q4_K setup: stage IDs and probabilities and form the token/lane X address.
%ifndef DOWN_XY_READY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; cta_x
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(2, 1)  ; tok (0..batch-1)
%endif
    S_MOV_C0            R40, 0x194, CTRL_ALU(1)         ; topk
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2,  F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4,  F32_MAGIC_B1, CTRL_ALU(1)
    S_MOV_I             R42, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R43, F32_MAGIC_B1H, CTRL_ALU(4)

    ; Cooperatively cache sids[tok, 0..topk-1] & sprob[tok, 0..topk-1] in SMEM ONCE!
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(7, 13)
    S_BRA               .q4dn_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R0, R40, CTRL_YLD(13)
    S_IMAD_R            R5, R44, R40, R0, CTRL_ALU(6)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R5, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R5, 4, R18, CTRL_ALU(6)
    S_LDG_E             R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(RB120(2), 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(RB120(2), 16, 4), PRED_P0
.q4dn_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R12..R14 (3.8)

    ; R1 is a row index for the stock kernel and a pair index for the paired kernel.
    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R38, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R47, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(1)

    ; Precompute Q4_K qs lane offset ONCE: R39 = 16 + lane*4
    S_SHL_I             R39, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 16, RZ, CTRL_ALU(1)

    ; Base x_ptr for (tok, rank=0, lane): x_va + (tok*topk*K + c*64 + off4)*4
    S_IMAD_R            R15, R44, R40, RZ, CTRL_ALU(6)  ; tok * topk
    S_IMAD_R            R15, R15, R58, RZ, CTRL_ALU(6)  ; tok * topk * K
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 3, CTRL_ALU(1)         ; c = lane >> 3
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6) ; lane & 7
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)        ; off4 * 4 bytes
    S_IMAD_I            R15, R15, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 1, R56, CTRL_ALU(6)   ; x_tok_lane_base!
