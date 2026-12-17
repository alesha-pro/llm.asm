; A warp traverses rows in grid strides, keeping the earliest maximum.
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
%ifdef SASS_SM120
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
%endif
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R51, 0x174, CTRL_ALU(1)
    S_MOV_C0            R52, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R53, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5,  0x1a8, CTRL_ALU(1)             ; G
%ifdef SASS_SM120
    S_MOV_I             R28, 1, CTRL_ALU(1)
%endif
    S_MOV_I             R54, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R55, 0x7fffffff, CTRL_ALU(4)        ; best_id

    S_SHF_R_U32_I       R46, R0, 5, CTRL_WAIT(3, 2)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4)   ; lane
    S_SHL_I             R5, R5, 2, CTRL_ALU(1)              ; row step = 4G
    S_IMAD_I            R1, R1, 4, R46, CTRL_ALU(1)         ; first row = cta*4 + warp
%ifdef SASS_SM120
    S_SHF_R_U32_I       R49, R3, 8, CTRL_ALU(1)             ; n_blks
%endif

    ; h = lane>>4 (R16), g = (lane>>3)&1 (R17), q*4 (R18), sub16 = (lane&7)>>2 (R19)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)     ; P4 = (g != 0)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    ; per-row lane offsets: ql = h*64 + g*32 + q*4, qh = 128 + h*32 + q*4,
    ; sc = 192 + h*8 + g*2 + sub16; x bases as k_matvec_q6_k_q8_1
    S_IMAD_I            R46, R16, 64, R18, CTRL_ALU(6)
    S_IMAD_I            R46, R17, 32, R46, CTRL_ALU(1)
    S_IMAD_I            R47, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R47, R47, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R48, R16, 8, R19, CTRL_ALU(6)
    S_IMAD_I            R48, R17, 2, R48, CTRL_ALU(6)
    S_IADD3_I           R48, R48, 192, RZ, CTRL_ALU(1)
    S_IMAD_I            R20, R16, 128, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32,  R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R20, 1,   R50, CTRL_ALU(1)
    S_IMAD_I            R20, R16, 4,   R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R20, 8,   R52, CTRL_ALU(2)

    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am_rows_done, PRED_NP3, CTRL_ALU(5)
.q6am_row:
    ; previous row's loads (rd bar 0, bars 1..4) are done before the pointers move
    S_IMAD_WIDE_U32_R   R6, R1, R4, R44, CTRL_WAIT(31, 6)   ; blk_ptr
    S_IMAD_WIDE_U32_I   R10, R46, 1, R6, CTRL_ALU(1)        ; ql_ptr
    S_IMAD_WIDE_U32_I   R12, R47, 1, R6, CTRL_ALU(1)        ; qh_ptr
    S_IMAD_WIDE_U32_I   R14, R48, 1, R6, CTRL_ALU(1)        ; sc_ptr
%ifdef SASS_SM120
    S_MOV_R             R8,  R50, CTRL_ALU(1)
    S_MOV_R             R9,  R51, CTRL_ALU(1)
    S_MOV_R             R22, R52, CTRL_ALU(1)
    S_MOV_R             R23, R53, CTRL_ALU(1)
    S_MOV_R             R3,  R49, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

%define Q6K_LDG_W_U16 D6_LM_LDG_U16
%define Q6K_LDG_W_S8 D6_LM_LDG_S8
%define Q6K_LDG_X XLDG_E
    EMIT_Q6K_DP4A_LOOP  R3, 1, q6am
%else
    ; emit_persistent_head admits exactly eight blocks. Keep the row bases
    ; fixed and fold each block stride into the load immediate.
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
%macro ROW_U16 5
    S_LDG_E_U16 %1, %2, (%3 + _weight * Q6K_BLOCK_BYTES), %4, %5
%endmacro
%macro ROW_S8 5
    S_LDG_E_S8 %1, %2, (%3 + _weight * Q6K_BLOCK_BYTES), %4, %5
%endmacro
%define Q6K_LDG_W_U16 ROW_U16
%define Q6K_LDG_W_S8 ROW_S8
    %assign _weight 0
    EMIT_Q6K_DP4A_LD_A PRED_PT
    %rep 8
        S_LDG_E R25, R50, (_weight*256),    CTRL_WR(3, 1)
        S_LDG_E R26, R50, (_weight*256+64), CTRL_WR(3, 1)
        S_LDG_E R27, R52, (_weight*64),     CTRL_WR(4, 1)
        S_LDG_E R37, R52, (_weight*64+16),  CTRL_WR(4, 2)
        %assign _weight _weight+1
        %if _weight & 1
            EMIT_Q6K_DP4A_LD_B PRED_PT
            EMIT_Q6K_DP4A_COMPUTE R16, R17, R18, R19, R20, R21, R24, 2
        %else
            %if _weight < 8
                EMIT_Q6K_DP4A_LD_A PRED_PT
            %endif
            EMIT_Q6K_DP4A_COMPUTE R30, R31, R32, R33, R34, R35, R36, 4
        %endif
    %endrep
%unmacro ROW_U16 5
%unmacro ROW_S8 5
%endif
%define Q6K_LDG_W_U16 S_LDG_E_U16
%define Q6K_LDG_W_S8 S_LDG_E_S8
%define Q6K_LDG_X S_LDG_E
%ifdef SASS_SM120
    S_NOP               CTRL_WAIT(2, 1)
%else
    ; Drain both ping-pong paths before reusing bar 1 for SHFL and 0 for S2R.
    S_NOP               CTRL_WAIT(31, 1)
%endif

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FSETP_R           CMP_GT, P2, R29, R54, CTRL_YLD(13)
    S_MOV_R             R54, R29, CTRL_ALU(1), PRED_P2
    S_MOV_R             R55, R1, CTRL_ALU(1), PRED_P2
    S_IADD3_R           R1, R1, R5, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am_row, PRED_P3, CTRL_ALU(5)
.q6am_rows_done:
    ; CTA winner (k_argmax_fast_p2's 4-warp merge)
    S_S2R               R16, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)     ; lane 0
    S_SHF_R_U32_I       R17, R16, 5, CTRL_WAIT(1, 6)
    S_SHL_I             R17, R17, 3, CTRL_ALU(6)            ; warp * 8
    S_STS_64            R17, 0, R54, CTRL_RD(RB120(2), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_ISETP_U32_I       CMP_EQ, P6, R16, 0, CTRL_YLD(13)    ; P6 = thread 0 (kept)
%ifndef SASS_SM120
    S_EXIT              PRED_NP6, CTRL_ALU(5)
%endif
    S_LDS_64            R10, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 8,  CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 16, CTRL_WR(2, 1)
    S_LDS_64            R18, RZ, 24, CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R18, R19
