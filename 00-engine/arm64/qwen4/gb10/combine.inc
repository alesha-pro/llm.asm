; ID6 k_gb_combine: 64x128 CTA/thread grid, one residual element per thread.
; c0 args: +0x160 res f32[4][2048] (in place), +0x168 out f32[2048] mixer or
; f32[8][2048] FFN, +0x170 rawinj f32[4], +0x178 weights f32[8] or NULL mixer,
; +0x180 shared f32[2048] or NULL, +0x188 shared_gate_dot f32[1] or NULL.
%ifdef GB_RESIDENT
; GB_COMBINE_BODY tile=0 is ID6 (CTAID_X); tile=1 is ID28 with grid X*8,
; token T=CTAID_X&7 and original CTA CTAID_X>>3.
%macro GB_COMBINE_BODY 1
    SPECIAL             R0, SR_TID_X
    SPECIAL             R1, SR_CTAID_X
%if %1
    S_LOP3_I            R61, R1, 7, LOP3_AND, CTRL_ALU(6) ; token T
    S_SHF_R_U32_I       R1, R1, 3, CTRL_ALU(6)             ; original CTA
%endif
    PTR                 R4, 0
    PTR                 R6, 1
    PTR                 R8, 2
    PTR                 R10, 3
    PTR                 R12, 4
    PTR                 R14, 5
%if %1
    ; Residual token stride 0x8000, arena pointers 0x80000. R10 stays
    ; NULL for the mixer branch test and adjusts in the FFN branch only.
    S_IMAD_WIDE_U32_I   R4, R61, 0x8000, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R61, 0x80000, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R61, 0x80000, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R61, 0x80000, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R61, 0x80000, R14, CTRL_ALU(6)
%endif

    S_IMAD_I            R2, R1, 128, R0, CTRL_ALU(6)  ; i = cta*128+tid
    S_LOP3_I            R3, R2, 2047, LOP3_AND, CTRL_ALU(6) ; x = i & 2047
    S_SHF_R_U32_I       R16, R2, 11, CTRL_ALU(6)      ; stream = i >> 11
    S_IMAD_WIDE_U32_I   R4, R2, 4, R4, CTRL_ALU(6)    ; res + i*4
    S_IMAD_WIDE_U32_I   R6, R3, 4, R6, CTRL_ALU(6)    ; out + x*4
    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(6)   ; inj + stream*4
    S_IMAD_WIDE_U32_I   R12, R3, 4, R12, CTRL_ALU(6)  ; shared + x*4

    S_LDG_E             R18, R8, 0, CTRL_WR(3, 1)     ; rawinj[stream]
    GB_EXP_CONSTANTS
    S_FMUL_I            R18, R18, 0x3e800000, CTRL_WAIT(8, 6) ; * 0.25
    GB_SIGMOID_EXP
    GB_DIV_REFINED      R28, R29, R32, R30, R31, R49, 2
    S_FMUL_I            R33, R32, 0x40000000, CTRL_ALU(6) ; w = 2*sigmoid

    S_LOP3_R            R17, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .Lcombine_ffn, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R58, R4, 0, CTRL_WR(4, 1)     ; res
    S_LDG_E             R59, R6, 0, CTRL_WR(4, 1)     ; out
    S_NOP               CTRL_WAIT(16, 6)
    S_FFMA_R            R58, R59, R33, R58, CTRL_ALU(6)
    S_STG_E             R4, 0, R58, CTRL_ALU(6)
    FINISH

.Lcombine_ffn:
%if %1
    S_IMAD_WIDE_U32_I   R10, R61, 0x80000, R10, CTRL_ALU(6)
%endif
    S_LDG_E             R18, R14, 0, CTRL_WR(3, 1)    ; *shared_gate_dot
    S_NOP               CTRL_WAIT(8, 6)
    GB_SIGMOID_EXP
    GB_DIV_REFINED      R28, R29, R32, R30, R31, R49, 2

    S_LDG_E             R58, R4, 0, CTRL_WR(4, 1)     ; res
    S_LDG_E             R59, R12, 0, CTRL_WR(4, 1)    ; shared[x]
    S_LDG_E             R18, R10, 0, CTRL_WR(4, 1)    ; weights[0]
    S_LDG_E             R19, R10, 4, CTRL_WR(4, 1)    ; weights[1]
    S_LDG_E             R34, R10, 8, CTRL_WR(4, 1)    ; weights[2]
    S_LDG_E             R35, R10, 12, CTRL_WR(4, 1)   ; weights[3]
    S_LDG_E             R36, R10, 16, CTRL_WR(4, 1)   ; weights[4]
    S_LDG_E             R37, R10, 20, CTRL_WR(4, 1)   ; weights[5]
    S_LDG_E             R38, R10, 24, CTRL_WR(4, 1)   ; weights[6]
    S_LDG_E             R39, R10, 28, CTRL_WR(4, 1)   ; weights[7]
    S_LDG_E             R50, R6, 0, CTRL_WR(4, 1)     ; out[0]
    S_LDG_E             R51, R6, 8192, CTRL_WR(4, 1)  ; out[1]
    S_LDG_E             R52, R6, 16384, CTRL_WR(4, 1) ; out[2]
    S_LDG_E             R53, R6, 24576, CTRL_WR(4, 1) ; out[3]
    S_LDG_E             R54, R6, 32768, CTRL_WR(4, 1) ; out[4]
    S_LDG_E             R55, R6, 40960, CTRL_WR(4, 1) ; out[5]
    S_LDG_E             R56, R6, 49152, CTRL_WR(4, 1) ; out[6]
    S_LDG_E             R57, R6, 57344, CTRL_WR(4, 1) ; out[7]
    S_NOP               CTRL_WAIT(16, 6)

    S_MOV_I             R60, F32_ZERO, CTRL_ALU(6)
    S_FFMA_R            R60, R50, R18, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R51, R19, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R52, R34, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R53, R35, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R54, R36, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R55, R37, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R56, R38, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R57, R39, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R59, R32, R60, CTRL_ALU(6)
    S_FFMA_R            R58, R60, R33, R58, CTRL_ALU(6)
    S_STG_E             R4, 0, R58, CTRL_ALU(6)
    FINISH
%endmacro

KERNEL k_gb_combine
    GB_COMBINE_BODY 0
KERNEL k_gb_combine_tile
    GB_COMBINE_BODY 1
%endif
