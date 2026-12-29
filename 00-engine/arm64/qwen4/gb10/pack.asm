; SM120 Qwen4 backbone kernel pack: 15 kernels in the shared GB10 ABI.
; Wrapper is assembled from the qwen35-moe directory so the upstream
; kernels.asm and its includes resolve unchanged.
%include "kernels.asm"

section .rodata align=256

; The six IQ matvec IDs share one warp-per-row kernel. With slot3 zero the
; warp computes one row of a single matrix from slot0. Otherwise the linear
; row splits into an expert rank (slot7 shift) and an expert row (slot6 mask),
; so eight selected experts run in one launch on the original packed bytes.
%macro GB_PACK_IQ 2
    KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R58,SR_TID_X
    S_SHF_R_U32_I R58,R58,5,ALU      ; warp within CTA
    S_IMAD_I R1,R1,4,R58,ALU         ; linear row = 4*CTA + warp
    S_MOV_R R58,R1,ALU
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    PTR R38,11
    ARG32 R12,4
    ARG32 R13,5
    ARG32 R14,6
    ARG32 R15,7
    ARG32 R16,8
    ADDR R8,R8,R58,4                 ; Y + linear_row*4
    S_LOP3_R R17,R10,R11,LOP3_OR,ALU
    S_ISETP_U32_I CMP_EQ,P0,R17,0,CTRL_YLD(13)
    S_BRA %%single,PRED_P0
    S_SHF_R_U32_R R17,R58,R15,ALU    ; rank = linear_row >> shift
    S_IADD3_I R18,R14,-1,RZ,ALU      ; M-1
    S_LOP3_R R2,R58,R18,LOP3_AND,ALU ; row within rank
    ADDR R10,R10,R17,8               ; table + rank*8
    S_LDG_E_64 R4,R10,0,CTRL_WR(0,1) ; W = table[rank]
    S_IMAD_R R18,R17,R16,RZ,ALU      ; rank*input_stride
    S_IMAD_I R18,R0,8,R18,ALU        ; + lane*8 elements
    ADDR R6,R6,R18,4
    S_NOP CTRL_WAIT(1,6)
    S_BRA %%row_ready
%%single:
    S_MOV_R R2,R58,ALU
    S_IMAD_I R18,R0,8,RZ,ALU
    ADDR R6,R6,R18,4
%%row_ready:
    S_IMAD_WIDE_U32_R R4,R2,R13,R4,ALU ; W + row*row_bytes
    S_MOV_I R19,0,ALU
    S_MOV_I R20,0,ALU
    %define GROUPS 8
%%block:
    IQ_DOT %2,0
    S_IADD3_I R19,R19,GROUPS*32,RZ,ALU
    S_MOV_I R32,1,ALU
    ADDR R4,R4,R32,PACK_SIZE
    ADDR R6,R6,R32,GROUPS*128
    S_ISETP_U32_R CMP_LT,P0,R19,R12,CTRL_YLD(13)
    S_BRA %%block,PRED_P0
    REDUCE R20,R21,S_FADD_R
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    PUT R8,0,R20
    FINISH
%endmacro

GB_PACK_IQ k_gemv_iq2xxs,16
GB_PACK_IQ k_gemv_iq2xs,17
GB_PACK_IQ k_gemv_iq3xxs,18
GB_PACK_IQ k_gemv_iq3s,21
GB_PACK_IQ k_gemv_iq2s,22
GB_PACK_IQ k_gemv_iq1m,29

KERNEL_ALIGN
global gb_pack_end
gb_pack_end:
