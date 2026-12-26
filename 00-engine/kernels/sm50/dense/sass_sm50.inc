%ifndef SASS_SM50_INC
%define SASS_SM50_INC
; ============================================================================
; sass_sm50.inc - NASM macros for NVIDIA Maxwell GM107 (SM50, Quadro K2200)
;                 64-bit SASS instructions in 32-byte bundles.
;
; Each 32-byte bundle = 1x64-bit sched control word + 3x64-bit instructions.
; Control word = s0 | (s1 << 21) | (s2 << 42), where each 21-bit sched is:
;   stall[3:0] | (noyield<<4) | (wr<<5) | (rd<<8) | (wait<<11) | (reuse<<17)
; ============================================================================

; --- Registers R0..R254, RZ ---
%assign M_I 0
%rep 255
%xdefine R%[M_I] M_I
%assign M_I M_I+1
%endrep
%define RZ 255

; --- Predicates and guards ---
%define P0 0
%define P1 1
%define P2 2
%define P3 3
%define P4 4
%define P5 5
%define P6 6
%define PT 7
%define PRED_P0  0
%define PRED_P1  1
%define PRED_P2  2
%define PRED_P3  3
%define PRED_P4  4
%define PRED_P5  5
%define PRED_P6  6
%define PRED_PT  7
%define PRED_NP0 8
%define PRED_NP1 9
%define PRED_NP2 10
%define PRED_NP3 11
%define PRED_NP4 12
%define PRED_NP5 13
%define PRED_NP6 14
%define PRED_NPT 15

; --- Special registers for S2R ---
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; --- Schedule helper: default no-yield=1, wr=7, rd=7, wait=0, reuse=0 ---
%define M_SCHED(stall, wr, rd, wait) (((stall) & 15) | (1 << 4) | (((wr) & 7) << 5) | (((rd) & 7) << 8) | (((wait) & 63) << 11))
%define M_S_DEF   0x0007f1          ; stall=1, noyield=1, wr=7, rd=7
%define M_S_EXIT  0x0007ff          ; stall=15, noyield=1, wr=7, rd=7

; --- Field encoders ---
%define M_D(r)      ((r) & 255)
%define M_A(r)      (((r) & 255) << 8)
%define M_GUARD(p)  (((p) & 15) << 16)
%define M_B(r)      (((r) & 255) << 20)
%define M_C(r)      (((r) & 255) << 39)
%define M_P(p)      (((p) & 7) << 3)
%define M_Q(p)      ((p) & 7)
%define M_R(p)      (((p) & 15) << 39)
%define M_Z(p)      (((p) & 7) << 48)
%define M_C0(off)   ((((off) >> 2) & 0x3fff) << 20)
%define M_I20(v)    ((((v) & 0x7ffff) << 20) | ((((v) >> 19) & 1) << 56))
%define M_I16(v)    (((v) & 0xffff) << 20)
%define M_FIMM(v)   (((((v) >> 12) & 0x7ffff) << 20) | ((((v) >> 31) & 1) << 56))
%define M_OFF24(v)  (((v) & 0xffffff) << 20)
%define M_U32(v)    (((v) & 0xffffffff) << 20)
%define M_U5(v)     (((v) & 31) << 20)
%define M_SHAMT(v)  (((v) & 31) << 39)
%define M_SHFLW(v)  (((v) & 31) << 20)
%define M_SHFLM(v)  (((v) & 31) << 34)

%define M_NOP_WORD  0x50b0000000070f00

; --- Bundle state ---
%assign M_GRP  0
%assign M_SLOT 0
%assign M_S0   0
%assign M_S1   0
%assign M_S2   0

%macro M_EMIT 2
    %if M_SLOT == 0
        dq M_CTRL_%[M_GRP]
        %assign M_S0 (%2) & 0x1fffff
        dq (%1)
        %assign M_SLOT 1
    %elif M_SLOT == 1
        %assign M_S1 (%2) & 0x1fffff
        dq (%1)
        %assign M_SLOT 2
    %else
        %assign M_S2 (%2) & 0x1fffff
        dq (%1)
        M_CTRL_%[M_GRP] equ (M_S0 | (M_S1 << 21) | (M_S2 << 42))
        %assign M_GRP  M_GRP + 1
        %assign M_SLOT 0
    %endif
%endmacro

%macro M_ALIGN 1
    %if M_SLOT != 0
        %error "sm50: M_ALIGN inside an incomplete 32-byte bundle"
    %endif
    %assign _pad_rem ((%1) - (($ - $$) % (%1))) % (%1)
    %rep (_pad_rem / 32)
        M_NOP 0x0007f0
        M_NOP 0x0007f0
        M_NOP 0x0007f0
    %endrep
%endmacro

; End kernel with BRA to self (inside current or new bundle) and pad to 32 bytes.
%macro M_END_KERNEL 0
%%self_bra:
    M_BRA %%self_bra, M_S_EXIT
%rep 2
    %if M_SLOT != 0
        M_EMIT M_NOP_WORD, 0x0007f0
    %endif
%endrep
%endmacro

; --- Instruction macros (optional final arg = guard, default PRED_PT) ---
%macro M_NOP 1-2 PRED_PT
    M_EMIT (0x50b0000000000f00 | M_GUARD(%2)), (%1)
%endmacro

%macro M_EXIT 1-2 PRED_PT
    M_EMIT (0xe30000000000000f | M_GUARD(%2)), (%1)
%endmacro

%macro M_BRA 2-3 PRED_PT
    M_EMIT (0xe24000000000000f | M_GUARD(%3) | M_OFF24((%1) - ($ + 8))), (%2)
%endmacro

%macro M_BAR_SYNC 2-3 PRED_PT
    M_EMIT (0xf0a81b8000000000 | M_GUARD(%3) | M_U5(%1)), (%2)
%endmacro

%macro M_MEMBAR_CTA 1-2 PRED_PT
    M_EMIT (0xef98000000000000 | M_GUARD(%2)), (%1)
%endmacro

%macro M_S2R 3-4 PRED_PT
    M_EMIT (0xf0c8000000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV 3-4 PRED_PT
    M_EMIT (0x5c98078000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV_C0 3-4 PRED_PT
    M_EMIT (0x4c98078000000000 | M_GUARD(%4) | M_C0(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MOV32I 3-4 PRED_PT
    M_EMIT (0x010000000000f000 | M_GUARD(%4) | M_U32(%2) | M_D(%1)), (%3)
%endmacro

%macro M_SEL 5-6 PRED_PT
    M_EMIT (0x5ca0000000000000 | M_GUARD(%6) | M_R(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_SEL_C0 5-6 PRED_PT
    M_EMIT (0x4ca0000000000000 | M_GUARD(%6) | M_R(%4) | M_C0(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

; --- Integer ALU ---
%macro M_IADD 4-5 PRED_PT
    M_EMIT (0x5c10000000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_I 4-5 PRED_PT
    M_EMIT (0x3810000000000000 | M_GUARD(%5) | M_I20(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_C0 4-5 PRED_PT
    M_EMIT (0x4c10000000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_CC 4-5 PRED_PT
    M_EMIT (0x5c10800000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_CC_C0 4-5 PRED_PT
    M_EMIT (0x4c10800000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_X 4-5 PRED_PT
    M_EMIT (0x5c10080000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_IADD_X_C0 4-5 PRED_PT
    M_EMIT (0x4c10080000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_ISCADD_C0 5-6 PRED_PT
    M_EMIT (0x4c18000000000000 | M_GUARD(%6) | M_SHAMT(%4) | M_C0(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_ISCADD_CC_C0 5-6 PRED_PT
    M_EMIT (0x4c18800000000000 | M_GUARD(%6) | M_SHAMT(%4) | M_C0(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_SHL 4-5 PRED_PT
    M_EMIT (0x3848000000000000 | M_GUARD(%5) | M_U5(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_SHR_U32 4-5 PRED_PT
    M_EMIT (0x3828000000000000 | M_GUARD(%5) | M_U5(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_SHR_S32 4-5 PRED_PT
    M_EMIT (0x3829000000000000 | M_GUARD(%5) | M_U5(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_AND 4-5 PRED_PT
    M_EMIT (0x5c47000000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_AND_I 4-5 PRED_PT
    M_EMIT (0x3847000000000000 | M_GUARD(%5) | M_I20(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_OR 4-5 PRED_PT
    M_EMIT (0x5c47020000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_OR_I 4-5 PRED_PT
    M_EMIT (0x3847020000000000 | M_GUARD(%5) | M_I20(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_XOR 4-5 PRED_PT
    M_EMIT (0x5c47040000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LOP_XOR_I 4-5 PRED_PT
    M_EMIT (0x3847040000000000 | M_GUARD(%5) | M_I20(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

; --- XMAD ---
%macro M_XMAD 5-6 PRED_PT
    M_EMIT (0x5b00000000000000 | M_GUARD(%6) | M_C(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_C0 5-6 PRED_PT
    M_EMIT (0x5100000000000000 | M_GUARD(%6) | M_C(%3) | M_C0(%4) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_PSL 5-6 PRED_PT
    M_EMIT (0x3600001000000000 | M_GUARD(%6) | M_C(%4) | M_I16(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_PSL_AH1 5-6 PRED_PT
    M_EMIT (0x3620001000000000 | M_GUARD(%6) | M_C(%4) | M_I16(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_MRG 5-6 PRED_PT
    M_EMIT (0x5b10000000000000 | M_GUARD(%6) | M_C(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_XMAD_PSL_CBCC 5-6 PRED_PT
    M_EMIT (0x5b30001800000000 | M_GUARD(%6) | M_C(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

; --- Predicates ---
%macro M_ISETP_GE_U32_AND 6-7 PRED_PT
    M_EMIT (0x5b6c000000000000 | M_GUARD(%7) | M_R(%5) | M_B(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_GE_U32_AND_C0 6-7 PRED_PT
    M_EMIT (0x4b6c000000000000 | M_GUARD(%7) | M_R(%5) | M_C0(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_GE_AND_I 6-7 PRED_PT
    M_EMIT (0x366d000000000000 | M_GUARD(%7) | M_R(%5) | M_I20(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_LT_AND 6-7 PRED_PT
    M_EMIT (0x5b63000000000000 | M_GUARD(%7) | M_R(%5) | M_B(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_LT_AND_I 6-7 PRED_PT
    M_EMIT (0x3663000000000000 | M_GUARD(%7) | M_R(%5) | M_I20(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_EQ_AND 6-7 PRED_PT
    M_EMIT (0x5b65000000000000 | M_GUARD(%7) | M_R(%5) | M_B(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_ISETP_EQ_AND_I 6-7 PRED_PT
    M_EMIT (0x3665000000000000 | M_GUARD(%7) | M_R(%5) | M_I20(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_FSETP_GT_AND 6-7 PRED_PT
    M_EMIT (0x5bb4000000000000 | M_GUARD(%7) | M_R(%5) | M_B(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

%macro M_FSETP_GT_AND_C0 6-7 PRED_PT
    M_EMIT (0x4bb4000000000000 | M_GUARD(%7) | M_R(%5) | M_C0(%4) | M_A(%3) | M_P(%1) | M_Q(%2)), (%6)
%endmacro

; --- FP32 & MUFU ---
%macro M_FADD 4-5 PRED_PT
    M_EMIT (0x5c58000000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FADD_FIMM 4-5 PRED_PT
    M_EMIT (0x3858000000000000 | M_GUARD(%5) | M_FIMM(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FADD_C0 4-5 PRED_PT
    M_EMIT (0x4c58000000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FMUL 4-5 PRED_PT
    M_EMIT (0x5c68000000000000 | M_GUARD(%5) | M_B(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FMUL_FIMM 4-5 PRED_PT
    M_EMIT (0x3868000000000000 | M_GUARD(%5) | M_FIMM(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FMUL_C0 4-5 PRED_PT
    M_EMIT (0x4c68000000000000 | M_GUARD(%5) | M_C0(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_FFMA 5-6 PRED_PT
    M_EMIT (0x5980000000000000 | M_GUARD(%6) | M_C(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_FFMA_C0 5-6 PRED_PT
    M_EMIT (0x5180000000000000 | M_GUARD(%6) | M_C(%3) | M_C0(%4) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_FMNMX 5-6 PRED_PT
    M_EMIT (0x5c60000000000000 | M_GUARD(%6) | M_R(%4) | M_B(%3) | M_A(%2) | M_D(%1)), (%5)
%endmacro

%macro M_I2F_S32 3-4 PRED_PT
    M_EMIT (0x5cb8000000002a00 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_F2F_F16 3-4 PRED_PT
    M_EMIT (0x5ca8000000000600 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_F2I_S32 3-4 PRED_PT
    M_EMIT (0x5cb0000000002a00 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_RRO_SINCOS 3-4 PRED_PT
    M_EMIT (0x5c90000000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_RRO_EX2 3-4 PRED_PT
    M_EMIT (0x5c90008000000000 | M_GUARD(%4) | M_B(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MUFU_COS 3-4 PRED_PT
    M_EMIT (0x5080000000000000 | M_GUARD(%4) | M_A(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MUFU_SIN 3-4 PRED_PT
    M_EMIT (0x5080000000100000 | M_GUARD(%4) | M_A(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MUFU_EX2 3-4 PRED_PT
    M_EMIT (0x5080000000200000 | M_GUARD(%4) | M_A(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MUFU_RCP 3-4 PRED_PT
    M_EMIT (0x5080000000400000 | M_GUARD(%4) | M_A(%2) | M_D(%1)), (%3)
%endmacro

%macro M_MUFU_RSQ 3-4 PRED_PT
    M_EMIT (0x5080000000500000 | M_GUARD(%4) | M_A(%2) | M_D(%1)), (%3)
%endmacro

; --- Memory & Warp Shuffle ---
%macro M_LDG_S8 4-5 PRED_PT
    M_EMIT (0xeed1200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LDG_U16 4-5 PRED_PT
    M_EMIT (0xeed2200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LDG_32 4-5 PRED_PT
    M_EMIT (0xeed4200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LDG_64 4-5 PRED_PT
    M_EMIT (0xeed5200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_LDG_128 4-5 PRED_PT
    M_EMIT (0xeed6200000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_STG_32 4-5 PRED_PT
    M_EMIT (0xeedc200000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%macro M_STG_64 4-5 PRED_PT
    M_EMIT (0xeedd200000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%macro M_STG_128 4-5 PRED_PT
    M_EMIT (0xeede200000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%macro M_LDS_32 4-5 PRED_PT
    M_EMIT (0xef4c100000000000 | M_GUARD(%5) | M_OFF24(%3) | M_A(%2) | M_D(%1)), (%4)
%endmacro

%macro M_STS_32 4-5 PRED_PT
    M_EMIT (0xef5c000000000000 | M_GUARD(%5) | M_OFF24(%2) | M_A(%1) | M_D(%3)), (%4)
%endmacro

%macro M_SHFL_IDX 6-7 PRED_PT
    M_EMIT (0xef17000020000000 | M_GUARD(%7) | M_Z(%1) | M_SHFLM(%5) | M_B(%4) | M_A(%3) | M_D(%2)), (%6)
%endmacro

%macro M_SHFL_DOWN 6-7 PRED_PT
    M_EMIT (0xef170000b0000000 | M_GUARD(%7) | M_Z(%1) | M_SHFLM(%5) | M_SHFLW(%4) | M_A(%3) | M_D(%2)), (%6)
%endmacro

%macro M_SHFL_BFLY 6-7 PRED_PT
    M_EMIT (0xef170000f0000000 | M_GUARD(%7) | M_Z(%1) | M_SHFLM(%5) | M_SHFLW(%4) | M_A(%3) | M_D(%2)), (%6)
%endmacro

%endif
