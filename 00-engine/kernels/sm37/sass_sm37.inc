%ifndef SASS_SM37_INC
%define SASS_SM37_INC
; ============================================================================
; sass_sm37.inc - NASM macros that encode NVIDIA Kepler GK210 (SM37, Tesla K80)
;                 SASS machine code.
;
; Kepler code is a series of 64-byte groups: one control word, then seven
; 64-bit instructions. The control word holds one schedule byte for each of
; the seven (bits 2+8k for instruction k), with bits 1:0 = 00 and
; bits 63:58 = 000010. Every instruction macro takes its schedule byte, and
; K_EMIT places the control word: its value is defined by an EQU once the
; group's seventh instruction is in, and NASM resolves the forward reference.
;
; A label placed where a group starts names the group's address, its control
; word. ptxas branches to a group's first instruction the same way.
;
; The encodings are the forms of tools/sass-toolchain/kepler.py, which are
; checked against CUDA 11.4 nvdisasm -b SM37. `make -C kernels/sm37 test`
; checks these macros against kepler.py, and `make verify-sass
; TARGET=nvidia-gk210 NVDISASM=...` checks the pack against nvdisasm.
;
; The meaning of the schedule bits is not established (see the toolchain
; README), so schedules are copied from ptxas output for equivalent code.
; ============================================================================

; --- Registers R0..R254, RZ ---
%assign K_I 0
%rep 255
%xdefine R%[K_I] K_I
%assign K_I K_I+1
%endrep
%define RZ 255

; --- Predicates and guards ---
; A guard is a predicate number (0..6, PT = 7), plus 8 to negate it.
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

; --- Special registers for S2R ---
%define SR_LANEID  0x00
%define SR_TID_X   0x21
%define SR_TID_Y   0x22
%define SR_TID_Z   0x23
%define SR_CTAID_X 0x25
%define SR_CTAID_Y 0x26
%define SR_CTAID_Z 0x27

; --- Field encoders ---
%define K_GUARD(p)  (((p) & 15) << 18)
%define K_D(r)      (((r) & 255) << 2)
%define K_A(r)      (((r) & 255) << 10)
%define K_C(r)      (((r) & 255) << 42)
; c[0x0][off]: signed 14-bit word index at bit 23, bank (0) at bit 37.
%define K_C0(off)   ((((off) >> 2) & 0x3fff) << 23)
%define K_IMM32(v)  (((v) & 0xffffffff) << 23)

%define K_CONTROL_TAG 0x0800000000000000
%define K_NOP_WORD    0x85800000001c3c02

; --- Operand checks: a bad operand stops the build ---
%macro K_CHECK_REG 1
%if (%1) < 0 || (%1) > 255
    %error "sm37: register out of range"
%endif
%endmacro

%macro K_CHECK_GUARD 1
%if (%1) < 0 || (%1) > 15
    %error "sm37: guard out of range (0..15)"
%endif
%endmacro

%macro K_CHECK_C0 1
%if ((%1) & 3) || (%1) < 0 || (%1) > 0x7ffc
    %error "sm37: c[0x0] offset must be 4-byte aligned, 0..0x7ffc (a signed 14-bit word index)"
%endif
%endmacro

; ============================================================================
; Groups and control words
; ============================================================================

%assign K_SLOT  0          ; position of the next instruction in its group, 0..6
%assign K_GROUP 0          ; number of the current group, for its EQU name

; K_EMIT word, sched - one instruction and its schedule byte
%macro K_EMIT 2
%if (%2) < 0 || (%2) > 255
    %error "sm37: schedule byte out of range (0..255)"
%endif
%if K_SLOT == 0
    dq ..@k37_ctrl_%[K_GROUP]
    %assign K_CTRL K_CONTROL_TAG
%endif
    dq (%1)
%assign K_CTRL K_CTRL | (((%2) & 255) << (2 + 8 * K_SLOT))
%assign K_SLOT K_SLOT + 1
%if K_SLOT == 7
..@k37_ctrl_%[K_GROUP] equ K_CTRL
    %assign K_GROUP K_GROUP + 1
    %assign K_SLOT 0
%endif
%endmacro

; K_FILL_GROUP - NOPs (schedule 0x00) to the end of the current group
%macro K_FILL_GROUP 0
%if K_SLOT
    %rep 7 - K_SLOT
    K_NOP 0x00
    %endrep
%endif
%endmacro

; K_ALIGN n - close the group, then whole NOP groups up to an n-byte boundary
; of the section. The padding decodes as code, so a pack stays one image.
%macro K_ALIGN 1
    K_FILL_GROUP
    times ((((%1) - (($ - $$) % (%1))) % (%1)) / 64) dq K_CONTROL_TAG, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD, K_NOP_WORD
%endmacro

; K_PACK_END - fails the build if a group was left open
%macro K_PACK_END 0
%if K_SLOT
    %error "sm37: a group is still open; end each kernel with K_END_KERNEL"
%endif
%endmacro

; ============================================================================
; Control flow
; ============================================================================

; K_NOP sched
%macro K_NOP 1
    K_EMIT K_NOP_WORD, %1
%endmacro

; K_EXIT sched [, guard]
%macro K_EXIT 1-2 PRED_PT
    K_CHECK_GUARD %2
    K_EMIT (0x180000000000003c | K_GUARD(%2)), %1
%endmacro

; K_BRA target, sched [, guard] - 24-bit byte displacement from the next instruction
%macro K_BRA 2-3 PRED_PT
    K_CHECK_GUARD %3
    K_EMIT (0x120000000000003c | K_GUARD(%3) | ((((%1) - ($ + 8)) & 0xffffff) << 23)), %2
%endmacro

; K_END_KERNEL - BRA to itself, as ptxas ends a kernel, and NOPs to the end of
; the group. At a group's start the label is the group's address.
%macro K_END_KERNEL 0
%%self:
    K_BRA %%self, 0x00
    K_FILL_GROUP
%endmacro

; ============================================================================
; Moves and special registers
; ============================================================================

; K_MOV_C0 Rd, off, sched [, guard] - MOV Rd, c[0x0][off]
%macro K_MOV_C0 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_C0 %2
    K_CHECK_GUARD %4
    K_EMIT (0x64c03c0000000002 | K_GUARD(%4) | K_D(%1) | K_C0(%2)), %3
%endmacro

; K_MOV32I Rd, imm32, sched [, guard]
%macro K_MOV32I 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_GUARD %4
    K_EMIT (0x740000000003c002 | K_GUARD(%4) | K_D(%1) | K_IMM32(%2)), %3
%endmacro

; K_S2R Rd, SR_*, sched [, guard]
%macro K_S2R 3-4 PRED_PT
    K_CHECK_REG %1
    K_CHECK_GUARD %4
    K_EMIT (0x8640000000000002 | K_GUARD(%4) | K_D(%1) | (((%2) & 255) << 23)), %3
%endmacro

; ============================================================================
; Integer arithmetic
; ============================================================================

; K_IMAD_C0 Rd, Ra, off, Rc, sched [, guard] - IMAD Rd, Ra, c[0x0][off], Rc
%macro K_IMAD_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_C0 %3
    K_CHECK_REG %4
    K_CHECK_GUARD %6
    K_EMIT (0x5108000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C0(%3) | K_C(%4)), %5
%endmacro

; K_IMAD_R_C0 Rd, Ra, Rb, off, sched [, guard] - IMAD Rd, Ra, Rb, c[0x0][off]
%macro K_IMAD_R_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_GUARD %6
    K_EMIT (0x9108000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C(%3) | K_C0(%4)), %5
%endmacro

; K_IMAD_U32_HI_X_R_C0 Rd, Ra, Rb, off, sched [, guard]
;   IMAD.U32.U32.HI.X Rd, Ra, Rb, c[0x0][off]: high half of a 64-bit address,
;   with the carry from a preceding .CC instruction.
%macro K_IMAD_U32_HI_X_R_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_REG %3
    K_CHECK_C0 %4
    K_CHECK_GUARD %6
    K_EMIT (0x9210000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C(%3) | K_C0(%4)), %5
%endmacro

; K_ISCADD_CC_C0 Rd, Ra, off, shift, sched [, guard]
;   ISCADD Rd.CC, Ra, c[0x0][off], shift: Rd = (Ra << shift) + c, setting the carry.
%macro K_ISCADD_CC_C0 5-6 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %2
    K_CHECK_C0 %3
    K_CHECK_GUARD %6
%if (%4) < 0 || (%4) > 31
    %error "sm37: ISCADD shift out of range (0..31)"
%endif
    K_EMIT (0x60c4000000000002 | K_GUARD(%6) | K_D(%1) | K_A(%2) | K_C0(%3) | (((%4) & 31) << 42)), %5
%endmacro

; ============================================================================
; Memory
; ============================================================================

; K_ST_E Ra, off, Rs, sched [, guard] - ST.E [Ra+off], Rs (32-bit, 64-bit address in Ra:Ra+1)
%macro K_ST_E 4-5 PRED_PT
    K_CHECK_REG %1
    K_CHECK_REG %3
    K_CHECK_GUARD %5
    K_EMIT (0xe480000000000000 | K_GUARD(%5) | K_A(%1) | K_IMM32(%2) | K_D(%3)), %4
%endmacro

%endif
