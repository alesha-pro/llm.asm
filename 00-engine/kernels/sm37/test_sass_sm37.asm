; test_sass_sm37.asm - every sass_sm37.inc macro, with edge-case operands.
; test_sass_sm37.sass lists the same code in the toolchain's text format;
; test_kernels_sm37.py requires the two to give identical bytes.

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_test_a
global k_test_b
global k_test_c

sass_kernels_start:

k_test_a:                                           ; group 0 starts here
    K_MOV_C0             R0, 0x0, 0x20
    K_MOV_C0             R254, 0x7ffc, 0xff, PRED_P0
    K_MOV32I             RZ, 0xffffffff, 0x00, PRED_NP6
    K_MOV32I             R7, -2, 0x01
    K_S2R                R8, SR_LANEID, 0x10
    K_S2R                R9, SR_TID_Z, 0x11, PRED_NP3
    K_S2R                R10, SR_CTAID_Y, 0x12
.mid:                                               ; group 1: a group address
    K_IMAD_C0            R11, R12, 0x140, R13, 0x2c, PRED_P6
    K_IMAD_R_C0          R14, R15, R16, 0x8, 0x2d
.inner:                                             ; mid-group: the instruction itself
    K_IMAD_U32_HI_X_R_C0 R17, R18, R19, 0x14c, 0x2e, PRED_NP0
    K_ISCADD_CC_C0       R20, R21, 0x150, 0, 0x2f
    K_ISCADD_CC_C0       R22, R23, 0x154, 31, 0x30
    K_ST_E               R24, 0x10, R25, 0x31
    K_ST_E               R26, -4, R27, 0x32, PRED_P1
    K_BRA                .mid, 0x33                  ; backward, to a group address
    K_BRA                .inner, 0x34, PRED_NP2       ; backward, mid-group
    K_BRA                .fwd, 0x35, PRED_P4          ; forward, to a later group
    K_NOP                0x36
    K_EXIT               0x37, PRED_NP5
    K_EXIT               0x38
    K_NOP                0x39
.fwd:                                               ; group 3
    K_EXIT               0x3a
    K_END_KERNEL                                    ; slot 1: BRA to itself

    K_ALIGN 256                                     ; already aligned: no padding
k_test_b:
    K_MOV_C0             R1, 0x44, 0x30
    K_EXIT               0x2e
    K_MOV_C0             R2, 0x48, 0x30
    K_MOV_C0             R3, 0x4c, 0x30
    K_MOV_C0             R4, 0x50, 0x30
    K_MOV_C0             R5, 0x54, 0x30
    K_MOV_C0             R6, 0x58, 0x30
    K_END_KERNEL                                    ; slot 0: BRA to the group address

    K_ALIGN 256                                     ; two NOP groups
k_test_c:
    K_EXIT               0x2e
    K_END_KERNEL

sass_kernels_end:
    K_PACK_END
