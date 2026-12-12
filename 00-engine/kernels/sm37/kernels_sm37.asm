; ============================================================================
; kernels_sm37.asm - Kepler GK210 (SM37, Tesla K80) kernel pack
;
; Assembled by NASM with sass_sm37.inc. Zero nvcc. Zero ptxas.
; For now the pack holds only the smoke kernel; the inference kernels come later.
;
; Kernels (each 256-byte aligned in .rodata, as in the SM86 pack):
;   1. k_smoke   out[i] = i * 3 + base, i = ctaid.x * ntid.x + tid.x
;                A smoke kernel for a first run on a K80. Its instructions
;                and schedule bytes are those CUDA 11.4 ptxas emits for "smoke" in
;                tools/sass-toolchain/sm37_reference.ptx, and its bytes equal
;                tools/sass-toolchain/hello_sm37.sass (make test).
;
; Constant bank 0 on Kepler: c[0x0][0x28] = ntid.x, c[0x0][0x44] = the stack
; top that ptxas loads into R1, and kernel parameters from c[0x0][0x140].
; ============================================================================

bits 64

%include "sass_sm37.inc"

section .rodata align=256

global sass_kernels_start
global sass_kernels_end
global k_smoke

sass_kernels_start:

; ----------------------------------------------------------------------------
; k_smoke(u64 out, u32 base)    params: out at c[0x0][0x140], base at 0x148
; ----------------------------------------------------------------------------
k_smoke:
    K_MOV_C0             R1, 0x44, 0x30                 ; R1 = stack top
    K_S2R                R0, SR_CTAID_X, 0x04
    K_MOV32I             R4, 3, 0x23
    K_S2R                R3, SR_TID_X, 0x28
    K_IMAD_C0            R0, R0, 0x28, R3, 0x04         ; i = ctaid.x * ntid.x + tid.x
    K_MOV32I             R3, 4, 0x28
    K_ISCADD_CC_C0       R2, R0, 0x140, 2, 0x20         ; R2 = lo(out + 4 * i)
    K_IMAD_R_C0          R4, R0, R4, 0x148, 0x2b        ; R4 = i * 3 + base
    K_IMAD_U32_HI_X_R_C0 R3, R0, R3, 0x144, 0x28        ; R3 = hi(out + 4 * i)
    K_ST_E               R2, 0, R4, 0x04                ; out[i] = R4
    K_EXIT               0x2e
    K_END_KERNEL

; Further kernels follow, each after K_ALIGN 256.

sass_kernels_end:
    K_PACK_END
