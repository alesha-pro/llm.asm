/* Static AArch64 parity harness for 00-engine/arm64/qwen4 GB10 gb_gemv.
 * Input cases in gb10_cases.inc: .word layer, slot, type, K, rows (99 ends).
 * Runs q4_gemv and two gb_gemv calls on each 64-row slice, writes
 * 3*N f32 values per case to stdout, then checks invalid arguments fail.
 * Finally compares gb_experts for all 40 layers slots 7,8,9 against eight
 * individual q4_mm/gb_gemv runs, checks invalid expert ID 256 fails, and
 * writes a 32-byte summary record to stdout.
 */
.equ N, 64

.bss
.balign 64
xvec: .skip 32768
dst: .skip N * 4 * 3
neg: .skip 16
.balign 64
gdst: .skip 65536
refdst: .skip 65536

.section .rodata
.balign 4
cases:
.include "gb10_cases.inc"
.balign 4
selected:
    .word 0, 7, 31, 73, 128, 163, 211, 255
bad_ids:
    .word 0, 1, 2, 3, 4, 5, 6, 256
summary:
    .word 0x47425831            /* magic */
    .word 40                    /* layers */
    .word 3                     /* slots per layer */
    .word 120                   /* grouped calls */
    .word 960                   /* rank comparisons */
    .word 3932160               /* bytes compared */
    .word 1                     /* invalid index=256 checks */
    .word 0                     /* failures */

.text
.global _start, q4_gpu_error

_start:
    ldp x0, x1, [sp, #16]          /* argv[1], argv[2] */
    bl q4_load
    cbnz w0, .Lfail

    adrp x21, xvec
    add x21, x21, :lo12:xvec
    adrp x22, dst
    add x22, x22, :lo12:dst

    /* 8192 distinct deterministic non-zero f32 values in +/-0.03125. */
    mov w9, #0
    mov w11, #40503
    mov w13, #32767
.Lfill:
    mul w12, w9, w11
    ubfx w12, w12, #0, #15
    lsl w12, w12, #1
    sub w12, w12, w13
    scvtf s0, w12, #20
    str s0, [x21, x9, lsl #2]
    add w9, w9, #1
    cmp w9, #8192
    b.lo .Lfill

    adrp x19, cases
    add x19, x19, :lo12:cases
.Lcase:
    ldp w0, w1, [x19]              /* layer, slot */
    cmp w0, #99
    b.eq .Lnegative
    ldr w23, [x19, #8]             /* expected type */
    ldr w24, [x19, #12]            /* K */
    ldr w25, [x19, #16]            /* full rows */
    bl q4_tensor
    cbz x0, .Lfail
    cmp w1, w23
    b.ne .Lfail
    cmp w2, w24
    b.ne .Lfail
    cmp w3, w25
    b.ne .Lfail
    mov x20, x0
    mov w9, #37
    madd x20, x4, x9, x20          /* expert stripe 37 when stride x4 != 0 */

    mov x0, x20
    mov x1, x21
    mov w2, w24
    mov w3, w23
    mov x4, x22
    mov w5, #N
    bl q4_gemv

    mov x25, x22
    mov w26, #2
.Lgb:
    add x25, x25, #(N * 4)
    mov x0, x20
    mov x1, x21
    mov w2, w24
    mov w3, w23
    mov x4, x25
    mov w5, #N
    bl gb_gemv
    cbnz w0, .Lfail
    subs w26, w26, #1
    b.ne .Lgb

    mov x0, #1
    mov x1, x22
    mov x2, #(N * 12)
    bl sys_write_all
    cbnz x0, .Lfail
    add x19, x19, #20
    b .Lcase

.Lnegative:
    adrp x19, cases
    add x19, x19, :lo12:cases
    ldp w0, w1, [x19]
    bl q4_tensor
    cbz x0, .Lfail
    mov x20, x0
    adrp x22, neg
    add x22, x22, :lo12:neg
    movz w27, #0x4180, lsl #16     /* 16.0f sentinel */
    stp w27, w27, [x22]
    stp w27, w27, [x22, #8]

    mov x0, x20
    mov x1, x21
    mov w2, #256
    mov w3, #7                     /* unsupported type */
    mov x4, x22
    mov w5, #4
    bl gb_gemv
    cbz w0, .Lfail
    ldp w9, w10, [x22]
    ldp w11, w12, [x22, #8]
    cmp w9, w27
    b.ne .Lfail
    cmp w10, w27
    b.ne .Lfail
    cmp w11, w27
    b.ne .Lfail
    cmp w12, w27
    b.ne .Lfail

    mov x0, x20
    mov x1, x21
    mov w2, #128                   /* unaligned Q4_K K */
    mov w3, #12
    mov x4, x22
    mov w5, #4
    bl gb_gemv
    cbz w0, .Lfail
    ldp w9, w10, [x22]
    ldp w11, w12, [x22, #8]
    cmp w9, w27
    b.ne .Lfail
    cmp w10, w27
    b.ne .Lfail
    cmp w11, w27
    b.ne .Lfail
    cmp w12, w27
    b.ne .Lfail

    /* Grouped expert parity over all 40 layers: gate 7, up 8, down 9. */
    adrp x21, xvec
    add x21, x21, :lo12:xvec
    adrp x22, gdst
    add x22, x22, :lo12:gdst
    adrp x23, refdst
    add x23, x23, :lo12:refdst
    adrp x24, selected
    add x24, x24, :lo12:selected

    adrp x9, bad_ids
    add x9, x9, :lo12:bad_ids
    mov w0, #0
    mov w1, #7
    mov x2, x21
    mov x3, x22
    mov x4, x9
    bl gb_experts
    cbz w0, .Lfail

    mov w25, #0                    /* layer */
.Llayer:
    mov w26, #7                    /* slot */
.Lslot:
    mov w0, w25
    mov w1, w26
    bl q4_tensor
    cbz x0, .Lfail
    cmp w26, #9
    b.eq .Lshape9
    cmp w2, #2048
    b.ne .Lfail
    cmp w3, #512
    b.ne .Lfail
    mov w28, #512
    b .Lshape_ok
.Lshape9:
    cmp w2, #512
    b.ne .Lfail
    cmp w3, #2048
    b.ne .Lfail
    mov w28, #2048
.Lshape_ok:
    mov w0, w25
    mov w1, w26
    mov x2, x21
    mov x3, x22
    mov x4, x24
    bl gb_experts
    cbnz w0, .Lfail

    mov x20, x23
    mov w19, #0
.Lrank:
    ldr w4, [x24, x19, lsl #2]
    mov w0, w25
    mov w1, w26
    cmp w26, #9
    b.eq .Lrank9
    mov x2, x21
    b .Lrank_call
.Lrank9:
    add x2, x21, x19, lsl #11      /* 512 f32 per rank slice */
.Lrank_call:
    mov x3, x20
    bl q4_mm
    add x20, x20, x28, lsl #2      /* M f32 per rank */
    add w19, w19, #1
    cmp w19, #8
    b.ne .Lrank

    mov x9, x22
    mov x10, x23
    lsl x11, x28, #2               /* M*8*4 bytes as 8-byte words */
.Lcmp:
    ldr x12, [x9], #8
    ldr x13, [x10], #8
    cmp x12, x13
    b.ne .Lfail
    subs x11, x11, #1
    b.ne .Lcmp

    add w26, w26, #1
    cmp w26, #10
    b.ne .Lslot
    add w25, w25, #1
    cmp w25, #40
    b.ne .Llayer

    mov x0, #1
    adrp x1, summary
    add x1, x1, :lo12:summary
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #0
    b .Lexit
.Lfail:
    mov x0, #1
    b .Lexit
q4_gpu_error:
    mov x0, #1
.Lexit:
    mov x8, #93
    svc #0
