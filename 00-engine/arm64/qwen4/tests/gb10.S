/* Static AArch64 parity harness for 00-engine/arm64/qwen4 GB10 gb_gemv.
 * Input cases in gb10_cases.inc: .word layer, slot, type, K, rows (99 ends).
 * Runs q4_gemv and two gb_gemv calls on each 64-row slice, writes
 * 3*N f32 values per case to stdout, then checks invalid arguments fail.
 * Compares gb_experts for all 40 layers slots 7,8,9 against eight individual
 * q4_mm/gb_gemv runs. Also checks gb_gate_up combined gate+up bytes against
 * ordinary grouped 7/8 output on all 40 layers and rejects ID 256. Checks
 * gb_hc_mm exact bytes for batches 2..8 on down K=8192->260 and up
 * K=256->8192 shapes against individual q4_mm calls, rejecting batch 0,
 * batch 9, and invalid slots. Writes the original 32-byte summary followed
 * by two 32-byte extension summaries.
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
.balign 64
gatebuf: .skip 16384
comb: .skip 32768
.balign 64
hc_in_down: .skip 8 * 8192 * 4
hc_in_up: .skip 8 * 256 * 4
hc_out: .skip 8 * 8192 * 4
hc_ref: .skip 8192 * 4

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
.balign 4
extra_gu:
    .word 0x47425832            /* magic */
    .word 40                    /* layers */
    .word 80                    /* combined gate/up comparisons */
    .word 1310720               /* exact bytes */
    .word 1                     /* invalid ID=256 checks */
    .word 0                     /* failures */
    .word 0
    .word 0
extra_hc:
    .word 0x47425833            /* magic */
    .word 7                     /* batches 2..8 */
    .word 2                     /* down/up shapes */
    .word 14                    /* batch calls */
    .word 70                    /* scalar comparisons */
    .word 1183280               /* exact bytes */
    .word 6                     /* negative checks */
    .word 0                     /* failures */

.text
.global _start, q4_gpu_error

/* w0=layer, w1=slot, x2=packed input, x3=packed output, w4=batch,
 * w5=K, w6=M. Compare gb_hc_mm bytes against per-token q4_mm calls.
 * Returns w0=0 when every token is bit-exact and nonzero. */
hc_check_shape:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    mov w19, w0
    mov w20, w1
    mov x21, x2
    mov x22, x3
    mov w23, w4
    mov w24, w5
    mov w25, w6
    mov w0, w19
    mov w1, w20
    mov x2, x21
    mov x3, x22
    mov w4, w23
    bl gb_hc_mm
    cbnz w0, .Lhcs_fail
    mov w26, #0
.Lhcs_tok:
    mul w9, w26, w24
    add x2, x21, x9, lsl #2
    adrp x3, hc_ref
    add x3, x3, :lo12:hc_ref
    mov w0, w19
    mov w1, w20
    mov w4, #0
    bl q4_mm
    mul w10, w26, w25
    add x10, x22, x10, lsl #2
    adrp x11, hc_ref
    add x11, x11, :lo12:hc_ref
    lsr w12, w25, #1
    mov x15, #0
.Lhcs_cmp:
    ldr x13, [x11], #8
    ldr x14, [x10], #8
    cmp x13, x14
    b.ne .Lhcs_fail
    orr x15, x15, x13
    subs x12, x12, #1
    b.ne .Lhcs_cmp
    cbz x15, .Lhcs_fail
    add w26, w26, #1
    cmp w26, w23
    b.ne .Lhcs_tok
    mov w0, #0
    b .Lhcs_done
.Lhcs_fail:
    mov w0, #1
.Lhcs_done:
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp x29, x30, [sp], #96
    ret

/* w0=layer, w1=slot, w4=batch. Require gb_hc_mm rejection with hc_out
 * sentinel bytes untouched. Returns w0=0 on rejection. */
hc_neg_check:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov w19, w0
    mov w20, w1
    mov w21, w4
    adrp x9, hc_out
    add x9, x9, :lo12:hc_out
    movz w10, #0x4180, lsl #16
    stp w10, w10, [x9]
    stp w10, w10, [x9, #8]
    mov w0, w19
    mov w1, w20
    adrp x2, hc_in_down
    add x2, x2, :lo12:hc_in_down
    mov x3, x9
    mov w4, w21
    bl gb_hc_mm
    cbz w0, .Lhcn_fail
    adrp x9, hc_out
    add x9, x9, :lo12:hc_out
    movz w11, #0x4180, lsl #16
    ldp w10, w12, [x9]
    cmp w10, w11
    b.ne .Lhcn_fail
    cmp w12, w11
    b.ne .Lhcn_fail
    ldp w10, w12, [x9, #8]
    cmp w10, w11
    b.ne .Lhcn_fail
    cmp w12, w11
    b.ne .Lhcn_fail
    mov w0, #0
    b .Lhcn_done
.Lhcn_fail:
    mov w0, #1
.Lhcn_done:
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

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
.ifdef DP_TYPES
    movz w9, #(DP_TYPES & 0xffff)
    movk w9, #(DP_TYPES >> 16), lsl #16
    lsr w9, w9, w23
    tst w9, #1
    adrp x1, refx
    add x1, x1, :lo12:refx
    b.ne .Luse_refx
.endif
    mov x1, x21
.ifdef DP_TYPES
.Luse_refx:
.endif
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

    /* gb_gate_up must reject selected expert ID 256 before launching. */
    adrp x19, comb
    add x19, x19, :lo12:comb
    movz w27, #0x4180, lsl #16
    stp w27, w27, [x19]
    stp w27, w27, [x19, #8]
    adrp x9, bad_ids
    add x9, x9, :lo12:bad_ids
    mov w0, #0
    mov w1, #7
    mov x2, x21
    mov x3, x19
    mov x4, x9
    bl gb_gate_up
    cbz w0, .Lfail
    ldp w9, w10, [x19]
    ldp w11, w12, [x19, #8]
    cmp w9, w27
    b.ne .Lfail
    cmp w10, w27
    b.ne .Lfail
    cmp w11, w27
    b.ne .Lfail
    cmp w12, w27
    b.ne .Lfail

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

    cmp w26, #7
    b.ne .Lnot_l7
    adrp x9, gatebuf
    add x9, x9, :lo12:gatebuf
    mov x10, x22
    mov x11, #2048
.Lcp_gate:
    ldr x12, [x10], #8
    str x12, [x9], #8
    subs x11, x11, #1
    b.ne .Lcp_gate
    b .Lslot_next
.Lnot_l7:
    cmp w26, #8
    b.ne .Lslot_next
    mov w0, w25
    mov w1, #7
    mov x2, x21
    adrp x3, comb
    add x3, x3, :lo12:comb
    mov x4, x24
    bl gb_gate_up
    cbnz w0, .Lfail
    adrp x9, comb
    add x9, x9, :lo12:comb
    adrp x10, gatebuf
    add x10, x10, :lo12:gatebuf
    mov x11, #2048
.Lcmp_gu_gate:
    ldr x12, [x9], #8
    ldr x13, [x10], #8
    cmp x12, x13
    b.ne .Lfail
    subs x11, x11, #1
    b.ne .Lcmp_gu_gate
    adrp x9, comb
    add x9, x9, :lo12:comb
    add x9, x9, #16384
    mov x10, x22
    mov x11, #2048
.Lcmp_gu_up:
    ldr x12, [x9], #8
    ldr x13, [x10], #8
    cmp x12, x13
    b.ne .Lfail
    subs x11, x11, #1
    b.ne .Lcmp_gu_up
.Lslot_next:
    add w26, w26, #1
    cmp w26, #10
    b.ne .Lslot
    add w25, w25, #1
    cmp w25, #40
    b.ne .Llayer

    /* Build token-major packed distinct nonzero inputs for batches 0..7. */
    adrp x19, xvec
    add x19, x19, :lo12:xvec
    adrp x20, hc_in_down
    add x20, x20, :lo12:hc_in_down
    mov x15, x20
    mov w9, #0
.Lhc_fd_t:
    mov w10, #0
    mov w12, #37
    mul w12, w9, w12
.Lhc_fd_j:
    add w11, w10, w12
    and w11, w11, #8191
    ldr w14, [x19, x11, lsl #2]
    str w14, [x15], #4
    add w10, w10, #1
    cmp w10, #8192
    b.ne .Lhc_fd_j
    add w9, w9, #1
    cmp w9, #8
    b.ne .Lhc_fd_t

    adrp x20, hc_in_up
    add x20, x20, :lo12:hc_in_up
    mov x15, x20
    mov w9, #0
.Lhc_fu_t:
    mov w10, #0
    mov w12, #37
    mul w12, w9, w12
.Lhc_fu_j:
    add w11, w10, w12
    and w11, w11, #8191
    ldr w14, [x19, x11, lsl #2]
    str w14, [x15], #4
    add w10, w10, #1
    cmp w10, #256
    b.ne .Lhc_fu_j
    add w9, w9, #1
    cmp w9, #8
    b.ne .Lhc_fu_t

    mov w25, #2                    /* batch 2..8; layer=batch */
.Lhc_batch:
    mov w26, w25
    mov w27, #1                    /* down slot 1 (even) or 4 (odd) */
    mov w9, #4
    tst w25, #1
    csel w27, w9, w27, ne
    mov w28, #2                    /* up slot 2 (even) or 5 (odd) */
    mov w9, #5
    tst w25, #1
    csel w28, w9, w28, ne
    mov w0, w26
    mov w1, w27
    adrp x2, hc_in_down
    add x2, x2, :lo12:hc_in_down
    adrp x3, hc_out
    add x3, x3, :lo12:hc_out
    mov w4, w25
    mov w5, #8192
    mov w6, #260
    bl hc_check_shape
    cbnz w0, .Lfail
    mov w0, w26
    mov w1, w28
    adrp x2, hc_in_up
    add x2, x2, :lo12:hc_in_up
    adrp x3, hc_out
    add x3, x3, :lo12:hc_out
    mov w4, w25
    mov w5, #256
    mov w6, #8192
    bl hc_check_shape
    cbnz w0, .Lfail
    add w25, w25, #1
    cmp w25, #9
    b.ne .Lhc_batch

    mov w0, #0
    mov w1, #1
    mov w4, #0
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #1
    mov w4, #9
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #0
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #3
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #7
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #9
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail

    mov x0, #1
    adrp x1, summary
    add x1, x1, :lo12:summary
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #1
    adrp x1, extra_gu
    add x1, x1, :lo12:extra_gu
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #1
    adrp x1, extra_hc
    add x1, x1, :lo12:extra_hc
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
