/*
 * GB10 Qwen4 grouped expert dispatcher (AArch64 GAS, AAPCS64).
 * Repository license: MITNC-1.0 (see LICENSE).
 *
 *   uint32_t gb_experts(uint32_t layer, uint32_t slot,
 *                       const float *x, float *dst,
 *                       const uint32_t selected[8])
 *
 *   uint32_t gb_gate_up(uint32_t layer, uint32_t gate_slot,
 *                       const float *x, float *dst,
 *                       const uint32_t selected[8])
 *
 * layer is 0..39; slot 7/8 is gate/up (K=2048, M=512, shared input),
 * slot 9 is down (K=512, M=2048, rank-major input).  Stages the selected
 * expert matrices into gb_weights, copies x into the shared GB10 scratch
 * mapping, and copies the rank-major output back to dst.  Returns 0 on
 * success, nonzero on invalid arguments or runtime failure.
 *
 * gb_gate_up requires gate_slot 7.  It validates slots 7 and 8 and launches
 * all 16 ranks together through gb_start with W table entries [gate ids
 * 0..7, up ids 0..7] and 2048 CTAs.  While that kernel is in flight it
 * resolves the slot 9 expert weights through gb_weights on the CPU, always
 * calls gb_finish before any error return or output copy, then copies 8192
 * floats (gate then up).
 *
 * gb_routed(w0 = layer, w1 = 7, x2 = input, x3 = out f32[8*2048],
 *           x4 = selected[8]) is resident mode 2.  It stages gate/up and
 * down into one weight table and launches three ordered batch nodes:
 * GU (E_TYPE), packed tmp (kernel 3), then down (E_DTYPE).
 * Scratch for the three nodes: input X at scratch+0x00000; in the 48 KiB
 * gb_intermediate buffer gate at +0x0000, up at +0x4000, packed activation
 * at +0x8000; down output at scratch+0x30000; GPU table at scratch+0x120000
 * (gate +0x00, up +0x40, down +0x80); down stride E_DSTRIDE >> 11 goes in
 * node 2 slot 5; IQ codebook at scratch+0x180000.  E_MODE is 0 single,
 * 1 gate/up, 2 routed.
 *
 * Scratch layout: x at +0x00000, y at +0x10000, GPU weight pointer table
 * at +0x120000 (8 entries for gb_experts, 16 for gb_gate_up), interleaved
 * IQ codebook at +0x180000 (initialized by gb_iq_scratch).
 *
 * Kernel args (128 bytes, 8-byte slots):
 *   0 0 (unused; single-matrix W)
 *   1 X, 2 Y, 3 grouped GPU W pointer table
 *   4 K, 5 row_bytes, 6 M, 7 log2(M), 8 input stride in elements
 *   9,10 0, 11 IQ table, 12..15 0
 *
 * Stack frame: 96 saved-register bytes plus 320 bytes of locals below the
 * 128-byte kernel args.  The primed slot 9 pointer array shares CPU-only
 * stack storage at +128; scalar state starts at +192.
 */

    .equ E_DOWN,    128
    .equ E_MODE,    192
    .equ E_LAYER,   200
    .equ E_SLOT,    208
    .equ E_GATE,    216
    .equ E_GSTRIDE, 224
    .equ E_UP,      232
    .equ E_USTRIDE, 240
    .equ E_DOWNB,   248
    .equ E_DSTRIDE, 256
    .equ E_K,       264
    .equ E_M,       272
    .equ E_SHIFT,   280
    .equ E_TYPE,    288
    .equ E_STATUS,  296

.ifdef GB_RESIDENT
    .equ E_DTYPE,   300
    .include "batch.inc"
.endif

    .text
    .balign 4
    .global gb_experts
    .type gb_experts, %function
gb_experts:
    mov     w5, #0
    b       .Lex_common
.size gb_experts, .-gb_experts

    .balign 4
    .global gb_gate_up
    .type gb_gate_up, %function
gb_gate_up:
    mov     w5, #1
    b       .Lex_common
.size gb_gate_up, .-gb_gate_up

.ifdef GB_RESIDENT
    .balign 4
    .global gb_routed
    .type gb_routed, %function
gb_routed:
    mov     w5, #2
    b       .Lex_common
.size gb_routed, .-gb_routed
.endif

    .balign 4
.Lex_common:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #320

    /* Zero all 128 bytes of kernel args. */
    movi    v0.16b, #0
    stp     q0, q0, [sp]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]

    mov     x19, x4                     /* selected[8] */
    str     w5, [sp, #E_MODE]
    cbz     x2, .Lex_err_args
    cbz     x3, .Lex_err_args
    cbz     x4, .Lex_err_args
    cmp     w0, #40
    b.hs    .Lex_err_args
    str     w0, [sp, #E_LAYER]

    ldr     w9, [sp, #E_MODE]
    cbnz    w9, .Lex_slot_gu
    cmp     w1, #7
    b.eq    .Lex_slot_ok
    cmp     w1, #8
    b.eq    .Lex_slot_ok
    cmp     w1, #9
    b.ne    .Lex_err_args
    b       .Lex_slot_ok
.Lex_slot_gu:
    cmp     w1, #7
    b.ne    .Lex_err_args
.Lex_slot_ok:
    str     w1, [sp, #E_SLOT]
    mov     x20, x2                     /* CPU input */
    mov     x21, x3                     /* CPU output */

    /* Every selected expert ID must be below 256. */
    mov     x9, x19
    mov     w10, #8
.Lex_ids:
    ldr     w11, [x9], #4
    cmp     w11, #256
    b.hs    .Lex_err_args
    subs    w10, w10, #1
    b.ne    .Lex_ids

    ldr     w9, [sp, #E_MODE]
    cbnz    w9, .Lex_val_gu

    /* Single-slot gb_experts validation. */
.Lex_val_single:
    ldr     w0, [sp, #E_LAYER]
    ldr     w1, [sp, #E_SLOT]
    cmp     w1, #9
    b.eq    .Lex_vs_down
    mov     w2, #2048
    mov     w3, #512
    mov     w4, #9
    mov     w9, #2048
    str     w9, [sp, #E_K]
    mov     w9, #512
    str     w9, [sp, #E_M]
    mov     w9, #9
    str     w9, [sp, #E_SHIFT]
    b       .Lex_vs_call
.Lex_vs_down:
    mov     w2, #512
    mov     w3, #2048
    mov     w4, #11
    mov     w9, #512
    str     w9, [sp, #E_K]
    mov     w9, #2048
    str     w9, [sp, #E_M]
    mov     w9, #11
    str     w9, [sp, #E_SHIFT]
.Lex_vs_call:
    bl      .Lex_get
    cbnz    w0, .Lex_err_args
    str     x1, [sp, #E_GATE]
    str     x3, [sp, #E_GSTRIDE]
    str     w2, [sp, #E_TYPE]
    b       .Lex_val_done

.Lex_val_gu:
    /* Gate slot 7. */
    ldr     w0, [sp, #E_LAYER]
    mov     w1, #7
    mov     w2, #2048
    mov     w3, #512
    mov     w4, #9
    bl      .Lex_get
    cbnz    w0, .Lex_err_args
    str     x1, [sp, #E_GATE]
    str     x3, [sp, #E_GSTRIDE]
    str     w2, [sp, #E_TYPE]

    /* Up slot 8 must have the same kernel ID and geometry. */
    ldr     w0, [sp, #E_LAYER]
    mov     w1, #8
    mov     w2, #2048
    mov     w3, #512
    mov     w4, #9
    bl      .Lex_get
    cbnz    w0, .Lex_err_args
    ldr     w9, [sp, #E_TYPE]
    cmp     w2, w9
    b.ne    .Lex_err_args
    str     x1, [sp, #E_UP]
    str     x3, [sp, #E_USTRIDE]

    /* Next slot 9 down descriptor for in-flight weight preparation. */
    ldr     w0, [sp, #E_LAYER]
    mov     w1, #9
    mov     w2, #512
    mov     w3, #2048
    mov     w4, #11
    bl      .Lex_get
    cbnz    w0, .Lex_err_args
    str     x1, [sp, #E_DOWNB]
    str     x3, [sp, #E_DSTRIDE]
.ifdef GB_RESIDENT
    str     w2, [sp, #E_DTYPE]
.endif

    mov     w9, #2048
    str     w9, [sp, #E_K]
    mov     w9, #512
    str     w9, [sp, #E_M]
    mov     w9, #9
    str     w9, [sp, #E_SHIFT]

.Lex_val_done:
    bl      gb_iq_scratch
    cbz     x0, .Lex_err_scratch
    mov     x22, x0
    str     x22, [sp, #8]               /* slot 1: X */
    add     x9, x22, #0x10000
    str     x9, [sp, #16]               /* slot 2: Y */
    add     x9, x22, #0x120000
    str     x9, [sp, #24]               /* slot 3: GPU W table */
    ldr     w9, [sp, #E_K]
    str     x9, [sp, #32]               /* slot 4: K */
    ldr     x10, [sp, #E_GSTRIDE]
    ldr     w12, [sp, #E_SHIFT]
    lsr     x11, x10, x12
    str     x11, [sp, #40]              /* slot 5: row_bytes */
    ldr     w9, [sp, #E_M]
    str     x9, [sp, #48]               /* slot 6: M */
    ldr     w10, [sp, #E_SHIFT]
    str     x10, [sp, #56]              /* slot 7: shift for M */
    ldr     w9, [sp, #E_K]
    cmp     w9, #512
    csel    x11, x9, xzr, eq
    str     x11, [sp, #64]              /* slot 8: input stride */
    add     x9, x22, #0x180000
    str     x9, [sp, #88]               /* slot 11: IQ table */

    /* Copy input: shared K floats, or rank-major 8*K floats for down. */
    ldr     w9, [sp, #E_K]
    ldr     w10, [sp, #64]
    cbnz    w10, .Lex_in_multi
    lsl     x2, x9, #2                  /* K floats in bytes */
    b       .Lex_in_copy
.Lex_in_multi:
    lsl     x2, x9, #5                  /* 8*K floats in bytes */
.Lex_in_copy:
.ifdef GB_RESIDENT
    ldr     w10, [sp, #E_TYPE]
    cmp     w10, #21
    b.ne    .Lex_in_generic
    mov     x0, x20
    mov     x1, x22
    lsr     x2, x2, #2                  /* byte count / 4 = elements */
    bl      gb_pack8
    b       .Lex_in_done
.Lex_in_generic:
.endif
    mov     x0, x20
    mov     x1, x22
    bl      gb_copy16
.ifdef GB_RESIDENT
.Lex_in_done:
.endif

    ldr     w9, [sp, #E_MODE]
    cbnz    w9, .Lex_gu_stage

    ldr     x0, [sp, #E_GATE]
    ldr     x1, [sp, #E_GSTRIDE]
    ldr     x2, [sp, #24]
    mov     x3, x19
    bl      .Lex_stage8
    cbnz    w0, .Lex_err_weights
    b       .Lex_single_launch

.Lex_gu_stage:
    ldr     x0, [sp, #E_GATE]
    ldr     x1, [sp, #E_GSTRIDE]
    ldr     x2, [sp, #24]
    mov     x3, x19
    bl      .Lex_stage8
    cbnz    w0, .Lex_err_weights
    ldr     x0, [sp, #E_UP]
    ldr     x1, [sp, #E_USTRIDE]
    ldr     x2, [sp, #24]
    add     x2, x2, #0x40
    mov     x3, x19
    bl      .Lex_stage8
    cbnz    w0, .Lex_err_weights
.ifdef GB_RESIDENT
    ldr     w9, [sp, #E_MODE]
    cmp     w9, #2
    b.ne    .Lex_gu_launch
    ldr     x0, [sp, #E_DOWNB]
    ldr     x1, [sp, #E_DSTRIDE]
    ldr     x2, [sp, #24]
    add     x2, x2, #0x80
    mov     x3, x19
    bl      .Lex_stage8
    cbnz    w0, .Lex_err_weights
    b       .Lex_routed_launch
.else
    b       .Lex_gu_launch
.endif

.Lex_single_launch:
    ldr     w0, [sp, #E_TYPE]
    mov     x1, sp
    ldr     w9, [sp, #E_M]
    lsl     w2, w9, #1                  /* 8*M/4 = 2*M CTAs */
    mov     w3, #128
    bl      gb_launch
    cbnz    w0, .Lex_done

    add     x0, x22, #0x10000
    mov     x1, x21
    ldr     w9, [sp, #E_M]
    lsl     x2, x9, #5                  /* 8*M floats */
    bl      gb_copy16
    mov     w0, wzr
    b       .Lex_done

.Lex_gu_launch:
    ldr     w0, [sp, #E_TYPE]
    mov     x1, sp
    ldr     w9, [sp, #E_M]
    lsl     w2, w9, #2                  /* 16*M/4 = 4*M = 2048 CTAs */
    mov     w3, #128
    bl      gb_start
    cbnz    w0, .Lex_done

    /* Resolve slot 9 weights on CPU while gate/up is in flight. */
    ldr     x0, [sp, #E_DOWNB]
    ldr     x1, [sp, #E_DSTRIDE]
    add     x2, sp, #E_DOWN
    mov     x3, x19
    bl      .Lex_stage8
    str     w0, [sp, #E_STATUS]

    bl      gb_finish
    cbnz    w0, .Lex_done
    ldr     w9, [sp, #E_STATUS]
    cbnz    w9, .Lex_err_weights

    add     x0, x22, #0x10000
    mov     x1, x21
    ldr     w9, [sp, #E_M]
    lsl     x2, x9, #6                  /* 16*M floats */
    bl      gb_copy16
    mov     w0, wzr
    b       .Lex_done

.ifdef GB_RESIDENT
.Lex_routed_launch:
    mov     x26, sp
    sub     sp, sp, #432
    GB_ZERO_NODES 3
    mov     x0, x26
    mov     x1, sp
    mov     x2, #128
    bl      gb_copy16
    adrp    x13, gb_intermediate
    ldr     x13, [x13, :lo12:gb_intermediate]
    str     x13, [sp, #16]
    ldr     w11, [x26, #E_TYPE]
    ldr     w12, [x26, #E_M]
    lsl     w12, w12, #2
    GB_NODE 0, w11, w12

    /* Node 1: pack GU gate (+0) and up (+0x4000) to +0x8000. */
    add     x12, sp, #144
    str     x13, [x12, #0]
    add     x9, x13, #0x4000
    str     x9, [x12, #8]
    add     x9, x13, #0x8000
    str     x9, [x12, #16]
    ldr     w9, [x26, #E_DTYPE]
    str     w9, [x12, #24]
    GB_NODE 1, #3, #32

    /* Node 2: down from packed activation +0x8000 to scratch+0x30000. */
    add     x12, sp, #288
    add     x9, x13, #0x8000
    str     x9, [x12, #8]
    add     x9, x22, #0x30000
    str     x9, [x12, #16]
    add     x9, x22, #0x120000
    add     x9, x9, #0x80
    str     x9, [x12, #24]
    mov     w9, #512
    str     w9, [x12, #32]
    ldr     x9, [x26, #E_DSTRIDE]
    lsr     x9, x9, #11
    str     x9, [x12, #40]
    mov     w9, #2048
    str     w9, [x12, #48]
    mov     w9, #11
    str     w9, [x12, #56]
    mov     w9, #512
    str     w9, [x12, #64]
    add     x9, x22, #0x180000
    str     x9, [x12, #88]
    ldr     w11, [x26, #E_DTYPE]
    GB_NODE 2, w11, #4096

    mov     x0, sp
    mov     w1, #3
    bl      gb_launch_batch
    add     sp, sp, #432
    cbnz    w0, .Lex_done
    add     x0, x22, #0x30000
    mov     x1, x21
    mov     x2, #65536
    bl      gb_copy16
    mov     w0, wzr
    b       .Lex_done
.endif

.Lex_err_args:
    mov     w0, #1
    b       .Lex_done
.Lex_err_scratch:
    mov     w0, #2
    b       .Lex_done
.Lex_err_weights:
    mov     w0, #3
.Lex_done:
    add     sp, sp, #320
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

/*
 * .Lex_check(x0=raw, w1=type, w2=cols, w3=rows, x4=stride,
 *            w5=expected K, w6=expected M, w7=row shift) -> w0 = 0 valid.
 */
.Lex_check:
    cbz     x0, .Lck_bad
    cmp     w2, w5
    b.ne    .Lck_bad
    cmp     w3, w6
    b.ne    .Lck_bad
    cmp     w1, #29
    b.hi    .Lck_bad
    movz    w9, #0x2067, lsl #16
    lsr     w10, w9, w1
    tbz     w10, #0, .Lck_bad
    adrp    x9, gb_row_b
    add     x9, x9, :lo12:gb_row_b
    ldrh    w9, [x9, w1, uxtw #1]
    cbz     w9, .Lck_bad
    lsr     w10, w5, #8
    mul     w9, w9, w10
    lsr     x11, x4, x7
    mov     w12, w9
    cmp     x11, x12
    b.ne    .Lck_bad
    lsl     x12, x11, x7
    cmp     x4, x12
    b.ne    .Lck_bad
    mov     w0, wzr
    ret
.Lck_bad:
    mov     w0, #1
    ret

/*
 * .Lex_get(w0=layer, w1=slot, w2=K, w3=M, w4=shift) -> w0=0 valid,
 *          x1=raw base, w2=type, x3=expert byte stride.
 */
.Lex_get:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     w21, w2
    mov     w22, w3
    mov     w23, w4
    bl      q4_tensor
    mov     x19, x0
    mov     w20, w1
    mov     w5, w21
    mov     w6, w22
    mov     w7, w23
    mov     x21, x4
    bl      .Lex_check
    cbnz    w0, .Lget_bad
    mov     w0, wzr
    mov     x1, x19
    mov     w2, w20
    mov     x3, x21
    b       .Lget_ret
.Lget_bad:
    mov     w0, #1
    mov     x1, xzr
    mov     w2, wzr
    mov     x3, xzr
.Lget_ret:
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

/*
 * .Lex_stage8(x0=raw base, x1=expert stride, x2=GPU ptr dest,
 *             x3=selected) -> w0=0 staged all 8, else 1.
 */
.Lex_stage8:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     w23, #0
.Lst_loop:
    ldr     w12, [x22, x23, lsl #2]
    mul     x13, x12, x20
    add     x0, x19, x13
    mov     x1, x20
    bl      gb_weights
    cbz     x0, .Lst_fail
    str     x0, [x21], #8
    add     w23, w23, #1
    cmp     w23, #8
    b.ne    .Lst_loop
    mov     w0, wzr
    b       .Lst_ret
.Lst_fail:
    mov     w0, #1
.Lst_ret:
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .section .note.GNU-stack,"",@progbits
