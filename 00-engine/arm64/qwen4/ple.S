/* Qwen4-35B-A3B PLE layer (blk.1).
 * Math follows qwen4_ref.py ple()/ple_rows() with ple.layers=1,
 * ngram_size=3, heads_per_ngram=8, conv_kernel=4, D=2048, hc=4,
 * ple_ndim=128, eos=248044. GGML types: BF16=30, F32=0, Q8_0=8.
 * External ABI: q4_ple(x0=residual[8192], x1=token_history uint32*,
 * w2=position). Calls q4_mm(layer1 slots 27/28) and q4_tensor.
 */
    .equ PLE_LAYER, 1
    .equ SLOT_PER_LAYER_EMBD, 5
    .equ SLOT_PLE_KEY, 27
    .equ SLOT_PLE_VALUE, 28
    .equ SLOT_PLE_NORM_KEY, 29
    .equ SLOT_PLE_NORM_QUERY, 30
    .equ SLOT_PLE_NORM_CONV, 31
    .equ SLOT_PLE_CONV1D, 32
    .equ PLE_NGRAM_SIZE, 3
    .equ PLE_HEADS_PER_NGRAM, 8
    .equ PLE_HEAD_DIM, 128
    .equ PLE_EMB_DIM, 2048
    .equ PLE_D, 2048
    .equ PLE_HC, 4
    .equ PLE_FLAT, 8192
    .equ PLE_HEAD_BYTES, 8192
    .equ PLE_EOS, 248044
    .equ Q8_0_ROW_BYTES, 136          /* 128/32 blocks, 34 bytes each */

/* Shared PLE embedding gather: 16 heads * 128 f32 from Q8_0 rows.
 * Expects x0=destination[8192], x1=token history, w2=position; sets x19=arg0.
 * emb=1 writes fixed .Lple_emb (inline q4_ple); emb=0 writes x21=x19. */
    .macro PLE_GATHER_BODY emb
    mov     x19, x0                     /* residual */
    mov     x20, x1                     /* token history */
    mov     w21, w2                     /* zero-based position */

    /* ctx[0] = hist[pos], ctx[1], ctx[2] with eos cut rule. */
    ldr     w22, [x20, x21, lsl #2]     /* ctx0 */
    movz    w24, #0xC8EC
    movk    w24, #0x0003, lsl #16
    mov     x25, x24                    /* ctx1 default eos */
    mov     x26, x24                    /* ctx2 default eos */
    cbz     x21, .Lctx_done\@
    sub     x9, x21, #1
    ldr     w10, [x20, x9, lsl #2]
    cmp     w10, w24
    b.eq    .Lctx_done\@                  /* eos cuts all older context */
    mov     x25, x10
    cbz     x9, .Lctx_done\@              /* pos == 1: no ctx2 */
    sub     x9, x21, #2
    ldr     w10, [x20, x9, lsl #2]
    cmp     w10, w24
    b.eq    .Lctx_done\@
    mov     x26, x10
.Lctx_done\@:
    /* mixed2 = ctx0*mult0 ^ ctx1*mult1 (low 64 bits).
     * mixed3 = mixed2 ^ ctx2*mult2. */
    adrp    x9, ple_mult
    add     x9, x9, :lo12:ple_mult
    ldr     x10, [x9]
    mul     x11, x22, x10
    ldr     x10, [x9, #8]
    mul     x12, x25, x10
    eor     x22, x11, x12               /* mixed2 */
    ldr     x10, [x9, #16]
    mul     x12, x26, x10
    eor     x23, x22, x12               /* mixed3 */

    /* per_layer_token_embd.weight is Q8_0 with 128 columns (4 blocks). */
    mov     w0, #40                     /* global layer */
    mov     w1, #SLOT_PER_LAYER_EMBD
    bl      q4_tensor
    mov     x20, x0                     /* raw Q8_0 base */
    .if \emb
        adrp    x21, .Lple_emb
        add     x21, x21, :lo12:.Lple_emb
    .else
        mov     x21, x19
    .endif
    adrp    x26, ple_voc
    add     x26, x26, :lo12:ple_voc
    adrp    x27, ple_off
    add     x27, x27, :lo12:ple_off
    mov     x24, xzr                    /* row slot h = 0..15 */
.Lple_row\@:
    cmp     x24, #PLE_HEADS_PER_NGRAM
    csel    x9, x22, x23, lo            /* h<8 uses ngram 2 */
    ldr     x10, [x26, x24, lsl #3]     /* head_vocab_sizes[h] */
    ldr     x11, [x27, x24, lsl #3]     /* head_offsets[h] */
    udiv    x12, x9, x10
    msub    x12, x12, x10, x9           /* mixed % vocab */
    add     x12, x12, x11               /* row index */
    lsl     x13, x12, #7
    add     x13, x13, x12, lsl #3       /* row * 136 */
    add     x13, x20, x13               /* raw block pointer */
    mov     x14, #4                     /* four Q8_0 blocks per row */
.Lple_blk\@:
    ldr     h0, [x13], #2
    fcvt    s0, h0
    dup     v16.4s, v0.s[0]
    ldr     q0, [x13]                   /* 16 int8 */
    ldr     q1, [x13, #16]              /* 16 int8 */
    add     x13, x13, #32
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.4s, v2.4h
    sxtl2   v5.4s, v2.8h
    sxtl    v6.4s, v3.4h
    sxtl2   v7.4s, v3.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v16.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v16.4s
    str     q4, [x21], #16
    str     q5, [x21], #16
    str     q6, [x21], #16
    str     q7, [x21], #16
    sxtl    v2.8h, v1.8b
    sxtl2   v3.8h, v1.16b
    sxtl    v4.4s, v2.4h
    sxtl2   v5.4s, v2.8h
    sxtl    v6.4s, v3.4h
    sxtl2   v7.4s, v3.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v16.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v16.4s
    str     q4, [x21], #16
    str     q5, [x21], #16
    str     q6, [x21], #16
    str     q7, [x21], #16
    subs    x14, x14, #1
    b.ne    .Lple_blk\@
    add     x24, x24, #1
    cmp     x24, #16
    b.lo    .Lple_row\@
    .endm

    .text
    .align 2
    .global q4_ple
    .type q4_ple, %function
q4_ple:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]

.ifdef GB_RESIDENT
    mov     x19, x0                     /* residual */
    adrp    x0, .Lple_emb
    add     x0, x0, :lo12:.Lple_emb
    bl      ple_gather
.else
    PLE_GATHER_BODY 1
.endif

    /* key = W_key @ emb [8192], val = W_val @ emb [2048]. */
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_KEY
    adrp    x2, .Lple_emb
    add     x2, x2, :lo12:.Lple_emb
    adrp    x3, .Lple_key
    add     x3, x3, :lo12:.Lple_key
    mov     w4, #0
    bl      q4_mm
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_VALUE
    adrp    x2, .Lple_emb
    add     x2, x2, :lo12:.Lple_emb
    adrp    x3, .Lple_val
    add     x3, x3, :lo12:.Lple_val
    mov     w4, #0
    bl      q4_mm

    /* Raw pointers for the three norms and the BF16 conv weights. */
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_NORM_KEY
    bl      q4_tensor
    mov     x20, x0
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_NORM_QUERY
    bl      q4_tensor
    mov     x21, x0
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_NORM_CONV
    bl      q4_tensor
    mov     x22, x0
    mov     w0, #PLE_LAYER
    mov     w1, #SLOT_PLE_CONV1D
    bl      q4_tensor
    mov     x23, x0

    /* key = rmsnorm(key per head, ple_norm_key per head, eps). */
    adrp    x24, .Lple_key
    add     x24, x24, :lo12:.Lple_key
    mov     x25, #PLE_HC
.Lple_rmsk:
    mov     x0, x24
    mov     x1, x24
    mov     x2, x20
    mov     x3, #PLE_D
    mov     w9, #0x37bd
    movk    w9, #0x3586, lsl #16
    fmov    s0, w9
    bl      rmsnorm
    add     x24, x24, #PLE_HEAD_BYTES
    add     x20, x20, #PLE_HEAD_BYTES
    subs    x25, x25, #1
    b.ne    .Lple_rmsk

    /* qry = rmsnorm(residual per head, ple_norm_query per head, eps). */
    adrp    x27, .Lple_qry
    add     x27, x27, :lo12:.Lple_qry
    mov     x24, x19
    mov     x25, #PLE_HC
.Lple_rmsq:
    mov     x0, x27
    mov     x1, x24
    mov     x2, x21
    mov     x3, #PLE_D
    mov     w9, #0x37bd
    movk    w9, #0x3586, lsl #16
    fmov    s0, w9
    bl      rmsnorm
    add     x27, x27, #PLE_HEAD_BYTES
    add     x24, x24, #PLE_HEAD_BYTES
    add     x21, x21, #PLE_HEAD_BYTES
    subs    x25, x25, #1
    b.ne    .Lple_rmsq

    /* gate[h] = sigmoid(sign(s)*sqrt(max(|s|,1e-6))),
     * s = dot(key[h], qry[h]) / sqrt(2048). */
    adrp    x24, .Lple_key
    add     x24, x24, :lo12:.Lple_key
    adrp    x25, .Lple_qry
    add     x25, x25, :lo12:.Lple_qry
    adrp    x26, .Lple_gates
    add     x26, x26, :lo12:.Lple_gates
    mov     x27, #PLE_HC
.Lple_gate:
    mov     x9, x24
    mov     x10, x25
    mov     w11, #PLE_D
    movi    v16.4s, #0
.Lple_dot:
    ldr     q0, [x9], #16
    ldr     q1, [x10], #16
    fmla    v16.4s, v0.4s, v1.4s
    subs    w11, w11, #4
    b.ne    .Lple_dot
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s0, v16.2s
    mov     w9, #PLE_D
    ucvtf   s1, w9
    fsqrt   s1, s1
    fdiv    s0, s0, s1                  /* s */
    fabs    s1, s0
    mov     w9, #0x37bd
    movk    w9, #0x3586, lsl #16
    fmov    s2, w9                      /* 1e-6f */
    fmax    s1, s1, s2
    fsqrt   s1, s1
    fcmp    s0, #0.0
    b.eq    .Lple_gzero
    fneg    s2, s1
    fcsel   s1, s1, s2, gt
    b       .Lple_gsig
.Lple_gzero:
    fmov    s1, wzr
.Lple_gsig:
    fneg    s0, s1
    dup     v0.4s, v0.s[0]
    bl      fast_expf
    fmov    s2, #1.0
    fadd    s0, s0, s2
    fdiv    s0, s2, s0                  /* sigmoid */
    str     s0, [x26], #4
    add     x24, x24, #PLE_HEAD_BYTES
    add     x25, x25, #PLE_HEAD_BYTES
    subs    x27, x27, #1
    b.ne    .Lple_gate

    /* gated[h,j] = val[j] * gate[h]. */
    adrp    x24, .Lple_val
    add     x24, x24, :lo12:.Lple_val
    adrp    x25, .Lple_gated
    add     x25, x25, :lo12:.Lple_gated
    adrp    x26, .Lple_gates
    add     x26, x26, :lo12:.Lple_gates
    mov     x27, #PLE_HC
.Lple_gat:
    ldr     s16, [x26], #4
    dup     v16.4s, v16.s[0]
    mov     x9, x24
    mov     x10, x25
    mov     w11, #(PLE_D / 4)
.Lple_gat4:
    ldr     q0, [x9], #16
    fmul    v0.4s, v0.4s, v16.4s
    str     q0, [x10], #16
    subs    w11, w11, #1
    b.ne    .Lple_gat4
    add     x25, x25, #PLE_HEAD_BYTES
    subs    x27, x27, #1
    b.ne    .Lple_gat

    /* nrm = rmsnorm(gated per head, ple_norm_conv per head, eps). */
    adrp    x24, .Lple_nrm
    add     x24, x24, :lo12:.Lple_nrm
    adrp    x25, .Lple_gated
    add     x25, x25, :lo12:.Lple_gated
    mov     x26, x22
    mov     x27, #PLE_HC
.Lple_rmsc:
    mov     x0, x24
    mov     x1, x25
    mov     x2, x26
    mov     x3, #PLE_D
    mov     w9, #0x37bd
    movk    w9, #0x3586, lsl #16
    fmov    s0, w9
    bl      rmsnorm
    add     x24, x24, #PLE_HEAD_BYTES
    add     x25, x25, #PLE_HEAD_BYTES
    add     x26, x26, #PLE_HEAD_BYTES
    subs    x27, x27, #1
    b.ne    .Lple_rmsc

    /* Depthwise 4-tap conv over the 9-row history ring (rows 0,3,6 and
     * current nrm). ple_conv1d.weight is [8192,4] BF16. */
    adrp    x24, .Lple_hist
    add     x24, x24, :lo12:.Lple_hist
    adrp    x9, .Lple_head
    add     x9, x9, :lo12:.Lple_head
    ldr     x10, [x9]                   /* ring head 0..8 */
    mov     x20, x10                    /* remember old head */
    lsl     x11, x10, #15               /* row bytes = 32768 */
    add     x25, x24, x11
    add     x12, x10, #3
    cmp     x12, #9
    sub     x14, x12, #9
    csel    x12, x14, x12, hs
    lsl     x11, x12, #15
    add     x26, x24, x11
    add     x13, x10, #6
    cmp     x13, #9
    sub     x14, x13, #9
    csel    x13, x14, x13, hs
    lsl     x11, x13, #15
    add     x27, x24, x11
    adrp    x28, .Lple_nrm
    add     x28, x28, :lo12:.Lple_nrm
    adrp    x22, .Lple_out
    add     x22, x22, :lo12:.Lple_out
    mov     x21, #PLE_FLAT
.Lple_conv:
    ldrh    w9, [x23], #2
    lsl     w9, w9, #16
    fmov    s0, w9
    ldrh    w9, [x23], #2
    lsl     w9, w9, #16
    fmov    s1, w9
    ldrh    w9, [x23], #2
    lsl     w9, w9, #16
    fmov    s2, w9
    ldrh    w9, [x23], #2
    lsl     w9, w9, #16
    fmov    s3, w9
    ldr     s4, [x25], #4
    ldr     s5, [x26], #4
    ldr     s6, [x27], #4
    ldr     s7, [x28], #4
    fmul    s0, s0, s4
    fmadd   s0, s1, s5, s0
    fmadd   s0, s2, s6, s0
    fmadd   s0, s3, s7, s0
    str     s0, [x22], #4
    subs    x21, x21, #1
    b.ne    .Lple_conv

    /* Push nrm into the old head row, then advance the ring head. */
    adrp    x9, .Lple_hist
    add     x9, x9, :lo12:.Lple_hist
    lsl     x10, x20, #15
    add     x9, x9, x10
    adrp    x10, .Lple_nrm
    add     x10, x10, :lo12:.Lple_nrm
    mov     w12, #(PLE_FLAT / 4)        /* 2048 16-byte chunks */
.Lple_push:
    ldr     q0, [x10], #16
    str     q0, [x9], #16
    subs    w12, w12, #1
    b.ne    .Lple_push
    add     x10, x20, #1
    cmp     x10, #9
    csel    x10, xzr, x10, hs
    adrp    x9, .Lple_head
    add     x9, x9, :lo12:.Lple_head
    str     x10, [x9]

    /* res += gated + silu(conv_out). */
    mov     x24, x19
    adrp    x25, .Lple_gated
    add     x25, x25, :lo12:.Lple_gated
    adrp    x26, .Lple_out
    add     x26, x26, :lo12:.Lple_out
    mov     x27, #(PLE_FLAT / 4)
.Lple_fin:
    ldr     q0, [x26]
    fneg    v0.4s, v0.4s
    bl      fast_expf
    ldr     q1, [x26], #16
    fmov    s2, #1.0
    dup     v2.4s, v2.s[0]
    fadd    v0.4s, v0.4s, v2.4s
    fdiv    v1.4s, v1.4s, v0.4s         /* silu */
    ldr     q3, [x25], #16              /* gated */
    ldr     q4, [x24]                   /* residual */
    fadd    v3.4s, v3.4s, v1.4s
    fadd    v4.4s, v4.4s, v3.4s
    str     q4, [x24], #16
    subs    x27, x27, #1
    b.ne    .Lple_fin

    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
    .size q4_ple, . - q4_ple

.ifdef GB_RESIDENT
/* GB_RESIDENT GPU handoff: gb_ple_fetch(x0=dst[8192], x1=history,
 * w2=position) shares ple_gather. The GPU keeps PLE history in C, which
 * layer.S zeroes at plan init; no CPU ring transfer is needed. */
    .align 2
    .type ple_gather, %function
ple_gather:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]

    PLE_GATHER_BODY 0

    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
    .size ple_gather, . - ple_gather

    .align 2
    .globl gb_ple_fetch
    .hidden gb_ple_fetch
    .type gb_ple_fetch, %function
gb_ple_fetch:
    b       ple_gather
    .size gb_ple_fetch, . - gb_ple_fetch
.endif

    .bss
    .align 4
.Lple_emb:      .space 8192
.Lple_key:      .space 32768
.Lple_val:      .space 8192
.Lple_qry:      .space 32768
.Lple_gated:    .space 32768
.Lple_nrm:      .space 32768
.Lple_out:      .space 32768
.Lple_gates:    .space 16
.Lple_head:     .space 8
    .align 4
.Lple_hist:     .space 294912
