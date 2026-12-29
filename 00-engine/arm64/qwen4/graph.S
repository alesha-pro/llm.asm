/* Qwen4-35B-A3B (qwen4exp) AArch64 graph: hyper-connections, MoE, step.
 * Target: AArch64 ABI v1, single sequence up to 64 tokens.
 * Uses shared/arm64/math.S and 01-qwen3-inference/arm64/attention.S.
 * All scratch state is static .bss (zero at program start).
 */
    .text
    .globl q4_step, q4_moe

/* Tensor slot numbers (layer 0..39; layer 40 global). */
.equ SLOT_HC_ATTN_NORM,        0
.equ SLOT_HC_ATTN_DOWN,        1
.equ SLOT_HC_ATTN_UP,          2
.equ SLOT_HC_FFN_NORM,         3
.equ SLOT_HC_FFN_DOWN,         4
.equ SLOT_HC_FFN_UP,           5
.equ SLOT_FFN_GATE_INP,        6
.equ SLOT_FFN_GATE_EXPS,       7
.equ SLOT_FFN_UP_EXPS,         8
.equ SLOT_FFN_DOWN_EXPS,       9
.equ SLOT_FFN_GATE_INP_SHEXP, 10
.equ SLOT_FFN_GATE_SHEXP,     11
.equ SLOT_FFN_UP_SHEXP,       12
.equ SLOT_FFN_DOWN_SHEXP,     13
.equ SLOT_GLOBAL_TOKEN_EMBD,   0
.equ SLOT_GLOBAL_OUTPUT,       1
.equ SLOT_GLOBAL_OUT_NORM,     2
.equ SLOT_GLOBAL_OUT_DOWN,     3
.equ SLOT_GLOBAL_OUT_UP,       4

.equ D, 2048
.equ HC, 4
.equ HC_N, 8192
.equ FF, 512
.equ EXPERTS, 256
.equ TOPK, 8
.equ VOCAB, 248320
.equ EPS_LO, 0x37bd
.equ EPS_HI, 0x3586
/* Metadata: qwen4exp.ple.layers = [1]; full attention at l % 4 == 3. */

    .bss
    .balign 64
g_res:      .skip HC_N * 4          /* residual streams, f32[8192] */
g_xn:       .skip HC_N * 4          /* rms-normalized streams */
g_gate:     .skip HC_N * 4          /* HC up output */
g_li:       .skip 260 * 4           /* HC down output + 4 injections */
g_inj:      .skip HC * 4            /* HC mix injections */
g_x:        .skip D * 4             /* mixed input to mixer / output */
g_o:        .skip D * 4             /* mixer output */
g_logits:   .skip VOCAB * 4         /* step logits */
g_moe_log:  .skip EXPERTS * 4       /* MoE router logits/probabilities */
g_sel:      .skip TOPK * 4          /* selected expert indices */
g_w:        .skip TOPK * 4          /* normalized expert weights */
    .ifdef GB10
g_tgate:    .skip FF * 4 * TOPK     /* expert gate/silu-mul buffer, 8 ranks */
g_tup:      .skip FF * 4 * TOPK     /* expert up buffer, 8 ranks */
g_tout:     .skip D * 4 * TOPK      /* expert down output, 8 ranks */
    .else
g_tgate:    .skip FF * 4            /* expert gate/silu-mul buffer */
g_tup:      .skip FF * 4            /* expert up buffer */
g_tout:     .skip D * 4             /* expert down output */
    .endif

    .text

    .ifdef GB10
/* Grouped expert launch: caller sets x2 input, ranks come from g_sel. */
.macro GB_EXPERTS slot, dst
    mov     w0, w19
    mov     w1, #\slot
    adrp    x3, \dst
    add     x3, x3, :lo12:\dst
    adrp    x4, g_sel
    add     x4, x4, :lo12:g_sel
    bl      gb_experts
    cbz     w0, .Lgb_ok\@
    b       q4_gpu_error
.Lgb_ok\@:
.endm
    .endif

/* ===================================================================
 * vector sigmoid in place: x0 = f32*, x1 = count
 * =================================================================== */
graph_sigmoid_vec:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lsg_loop:
    cmp     x20, #4
    b.lo    .Lsg_tail
    ldr     q16, [x19]
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fmov    v17.4s, #1.0
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fdiv    v1.4s, v1.4s, v0.4s
    str     q1, [x19], #16
    sub     x20, x20, #4
    b       .Lsg_loop
.Lsg_tail:
    cbz     x20, .Lsg_done
    ldr     s16, [x19]
    dup     v16.4s, v16.s[0]
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fmov    v17.4s, #1.0
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fdiv    v1.4s, v1.4s, v0.4s
    str     s1, [x19], #4
    sub     x20, x20, #1
    b       .Lsg_tail
.Lsg_done:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* scalar sigmoid: s0 in/out */
graph_sigmoid_scalar:
    str     x30, [sp, #-16]!
    dup     v16.4s, v0.s[0]
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fmov    v17.4s, #1.0
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fdiv    v1.4s, v1.4s, v0.4s
    fmov    s0, s1
    ldr     x30, [sp], #16
    ret

/* ===================================================================
 * silu in place: x0 = f32*, x1 = count
 * stable form exp(-abs(x)), matching shared/math.S silu_mul.
 * =================================================================== */
graph_silu_inplace:
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lsu_loop:
    cmp     x20, #4
    b.lo    .Lsu_tail
    ldr     q16, [x19]
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fmov    v17.4s, #1.0
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v1.4s, v16.4s
    fdiv    v1.4s, v1.4s, v0.4s
    str     q1, [x19], #16
    sub     x20, x20, #4
    b       .Lsu_loop
.Lsu_tail:
    cbz     x20, .Lsu_done
    ldr     s16, [x19]
    dup     v16.4s, v16.s[0]
    fabs    v0.4s, v16.4s
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fmov    v17.4s, #1.0
    fcmlt   v1.4s, v16.4s, #0.0
    bsl     v1.16b, v0.16b, v17.16b
    fadd    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v1.4s, v16.4s
    fdiv    v1.4s, v1.4s, v0.4s
    str     s1, [x19], #4
    sub     x20, x20, #1
    b       .Lsu_tail
.Lsu_done:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* ===================================================================
 * stable top-8 descending selection.
 * x0 = probabilities (f32[256], consumed), x1 = indices (u32[8]),
 * x2 = selected probabilities (f32[8]). Ties keep lower index first.
 * =================================================================== */
graph_topk:
    movz    w6, #0xff80, lsl #16        /* -inf bits */
    mov     w3, #0
.Ltk_k:
    mov     x5, xzr
    fmov    s1, w6
    mov     w4, #0
.Ltk_i:
    ldr     s0, [x0, x4, lsl #2]
    fcmp    s0, s1
    b.le    .Ltk_skip
    fmov    s1, s0
    mov     x5, x4
.Ltk_skip:
    add     w4, w4, #1
    cmp     w4, #EXPERTS
    b.lo    .Ltk_i
    str     w5, [x1, x3, lsl #2]
    str     s1, [x2, x3, lsl #2]
    str     w6, [x0, x5, lsl #2]
    add     w3, w3, #1
    cmp     w3, #TOPK
    b.lo    .Ltk_k
    ret

/* ===================================================================
 * Hyper-connection mix.
 * w0 = layer, w1 = norm slot, w2 = down slot, w3 = up slot,
 * w4 = has injection (1: 260-row down + 4 inj; 0: 256-row output down).
 * Reads g_res, writes g_x[2048] and (if injected) g_inj[4].
 * =================================================================== */
graph_hc_mix:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    str     x30, [sp, #64]
    mov     w19, w0                     /* layer */
    mov     w20, w1                     /* norm slot */
    mov     w21, w2                     /* down slot */
    mov     w22, w3                     /* up slot */
    mov     w23, w4                     /* has injection */

    mov     w0, w19
    mov     w1, w20
    bl      q4_tensor                   /* x0 = norm weights */
    mov     x24, x0

    mov     w25, #0
.Lhcm_rms:
    cmp     w25, #HC
    b.hs    .Lhcm_rms_done
    adrp    x0, g_xn
    add     x0, x0, :lo12:g_xn
    adrp    x1, g_res
    add     x1, x1, :lo12:g_res
    mov     x2, x24
    lsl     x4, x25, #13                /* 2048 floats = 8192 bytes */
    add     x0, x0, x4
    add     x1, x1, x4
    add     x2, x2, x4
    mov     x3, #D
    movz    w5, #EPS_LO
    movk    w5, #EPS_HI, lsl #16
    fmov    s0, w5
    bl      rmsnorm
    add     w25, w25, #1
    b       .Lhcm_rms
.Lhcm_rms_done:

    mov     w0, w19
    mov     w1, w21
    adrp    x2, g_xn
    add     x2, x2, :lo12:g_xn
    adrp    x3, g_li
    add     x3, x3, :lo12:g_li
    mov     w4, #0
    bl      q4_mm
    /* down result / hyper_connection.count (4) */
    adrp    x1, g_li
    add     x1, x1, :lo12:g_li
    mov     w2, #65                     /* 260 / 4 */
    mov     w3, #64                     /* 256 / 4 */
    cmp     w23, #0
    csel    w2, w2, w3, ne
    fmov    v1.4s, #0.25
.Lhcm_div:
    ldr     q0, [x1]
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x1], #16
    subs    w2, w2, #1
    b.ne    .Lhcm_div

    cmp     w23, #0
    b.eq    .Lhcm_no_inj
    adrp    x1, g_li
    add     x1, x1, :lo12:g_li
    ldr     q0, [x1, #1024]             /* rows 256..259 */
    adrp    x2, g_inj
    add     x2, x2, :lo12:g_inj
    str     q0, [x2]
.Lhcm_no_inj:

    adrp    x0, g_li
    add     x0, x0, :lo12:g_li
    mov     x1, #256
    bl      graph_silu_inplace

    mov     w0, w19
    mov     w1, w22
    adrp    x2, g_li
    add     x2, x2, :lo12:g_li
    adrp    x3, g_gate
    add     x3, x3, :lo12:g_gate
    mov     w4, #0
    bl      q4_mm

    adrp    x0, g_gate
    add     x0, x0, :lo12:g_gate
    mov     x1, #HC_N
    bl      graph_sigmoid_vec

    /* mixed = mean over 4 streams of xn * sigmoid(gate) */
    adrp    x0, g_xn
    add     x0, x0, :lo12:g_xn
    adrp    x1, g_gate
    add     x1, x1, :lo12:g_gate
    adrp    x2, g_x
    add     x2, x2, :lo12:g_x
    mov     w3, #D / 4
    fmov    v17.4s, #0.25
.Lhcm_mean:
    ldr     q0, [x0]
    ldr     q1, [x1]
    fmul    v16.4s, v0.4s, v1.4s
    ldr     q0, [x0, #8192]
    ldr     q1, [x1, #8192]
    fmla    v16.4s, v0.4s, v1.4s
    ldr     q0, [x0, #16384]
    ldr     q1, [x1, #16384]
    fmla    v16.4s, v0.4s, v1.4s
    ldr     q0, [x0, #24576]
    ldr     q1, [x1, #24576]
    fmla    v16.4s, v0.4s, v1.4s
    fmul    v16.4s, v16.4s, v17.4s
    str     q16, [x2], #16
    add     x0, x0, #16
    add     x1, x1, #16
    subs    w3, w3, #1
    b.ne    .Lhcm_mean

    ldr     x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

/* ===================================================================
 * Hyper-connection combine:
 * x0 = residual f32[8192], x1 = out f32[2048], x2 = inj f32[4].
 * residual[c*D + i] += 2*sigmoid(inj[c]) * out[i].
 * =================================================================== */
graph_hc_combine:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0                     /* residual */
    mov     x20, x1                     /* out */
    mov     x21, x2                     /* inj */
    mov     x0, x21
    mov     x1, #HC
    bl      graph_sigmoid_vec
    mov     x2, #0
.Lhcc_stream:
    ldr     s0, [x21, x2, lsl #2]
    fmov    s1, #2.0
    fmul    s0, s0, s1
    dup     v16.4s, v0.s[0]
    mov     x3, x2
    lsl     x3, x3, #13
    add     x4, x19, x3
    mov     x5, x20
    mov     w6, #D / 4
.Lhcc_copy:
    ldr     q0, [x4]
    ldr     q1, [x5], #16
    fmla    v0.4s, v1.4s, v16.4s
    str     q0, [x4], #16
    subs    w6, w6, #1
    b.ne    .Lhcc_copy
    add     x2, x2, #1
    cmp     x2, #HC
    b.lo    .Lhcc_stream
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* ===================================================================
 * q4_moe(w0=layer, x1=input f32[2048], x2=dst f32[2048], w3=pos)
 * softmax over 256 router logits, stable top-8, weighted expert sum,
 * plus sigmoid-gated shared expert.
 * =================================================================== */
q4_moe:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2

    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_INP
    mov     x2, x20
    adrp    x3, g_moe_log
    add     x3, x3, :lo12:g_moe_log
    mov     w4, #0
    bl      q4_mm

    adrp    x0, g_moe_log
    add     x0, x0, :lo12:g_moe_log
    mov     x1, #EXPERTS
    bl      softmax

    adrp    x0, g_moe_log
    add     x0, x0, :lo12:g_moe_log
    adrp    x1, g_sel
    add     x1, x1, :lo12:g_sel
    adrp    x2, g_w
    add     x2, x2, :lo12:g_w
    bl      graph_topk

    adrp    x3, g_w
    add     x3, x3, :lo12:g_w
    mov     w4, #0
    mov     w5, #0
    fmov    s1, w5
.Lmoe_sum:
    ldr     s0, [x3, x4, lsl #2]
    fadd    s1, s1, s0
    add     w4, w4, #1
    cmp     w4, #TOPK
    b.lo    .Lmoe_sum
    fmov    s2, #1.0
    fdiv    s2, s2, s1
    mov     w4, #0
.Lmoe_norm:
    ldr     s0, [x3, x4, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x3, x4, lsl #2]
    add     w4, w4, #1
    cmp     w4, #TOPK
    b.lo    .Lmoe_norm

    mov     x2, x21
    mov     w3, #D / 4
    movi    v0.4s, #0
.Lmoe_zero:
    str     q0, [x2], #16
    subs    w3, w3, #1
    b.ne    .Lmoe_zero

    .ifdef GB10
    mov     x2, x20
    GB_EXPERTS SLOT_FFN_GATE_EXPS, g_tgate
    mov     x2, x20
    GB_EXPERTS SLOT_FFN_UP_EXPS, g_tup

    adrp    x0, g_tgate
    add     x0, x0, :lo12:g_tgate
    adrp    x1, g_tup
    add     x1, x1, :lo12:g_tup
    mov     x2, #FF * TOPK
    bl      silu_mul

    adrp    x2, g_tgate
    add     x2, x2, :lo12:g_tgate
    GB_EXPERTS SLOT_FFN_DOWN_EXPS, g_tout

    mov     w22, #0
.Lmoe_acc:
    adrp    x4, g_w
    add     x4, x4, :lo12:g_w
    ldr     s0, [x4, x22, lsl #2]
    mov     x0, x21
    adrp    x1, g_tout
    add     x1, x1, :lo12:g_tout
    lsl     x5, x22, #13               /* rank * D * 4 bytes */
    add     x1, x1, x5
    mov     x2, #D
    bl      saxpy_f32
    add     w22, w22, #1
    cmp     w22, #TOPK
    b.lo    .Lmoe_acc
    .else
    mov     w22, #0
.Lmoe_k:
    cmp     w22, #TOPK
    b.hs    .Lmoe_shared
    adrp    x4, g_sel
    add     x4, x4, :lo12:g_sel
    ldr     w23, [x4, x22, lsl #2]

    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_EXPS
    mov     x2, x20
    adrp    x3, g_tgate
    add     x3, x3, :lo12:g_tgate
    mov     w4, w23
    bl      q4_mm

    mov     w0, w19
    mov     w1, #SLOT_FFN_UP_EXPS
    mov     x2, x20
    adrp    x3, g_tup
    add     x3, x3, :lo12:g_tup
    mov     w4, w23
    bl      q4_mm

    adrp    x0, g_tgate
    add     x0, x0, :lo12:g_tgate
    adrp    x1, g_tup
    add     x1, x1, :lo12:g_tup
    mov     x2, #FF
    bl      silu_mul

    mov     w0, w19
    mov     w1, #SLOT_FFN_DOWN_EXPS
    adrp    x2, g_tgate
    add     x2, x2, :lo12:g_tgate
    adrp    x3, g_tout
    add     x3, x3, :lo12:g_tout
    mov     w4, w23
    bl      q4_mm

    adrp    x4, g_w
    add     x4, x4, :lo12:g_w
    ldr     s0, [x4, x22, lsl #2]
    mov     x0, x21
    adrp    x1, g_tout
    add     x1, x1, :lo12:g_tout
    mov     x2, #D
    bl      saxpy_f32
    add     w22, w22, #1
    b       .Lmoe_k
    .endif

.Lmoe_shared:
    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_SHEXP
    mov     x2, x20
    adrp    x3, g_tgate
    add     x3, x3, :lo12:g_tgate
    mov     w4, #0
    bl      q4_mm

    mov     w0, w19
    mov     w1, #SLOT_FFN_UP_SHEXP
    mov     x2, x20
    adrp    x3, g_tup
    add     x3, x3, :lo12:g_tup
    mov     w4, #0
    bl      q4_mm

    adrp    x0, g_tgate
    add     x0, x0, :lo12:g_tgate
    adrp    x1, g_tup
    add     x1, x1, :lo12:g_tup
    mov     x2, #FF
    bl      silu_mul

    mov     w0, w19
    mov     w1, #SLOT_FFN_DOWN_SHEXP
    adrp    x2, g_tgate
    add     x2, x2, :lo12:g_tgate
    adrp    x3, g_tout
    add     x3, x3, :lo12:g_tout
    mov     w4, #0
    bl      q4_mm

    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_INP_SHEXP
    bl      q4_tensor
    mov     x5, x0
    mov     w3, w1
    mov     x1, x20
    mov     x0, x5
    bl      q4_dot
    bl      graph_sigmoid_scalar

    mov     x0, x21
    adrp    x1, g_tout
    add     x1, x1, :lo12:g_tout
    mov     x2, #D
    bl      saxpy_f32

    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ===================================================================
 * q4_step(x0=uint32 token history base, w1=position, w2=want_logits)
 * -> x0 = g_logits f32[248320] when want_logits != 0, else NULL.
 * =================================================================== */
q4_step:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    mov     x19, x0
    mov     w20, w1
    mov     w21, w2
    ldr     w24, [x19, x20, lsl #2]     /* token at position */

    mov     w0, #40
    mov     w1, #SLOT_GLOBAL_TOKEN_EMBD
    bl      q4_tensor                   /* x0 raw, w2 cols */
    mov     x23, x0
    mov     w3, w2
    mul     x3, x24, x3
    lsl     x3, x3, #1                  /* BF16 row stride */
    add     x23, x23, x3

    adrp    x4, g_res
    add     x4, x4, :lo12:g_res
    mov     w5, #D / 8
.Lstep_emb:
    ldr     q0, [x23], #16
    shll    v1.4s, v0.4h, #16
    shll2   v2.4s, v0.8h, #16
    str     q1, [x4], #16
    str     q2, [x4], #16
    subs    w5, w5, #1
    b.ne    .Lstep_emb

    /* tile embedding into the 4 residual streams */
    mov     w7, #1
.Lstep_tile:
    cmp     w7, #HC
    b.hs    .Lstep_tile_done
    lsl     x8, x7, #13
    adrp    x4, g_res
    add     x4, x4, :lo12:g_res
    add     x5, x4, x8
    mov     x9, x4
    mov     w10, #D * 4 / 16
.Lstep_copy:
    ldr     q0, [x9], #16
    str     q0, [x5], #16
    subs    w10, w10, #1
    b.ne    .Lstep_copy
    add     w7, w7, #1
    b       .Lstep_tile
.Lstep_tile_done:

    mov     w22, #0
.Lstep_layer:
    cmp     w22, #40
    b.hs    .Lstep_layers_done
    /* metadata qwen4exp.ple.layers = [1] */
    cmp     w22, #1
    b.ne    .Lstep_no_ple
    adrp    x0, g_res
    add     x0, x0, :lo12:g_res
    mov     x1, x19
    mov     w2, w20
    bl      q4_ple
.Lstep_no_ple:
    mov     w0, w22
    mov     w1, #SLOT_HC_ATTN_NORM
    mov     w2, #SLOT_HC_ATTN_DOWN
    mov     w3, #SLOT_HC_ATTN_UP
    mov     w4, #1
    bl      graph_hc_mix

    /* metadata recurrent_layers: full attention at l % 4 == 3 */
    and     w5, w22, #3
    cmp     w5, #3
    b.eq    .Lstep_attn
    mov     w0, w22
    adrp    x1, g_x
    add     x1, x1, :lo12:g_x
    adrp    x2, g_o
    add     x2, x2, :lo12:g_o
    mov     w3, w20
    bl      q4_gdn
    b       .Lstep_mixer_done
.Lstep_attn:
    mov     w0, w22
    adrp    x1, g_x
    add     x1, x1, :lo12:g_x
    adrp    x2, g_o
    add     x2, x2, :lo12:g_o
    mov     w3, w20
    bl      q4_attn
.Lstep_mixer_done:
    adrp    x0, g_res
    add     x0, x0, :lo12:g_res
    adrp    x1, g_o
    add     x1, x1, :lo12:g_o
    adrp    x2, g_inj
    add     x2, x2, :lo12:g_inj
    bl      graph_hc_combine

    mov     w0, w22
    mov     w1, #SLOT_HC_FFN_NORM
    mov     w2, #SLOT_HC_FFN_DOWN
    mov     w3, #SLOT_HC_FFN_UP
    mov     w4, #1
    bl      graph_hc_mix

    mov     w0, w22
    adrp    x1, g_x
    add     x1, x1, :lo12:g_x
    adrp    x2, g_o
    add     x2, x2, :lo12:g_o
    mov     w3, w20
    bl      q4_moe

    adrp    x0, g_res
    add     x0, x0, :lo12:g_res
    adrp    x1, g_o
    add     x1, x1, :lo12:g_o
    adrp    x2, g_inj
    add     x2, x2, :lo12:g_inj
    bl      graph_hc_combine

    add     w22, w22, #1
    b       .Lstep_layer
.Lstep_layers_done:

    cbz     w21, .Lstep_ret0
    /* final output HC down has 256 BF16 rows (no injection) */
    mov     w0, #40
    mov     w1, #SLOT_GLOBAL_OUT_NORM
    mov     w2, #SLOT_GLOBAL_OUT_DOWN
    mov     w3, #SLOT_GLOBAL_OUT_UP
    mov     w4, #0
    bl      graph_hc_mix

    mov     w0, #40
    mov     w1, #SLOT_GLOBAL_OUTPUT
    adrp    x2, g_x
    add     x2, x2, :lo12:g_x
    adrp    x3, g_logits
    add     x3, x3, :lo12:g_logits
    mov     w4, #0
    bl      q4_mm
    adrp    x0, g_logits
    add     x0, x0, :lo12:g_logits
    b       .Lstep_ret
.Lstep_ret0:
    mov     x0, xzr
.Lstep_ret:
    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret
