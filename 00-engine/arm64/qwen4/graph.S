/* Qwen4-35B-A3B (qwen4exp) AArch64 graph: hyper-connections, MoE, step.
 * Target: AArch64 ABI v1, single sequence up to 64 tokens
 * (2048 under GB_RESIDENT).
 * Uses shared/arm64/math.S and 01-qwen3-inference/arm64/attention.S.
 * All scratch state is static .bss (zero at program start).
 */
    .text
.ifdef GB_RESIDENT
    .include "batch.inc"
.endif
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
.if (g_tup - g_tgate) != FF * 4 * TOPK
    .err "g_tup must immediately follow g_tgate"
.endif
g_tout:     .skip D * 4 * TOPK      /* expert down output, 8 ranks */
/* GB10 layer-major prefill tile buffers (up to 8 positions). */
.balign 64
gbt_res:    .skip 8 * 32768          /* residual states, 4 streams/position */
gbt_xn:     .skip 8 * 32768          /* RMS-normalized streams, packed */
.ifndef GB_RESIDENT
gbt_gate:   .skip 8 * 32768          /* HC up output, packed */
.endif
gbt_x:      .skip 8 * 8192           /* mixed mixer inputs */
.ifndef GB_RESIDENT
gbt_li:     .skip 8 * 260 * 4        /* HC down outputs, 260 f32/position */
gbt_lip:    .skip 8 * 256 * 4        /* compacted silu inputs, 256 f32/position */
.endif
gbt_inj:    .skip 8 * HC * 4         /* HC injections, 4 f32/position */
    .else
g_tgate:    .skip FF * 4            /* expert gate/silu-mul buffer */
g_tup:      .skip FF * 4            /* expert up buffer */
g_tout:     .skip D * 4             /* expert down output */
    .endif
.ifdef GB_RESIDENT
    .balign 32
g_shared:   .skip D * 4             /* shared FFN result, survives g_tout */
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
.ifdef GB_RESIDENT
    cbz     w23, .Lhcm_no_fused
    cmp     w21, #SLOT_HC_FFN_DOWN
    b.ne    .Lhcm_hc_pair
    /* FFN HC mix (slot 4): fuse the HC trio with the shared router pair
     * in one five-node batch.  .Lshared_hc returns g_x, g_inj, g_shared
     * and g_moe_log populated for q4_step's precomputed MoE entry. */
    mov     w0, w19
    adrp    x1, g_x
    add     x1, x1, :lo12:g_x
    adrp    x2, g_shared
    add     x2, x2, :lo12:g_shared
    bl      .Lshared_hc
    cbnz    w0, q4_gpu_error
    b       .Lhcm_return
.Lhcm_hc_pair:
    mov     w0, w19
    mov     w1, w21
    adrp    x2, g_xn
    add     x2, x2, :lo12:g_xn
    adrp    x3, g_x
    add     x3, x3, :lo12:g_x
    adrp    x4, g_inj
    add     x4, x4, :lo12:g_inj
    bl      gb_hc_pair
    cbnz    w0, q4_gpu_error
    b       .Lhcm_return
.Lhcm_no_fused:
.endif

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

.Lhcm_after_up:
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

.Lhcm_return:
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
 * Under GB_RESIDENT, exported q4_moe sets the internal precomputed flag
 * w4=0 and runs gb_shared_router; .Lmoe_precomputed sets w4=1 for q4_step,
 * whose fused slot-4 graph_hc_mix already filled g_moe_log and g_shared,
 * so the shared_router launch is skipped with logits untouched.  The
 * default build has no flag path.
 * =================================================================== */
.ifdef GB_RESIDENT
q4_moe:
    mov     w4, #0
    b       .Lmoe_entry
.Lmoe_precomputed:
    mov     w4, #1
.Lmoe_entry:
.else
q4_moe:
.endif
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2

.ifdef GB_RESIDENT
    cbnz    w4, .Lmoe_router_done
    mov     w0, w19
    mov     x1, x20
    adrp    x2, g_shared
    add     x2, x2, :lo12:g_shared
    bl      gb_shared_router
    cbz     w0, .Lmoe_router_done
    b       q4_gpu_error
.Lmoe_router_done:
.else
    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_INP
    mov     x2, x20
    adrp    x3, g_moe_log
    add     x3, x3, :lo12:g_moe_log
    mov     w4, #0
    bl      q4_mm
.endif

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
.ifdef GB_RESIDENT
    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_EXPS
    mov     x2, x20
    adrp    x3, g_tout
    add     x3, x3, :lo12:g_tout
    adrp    x4, g_sel
    add     x4, x4, :lo12:g_sel
    bl      gb_routed
    cbnz    w0, q4_gpu_error
.else
    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_EXPS
    mov     x2, x20
    adrp    x3, g_tgate
    add     x3, x3, :lo12:g_tgate
    adrp    x4, g_sel
    add     x4, x4, :lo12:g_sel
    bl      gb_gate_up
    cbz     w0, .Lmoe_gu_ok
    b       q4_gpu_error
.Lmoe_gu_ok:

    adrp    x0, g_tgate
    add     x0, x0, :lo12:g_tgate
    adrp    x1, g_tup
    add     x1, x1, :lo12:g_tup
    mov     x2, #FF * TOPK
    bl      silu_mul

    adrp    x2, g_tgate
    add     x2, x2, :lo12:g_tgate
    GB_EXPERTS SLOT_FFN_DOWN_EXPS, g_tout
.endif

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
.ifndef GB_RESIDENT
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
.endif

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
.ifdef GB_RESIDENT
    adrp    x1, g_shared
    add     x1, x1, :lo12:g_shared
.else
    adrp    x1, g_tout
    add     x1, x1, :lo12:g_tout
.endif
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
.ifdef GB_RESIDENT
    /* Preload is fixed on entry: reject sticky -1 before any work. */
    adrp    x9, gb_preload_gpu
    add     x9, x9, :lo12:gb_preload_gpu
    ldr     x22, [x9]
    cmn     x22, #1
    b.eq    q4_gpu_error
.endif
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
.ifdef GB_RESIDENT
    cbz     x22, .Lstep_layers_legacy
    adrp    x0, g_res
    add     x0, x0, :lo12:g_res
    mov     x1, x19
    mov     w2, w20
    bl      gb_decode_blocks
    cbnz    w0, q4_gpu_error
    b       .Lstep_layers_done
.Lstep_layers_legacy:
.endif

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
.ifdef GB_RESIDENT
    bl      .Lmoe_precomputed
.else
    bl      q4_moe
.endif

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

.ifdef GB10
/* ===================================================================
 * Batched hyper-connection mix over a prefill tile.
 * w0 = layer, w1 = norm slot, w2 = down slot, w3 = up slot,
 * w4 = batch 1..8.  Reads gbt_res, writes gbt_x and gbt_inj.
 * =================================================================== */
.Lprefill_hc:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w19, w0                     /* layer */
    mov     w21, w2                     /* down slot */
    mov     w22, w3                     /* up slot */
    mov     w23, w4                     /* batch */

    mov     w0, w19
    bl      q4_tensor                   /* x0 = norm weights */
    mov     x24, x0

    /* RMS-normalize each stream of each position into packed xn. */
    mov     w25, #0                     /* j */
.Lhc_rms_j:
    cmp     w25, w23
    b.hs    .Lhc_rms_done
    mov     w26, #0                     /* stream */
.Lhc_rms_c:
    cmp     w26, #HC
    b.hs    .Lhc_rms_c_done
    lsl     x9, x25, #15                /* j * 32768 */
    lsl     x10, x26, #13               /* stream * 8192 */
    adrp    x0, gbt_xn
    add     x0, x0, :lo12:gbt_xn
    add     x0, x0, x9
    add     x0, x0, x10
    adrp    x1, gbt_res
    add     x1, x1, :lo12:gbt_res
    add     x1, x1, x9
    add     x1, x1, x10
    mov     x2, x24
    add     x2, x2, x10
    mov     x3, #D
    movz    w5, #EPS_LO
    movk    w5, #EPS_HI, lsl #16
    fmov    s0, w5
    bl      rmsnorm
    add     w26, w26, #1
    b       .Lhc_rms_c
.Lhc_rms_c_done:
    add     w25, w25, #1
    b       .Lhc_rms_j
.Lhc_rms_done:
.ifdef GB_RESIDENT
    mov     w0, w19
    mov     w1, w21
    adrp    x2, gbt_xn
    add     x2, x2, :lo12:gbt_xn
    adrp    x3, gbt_x
    add     x3, x3, :lo12:gbt_x
    adrp    x4, gbt_inj
    add     x4, x4, :lo12:gbt_inj
    mov     w5, w23
    bl      gb_hc_tile
    cbz     w0, .Lhc_x_done
    b       q4_gpu_error
.else

    mov     w0, w19
    mov     w1, w21
    adrp    x2, gbt_xn
    add     x2, x2, :lo12:gbt_xn
    adrp    x3, gbt_li
    add     x3, x3, :lo12:gbt_li
    mov     w4, w23
    bl      gb_hc_mm
    cbz     w0, .Lhc_down_ok
    b       q4_gpu_error
.Lhc_down_ok:

    /* Scale 260 rows by 1/4, save 4 injections, silu first 256, pack. */
    mov     w25, #0
.Lhc_li_j:
    cmp     w25, w23
    b.hs    .Lhc_li_done
    mov     x26, #1040                  /* 260 * 4 */
    mul     x26, x25, x26
    adrp    x27, gbt_li
    add     x27, x27, :lo12:gbt_li
    add     x27, x27, x26
    mov     x9, x27
    mov     w10, #65                    /* 260 / 4 */
    fmov    v1.4s, #0.25
.Lhc_scale:
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x9], #16
    subs    w10, w10, #1
    b.ne    .Lhc_scale
    ldr     q0, [x27, #1024]            /* rows 256..259 */
    lsl     x9, x25, #4
    adrp    x10, gbt_inj
    add     x10, x10, :lo12:gbt_inj
    str     q0, [x10, x9]
    mov     x0, x27
    mov     x1, #256
    bl      graph_silu_inplace
    lsl     x9, x25, #10                /* j * 1024 bytes */
    adrp    x10, gbt_lip
    add     x10, x10, :lo12:gbt_lip
    add     x10, x10, x9
    mov     x0, x27
    mov     w11, #64                    /* 256 floats / 4 */
.Lhc_pack:
    ldr     q0, [x0], #16
    str     q0, [x10], #16
    subs    w11, w11, #1
    b.ne    .Lhc_pack
    add     w25, w25, #1
    b       .Lhc_li_j
.Lhc_li_done:

    mov     w0, w19
    mov     w1, w22
    adrp    x2, gbt_lip
    add     x2, x2, :lo12:gbt_lip
    adrp    x3, gbt_gate
    add     x3, x3, :lo12:gbt_gate
    mov     w4, w23
    bl      gb_hc_mm
    cbz     w0, .Lhc_up_ok
    b       q4_gpu_error
.Lhc_up_ok:

    /* sigmoid(up), then mean of xn * sigmoid(up) across 4 streams. */
    mov     w25, #0
.Lhc_x_j:
    cmp     w25, w23
    b.hs    .Lhc_x_done
    lsl     x26, x25, #15
    adrp    x27, gbt_gate
    add     x27, x27, :lo12:gbt_gate
    add     x27, x27, x26
    mov     x0, x27
    mov     x1, #HC_N
    bl      graph_sigmoid_vec
    adrp    x0, gbt_xn
    add     x0, x0, :lo12:gbt_xn
    add     x0, x0, x26
    mov     x1, x27
    lsl     x9, x25, #13
    adrp    x2, gbt_x
    add     x2, x2, :lo12:gbt_x
    add     x2, x2, x9
    mov     w3, #D / 4
    fmov    v17.4s, #0.25
.Lhc_mean:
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
    b.ne    .Lhc_mean
    add     w25, w25, #1
    b       .Lhc_x_j
.endif
.Lhc_x_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

/* ===================================================================
 * q4_prefill(x0 = token history, w1 = start position, w2 = count 1..8)
 * Layer-major output-free prefill: embeddings, 40 layers, ascending
 * positions within each layer, no final output HC/head.
 * =================================================================== */
    .globl  q4_prefill
    .type   q4_prefill, %function
q4_prefill:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                     /* token history */
    mov     w21, w1                     /* start position */
    mov     w22, w2                     /* batch */
.ifdef GB_RESIDENT
    /* --preload is fixed on entry. Preload uses the GPU plan for prefill
     * and decode; lazy mode keeps the CPU path. Fatal state rejects. */
    adrp    x9, gb_preload_gpu
    add     x9, x9, :lo12:gb_preload_gpu
    ldr     x10, [x9]
    cbz     x10, .Lpf_lazy_check
    cmn     x10, #1
    b.eq    q4_gpu_error
    adrp    x9, gb_layer_state
    add     x9, x9, :lo12:gb_layer_state
    ldr     w10, [x9]
    cmp     w10, #1
    b.hi    q4_gpu_error
    /* Exactly 8 tokens use one GPU tile; other counts use serial q4_step
     * decode without duplicate tile embedding or final head. */
    cmp     w22, #8
    b.ne    .Lpf_preload_steps
    mov     w20, #1
    b       .Lpf_embed
.Lpf_lazy_check:
    adrp    x9, gb_layer_state
    add     x9, x9, :lo12:gb_layer_state
    ldr     w10, [x9]
    cbnz    w10, q4_gpu_error
    mov     w20, #0
    b       .Lpf_embed
.Lpf_preload_steps:
    mov     w23, #0
.Lpf_step_loop:
    cmp     w23, w22
    b.hs    .Lpf_done
    mov     x0, x19
    add     w1, w21, w23
    mov     w2, wzr
    bl      q4_step
    add     w23, w23, #1
    b       .Lpf_step_loop
.Lpf_embed:
.endif

    /* Embed each prompt token into its four residual streams. */
    mov     w0, #40
    mov     w1, #SLOT_GLOBAL_TOKEN_EMBD
    bl      q4_tensor
    mov     x24, x0                     /* raw embedding weights */
    mov     w25, w2                     /* columns */
    mov     w23, #0
.Lpf_emb_j:
    cmp     w23, w22
    b.hs    .Lpf_emb_done
    add     w9, w21, w23
    ldr     w10, [x19, x9, lsl #2]
    mul     x3, x10, x25
    lsl     x3, x3, #1                  /* BF16 row stride */
    add     x3, x24, x3
    lsl     x8, x23, #15
    adrp    x4, gbt_res
    add     x4, x4, :lo12:gbt_res
    add     x4, x4, x8
    mov     x9, x4
    mov     w5, #D / 8
.Lpf_emb_loop:
    ldr     q0, [x3], #16
    shll    v1.4s, v0.4h, #16
    shll2   v2.4s, v0.8h, #16
    str     q1, [x4], #16
    str     q2, [x4], #16
    subs    w5, w5, #1
    b.ne    .Lpf_emb_loop
    mov     w6, #1
.Lpf_tile_c:
    cmp     w6, #HC
    b.hs    .Lpf_tile_done
    lsl     x7, x6, #13
    add     x5, x9, x7
    mov     x10, x9
    mov     w11, #D * 4 / 32
.Lpf_tile_copy:
    ldp     q0, q1, [x10], #32
    stp     q0, q1, [x5], #32
    subs    w11, w11, #1
    b.ne    .Lpf_tile_copy
    add     w6, w6, #1
    b       .Lpf_tile_c
.Lpf_tile_done:
    add     w23, w23, #1
    b       .Lpf_emb_j
.Lpf_emb_done:
.ifdef GB_RESIDENT
    cbnz    w20, .Lpf_preload_tile
.endif
    mov     w20, #0                     /* layer */
.Lpf_layer:
    cmp     w20, #40
    b.hs    .Lpf_done
    cmp     w20, #1
    b.ne    .Lpf_no_ple
    mov     w23, #0
.Lpf_ple_j:
    cmp     w23, w22
    b.hs    .Lpf_no_ple
    lsl     x9, x23, #15
    adrp    x0, gbt_res
    add     x0, x0, :lo12:gbt_res
    add     x0, x0, x9
    mov     x1, x19
    add     w2, w21, w23
    bl      q4_ple
    add     w23, w23, #1
    b       .Lpf_ple_j
.Lpf_no_ple:

    mov     w0, w20
    mov     w1, #SLOT_HC_ATTN_NORM
    mov     w2, #SLOT_HC_ATTN_DOWN
    mov     w3, #SLOT_HC_ATTN_UP
    mov     w4, w22
    bl      .Lprefill_hc

    /* Sequence mixer per position, ascending. */
.ifdef GB_RESIDENT
    /* Reuse gbt_xn (dead after HC until next FFN HC) for 1..4 projections. */
    and     w9, w20, #3
    cmp     w9, #3
    mov     w26, #14
    mov     w9, #21
    csel    w26, w9, w26, eq
    mov     w27, #49408
    mov     w9, #36864
    csel    w27, w9, w27, eq
    adrp    x28, gbt_xn
    add     x28, x28, :lo12:gbt_xn
.endif
    mov     w23, #0
.Lpf_mix_j:
    cmp     w23, w22
    b.hs    .Lpf_mix_done
.ifdef GB_RESIDENT
    tst     w23, #3
    b.ne    .Lpf_grp_proj
    lsl     x9, x23, #13
    adrp    x2, gbt_x
    add     x2, x2, :lo12:gbt_x
    add     x2, x2, x9
    mov     w0, w20
    mov     w1, w26
    mov     x3, x28
    sub     w4, w22, w23
    cmp     w4, #4
    mov     w9, #4
    csel    w4, w9, w4, hi
    bl      gb_project_many
    cbnz    w0, q4_gpu_error
.Lpf_grp_proj:
    and     w9, w23, #3
    madd    x1, x9, x27, x28
.else
    lsl     x9, x23, #13
    adrp    x1, gbt_x
    add     x1, x1, :lo12:gbt_x
    add     x1, x1, x9
.endif
    adrp    x2, g_o
    add     x2, x2, :lo12:g_o
    add     w3, w21, w23
    mov     w0, w20
    and     w5, w20, #3
    cmp     w5, #3
    b.eq    .Lpf_attn_call
.ifdef GB_RESIDENT
    bl      q4_gdn_projected
.else
    bl      q4_gdn
.endif
    b       .Lpf_mix_called
.Lpf_attn_call:
.ifdef GB_RESIDENT
    bl      q4_attn_projected
.else
    bl      q4_attn
.endif
.Lpf_mix_called:
    lsl     x9, x23, #15
    adrp    x0, gbt_res
    add     x0, x0, :lo12:gbt_res
    add     x0, x0, x9
    adrp    x1, g_o
    add     x1, x1, :lo12:g_o
    lsl     x10, x23, #4
    adrp    x2, gbt_inj
    add     x2, x2, :lo12:gbt_inj
    add     x2, x2, x10
    bl      graph_hc_combine
    add     w23, w23, #1
    b       .Lpf_mix_j
.Lpf_mix_done:

    /* Output-free prefill: layer 39 FFN has no consumer after K/V update. */
    cmp     w20, #39
    b.eq    .Lpf_next_layer

    mov     w0, w20
    mov     w1, #SLOT_HC_FFN_NORM
    mov     w2, #SLOT_HC_FFN_DOWN
    mov     w3, #SLOT_HC_FFN_UP
    mov     w4, w22
    bl      .Lprefill_hc

    mov     w23, #0
.Lpf_moe_j:
    cmp     w23, w22
    b.hs    .Lpf_next_layer
    mov     w0, w20
    lsl     x9, x23, #13
    adrp    x1, gbt_x
    add     x1, x1, :lo12:gbt_x
    add     x1, x1, x9
    adrp    x2, g_o
    add     x2, x2, :lo12:g_o
    add     w3, w21, w23
    bl      q4_moe
    lsl     x9, x23, #15
    adrp    x0, gbt_res
    add     x0, x0, :lo12:gbt_res
    add     x0, x0, x9
    adrp    x1, g_o
    add     x1, x1, :lo12:g_o
    lsl     x10, x23, #4
    adrp    x2, gbt_inj
    add     x2, x2, :lo12:gbt_inj
    add     x2, x2, x10
    bl      graph_hc_combine
    add     w23, w23, #1
    b       .Lpf_moe_j
.Lpf_next_layer:
    add     w20, w20, #1
    b       .Lpf_layer
.Lpf_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
.ifdef GB_RESIDENT
.Lpf_preload_tile:
    adrp    x0, gbt_res
    add     x0, x0, :lo12:gbt_res
    mov     x1, x19
    mov     w2, w21
    bl      gb_prefill_blocks
    cbnz    w0, q4_gpu_error
    b       .Lpf_done
.endif
    .size   q4_prefill, .-q4_prefill
.endif


.ifdef GB_RESIDENT
/* Validate one Q8_0 shared-expert tensor and map it into GB10 weights.
 * layer is in w19. Shape is columns/rows, expert stride must be zero.
 */
    .macro GB_SHEXP_WEIGHT reg, slot, cols, rows
    mov     w0, w19
    mov     w1, #\slot
    bl      q4_tensor
    cbz     x0, .Lsh_err_args
    cmp     w1, #8
    b.ne    .Lsh_err_args
    cmp     w2, #\cols
    b.ne    .Lsh_err_args
    cmp     w3, #\rows
    b.ne    .Lsh_err_args
    cbnz    x4, .Lsh_err_args
    mov     x1, #0x110000
    bl      gb_weights
    cbz     x0, .Lsh_err_weights
    mov     \reg, x0
    .endm

/* Validate the raw F32 router matrix (K=D, M=EXPERTS, no expert stride)
 * and map its 0x200000 bytes into GB10 weights. layer is in w19.
 */
    .macro GB_ROUTER_WEIGHT reg
    mov     w0, w19
    mov     w1, #SLOT_FFN_GATE_INP
    bl      q4_tensor
    cbz     x0, .Lsh_err_args
    cbnz    w1, .Lsh_err_args           /* F32 type 0 */
    cmp     w2, #D
    b.ne    .Lsh_err_args
    cmp     w3, #EXPERTS
    b.ne    .Lsh_err_args
    cbnz    x4, .Lsh_err_args           /* no expert stride */
    mov     x1, #0x200000               /* D * EXPERTS * 4 bytes */
    bl      gb_weights
    cbz     x0, .Lsh_err_weights
    mov     \reg, x0
    .endm

/* Fused router + shared expert FFN in one 2-node GB10 batch.
 * gb_shared_router(w0 = layer, x1 = input f32[2048], x2 = dst f32[2048])
 * -> w0 = 0 ok, nonzero error. Caller passes g_shared as dst.
 * .Lshared_hc is the fused entry used by slot-4 graph_hc_mix:
 * (w0 = layer, x1 = &g_x mean output, x2 = &g_shared); it skips the
 * input copy and launches gb_hc_ffn with these two validated nodes as
 * trailing batch slots, so HC supplies ID1's X and copies g_x/g_inj.
 * Scratch layout: input X at +0x20000; ID2 final shared output at +0;
 * the shared GU SiLU-mul gate*up result is in gb_intermediate+0 (not
 * scratch+0x10000); Y2 (+0x24000) holds the 256 router logits. Node 0
 * ID1 is the
 * Q8_0 shared gate+up with 256 appended F32 router CTAs (grid 384);
 * node 1 ID2 is the Q8_0 down. Router logits are copied to g_moe_log
 * after the batch, then shared output from +0 is copied to dst.
 */
    .balign 4
    .type gb_shared_router, %function
gb_shared_router:
    mov     w3, #0                      /* standalone: copy CPU X */
    b       .Lsh_entry
.Lshared_hc:
    mov     w3, #1                      /* fused FFN: HC supplies ID1 X */
.Lsh_entry:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #288
    mov     w27, w3

    cbz     x1, .Lsh_err_args
    cbz     x2, .Lsh_err_args
    cmp     w0, #40
    b.hs    .Lsh_err_args
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2

    bl      gb_scratch
    cbz     x0, .Lsh_err_scratch
    mov     x22, x0
    add     x28, x22, #0x24000          /* router logits Y2 */

    /* router: F32 K=D M=EXPERTS; gate/up: Q8_0 K=D M=FF; down: Q8_0 K=FF M=D. */
    GB_ROUTER_WEIGHT x26
    GB_SHEXP_WEIGHT x23, SLOT_FFN_GATE_SHEXP, D, FF
    GB_SHEXP_WEIGHT x24, SLOT_FFN_UP_SHEXP, D, FF
    GB_SHEXP_WEIGHT x25, SLOT_FFN_DOWN_SHEXP, FF, D

    /* Scratch X (+0x20000) = input f32[2048] unless the fused HC
     * batch writes it from node 2's mixed-row output. */
    cbnz    w27, .Lsh_no_copy
    mov     x0, x20
    add     x1, x22, #0x20000
    mov     x2, #8192
    bl      gb_copy16
.Lsh_no_copy:

    /* Zero both 144-byte batch nodes; unused c0 slots stay zero. */
    GB_ZERO_NODES 2
    adrp    x14, gb_intermediate
    ldr     x14, [x14, :lo12:gb_intermediate]

    /* Node 0 ID1: Q8_0 fused gate+up+SiLU plus 256 appended F32 router
     * CTAs (row = ctaid_x - 128), grid 384, CTA 128. */
    str     x23, [sp, #0]
    add     x9, x22, #0x20000
    str     x9, [sp, #8]
    str     x14, [sp, #16]
    mov     w9, #512
    str     w9, [sp, #24]
    mov     w9, #2048
    str     w9, [sp, #28]
    mov     w9, #2176
    str     w9, [sp, #32]
    str     x24, [sp, #40]
    str     x26, [sp, #48]              /* c0 +0x190 Wrouter GPU ptr */
    str     x28, [sp, #56]              /* c0 +0x198 Yrouter scratch+0x24000 */
    GB_NODE 0, #1, #384

    /* Node 1: original FP32 Q8 GEMV, gb_intermediate -> X, grid 512, CTA 128. */
    add     x12, sp, #144
    str     x25, [x12, #0]
    str     x14, [x12, #8]
    str     x22, [x12, #16]
    mov     w9, #2048
    str     w9, [x12, #24]
    mov     w9, #512
    str     w9, [x12, #28]
    mov     w9, #544
    str     w9, [x12, #32]
    GB_NODE 1, #2, #512

    cbnz    w27, .Lsh_hc_launch
    mov     x0, sp
    mov     w1, #2
    bl      gb_launch_batch
    b       .Lsh_launched
.Lsh_hc_launch:
    mov     w0, w19
    adrp    x2, g_xn
    add     x2, x2, :lo12:g_xn
    mov     x3, x20
    adrp    x4, g_inj
    add     x4, x4, :lo12:g_inj
    mov     x6, sp
    bl      gb_hc_ffn
.Lsh_launched:
    cbnz    w0, .Lsh_done

    /* Copy 256 router floats from Y2 (+0x24000) to g_moe_log. */
    add     x0, x22, #0x24000
    adrp    x1, g_moe_log
    add     x1, x1, :lo12:g_moe_log
    mov     x2, #EXPERTS * 4
    bl      gb_copy16

    /* Copy final 2048 shared floats from scratch +0 to destination. */
    mov     x0, x22
    mov     x1, x21
    mov     x2, #8192
    bl      gb_copy16
    mov     w0, wzr
    b       .Lsh_done

.Lsh_err_args:
    mov     w0, #1
    b       .Lsh_done
.Lsh_err_scratch:
    mov     w0, #2
    b       .Lsh_done
.Lsh_err_weights:
    mov     w0, #3
.Lsh_done:
    add     sp, sp, #288
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size gb_shared_router, .-gb_shared_router
.endif

.ifdef GB_RESIDENT
    .include "layers.inc"
    .include "layer.S"
.endif
