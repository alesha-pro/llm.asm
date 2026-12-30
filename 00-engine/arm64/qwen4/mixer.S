/* ARMv8-A GDN and gated full-attention mixers for Qwen4-35B-A3B (qwen4exp).
 * Math follows upstream qwen4_ref.py (llm.asm, MITNC-1.0):
 *   gdn(): conv1d + L2 norm, delta-rule recurrence with sigmoid(z) output
 *          gate, per-head RMSNorm, ssm_out projection.
 *   attn(): head-interleaved q/gate, per-head q/k RMSNorm + partial RoPE
 *          (64 of 256 dims, base 1e7), GQA 2 KV heads, all cells selected
 *          for a sequence of at most 64 tokens (2048 under GB_RESIDENT),
 *          sigmoid(gate), out proj.
 * Static .bss holds the single-sequence state, initially zero.
 * Only q4_gdn and q4_attn are exported; shared math/attention helpers are
 * linked separately (shared/arm64/math.S, 01-qwen3-inference/arm64/attention.S).
 */
    .text
    .globl q4_gdn, q4_attn
.ifdef GB_RESIDENT
    .globl q4_gdn_projected, q4_attn_projected
    .hidden q4_gdn_projected, q4_attn_projected
.endif

/* ------------------------------------------------------------------ *
 * Local double-precision exp/log helpers (same algorithms as
 * shared/arm64/math.S, whose log_f64/exp_f64 are file-local there).
 * Clobber caller-saved registers only.
 * ------------------------------------------------------------------ */
mixer_exp_f64:
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    ldr     d1, [x10, :lo12:M_D_LOG2E]
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x0, d1
    ldr     d2, [x10, :lo12:M_D_LN2]
    fmsub   d0, d1, d2, d0
    ldr     d3, [x10, :lo12:M_D_E10]
    ldr     d4, [x10, :lo12:M_D_E9]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E8]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E7]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E6]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E5]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E4]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_E3]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_HALF]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x10, :lo12:M_D_ONE]
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d4
    add     x0, x0, #1023
    lsl     x0, x0, #52
    fmov    d2, x0
    fmul    d0, d3, d2
    ret

mixer_log_f64:
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    fmov    x1, d0
    lsr     x2, x1, #52
    sub     x2, x2, #1023
    ldr     x3, [x10, :lo12:M_D_LOWMASK]
    and     x1, x1, x3
    ldr     x3, [x10, :lo12:M_D_EXP1023]
    orr     x1, x1, x3
    fmov    d0, x1
    ldr     d1, [x10, :lo12:M_D_SQRT2]
    fcmp    d0, d1
    b.lo    .Lml_red
    ldr     d1, [x10, :lo12:M_D_HALF]
    fmul    d0, d0, d1
    add     x2, x2, #1
.Lml_red:
    ldr     d1, [x10, :lo12:M_D_ONE]
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3
    fmul    d2, d0, d0
    ldr     d3, [x10, :lo12:M_D_INV13]
    ldr     d4, [x10, :lo12:M_D_INV11]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, :lo12:M_D_INV9]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, :lo12:M_D_INV7]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, :lo12:M_D_INV5]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, :lo12:M_D_INV3]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x10, :lo12:M_D_ONE]
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0
    fadd    d3, d3, d3
    scvtf   d4, x2
    ldr     d5, [x10, :lo12:M_D_LN2]
    fmadd   d3, d4, d5, d3
    fmov    d0, d3
    ret

/* d0 = softplus(d0): x if x > 20, else log1p(exp(x)). */
mixer_softplus_f64:
    stp     x29, x30, [sp, #-16]!
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    ldr     d1, [x10, :lo12:M_D_20]
    fcmp    d0, d1
    b.gt    .Lsp_exit
    ldr     d1, [x10, :lo12:M_D_NEG80]
    fcmp    d0, d1
    b.lt    .Lsp_zero
    bl      mixer_exp_f64
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    ldr     d1, [x10, :lo12:M_D_SMALLE]
    fcmp    d0, d1
    b.lt    .Lsp_small
    ldr     d1, [x10, :lo12:M_D_ONE]
    fadd    d0, d0, d1
    bl      mixer_log_f64
    b       .Lsp_exit
.Lsp_small:
    fmul    d1, d0, d0
    ldr     d2, [x10, :lo12:M_D_HALF]
    fmsub   d0, d2, d1, d0
    b       .Lsp_exit
.Lsp_zero:
    fmov    d0, xzr
.Lsp_exit:
    ldp     x29, x30, [sp], #16
    ret

/* d0 = sigmoid(d0). */
mixer_sigmoid_f64:
    stp     x29, x30, [sp, #-16]!
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    ldr     d1, [x10, :lo12:M_D_80]
    fmin    d0, d0, d1
    ldr     d2, [x10, :lo12:M_D_NEG80]
    fmax    d0, d0, d2
    fneg    d0, d0
    bl      mixer_exp_f64
    adrp    x10, mixer_dc
    add     x10, x10, :lo12:mixer_dc
    ldr     d1, [x10, :lo12:M_D_ONE]
    fadd    d0, d0, d1
    fdiv    d0, d1, d0
    ldp     x29, x30, [sp], #16
    ret

/* Normalize 128 f32 values in place: x /= max(sqrt(sum(x*x)), eps). */
mixer_l2norm128:
    mov     x1, x0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x2, #8
.Ll2_sum:
    ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    fmla    v16.4s, v0.4s, v0.4s
    fmla    v17.4s, v1.4s, v1.4s
    fmla    v18.4s, v2.4s, v2.4s
    fmla    v19.4s, v3.4s, v3.4s
    subs    x2, x2, #1
    b.ne    .Ll2_sum
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v17.4s, v17.4s, v19.4s
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s0, v16.2s
    fsqrt   s0, s0
    adrp    x9, mixer_c_eps
    add     x9, x9, :lo12:mixer_c_eps
    ldr     s1, [x9]
    fmax    s0, s0, s1
    fmov    s1, s0
    dup     v1.4s, v1.s[0]
    mov     x2, #32
.Ll2_div:
    ldr     q0, [x0]
    fdiv    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #1
    b.ne    .Ll2_div
    ret

/* ================================================================== *
 * void q4_gdn(uint32 layer w0, const float *input x1, float *dst x2,
 *             uint32 pos w3)
 * input/dst are 2048 f32. pos is unused by the reference gdn().
 * q4_gdn_projected takes the 12352 projected floats in x1 instead.
 * ================================================================== */
q4_gdn:
.ifdef GB_RESIDENT
    mov     w4, #0
    b       .Lgdn_common
q4_gdn_projected:
    mov     w4, #1
.Lgdn_common:
.endif
    stp     x29, x30, [sp, #-192]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     w0, [sp, #96]                   /* layer */
    str     x2, [sp, #104]                  /* dst */
    mov     w19, w0
    mov     x20, x1

.ifdef GB_RESIDENT
    cbnz    w4, .Lgdn_copy_proj
    /* qkvz [12288] + ba [64] co-launch, contiguous output */
    mov     w0, w19
    mov     w1, #14
    mov     x2, x20
    adrp    x3, mixer_qkvz
    add     x3, x3, :lo12:mixer_qkvz
    bl      gb_project
    cbnz    w0, q4_gpu_error
    b       .Lgdn_proj_done
.Lgdn_copy_proj:
    mov     x0, x20
    adrp    x1, mixer_qkvz
    add     x1, x1, :lo12:mixer_qkvz
    mov     x2, #49408
    bl      gb_copy16
.Lgdn_proj_done:
.else
    /* qkvz = x @ attn_qkv_gate.weight  [12288] */
    mov     w0, w19
    mov     w1, #14
    mov     x2, x20
    adrp    x3, mixer_qkvz
    add     x3, x3, :lo12:mixer_qkvz
    mov     w4, #0
    bl      q4_mm

    /* ba = x @ ssm_beta_alpha.weight  [64] */
    mov     w0, w19
    mov     w1, #15
    mov     x2, x20
    adrp    x3, mixer_ba
    add     x3, x3, :lo12:mixer_ba
    mov     w4, #0
    bl      q4_mm
.endif

    /* raw f32 tensors: ssm_a, ssm_dt.bias, ssm_conv1d, ssm_norm */
    mov     w0, w19
    mov     w1, #16
    bl      q4_tensor
    mov     x22, x0
    mov     w0, w19
    mov     w1, #17
    bl      q4_tensor
    mov     x28, x0
    mov     w0, w19
    mov     w1, #18
    bl      q4_tensor
    mov     x24, x0
    mov     w0, w19
    mov     w1, #19
    bl      q4_tensor
    mov     x25, x0

.ifdef GB10
    /* GPU delta kernel consumes raw ssm_a, dt_bias, alpha and beta. */
    str     x22, [sp, #112]
    str     x28, [sp, #120]
.else
    /* beta[h] = sigmoid(ba[h]);
     * decay[h] = exp(softplus(ba[32+h] + dt_bias[h]) * ssm_a[h]) */
    adrp    x27, mixer_ba
    add     x27, x27, :lo12:mixer_ba
    mov     x26, #0
.Lbg_lp:
    ldr     s0, [x27, x26, lsl #2]
    fcvt    d0, s0
    bl      mixer_sigmoid_f64
    fcvt    s0, d0
    adrp    x9, mixer_beta
    add     x9, x9, :lo12:mixer_beta
    str     s0, [x9, x26, lsl #2]
    add     x9, x27, #128
    ldr     s1, [x9, x26, lsl #2]
    ldr     s2, [x28, x26, lsl #2]
    fcvt    d0, s1
    fcvt    d1, s2
    fadd    d0, d0, d1
    bl      mixer_softplus_f64
    ldr     s2, [x22, x26, lsl #2]
    fcvt    d1, s2
    fmul    d0, d0, d1
    bl      mixer_exp_f64
    fcvt    s0, d0
    adrp    x9, mixer_decay
    add     x9, x9, :lo12:mixer_decay
    str     s0, [x9, x26, lsl #2]
    add     x26, x26, #1
    cmp     x26, #32
    b.lt    .Lbg_lp
.endif

    /* conv state base for this layer: 3 rows * 8192 f32 */
    adrp    x22, mixer_conv_state
    add     x22, x22, :lo12:mixer_conv_state
    add     x9, x19, x19, lsl #1            /* 3*layer */
    lsl     x9, x9, #15                     /* * 32768 */
    add     x22, x22, x9                    /* st0 */
    mov     x9, #32768
    add     x26, x22, x9                    /* st1 */
    add     x27, x26, x9                    /* st2 */
    adrp    x20, mixer_co
    add     x20, x20, :lo12:mixer_co
    adrp    x28, mixer_qkvz
    add     x28, x28, :lo12:mixer_qkvz
    mov     x23, #2048
    fmov    v25.4s, #1.0
.Lconv_lp:
    ld4     {v16.4s, v17.4s, v18.4s, v19.4s}, [x24], #64
    ldr     q20, [x22]
    ldr     q21, [x26]
    ldr     q22, [x27]
    ldr     q23, [x28]
    fmul    v0.4s, v20.4s, v16.4s
    fmla    v0.4s, v21.4s, v17.4s
    fmla    v0.4s, v22.4s, v18.4s
    fmla    v0.4s, v23.4s, v19.4s
    mov     v24.16b, v0.16b
    fneg    v0.4s, v0.4s
    bl      fast_expf
    fadd    v0.4s, v0.4s, v25.4s
    fdiv    v0.4s, v24.4s, v0.4s
    str     q0, [x20], #16
    str     q21, [x22], #16
    str     q22, [x26], #16
    str     q23, [x27], #16
    add     x28, x28, #16
    subs    x23, x23, #1
    b.ne    .Lconv_lp

    /* L2-normalize q (16 heads) and k (16 heads), 128 dims each */
    adrp    x24, mixer_co
    add     x24, x24, :lo12:mixer_co
    mov     x22, x24
    mov     x23, #16
.Lgdn_qn:
    mov     x0, x22
    bl      mixer_l2norm128
    add     x22, x22, #512
    subs    x23, x23, #1
    b.ne    .Lgdn_qn
    mov     x9, #0x2000
    add     x22, x24, x9
    mov     x23, #16
.Lgdn_kn:
    mov     x0, x22
    bl      mixer_l2norm128
    add     x22, x22, #512
    subs    x23, x23, #1
    b.ne    .Lgdn_kn

.ifdef GB10
    /* GB10 recurrent state update: k_delta128_fast (ID 31), T=1. */
    bl      mix_gb_ready
    mov     x20, x0                         /* persistent state base */
    mov     x21, x1                         /* 2 MiB scratch */
    lsr     x9, x19, #2
    add     x9, x9, x9, lsl #1              /* (layer >> 2) * 3 */
    and     x10, x19, #3
    add     x9, x9, x10                     /* compact GDN layer index */
    lsl     x9, x9, #21                     /* 2 MiB per layer */
    add     x26, x20, x9                    /* GPU state pointer */

    /* Stage normalized QKV and raw alpha/beta/ssm_a/dt.bias in scratch. */
    adrp    x0, mixer_co
    add     x0, x0, :lo12:mixer_co
    mov     x1, x21
    mov     x2, #0x8000
    bl      mix_copy32
    add     x27, x21, #0x8000               /* alpha at +0x8000 */
    adrp    x0, mixer_ba
    add     x0, x0, :lo12:mixer_ba
    add     x0, x0, #128
    mov     x1, x27
    mov     x2, #128
    bl      mix_copy32
    adrp    x0, mixer_ba
    add     x0, x0, :lo12:mixer_ba
    add     x1, x27, #0x80                  /* beta */
    mov     x2, #128
    bl      mix_copy32
    ldr     x0, [sp, #112]                  /* raw ssm_a */
    add     x1, x27, #0x100
    mov     x2, #128
    bl      mix_copy32
    ldr     x0, [sp, #120]                  /* raw ssm_dt.bias */
    add     x1, x27, #0x180
    mov     x2, #128
    bl      mix_copy32

    /* 128-byte launch packet; unused fields stay zero. */
    adrp    x9, mix_args
    add     x9, x9, :lo12:mix_args
    stp     xzr, xzr, [x9, #0]
    stp     xzr, xzr, [x9, #16]
    stp     xzr, xzr, [x9, #32]
    stp     xzr, xzr, [x9, #48]
    stp     xzr, xzr, [x9, #64]
    stp     xzr, xzr, [x9, #80]
    stp     xzr, xzr, [x9, #96]
    stp     xzr, xzr, [x9, #112]
    str     x21, [x9, #0x00]                /* q */
    add     x10, x21, #0x2000
    str     x10, [x9, #0x08]                /* k */
    add     x10, x21, #0x4000
    str     x10, [x9, #0x10]                /* v */
    str     x27, [x9, #0x18]                /* alpha */
    add     x10, x27, #0x80
    str     x10, [x9, #0x20]                /* beta */
    add     x10, x27, #0x100
    str     x10, [x9, #0x28]                /* ssm_a */
    add     x10, x27, #0x180
    str     x10, [x9, #0x30]                /* ssm_dt.bias */
    str     x26, [x9, #0x38]                /* state */
    add     x10, x21, #0x10000
    str     x10, [x9, #0x40]                /* out */
    mov     w10, #16
    str     w10, [x9, #0x48]                /* Hk */
    mov     w10, #32
    str     w10, [x9, #0x4c]                /* Hv */
    mov     w10, #4096
    str     w10, [x9, #0x50]                /* v_stride */
    mov     w10, #1
    str     w10, [x9, #0x54]                /* T */
    mov     w0, #31
    mov     x1, x9
    mov     w2, #1024
    mov     w3, #128
    bl      gb_launch
    cbnz    w0, q4_gpu_error

    add     x0, x21, #0x10000
    adrp    x1, mixer_o
    add     x1, x1, :lo12:mixer_o
    mov     x2, #16384
    bl      mix_copy32

    adrp    x22, mixer_o
    add     x22, x22, :lo12:mixer_o
    adrp    x23, mixer_qkvz
    add     x23, x23, :lo12:mixer_qkvz
    mov     x9, #0x8000
    add     x23, x23, x9
    mov     x24, x25                        /* ssm_norm weights */
    mov     x19, #0
    b       .Lgdn_post
.else
    /* recurrence over 32 v heads (state head stride 0x10000) */
    mov     x21, x24                        /* co base */
    mov     x24, x25                        /* ssm_norm weights */
    adrp    x20, mixer_ssm_state
    add     x20, x20, :lo12:mixer_ssm_state
    lsl     x9, x19, #21
    add     x20, x20, x9
    adrp    x22, mixer_o
    add     x22, x22, :lo12:mixer_o
    adrp    x23, mixer_qkvz
    add     x23, x23, :lo12:mixer_qkvz
    mov     x9, #0x8000
    add     x23, x23, x9                    /* z = qkvz + 8192 f32 */
    mov     x19, #0                         /* h */
.Lgdn_head:
    and     x9, x19, #15
    lsl     x9, x9, #9
    add     x25, x21, x9                    /* q[kh] */
    mov     x10, #0x2000
    add     x26, x25, x10                   /* k[kh] */
    lsl     x9, x19, #9
    add     x27, x21, x9
    mov     x10, #0x4000
    add     x27, x27, x10                   /* v[h] */

    /* S = S * exp(g); mem = k @ S */
    adrp    x9, mixer_decay
    add     x9, x9, :lo12:mixer_decay
    ldr     s24, [x9, x19, lsl #2]
    dup     v24.4s, v24.s[0]
    adrp    x11, mixer_mem
    add     x11, x11, :lo12:mixer_mem
    mov     x10, #0
.Lgdn_scale_jb:
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    add     x9, x20, x10
    mov     x12, #128
    mov     x13, x26
.Lgdn_scale_i:
    ldp     q0, q1, [x9]
    ldp     q2, q3, [x9, #32]
    fmul    v0.4s, v0.4s, v24.4s
    fmul    v1.4s, v1.4s, v24.4s
    fmul    v2.4s, v2.4s, v24.4s
    fmul    v3.4s, v3.4s, v24.4s
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    ldr     s4, [x13], #4
    dup     v4.4s, v4.s[0]
    fmla    v20.4s, v4.4s, v0.4s
    fmla    v21.4s, v4.4s, v1.4s
    fmla    v22.4s, v4.4s, v2.4s
    fmla    v23.4s, v4.4s, v3.4s
    add     x9, x9, #512
    subs    x12, x12, #1
    b.ne    .Lgdn_scale_i
    add     x14, x11, x10
    stp     q20, q21, [x14]
    stp     q22, q23, [x14, #32]
    add     x10, x10, #64
    cmp     x10, #512
    b.lt    .Lgdn_scale_jb

    /* delta = (v - mem) * beta */
    adrp    x9, mixer_beta
    add     x9, x9, :lo12:mixer_beta
    ldr     s25, [x9, x19, lsl #2]
    dup     v25.4s, v25.s[0]
    adrp    x10, mixer_mem
    add     x10, x10, :lo12:mixer_mem
    adrp    x11, mixer_delta
    add     x11, x11, :lo12:mixer_delta
    mov     x12, x27
    mov     x13, #32
.Lgdn_delta:
    ldr     q0, [x10], #16
    ldr     q1, [x12], #16
    fsub    v0.4s, v1.4s, v0.4s
    fmul    v0.4s, v0.4s, v25.4s
    str     q0, [x11], #16
    subs    x13, x13, #1
    b.ne    .Lgdn_delta

    /* S += outer(k, delta); o = q @ S / sqrt(128) */
    adrp    x9, mixer_c_inv_sqrt128
    add     x9, x9, :lo12:mixer_c_inv_sqrt128
    ldr     s26, [x9]
    dup     v26.4s, v26.s[0]
    mov     x10, #0
.Lgdn_out_jb:
    adrp    x11, mixer_delta
    add     x11, x11, :lo12:mixer_delta
    add     x11, x11, x10
    ldp     q16, q17, [x11]
    ldp     q18, q19, [x11, #32]
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    add     x9, x20, x10
    mov     x12, #128
    mov     x13, x26
    mov     x14, x25
.Lgdn_out_i:
    ldp     q0, q1, [x9]
    ldp     q2, q3, [x9, #32]
    ldr     s4, [x13], #4
    dup     v4.4s, v4.s[0]
    ldr     s5, [x14], #4
    dup     v5.4s, v5.s[0]
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v4.4s, v17.4s
    fmla    v2.4s, v4.4s, v18.4s
    fmla    v3.4s, v4.4s, v19.4s
    stp     q0, q1, [x9]
    stp     q2, q3, [x9, #32]
    fmla    v20.4s, v5.4s, v0.4s
    fmla    v21.4s, v5.4s, v1.4s
    fmla    v22.4s, v5.4s, v2.4s
    fmla    v23.4s, v5.4s, v3.4s
    add     x9, x9, #512
    subs    x12, x12, #1
    b.ne    .Lgdn_out_i
    fmul    v20.4s, v20.4s, v26.4s
    fmul    v21.4s, v21.4s, v26.4s
    fmul    v22.4s, v22.4s, v26.4s
    fmul    v23.4s, v23.4s, v26.4s
    add     x11, x22, x10
    stp     q20, q21, [x11]
    stp     q22, q23, [x11, #32]
    add     x10, x10, #64
    cmp     x10, #512
    b.lt    .Lgdn_out_jb
.endif

.Lgdn_post:
    /* per-head RMSNorm, then multiply by sigmoid(z) */
    mov     x0, x22
    mov     x1, x22
    mov     x2, x24
    mov     x3, #128
    adrp    x9, mixer_c_eps
    add     x9, x9, :lo12:mixer_c_eps
    ldr     s0, [x9]
    bl      rmsnorm
    mov     x10, x22
    mov     x11, x23
    mov     x12, #32
    fmov    v26.4s, #1.0
.Lgdn_sig_lp:
    ldr     q16, [x11], #16
    ldr     q17, [x10]
    fneg    v0.4s, v16.4s
    bl      fast_expf
    fadd    v0.4s, v0.4s, v26.4s
    fdiv    v0.4s, v26.4s, v0.4s
    fmul    v0.4s, v0.4s, v17.4s
    str     q0, [x10], #16
    subs    x12, x12, #1
    b.ne    .Lgdn_sig_lp

.ifdef GB10
    add     x22, x22, #512
    add     x23, x23, #512
    add     x19, x19, #1
    cmp     x19, #32
    b.lt    .Lgdn_post
.else
    mov     x9, #0x10000
    add     x20, x20, x9
    add     x22, x22, #512
    add     x23, x23, #512
    add     x19, x19, #1
    cmp     x19, #32
    b.lt    .Lgdn_head
.endif

    /* dst = o @ ssm_out.weight */
    ldr     w0, [sp, #96]
    mov     w1, #20
    adrp    x2, mixer_o
    add     x2, x2, :lo12:mixer_o
    ldr     x3, [sp, #104]
    mov     w4, #0
    bl      q4_mm

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #192
    ret

/* ================================================================== *
 * void q4_attn(uint32 layer w0, const float *input x1, float *dst x2,
 *              uint32 pos w3)
 * 64-token max (2048 under GB_RESIDENT) -> QSA selects all cells 0..pos.
 * q4_attn_projected takes the 9216 projected floats in x1.
 * ================================================================== */
q4_attn:
.ifdef GB_RESIDENT
    mov     w4, #0
    b       .Lattn_common
q4_attn_projected:
    mov     w4, #1
.Lattn_common:
.endif
    stp     x29, x30, [sp, #-160]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w19, w0                         /* layer */
    mov     x20, x1                         /* input */
    mov     x21, x2                         /* dst */
    mov     w22, w3                         /* pos (zero-extended) */

.ifdef GB_RESIDENT
    cbnz    w4, .Lattn_copy_proj
    /* qg [8192] + k [512] + v [512] co-launch, contiguous outputs */
    mov     w0, w19
    mov     w1, #21
    mov     x2, x20
    adrp    x3, mixer_qg
    add     x3, x3, :lo12:mixer_qg
    bl      gb_project
    cbnz    w0, q4_gpu_error
    b       .Lattn_proj_done
.Lattn_copy_proj:
    mov     x0, x20
    adrp    x1, mixer_qg
    add     x1, x1, :lo12:mixer_qg
    mov     x2, #36864
    bl      gb_copy16
.Lattn_proj_done:
.else
    /* qg [8192], k [512], v [512] projections */
    mov     w0, w19
    mov     w1, #21
    mov     x2, x20
    adrp    x3, mixer_qg
    add     x3, x3, :lo12:mixer_qg
    mov     w4, #0
    bl      q4_mm
    mov     w0, w19
    mov     w1, #22
    mov     x2, x20
    adrp    x3, mixer_k
    add     x3, x3, :lo12:mixer_k
    mov     w4, #0
    bl      q4_mm
    mov     w0, w19
    mov     w1, #23
    mov     x2, x20
    adrp    x3, mixer_v
    add     x3, x3, :lo12:mixer_v
    mov     w4, #0
    bl      q4_mm
.endif

    /* q/k RMSNorm weights */
    mov     w0, w19
    mov     w1, #24
    bl      q4_tensor
    mov     x24, x0
    mov     w0, w19
    mov     w1, #25
    bl      q4_tensor
    mov     x25, x0

    /* one-time RoPE inverse frequencies: theta^(-2i/64), theta=1e7 */
    adrp    x9, mixer_rope_flag
    add     x9, x9, :lo12:mixer_rope_flag
    ldr     w10, [x9]
    cbnz    w10, .Lrope_ready
    adrp    x0, mixer_inv_freq
    add     x0, x0, :lo12:mixer_inv_freq
    mov     x1, #64
    adrp    x9, mixer_c_theta
    add     x9, x9, :lo12:mixer_c_theta
    ldr     s0, [x9]
    bl      init_rope_freqs
    adrp    x9, mixer_rope_flag
    add     x9, x9, :lo12:mixer_rope_flag
    mov     w10, #1
    str     w10, [x9]
.Lrope_ready:
    adrp    x0, mixer_cos
    add     x0, x0, :lo12:mixer_cos
    adrp    x1, mixer_sin
    add     x1, x1, :lo12:mixer_sin
    adrp    x2, mixer_inv_freq
    add     x2, x2, :lo12:mixer_inv_freq
    mov     x3, #32
    mov     x4, x22
    bl      compute_rope_cs

    /* per-head RMSNorm + partial RoPE on q (16 heads, 256 dims) */
    adrp    x20, mixer_qg
    add     x20, x20, :lo12:mixer_qg
    mov     x26, #16
.Latt_qn:
    mov     x0, x20
    mov     x1, x20
    mov     x2, x24
    mov     x3, #256
    adrp    x9, mixer_c_eps
    add     x9, x9, :lo12:mixer_c_eps
    ldr     s0, [x9]
    bl      rmsnorm
    mov     x0, x20
    adrp    x1, mixer_cos
    add     x1, x1, :lo12:mixer_cos
    adrp    x2, mixer_sin
    add     x2, x2, :lo12:mixer_sin
    mov     x3, #1
    mov     x4, #64
    bl      rope_apply
    add     x20, x20, #2048
    subs    x26, x26, #1
    b.ne    .Latt_qn

    /* k (2 heads) */
    adrp    x20, mixer_k
    add     x20, x20, :lo12:mixer_k
    mov     x26, #2
.Latt_kn:
    mov     x0, x20
    mov     x1, x20
    mov     x2, x25
    mov     x3, #256
    adrp    x9, mixer_c_eps
    add     x9, x9, :lo12:mixer_c_eps
    ldr     s0, [x9]
    bl      rmsnorm
    mov     x0, x20
    adrp    x1, mixer_cos
    add     x1, x1, :lo12:mixer_cos
    adrp    x2, mixer_sin
    add     x2, x2, :lo12:mixer_sin
    mov     x3, #1
    mov     x4, #64
    bl      rope_apply
    add     x20, x20, #1024
    subs    x26, x26, #1
    b.ne    .Latt_kn

.ifdef GB10
    /* GB10 GQA attention + gate: k_attn_gate_256 (ID 32). */
    mov     x27, x22                        /* current pos */
    bl      mix_gb_ready
    mov     x20, x0                         /* persistent state base */
    mov     x23, x1                         /* 2 MiB scratch */
    lsr     x9, x19, #2                     /* compact attention layer index */
.ifdef GB_RESIDENT
    lsl     x10, x9, #23                    /* * 0x800000 */
    add     x10, x10, x9, lsl #7            /* + * 0x80 -> * 0x800080 */
.else
    lsl     x10, x9, #18                    /* * 0x40000 */
    add     x10, x10, x9, lsl #7            /* + * 0x80 -> * 0x40080 */
.endif
    mov     x11, #30
    lsl     x11, x11, #21                   /* 30 * 2 MiB */
    add     x28, x20, x11
    add     x28, x28, x10                   /* block: K, V, state */

    /* Append current K and V rows in [pos, 2, 256] cache order. */
    lsl     x12, x27, #11                   /* pos * 2048 bytes */
    add     x1, x28, x12
    adrp    x0, mixer_k
    add     x0, x0, :lo12:mixer_k
    mov     x2, #2048
    bl      mix_copy32
    lsl     x12, x27, #11
.ifdef GB_RESIDENT
    add     x1, x28, #0x400000
.else
    add     x1, x28, #0x20000
.endif
    add     x1, x1, x12
    adrp    x0, mixer_v
    add     x0, x0, :lo12:mixer_v
    mov     x2, #2048
    bl      mix_copy32
.ifdef GB_RESIDENT
    add     x12, x28, #0x800000             /* attention state slot */
.else
    add     x12, x28, #0x40000              /* attention state slot */
.endif
    str     w27, [x12, #4]                  /* start position */

    /* Copy interleaved Q+gate and pack rotated Q contiguously. */
    adrp    x0, mixer_qg
    add     x0, x0, :lo12:mixer_qg
    add     x1, x23, #0x4000
    mov     x2, #0x8000
    bl      mix_copy32
    mov     x24, #0
    mov     x26, x23
    adrp    x25, mixer_qg
    add     x25, x25, :lo12:mixer_qg
.Latt_gb_pack:
    lsl     x9, x24, #11
    add     x0, x25, x9
    mov     x1, x26
    mov     x2, #1024
    bl      mix_copy32
    add     x26, x26, #1024
    add     x24, x24, #1
    cmp     x24, #16
    b.lt    .Latt_gb_pack

    /* 128-byte launch packet; only documented fields are populated. */
    adrp    x9, mix_args
    add     x9, x9, :lo12:mix_args
    stp     xzr, xzr, [x9, #0]
    stp     xzr, xzr, [x9, #16]
    stp     xzr, xzr, [x9, #32]
    stp     xzr, xzr, [x9, #48]
    stp     xzr, xzr, [x9, #64]
    stp     xzr, xzr, [x9, #80]
    stp     xzr, xzr, [x9, #96]
    stp     xzr, xzr, [x9, #112]
    str     x23, [x9, #0x00]                /* packed rotated Q */
    str     x28, [x9, #0x08]                /* k_cache */
.ifdef GB_RESIDENT
    add     x10, x28, #0x400000
.else
    add     x10, x28, #0x20000
.endif
    str     x10, [x9, #0x10]                /* v_cache */
    add     x10, x23, #0x4000
    str     x10, [x9, #0x18]                /* interleaved Q+gate */
    add     x10, x23, #0x10000
    str     x10, [x9, #0x20]                /* output */
.ifdef GB_RESIDENT
    add     x10, x28, #0x800000
.else
    add     x10, x28, #0x40000
.endif
    str     x10, [x9, #0x28]                /* state */
    mov     w10, #16
    str     w10, [x9, #0x30]                /* nhead */
    mov     w10, #2
    str     w10, [x9, #0x34]                /* nkv */
    mov     w10, #3
    str     w10, [x9, #0x38]                /* gqa_shift */
    movz    w10, #0x3D80, lsl #16           /* 0.0625f scale */
    str     w10, [x9, #0x3c]
    mov     w0, #32
    mov     x1, x9
    mov     w2, #16
    mov     w3, #128
    bl      gb_launch
    cbnz    w0, q4_gpu_error

    add     x0, x23, #0x10000
    adrp    x1, mixer_att_o
    add     x1, x1, :lo12:mixer_att_o
    mov     x2, #16384
    bl      mix_copy32
    b       .Latt_proj
.else
    /* cache[layer][kv_h][pos][256] for k and v */
    adrp    x26, mixer_k_cache
    add     x26, x26, :lo12:mixer_k_cache
    adrp    x27, mixer_v_cache
    add     x27, x27, :lo12:mixer_v_cache
    lsl     x9, x19, #17
    add     x26, x26, x9
    add     x27, x27, x9
    lsl     x28, x22, #10
    mov     x20, #0
.Latt_kv_lp:
    lsl     x9, x20, #16
    add     x11, x26, x9
    add     x11, x11, x28
    lsl     x9, x20, #10
    adrp    x12, mixer_k
    add     x12, x12, :lo12:mixer_k
    add     x12, x12, x9
    mov     x13, #32
.Latt_cpy_k:
    ldp     q0, q1, [x12], #32
    stp     q0, q1, [x11], #32
    subs    x13, x13, #1
    b.ne    .Latt_cpy_k
    lsl     x9, x20, #16
    add     x11, x27, x9
    add     x11, x11, x28
    lsl     x9, x20, #10
    adrp    x12, mixer_v
    add     x12, x12, :lo12:mixer_v
    add     x12, x12, x9
    mov     x13, #32
.Latt_cpy_v:
    ldp     q0, q1, [x12], #32
    stp     q0, q1, [x11], #32
    subs    x13, x13, #1
    b.ne    .Latt_cpy_v
    add     x20, x20, #1
    cmp     x20, #2
    b.lt    .Latt_kv_lp

    /* n = pos + 1 */
    add     x22, x22, #1

    /* attention per q head */
    mov     x20, #0
.Latt_head:
    lsr     x9, x20, #3                     /* kv_h = h / 8 */
    lsl     x9, x9, #16
    add     x24, x26, x9                    /* k base for kv head */
    add     x25, x27, x9                    /* v base for kv head */
    lsl     x9, x20, #11
    adrp    x23, mixer_qg
    add     x23, x23, :lo12:mixer_qg
    add     x23, x23, x9                    /* q head; gate = +1024 B */
    lsl     x9, x20, #10
    adrp    x28, mixer_att_o
    add     x28, x28, :lo12:mixer_att_o
    add     x28, x28, x9                    /* o head */

    /* scores[t] = dot(q, k[t]) / 16 */
    mov     x10, #0
    str     x10, [sp, #96]                  /* t */
    mov     x11, x24
    str     x11, [sp, #104]                 /* k ptr */
    adrp    x12, mixer_scores
    add     x12, x12, :lo12:mixer_scores
    str     x12, [sp, #112]                 /* scores */
.Latt_sc_lp:
    mov     x0, x23
    ldr     x1, [sp, #104]
    mov     x2, #256
    bl      dot_f32
    adrp    x9, mixer_c_scale16
    add     x9, x9, :lo12:mixer_c_scale16
    ldr     s1, [x9]
    fmul    s0, s0, s1
    ldr     x12, [sp, #112]
    ldr     x10, [sp, #96]
    str     s0, [x12, x10, lsl #2]
    ldr     x11, [sp, #104]
    add     x11, x11, #1024
    str     x11, [sp, #104]
    add     x10, x10, #1
    str     x10, [sp, #96]
    cmp     x10, x22
    b.lt    .Latt_sc_lp

    ldr     x0, [sp, #112]
    mov     x1, x22
    bl      softmax

    /* zero o head, then o += p[t] * v[t] */
    movi    v0.16b, #0
    mov     x14, x28
    mov     x10, #32
.Latt_zero_o:
    stp     q0, q0, [x14], #32
    subs    x10, x10, #1
    b.ne    .Latt_zero_o
    mov     x10, #0
    str     x10, [sp, #96]
    mov     x11, x25
    str     x11, [sp, #104]
.Latt_v_lp:
    ldr     x12, [sp, #112]
    ldr     x10, [sp, #96]
    ldr     s0, [x12, x10, lsl #2]
    mov     x0, x28
    ldr     x1, [sp, #104]
    mov     x2, #256
    bl      saxpy_f32
    ldr     x11, [sp, #104]
    add     x11, x11, #1024
    str     x11, [sp, #104]
    ldr     x10, [sp, #96]
    add     x10, x10, #1
    str     x10, [sp, #96]
    cmp     x10, x22
    b.lt    .Latt_v_lp

    /* o *= sigmoid(gate) */
    add     x11, x23, #1024
    mov     x10, x28
    mov     x12, #64
    fmov    v26.4s, #1.0
.Latt_gate:
    ldr     q16, [x11], #16
    ldr     q17, [x10]
    fneg    v0.4s, v16.4s
    bl      fast_expf
    fadd    v0.4s, v0.4s, v26.4s
    fdiv    v0.4s, v26.4s, v0.4s
    fmul    v0.4s, v0.4s, v17.4s
    str     q0, [x10], #16
    subs    x12, x12, #1
    b.ne    .Latt_gate

    add     x20, x20, #1
    cmp     x20, #16
    b.lt    .Latt_head
.endif

.Latt_proj:
    /* dst = o @ attn_output.weight */
    mov     w0, w19
    mov     w1, #26
    adrp    x2, mixer_att_o
    add     x2, x2, :lo12:mixer_att_o
    mov     x3, x21
    mov     w4, #0
    bl      q4_mm

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

/* ------------------------------------------------------------------ *
 * Read-only constants
 * ------------------------------------------------------------------ */
    .section .rodata
    .align 3
mixer_dc:
    .equ M_D_ONE, . - mixer_dc
    .double 1.0
    .equ M_D_HALF, . - mixer_dc
    .double 0.5
    .equ M_D_SQRT2, . - mixer_dc
    .double 1.4142135623730951
    .equ M_D_LN2, . - mixer_dc
    .double 0.69314718055994530942
    .equ M_D_LOG2E, . - mixer_dc
    .double 1.44269504088896340736
    .equ M_D_INV3, . - mixer_dc
    .double 0.33333333333333333333
    .equ M_D_INV5, . - mixer_dc
    .double 0.2
    .equ M_D_INV7, . - mixer_dc
    .double 0.14285714285714285714
    .equ M_D_INV9, . - mixer_dc
    .double 0.11111111111111111111
    .equ M_D_INV11, . - mixer_dc
    .double 0.09090909090909090909
    .equ M_D_INV13, . - mixer_dc
    .double 0.07692307692307692308
    .equ M_D_E3, . - mixer_dc
    .double 0.16666666666666666667
    .equ M_D_E4, . - mixer_dc
    .double 0.04166666666666666667
    .equ M_D_E5, . - mixer_dc
    .double 0.00833333333333333333
    .equ M_D_E6, . - mixer_dc
    .double 0.00138888888888888889
    .equ M_D_E7, . - mixer_dc
    .double 0.00019841269841269841
    .equ M_D_E8, . - mixer_dc
    .double 0.00002480158730158730
    .equ M_D_E9, . - mixer_dc
    .double 0.00000275573192239859
    .equ M_D_E10, . - mixer_dc
    .double 0.00000027557319223986
    .equ M_D_LOWMASK, . - mixer_dc
    .quad 0x000FFFFFFFFFFFFF
    .equ M_D_EXP1023, . - mixer_dc
    .quad 0x3FF0000000000000
    .equ M_D_20, . - mixer_dc
    .double 20.0
    .equ M_D_NEG80, . - mixer_dc
    .double -80.0
    .equ M_D_80, . - mixer_dc
    .double 80.0
    .equ M_D_SMALLE, . - mixer_dc
    .double 1.0e-8

    .align 2
mixer_c_eps:            .float 1.0e-6
mixer_c_scale16:        .float 0.0625
mixer_c_inv_sqrt128:    .float 0.08838834764831845
mixer_c_theta:          .float 10000000.0

/* ------------------------------------------------------------------ *
 * Per-sequence scratch and state, zero on startup
 * ------------------------------------------------------------------ */
    .section .bss
    .align 4
mixer_qkvz:       .space 49152
mixer_ba:         .space 256
mixer_beta:       .space 128
mixer_decay:      .space 128
mixer_co:         .space 32768
mixer_o:          .space 16384
mixer_mem:        .space 512
mixer_delta:      .space 512
mixer_qg:         .space 32768
mixer_k:          .space 2048
mixer_v:          .space 2048
.ifdef GB_RESIDENT
.if (mixer_ba - mixer_qkvz) != 49152
.error "mixer_ba must directly follow mixer_qkvz"
.endif
.if (mixer_k - mixer_qg) != 32768
.error "mixer_k must directly follow mixer_qg"
.endif
.if (mixer_v - mixer_k) != 2048
.error "mixer_v must directly follow mixer_k"
.endif
.endif
mixer_att_o:      .space 16384
mixer_scores:     .space 256
mixer_cos:        .space 128
mixer_sin:        .space 128
mixer_inv_freq:   .space 256
mixer_rope_flag:  .space 16

    .align 4
/* Legacy CPU convolution state [40 layers][3 rows][8192 f32].
 * GPU plans keep convolution history in C; layer.S zeroes it at init. */
mixer_conv_state: .space 3932160

.ifndef GB10
/* [40 layers][32 heads][128][128 f32] */
mixer_ssm_state:  .space 83886080
/* [40 layers][2 kv_heads][64 tokens][256 f32], K and V */
mixer_k_cache:    .space 5242880
mixer_v_cache:    .space 5242880
.else
    .include "mix.inc"
.endif
