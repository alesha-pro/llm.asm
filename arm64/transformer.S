/*
 * transformer.S — arm64 port of shared/transformer.asm (FAST_Q8 path only)
 *
 * Qwen3 model loader (.asmbin mmap + arena) and single-token forward pass.
 * All numeric kernels live in math.S / matmul.S (verified by test_math-a64);
 * parallelism via tp_* (threads.S).  Same g_ctx layout as arm64/constants.inc.
 *
 * Conventions (AAPCS64): args x0..x4 / s0, results x0 / s0.
 * Every exported function strictly preserves x19-x28, v8-v15 (worker threads
 * cache bases in callee-saved regs across calls).
 */
    .include "constants.inc"

/* ---- transformer_forward frame (96B saves + 192B locals = 288) ---------- */
    .set F_POS,     96            /* u64 token position                      */
    .set F_LOG,     104           /* u64 compute_logits                      */
    .set F_L,       112           /* u64 layer index                         */
    .set F_IN,      120           /* p_in_norm                               */
    .set F_QN,      128           /* p_q_norm                                */
    .set F_KN,      136           /* p_k_norm                                */
    .set F_POST,    144           /* p_post_norm                             */
    .set F_QP,      152           /* p_q_proj (contig k/v)                   */
    .set F_KP,      160
    .set F_VP,      168
    .set F_OP,      176
    .set F_GP,      184           /* p_gate_proj (contig up)                 */
    .set F_UP,      192
    .set F_DP,      200
    .set F_AS,      208           /* f32 att_scale                           */
    .set F_GQA,     212           /* u32 gqa_ratio                           */
    .set F_LKVB,    216           /* layer_kv_base bytes                     */
    .set TF_FRAME,  288

/* ---- model_init frame (96B saves + stat buf 160B = 256) ------------------ */
    .set M_STAT,    96
    .set MI_FRAME,  256

/* ---- gqa_attn_range frame (96B saves + 64B locals = 160) ----------------- */
    .set G_BASE,    96            /* u64 layer_kv_base                       */
    .set G_POS,     104           /* u64 pos                                 */
    .set G_SC,      112           /* u32 att_scale bits                      */
    .set G_R,       116           /* u32 gqa_ratio                           */
    .set G_H1,      120           /* u64 h end                               */
    .set G_KVS,     128           /* u64 kv_head_stride                      */
    .set GA_FRAME,  160

    .extern sys_openat_ro, sys_close, sys_fstat, sys_mmap_file
    .extern sys_mmap_anon, sys_munmap
    .extern init_rope_freqs, compute_rope_cs, rope_apply_avx2, rmsnorm_avx2
    .extern softmax_avx2, silu_mul_avx2, vec_add_avx2
    .extern matmul_set_fp16, dequant_row_q8_0
    .extern sys_openat_wr, sys_close
    .extern tp_matmul_q8_0, tp_gqa_attn

    .macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endm

    .macro align64 reg                        /* clear low 6 bits of \reg    */
    add     \reg, \reg, #63
    bic     \reg, \reg, #63
    .endm

/* ALLOC_BUF: like the x86 macro — align running offset x24, stash relative
 * offset into ctx slot x19+slot, advance by size register.                */
    .macro abuf slot, sz
    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #\slot]
    add     x24, x24, \sz
    .endm

    .text

    .globl g_ctx
    .globl model_init
    .globl model_free
    .globl transformer_forward
    .globl gqa_attn_range

/* ======================================================================
 * int64 model_init(const char *path x0, uint64 max_seq_override x1)
 * 0 on success, negative errno-ish on failure (-1..-4).
 * ====================================================================== */
model_init:
    stp     x19, x20, [sp, #-MI_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    adrl    x19, g_ctx
    mov     x22, x1                         /* max_seq_override */

    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .mi_err
    mov     x23, x0                         /* fd */
    mov     x1, sp
    add     x1, x1, #M_STAT
    bl      sys_fstat                       /* x0 = fd still */
    cmp     x0, #0
    b.lt    .mi_err_close
    ldr     x21, [sp, #M_STAT + STAT_ST_SIZE]   /* file size */

    mov     x0, x21
    mov     x1, x23
    bl      sys_mmap_file
    mov     x20, x0                         /* mmap base */
    mov     x0, x23
    bl      sys_close
    cmp     x20, #0
    b.lt    .mi_err_mmap

    /* header magic + version (v1 fp32 scales / v2 fp16 scales) */
    ldr     w8, =ASMBIN_MAGIC
    ldr     w9, [x20, #HDR_MAGIC]
    cmp     w9, w8
    b.ne    .mi_err_badhdr
    ldr     w9, [x20, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION
    b.eq    .mi_ver_ok
    cmp     w9, #ASMBIN_VERSION_V2
    b.ne    .mi_err_badhdr
.mi_ver_ok:
    ldr     w10, [x20, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w11, ne
    cmp     w9, #ASMBIN_VERSION_V2
    b.lo    1f
    mov     w11, #1                         /* v2 always fp16 scales */
1:  str     w11, [x19, #CTX_FP16_SCALES]
    add     w12, w11, #3                    /* scale shift: 3 fp32 / 4 fp16 */
    str     w12, [x19, #CTX_SCALE_SHIFT]
    mov     x0, x11
    bl      matmul_set_fp16
    stp     x20, x21, [x19, #CTX_MMAP_BASE]

    /* scalar dimensions */
    ldr     w8, [x20, #HDR_DIM]
    str     x8, [x19, #CTX_DIM]
    ldr     w8, [x20, #HDR_HIDDEN_DIM]
    str     x8, [x19, #CTX_HIDDEN_DIM]
    ldr     w8, [x20, #HDR_N_LAYERS]
    str     x8, [x19, #CTX_N_LAYERS]
    ldr     w8, [x20, #HDR_N_HEADS]
    str     x8, [x19, #CTX_N_HEADS]
    ldr     w8, [x20, #HDR_N_KV_HEADS]
    str     x8, [x19, #CTX_N_KV_HEADS]
    ldr     w8, [x20, #HDR_HEAD_DIM]
    str     x8, [x19, #CTX_HEAD_DIM]

    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_HEAD_DIM]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_Q_DIM]
    ldr     x8, [x19, #CTX_N_KV_HEADS]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_KV_DIM]

    ldr     w8, [x20, #HDR_VOCAB_SIZE]
    str     x8, [x19, #CTX_VOCAB_SIZE]
    ldr     w8, [x20, #HDR_MAX_SEQ_LEN]     /* x8 zero-extended */
    cbz     x22, .mi_usehdr
    cmp     x22, x8
    b.hi    .mi_usehdr
    mov     x8, x22
.mi_usehdr:
    str     x8, [x19, #CTX_MAX_SEQ]

    ldr     x8, [x20, #HDR_LAYER_STRIDE]
    str     x8, [x19, #CTX_LAYER_STRIDE]
    ldr     w8, [x20, #HDR_HT_MASK]
    str     x8, [x19, #CTX_HT_MASK]
    ldr     w8, [x20, #HDR_EOS_1]
    str     x8, [x19, #CTX_EOS_1]
    ldr     w8, [x20, #HDR_EOS_2]
    str     x8, [x19, #CTX_EOS_2]
    ldr     w8, [x20, #HDR_RMS_EPS]
    str     w8, [x19, #CTX_RMS_EPS]
    ldr     w8, [x20, #HDR_ROPE_THETA]
    str     w8, [x19, #CTX_ROPE_THETA]

    /* tokenizer pointers (relative to tok_base) */
    ldr     x11, [x20, #HDR_OFF_TOKENIZER]
    add     x11, x11, x20
    ldr     x10, [x11, #TOKH_OFF_B2T]
    add     x10, x10, x11
    str     x10, [x19, #CTX_B2T_PTR]
    ldr     x10, [x11, #TOKH_OFF_OFFSETS]
    add     x10, x10, x11
    str     x10, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x10, [x11, #TOKH_OFF_BYTES]
    add     x10, x10, x11
    str     x10, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x10, [x11, #TOKH_OFF_HT]
    add     x10, x10, x11
    str     x10, [x19, #CTX_HT_PTR]

    ldr     x8, [x20, #HDR_OFF_EMBED]
    add     x8, x8, x20
    str     x8, [x19, #CTX_EMB_PTR]
    ldr     x8, [x20, #HDR_OFF_LAYERS]
    add     x8, x8, x20
    str     x8, [x19, #CTX_LAYERS_PTR]
    ldr     x8, [x20, #HDR_OFF_FINAL_NORM]
    add     x8, x8, x20
    str     x8, [x19, #CTX_FINAL_NORM_PTR]

    /* ---------- arena layout (relative offsets; relocated after mmap) ---- */
    mov     x24, xzr                        /* running offset */

    ldr     x8, [x19, #CTX_DIM]
    lsl     x8, x8, #2                      /* dim * 4 */
    abuf    CTX_BUF_X, x8
    abuf    CTX_BUF_XB, x8

    /* Q/K/V contiguous -> one fused matmul */
    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_Q, x8
    ldr     x8, [x19, #CTX_KV_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_K, x8
    abuf    CTX_BUF_V, x8

    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_ATT_OUT, x8

    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    lsl     x8, x8, #2                      /* n_heads * max_seq * 4 */
    abuf    CTX_BUF_ATT_SCR, x8

    /* gate/up contiguous -> one fused matmul */
    ldr     x8, [x19, #CTX_HIDDEN_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_GATE, x8
    abuf    CTX_BUF_UP, x8

    ldr     x8, [x19, #CTX_VOCAB_SIZE]
    lsl     x8, x8, #2
    abuf    CTX_BUF_LOGITS, x8
    abuf    CTX_BUF_PROBS, x8

    /* activation Q8_0: max_K = max(hidden_dim, q_dim) */
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     x8, [x19, #CTX_Q_DIM]
    cmp     x8, x9
    csel    x8, x8, x9, hs
    abuf    CTX_BUF_XQ, x8                  /* max_K int8 */
    lsr     x9, x8, #3                      /* (max_K/32)*4 f32 scales */
    abuf    CTX_BUF_XS, x9

    /* RoPE: inv_freq head_dim/2 * 8; cos/sin head_dim/2 * 4 */
    ldr     x8, [x19, #CTX_HEAD_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_INV_FREQ, x8
    lsr     x8, x8, #1
    abuf    CTX_BUF_COS, x8
    abuf    CTX_BUF_SIN, x8

    /* prompt & gen token buffers */
    ldr     x8, =MAX_PROMPT_TOKENS * 4
    abuf    CTX_BUF_PROMPT, x8
    ldr     x8, =MAX_GEN_TOKENS * 4
    abuf    CTX_BUF_GEN, x8

    /* KV caches: n_layers * max_seq * kv_dim * 4 each */
    ldr     x8, [x19, #CTX_N_LAYERS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    abuf    CTX_BUF_K_CACHE, x8
    abuf    CTX_BUF_V_CACHE, x8

    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #CTX_ARENA_SIZE]

    mov     x0, x24
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .mi_err_arena
    mov     x25, x0                         /* arena base */

    /* relocate the 20 CTX_BUF_* slots (CTX_BUF_X .. CTX_BUF_PROBS) */
    add     x9, x19, #CTX_BUF_X
    add     x10, x19, #CTX_BUF_PROBS + 8
.mi_reloc:
    ldr     x11, [x9]
    add     x11, x11, x25
    str     x11, [x9]
    add     x9, x9, #8
    cmp     x9, x10
    b.ne    .mi_reloc

    /* precompute FP64 RoPE inverse frequencies */
    ldr     s0, [x19, #CTX_ROPE_THETA]
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    bl      init_rope_freqs

    mov     x0, xzr
    b       .mi_ret
.mi_err_arena:
    mov     x0, x20
    mov     x1, x21
    bl      sys_munmap
    ldr     x0, =-4
    b       .mi_ret
.mi_err_badhdr:
    mov     x0, x20
    mov     x1, x21
    bl      sys_munmap
    ldr     x0, =-3
    b       .mi_ret
.mi_err_mmap:
    ldr     x0, =-2
    b       .mi_ret
.mi_err_close:
    mov     x0, x23
    bl      sys_close
.mi_err:
    ldr     x0, =-1
.mi_ret:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #MI_FRAME
    ret

/* ======================================================================
 * void model_free(void)
 * ====================================================================== */
model_free:
    adrp    x8, g_ctx
    add     x8, x8, :lo12:g_ctx
    ldr     x0, [x8, #CTX_ARENA_BASE]
    cbz     x0, .mf_model
    ldr     x1, [x8, #CTX_ARENA_SIZE]
    stp     x29, x30, [sp, #-16]!
    bl      sys_munmap
    ldp     x29, x30, [sp], #16
.mf_model:
    adrp    x8, g_ctx
    add     x8, x8, :lo12:g_ctx
    ldr     x0, [x8, #CTX_MMAP_BASE]
    cbz     x0, .mf_ret
    ldr     x1, [x8, #CTX_MMAP_SIZE]
    b       sys_munmap                      /* tail */
.mf_ret:
    ret

/* ======================================================================
 * void transformer_forward(uint32 token_id x0, uint64 pos x1,
 *                          int compute_logits x2)
 * ====================================================================== */
transformer_forward:
    stp     x19, x20, [sp, #-TF_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    adrl    x19, g_ctx
    str     x1, [sp, #F_POS]
    str     x2, [sp, #F_LOG]
    mov     x20, x0                         /* token_id */

    /* att_scale = 1/sqrt(head_dim) (f32), gqa_ratio = n_heads/n_kv_heads */
    ldr     x8, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x8
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s2, s1, s0
    str     s2, [sp, #F_AS]
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    udiv    x8, x8, x9
    str     w8, [sp, #F_GQA]

    /* 1. embedding row dequant -> buf_x */
    ldr     x8, [x19, #CTX_DIM]
    ldr     w9, [x19, #CTX_SCALE_SHIFT]
    lsr     x10, x8, x9
    add     x10, x8, x10                    /* emb row stride */
    ldr     x11, [x19, #CTX_EMB_PTR]
    madd    x0, x20, x10, x11
    ldr     x1, [x19, #CTX_BUF_X]
    mov     x2, x8
    bl      dequant_row_q8_0

    /* 2. RoPE cos/sin for this position, once for all layers */
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1
    ldr     x4, [sp, #F_POS]
    bl      compute_rope_cs

    /* 3. layer loop */
    str     xzr, [sp, #F_L]
.tf_layer:
    ldr     x8, [sp, #F_L]
    ldr     x9, [x19, #CTX_N_LAYERS]
    cmp     x8, x9
    b.ge    .tf_layers_done
    ldr     x9, [x19, #CTX_LAYER_STRIDE]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_LAYERS_PTR]
    add     x8, x8, x9

    str     x8, [sp, #F_IN]                 /* in_norm */
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10
    str     x8, [sp, #F_QN]                 /* q_norm */
    ldr     x10, [x19, #CTX_HEAD_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10
    str     x8, [sp, #F_KN]                 /* k_norm */
    add     x8, x8, x10
    str     x8, [sp, #F_POST]               /* post_norm */
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x8, x8, x10

    /* row_stride(K) = K + (K >> scale_shift) */
    ldr     w9, [x19, #CTX_SCALE_SHIFT]
    ldr     x20, [x19, #CTX_DIM]
    mov     x11, x20
    lsr     x11, x11, x9
    add     x20, x20, x11                   /* dim_stride */

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_QP]                 /* q_proj */
    ldr     x10, [x19, #CTX_Q_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_KP]                 /* k_proj */
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_VP]                 /* v_proj */
    add     x8, x8, x10

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_OP]                 /* o_proj */
    ldr     x21, [x19, #CTX_Q_DIM]
    mov     x11, x21
    lsr     x11, x11, x9
    add     x21, x21, x11                   /* q_dim_stride */
    ldr     x10, [x19, #CTX_DIM]
    mul     x21, x21, x10
    add     x8, x8, x21

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_GP]                 /* gate_proj */
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    mul     x10, x10, x20
    add     x8, x8, x10

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_UP]                 /* up_proj */
    add     x8, x8, x10

    add     x8, x8, #63
    bic     x8, x8, #63
    str     x8, [sp, #F_DP]                 /* down_proj */

    /* 3a. in RMSNorm -> buf_xb */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_IN]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    /* 3b. fused QKV projection */
    ldr     x0, [sp, #F_QP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9                      /* M = q_dim + 2*kv_dim */
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0
    ldr     x21, [x19, #CTX_BUF_Q]
    ldr     x22, [x19, #CTX_N_HEADS]
    ldr     x23, [x19, #CTX_HEAD_DIM]
    lsl     x23, x23, #2                    /* head_bytes */
.tf_qn:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #F_QN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    .tf_qn

    ldr     x21, [x19, #CTX_BUF_K]
    ldr     x22, [x19, #CTX_N_KV_HEADS]
.tf_kn:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #F_KN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    .tf_kn

    /* 3d. split-half RoPE on Q and K */
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply_avx2
    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_KV_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      rope_apply_avx2

    /* 3e. KV store, head-major layout cache[l, kv_h, pos, head_dim] */
    ldr     x8, [sp, #F_L]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    str     x8, [sp, #F_LKVB]

    ldr     x20, [x19, #CTX_HEAD_DIM]
    lsl     x20, x20, #2                    /* head_bytes */
    ldr     x21, [x19, #CTX_MAX_SEQ]
    mul     x21, x21, x20                   /* kv_head_stride */
    ldr     x22, [sp, #F_POS]
    mul     x22, x22, x20
    add     x8, x8, x22                     /* + pos offset */

    ldr     x23, [x19, #CTX_BUF_K_CACHE]
    add     x23, x23, x8
    ldr     x24, [x19, #CTX_BUF_V_CACHE]
    add     x24, x24, x8
    ldr     x25, [x19, #CTX_BUF_K]
    ldr     x26, [x19, #CTX_BUF_V]
    ldr     x27, [x19, #CTX_N_KV_HEADS]
.tf_kvh:
    mov     x28, xzr
.tf_kvc:
    cmp     x28, x20
    b.ge    .tf_kvhn
    add     x9, x25, x28
    ldr     q0, [x9]
    ldr     q1, [x9, #16]
    add     x10, x23, x28
    str     q0, [x10]
    str     q1, [x10, #16]
    add     x9, x26, x28
    ldr     q2, [x9]
    ldr     q3, [x9, #16]
    add     x10, x24, x28
    str     q2, [x10]
    str     q3, [x10, #16]
    add     x28, x28, #32
    b       .tf_kvc
.tf_kvhn:
    add     x25, x25, x20
    add     x26, x26, x20
    add     x23, x23, x21
    add     x24, x24, x21
    subs    x27, x27, #1
    b.ne    .tf_kvh

    /* 3f. parallel GQA attention */
    ldr     x0, [sp, #F_LKVB]
    ldr     x1, [sp, #F_POS]
    ldr     x0, [sp, #F_LKVB]
    ldr     x1, [sp, #F_POS]
    ldr     w9, [sp, #F_GQA]
    lsl     x9, x9, #32
    ldr     s2, [sp, #F_AS]
    fmov    w10, s2
    orr     x2, x9, x10                     /* packed = ratio<<32 | scale bits */
    ldr     x3, [x19, #CTX_N_HEADS]
    bl      tp_gqa_attn

    /* 3g. O-proj + residual */
    ldr     x0, [sp, #F_OP]
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    bl      tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    /* 3h. post-attn RMSNorm + SwiGLU MLP + residual */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_POST]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2

    ldr     x0, [sp, #F_GP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    lsl     x3, x3, #1                      /* M = 2 * hidden_dim */
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      silu_mul_avx2
    ldr     x0, [sp, #F_DP]
    ldr     x1, [x19, #CTX_BUF_GATE]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_avx2

    ldr     x8, [sp, #F_L]
    add     x8, x8, #1
    str     x8, [sp, #F_L]
    b       .tf_layer

.tf_layers_done:
    ldr     x8, [sp, #F_LOG]
    cbz     x8, .tf_ret

    /* 4. final RMSNorm + tied LM head */
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [x19, #CTX_EMB_PTR]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    bl      tp_matmul_q8_0

.tf_ret:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #TF_FRAME
    ret

/* ======================================================================
 * void gqa_attn_range(uint64 layer_kv_base x0, uint64 pos x1,
 *                     uint64 packed x2, uint64 h0 x3, uint64 h1 x4)
 * packed = (gqa_ratio << 32) | att_scale_f32_bits
 * Thread-safe attention over cache[l, kv_h, pos, head_dim] (head-major).
 * ====================================================================== */
gqa_attn_range:
    stp     x19, x20, [sp, #-GA_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     x0, [sp, #G_BASE]
    str     x1, [sp, #G_POS]
    str     w2, [sp, #G_SC]
    lsr     x9, x2, #32
    str     w9, [sp, #G_R]
    str     x4, [sp, #G_H1]
    mov     x19, x3                         /* h = h0 */
    adrl    x28, g_ctx

    ldr     x20, [x28, #CTX_HEAD_DIM]
    lsl     x20, x20, #2                    /* head_bytes */
    ldr     x9, [x28, #CTX_MAX_SEQ]
    mul     x9, x9, x20
    str     x9, [sp, #G_KVS]

.ga_h:
    ldr     x8, [sp, #G_H1]
    cmp     x19, x8
    b.ge    .ga_done

    /* kv_h = h / gqa_ratio; x23 = kv slice byte offset */
    ldr     w9, [sp, #G_R]
    udiv    x10, x19, x9
    ldr     x11, [sp, #G_KVS]
    mul     x10, x10, x11
    ldr     x11, [sp, #G_BASE]
    add     x23, x10, x11

    /* q_head = buf_q + h*head_bytes */
    ldr     x21, [x28, #CTX_BUF_Q]
    mul     x10, x19, x20
    add     x21, x21, x10

    /* scr_h = buf_att_scr + h*max_seq*4 */
    mov     x22, x19
    ldr     x9, [x28, #CTX_MAX_SEQ]
    mul     x22, x22, x9
    lsl     x22, x22, #2
    ldr     x9, [x28, #CTX_BUF_ATT_SCR]
    add     x22, x22, x9

    /* scores: dot(q_head, k[t]) * att_scale, t=0..pos.
       LIVE: x21=q_head, x26=k_ptr (callee-saved across dot!), x22=scr, x25=t, x24=n */
    ldr     x26, [x28, #CTX_BUF_K_CACHE]
    add     x26, x26, x23
    ldr     x24, [sp, #G_POS]
    add     x24, x24, #1                  /* n = pos+1 */
    mov     x25, xzr
.ga_sc:
    mov     x0, x21
    mov     x1, x26
    ldr     x2, [x28, #CTX_HEAD_DIM]
    bl      dot_f32_avx2
    ldr     w9, [sp, #G_SC]
    fmov    s1, w9
    fmul    s0, s0, s1
    str     s0, [x22, x25, lsl #2]
    add     x26, x26, x20
    add     x25, x25, #1
    cmp     x25, x24
    b.lt    .ga_sc
.ga_sc_done:

    /* softmax over t = 0..pos (x22=scr may advance: copy pointer!) */
    mov     x0, x22
    mov     x1, x24
    bl      softmax_avx2

    /* zero att_head = buf_att_out + h*head_bytes */
    ldr     x27, [x28, #CTX_BUF_ATT_OUT]
    mul     x10, x19, x20
    add     x27, x27, x10
    mov     x9, x27
    add     x10, x27, x20
    movi    v0.16b, #0
.ga_z:
    cmp     x9, x10
    b.ge    .ga_vsetup
    stp     q0, q0, [x9], #32
    b       .ga_z
.ga_vsetup:
    /* att_head += prob[t]*v[t]. LIVE: x27=att_head, x26=v_ptr, x23=scr_walk, x25=t, x24=n */
    ldr     x26, [x28, #CTX_BUF_V_CACHE]
    add     x26, x26, x23
    mov     x23, x22                      /* prob walk from scr base */
    mov     x25, xzr
.ga_v:
    ldr     s0, [x23], #4
    mov     x0, x27
    mov     x1, x26
    ldr     x2, [x28, #CTX_HEAD_DIM]
    bl      saxpy_f32_avx2
    add     x26, x26, x20
    add     x25, x25, #1
    cmp     x25, x24
    b.lt    .ga_v

.ga_next:
    add     x19, x19, #1
    b       .ga_h

.ga_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #GA_FRAME
    ret
    .section .data
    .balign 8
.align 3
    .space 8
    .space 8
    .align 2

    .extern sys_openat_wr, sys_close
    .section .bss
    .align 2
    .balign 64
g_ctx:
    .space CTX_SIZE
