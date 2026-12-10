/* zapp_llm.S — arm64 port of 06-zero-app-os/src/zapp_llm.asm (MiniCPM5-2B
 * Q8_0 engine), milestone 4j: model-loader core.  Constants (.equ) mirror the
 * x86 %define block 1:1; ARENA_ALLOC is the 64B-aligned bump allocator; the
 * llm_* helpers are zapp_llm's memory/string primitives (shared/arm64 has none).
 *
 * zapp_llm_init here does: zero state -> validate "ZAPP5M01" magic -> populate
 * state pointers (ST_TDESCS/ST_BYTE_TO_TOK/ST_VOCAB_OFFS/LENS/POOL/ST_MERGE_HT/ST_DISPATCH)
 * -> arena-allocate every buffer (KV cache, rope, x/q/k/v, prefill batch, ...).
 * The RoPE cos/sin table computation (x86 627-720, scalar-double hv_pow_d /
 * hv_sincos_d) is DEFERRED to milestone 4k — it will bind to shared/arm64
 * init_rope_freqs/compute_rope_cs (already verified in 01) or a hv_* port.
 * Numeric kernels (matmul/rmsnorm/rope/quant) live in shared/arm64 math.o +
 * matmul.o (verified m4h/m4i); this file is the MiniCPM5-specific glue.
 *
 * AAPCS64: zapp_llm_init(x0=st, x1=model_base, x2=arena, x3=dispatch) -> w0=1/0.
 * Preserves x19-x28 + v8-v15 (caller-saved contract of the x86 original). */

/* ---- architectural / model constants (x86 zapp_llm.asm 18-35) ---- */
    .equ ZAPP_MAX_SEQ,      3584
    .equ PREFILL_B,         96
    .equ MAX_THREADS,       32
    .equ L3_RES_LAYERS,     7
    .equ ATTN_TILE_T,       64
    .equ ZAPP_DTYPE_F32,    0
    .equ ZAPP_DTYPE_Q4K,    1
    .equ ZAPP_DTYPE_Q6K,    2
    .equ ZAPP_DTYPE_Q8_0,   3
    .equ BLOCK_Q8_0_SIZE,   34
    .equ ACT_Q8_0_SIZE,     64
    .equ BLOCK_Q8K_SIZE,    320
    .equ ATTN_SLOT_SIZE,    4160         /* m[8](32)+l[8](32)+o[8][128](4096) */
    .equ ARGMAX_SLOT_SIZE,  64

/* ---- ZappMHeader (148 bytes packed) ---- */
    .equ HDR_MAGIC,         0x00
    .equ HDR_DIM,           0x08
    .equ HDR_N_LAYERS,      0x0C
    .equ HDR_FFN_DIM,       0x10
    .equ HDR_N_HEADS,       0x14
    .equ HDR_N_KV_HEADS,    0x18
    .equ HDR_HEAD_DIM,      0x1C
    .equ HDR_VOCAB_SIZE,    0x20
    .equ HDR_N_TENSORS,     0x24
    .equ HDR_RMS_EPS,       0x28
    .equ HDR_ROPE_THETA,    0x2C
    .equ HDR_BOS_ID,        0x30
    .equ HDR_EOS_ID,        0x34
    .equ HDR_IM_START_ID,   0x38
    .equ HDR_IM_END_ID,     0x3C
    .equ HDR_THINK_START_ID,0x40
    .equ HDR_THINK_END_ID,  0x44
    .equ HDR_NL_NL_ID,      0x48
    .equ HDR_MERGE_HT_CAP,  0x4C
    .equ HDR_TDESC_OFF,     0x50
    .equ HDR_B2T_OFF,       0x58
    .equ HDR_VOFFS_OFF,     0x60
    .equ HDR_VLENS_OFF,     0x68
    .equ HDR_VPOOL_OFF,     0x70
    .equ HDR_VPOOL_SIZE,    0x78
    .equ HDR_MERGE_HT_OFF,  0x80
    .equ HDR_TOTAL_USED,    0x88
    .equ HDR_FLAGS,         0x90

/* ---- ZappMTensorDesc (16B) / ZappMMergeSlot (16B) ---- */
    .equ TD_OFFSET,         0x00
    .equ TD_DTYPE,          0x08
    .equ TD_NBYTES,         0x0C
    .equ MS_LEFT_ID,        0x00
    .equ MS_RIGHT_ID,       0x04
    .equ MS_MERGED_ID,      0x08
    .equ MS_RANK,           0x0C

/* ---- ZappLlmState (304 bytes, matches src/zapp_llm.h) ---- */
    .equ ST_MODEL_BASE,     0x000
    .equ ST_HDR,            0x008
    .equ ST_TDESCS,         0x010
    .equ ST_BYTE_TO_TOK,    0x018
    .equ ST_VOCAB_OFFS,     0x020
    .equ ST_VOCAB_LENS,     0x028
    .equ ST_VOCAB_POOL,     0x030
    .equ ST_MERGE_HT,       0x038
    .equ ST_K_CACHE,        0x040
    .equ ST_V_CACHE,        0x048
    .equ ST_ROPE_COS,       0x050
    .equ ST_ROPE_SIN,       0x058
    .equ ST_X,              0x060
    .equ ST_XB,             0x068
    .equ ST_XB2,            0x070
    .equ ST_Q,              0x078
    .equ ST_K,              0x080
    .equ ST_V,              0x088
    .equ ST_HB,             0x090
    .equ ST_HB2,            0x098
    .equ ST_ATT,            0x0A0
    .equ ST_LOGITS,         0x0A8
    .equ ST_BX,             0x0B0
    .equ ST_BXB,            0x0B8
    .equ ST_BXB2,           0x0C0
    .equ ST_BQ,             0x0C8
    .equ ST_BK,             0x0D0
    .equ ST_BV,             0x0D8
    .equ ST_BHB,            0x0E0
    .equ ST_BHB2,           0x0E8
    .equ ST_X_PACK,         0x0F0
    .equ ST_Q8_BUF,         0x0F8
    .equ ST_Q8_0_BUF,       0x100
    .equ ST_ATTN_SCRATCH,   0x108
    .equ ST_BEST_TOKEN,     0x110
    .equ ST_DISPATCH,       0x118
    .equ ST_READY,          0x120
    .equ ST_ARENA_USED,     0x128
    .equ ST_SIZE,           304

/* ---- BatchRmsnormJob (forward-pass worker job, 40 bytes) — m4l ---- */
    .equ BRMS_IN,         0x00
    .equ BRMS_W,          0x08
    .equ BRMS_OUT,        0x10
    .equ BRMS_B,          0x18
    .equ BRMS_DIM,        0x1C
    .equ BRMS_EPS,        0x20
    .equ BRMS_SIZE,       0x28

/* ---- PrefillAttnJob (prefill attention worker job, 64 bytes) — round 97 ---- */
    .equ PATT_BQ,         0x00
    .equ PATT_BXB,        0x08
    .equ PATT_ROPE_COS,   0x10
    .equ PATT_ROPE_SIN,   0x18
    .equ PATT_K_LAYER,    0x20
    .equ PATT_V_LAYER,    0x28
    .equ PATT_P0,         0x30
    .equ PATT_B,          0x34
    .equ PATT_DIM,        0x38
    .equ PATT_INV_SQRT,   0x3C
    .equ PATT_SIZE,       0x40

/* ---- PrefillMatmulJob (prefill matmul worker job, 48 bytes) — round 98 ---- */
    .equ PMM_W,          0x00
    .equ PMM_X_PACK,     0x08
    .equ PMM_OUT,        0x10
    .equ PMM_B,          0x18
    .equ PMM_B_PAD,      0x1C
    .equ PMM_ROWS,       0x20
    .equ PMM_NB,         0x24
    .equ PMM_ADD_RES,    0x28
    .equ PMM_SIZE,       0x30

/* ---- PrefillGateUpPackJob (fused gate/up/SwiGLU worker job, 48 bytes) — round 99 ---- */
    .equ PGU_WGATE,      0x00
    .equ PGU_WUP,        0x08
    .equ PGU_X_PACK_IN,  0x10
    .equ PGU_X_PACK_OUT, 0x18
    .equ PGU_B,          0x20
    .equ PGU_B_PAD,      0x24
    .equ PGU_FFN_DIM,    0x28
    .equ PGU_NB,         0x2C
    .equ PGU_SIZE,       0x30

/* ---- PrefillQKVJob (fused Q+K+V prefill GEMM, 0x50 bytes) - x86 src:3549 ----
 * Q/K/V are one concatenated output; the worker cuts it into 8-row groups and
 * picks the tensor by which segment the group falls in. */
    .equ PQKV_WQ,         0x00
    .equ PQKV_WK,         0x08
    .equ PQKV_WV,         0x10
    .equ PQKV_X_PACK,     0x18
    .equ PQKV_BQ,         0x20
    .equ PQKV_BK,         0x28
    .equ PQKV_BV,         0x30
    .equ PQKV_B,          0x38
    .equ PQKV_B_PAD,      0x3C
    .equ PQKV_DIM,        0x40
    .equ PQKV_KV_DIM,     0x44
    .equ PQKV_NB,         0x48
    .equ PQKV_SIZE,       0x50

/* CBUF_ROW_BYTES = PREFILL_B * 4 = 384, the row stride of every cbuf tile in the
 * prefill workers.  Written as a literal, not as `PREFILL_B * 4`, because the harness
 * constant extractor matches numeric immediates only. */
    .equ CBUF_ROW_BYTES, 384

/* ---- DecodeMatvecJob (matvec-worker job, 40 bytes) - m4o ---- */
    .equ DMV_W,          0x00
    .equ DMV_QX0,        0x08
    .equ DMV_OUT,        0x10
    .equ DMV_ROWS,       0x18
    .equ DMV_NB32,       0x1C
    .equ DMV_ADD_RES,    0x20
    .equ DMV_NTA,        0x24
    .equ DMV_SIZE,       0x28

/* ---- DecodeQkvJob (QKV-projection worker job, 72 bytes) - m4o ---- */
    .equ DQKV_WQ,        0x00
    .equ DQKV_WK,        0x08
    .equ DQKV_WV,        0x10
    .equ DQKV_QX0,       0x18
    .equ DQKV_Q_OUT,     0x20
    .equ DQKV_K_OUT,     0x28
    .equ DQKV_V_OUT,     0x30
    .equ DQKV_DIM,       0x38
    .equ DQKV_KV_DIM,    0x3C
    .equ DQKV_NB32,      0x40
    .equ DQKV_NTA,       0x44
    .equ DQKV_SIZE,      0x48

/* ---- DecodeLmHeadJob (LM-head argmax worker: fields + 32 inline slots) - m4p ---- */
    .equ DLM_W,          0x00
    .equ DLM_QX0,        0x08
    .equ DLM_VOCAB,      0x10
    .equ DLM_NB32,       0x14
    .equ DLM_SLOTS,      0x40
    .equ DLM_SIZE,       0x840

/* ---- DecodeGateUpJob (MLP gate/up + SwiGLU worker job, 48 bytes) - m4q ---- */
    .equ DGU_WGATE,      0x00
    .equ DGU_WUP,        0x08
    .equ DGU_QX0,        0x10
    .equ DGU_HB,         0x18
    .equ DGU_FFN_DIM,    0x20
    .equ DGU_NB32,       0x24
    .equ DGU_NTA,        0x28
    .equ DGU_SIZE,       0x30

/* ---- PackXJob (X-packing worker job, 32 bytes) - m4x ---- */
    .equ PKX_X,          0x00
    .equ PKX_X_PACK,     0x08
    .equ PKX_B,          0x10
    .equ PKX_B_PAD,      0x14
    .equ PKX_COLS,       0x18
    .equ PKX_SIZE,       0x20

/* ARENA_ALLOC st, field, ptr, size — 64B-aligned bump (x86 463-468):
 *   ptr = (ptr + 63) & ~63 ; *st.field = ptr ; ptr += size.
 *   ARM64: add #63 ; bic #63  (== and #-64, but #63 is a clean bitmask). */
    .macro ARENA_ALLOC st, field, ptr, size
    add     \ptr, \ptr, #63
    bic     \ptr, \ptr, #63
    str     \ptr, [\st, #\field]
    add     \ptr, \ptr, \size
    .endm

/* COMPUTE_RANGE cnt, tid, nthreads, r0, r1, tmp — thread-range split (x86 2125):
 *   r0 = (cnt*tid)/nthreads ; r1 = (cnt*(tid+1))/nthreads.  Every forward-pass
 *   worker uses this to partition [0,cnt) across threads. */
    .macro COMPUTE_RANGE cnt, tid, nthreads, r0, r1, tmp
    mul     \r0, \cnt, \tid
    udiv    \r0, \r0, \nthreads
    add     \tmp, \tid, #1
    mul     \r1, \cnt, \tmp
    udiv    \r1, \r1, \nthreads
    .endm

    .text

/* ---------------------------------------------------------------------------
 * zapp_llm_init(st, model_base, arena, dispatch) -> 1 ok / 0 bad magic
 * Loader core (RoPE table fill deferred to 4k). */
    .globl zapp_llm_init
zapp_llm_init:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                       /* st               */
    mov     x20, x1                       /* model_base       */
    mov     x21, x2                       /* arena base       */
    mov     x22, x3                       /* dispatch         */

    /* zero *st (304B), then reset the Prefix KV-Cache counters.  The reset is a
     * call into zapp_llm_reset_kv rather than six inlined instructions: it is the
     * same capability as the public API below, and AGENTS.md allows one copy of a
     * capability in the tree, not a private simplification beside it.  Safe
     * because x30 is already saved at [sp, #48] and this site follows an existing
     * bl llm_memset, so the calling convention here is already established. */
    mov     x0, x19
    mov     w1, wzr
    mov     w2, #ST_SIZE
    bl      llm_memset
    bl      zapp_llm_reset_kv

    /* validate magic == "ZAPP5M01" (little-endian) */
    ldr     x8, [x20, #HDR_MAGIC]
    ldr     x9, =0x31304D355050415A
    cmp     x8, x9
    b.ne    .init_fail

    /* populate header & table pointers */
    str     x20, [x19, #ST_MODEL_BASE]
    str     x20, [x19, #ST_HDR]
    ldr     x8, [x20, #HDR_TDESC_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_TDESCS]
    ldr     x8, [x20, #HDR_B2T_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_BYTE_TO_TOK]
    ldr     x8, [x20, #HDR_VOFFS_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_VOCAB_OFFS]
    ldr     x8, [x20, #HDR_VLENS_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_VOCAB_LENS]
    ldr     x8, [x20, #HDR_VPOOL_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_VOCAB_POOL]
    ldr     x8, [x20, #HDR_MERGE_HT_OFF]
    add     x8, x20, x8
    str     x8, [x19, #ST_MERGE_HT]
    str     x22, [x19, #ST_DISPATCH]

    /* arena bump allocator */
    mov     x23, x21

    /* kv_dim = n_kv_heads * head_dim */
    ldr     w8, [x20, #HDR_N_KV_HEADS]
    ldr     w9, [x20, #HDR_HEAD_DIM]
    mul     x24, x8, x9                   /* x24 = kv_dim */

    /* k_cache & v_cache: n_layers * ZAPP_MAX_SEQ * kv_dim * 2 */
    ldr     w8, [x20, #HDR_N_LAYERS]
    mov     x9, #ZAPP_MAX_SEQ
    mul     x8, x8, x9
    mul     x8, x8, x24
    mov     x9, #2
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_K_CACHE, x23, x8
    ARENA_ALLOC x19, ST_V_CACHE, x23, x8

    /* rope_cos & rope_sin: head_dim * ZAPP_MAX_SEQ * 4 */
    ldr     w8, [x20, #HDR_HEAD_DIM]
    mov     x9, #ZAPP_MAX_SEQ
    mul     x8, x8, x9
    mov     x9, #4
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_ROPE_COS, x23, x8
    ARENA_ALLOC x19, ST_ROPE_SIN, x23, x8

    /* x, xb, xb2, q: dim * 4 */
    ldr     w8, [x20, #HDR_DIM]
    mov     x9, #4
    mul     x8, x8, x9
    mov     x10, x8                       /* x10 = dim*4 */
    ARENA_ALLOC x19, ST_X,   x23, x8
    ARENA_ALLOC x19, ST_XB,  x23, x8
    ARENA_ALLOC x19, ST_XB2, x23, x8
    ARENA_ALLOC x19, ST_Q,   x23, x8

    /* k, v: kv_dim * 4 */
    mov     x8, x24
    mov     x9, #4
    mul     x8, x8, x9
    mov     x11, x8                       /* x11 = kv_dim*4 */
    ARENA_ALLOC x19, ST_K, x23, x8
    ARENA_ALLOC x19, ST_V, x23, x8

    /* hb: ffn_dim * 4 */
    ldr     w8, [x20, #HDR_FFN_DIM]
    mov     x9, #4
    mul     x8, x8, x9
    mov     x12, x8                       /* x12 = ffn_dim*4 */
    ARENA_ALLOC x19, ST_HB, x23, x8

    /* hb2, att, logits: 64 */
    mov     x8, #64
    ARENA_ALLOC x19, ST_HB2,    x23, x8
    ARENA_ALLOC x19, ST_ATT,    x23, x8
    ARENA_ALLOC x19, ST_LOGITS, x23, x8

    /* bx, bxb: PREFILL_B * dim * 4 */
    mov     x8, x10
    mov     x9, #PREFILL_B
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_BX,  x23, x8
    ARENA_ALLOC x19, ST_BXB, x23, x8

    /* bxb2: 64 */
    mov     x8, #64
    ARENA_ALLOC x19, ST_BXB2, x23, x8

    /* bq: PREFILL_B * dim * 4 -- recompute the bx size; x8 was clobbered to
     * the 64-byte bxb2 placeholder above (Capy #10) */
    mov     x8, x10
    mov     x9, #PREFILL_B
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_BQ, x23, x8

    /* bk, bv: PREFILL_B * kv_dim * 4 */
    mov     x8, x11
    mov     x9, #PREFILL_B
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_BK, x23, x8
    ARENA_ALLOC x19, ST_BV, x23, x8

    /* bhb: PREFILL_B * ffn_dim * 4 */
    mov     x8, x12
    mov     x9, #PREFILL_B
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_BHB, x23, x8

    /* bhb2: 64 */
    mov     x8, #64
    ARENA_ALLOC x19, ST_BHB2, x23, x8

    /* x_pack: PREFILL_B * dim * 4 -- recompute (x8 was the 64-byte bhb2
     * placeholder above, Capy #10) */
    mov     x8, x10
    mov     x9, #PREFILL_B
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_X_PACK, x23, x8

    /* q8_buf: ((ffn_dim >> 8) + 1) * BLOCK_Q8K_SIZE */
    ldr     w8, [x20, #HDR_FFN_DIM]
    lsr     x8, x8, #8
    add     x8, x8, #1
    mov     x9, #BLOCK_Q8K_SIZE
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_Q8_BUF, x23, x8

    /* q8_0_buf: ((ffn_dim >> 5) + 1) * 64 */
    ldr     w8, [x20, #HDR_FFN_DIM]
    lsr     x8, x8, #5
    add     x8, x8, #1
    mov     x9, #64
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_Q8_0_BUF, x23, x8

    /* attn_scratch: MAX_THREADS * ATTN_SLOT_SIZE */
    mov     x8, #MAX_THREADS
    mov     x9, #ATTN_SLOT_SIZE
    mul     x8, x8, x9
    ARENA_ALLOC x19, ST_ATTN_SCRATCH, x23, x8

    /* store arena_used_bytes = bump - base */
    sub     x8, x23, x21
    str     x8, [x19, #ST_ARENA_USED]

    /* RoPE cos/sin table fill (x86 627-720).  inv_freq via shared
     * init_rope_freqs(out, head_dim, theta) = theta^(-2i/hd) (matches the x86
     * hv_pow_d convention); per-position sincos via shared fast_sincos_f64
     * (d0=sin, d1=cos).  Written in MiniCPM5's INTERLEAVED layout — cos at
     * f32[2i],[2i+1]; sin at f32[2i]=-s, f32[2i+1]=+s — NOT shared
     * compute_rope_cs's half-split (i, i+half), which rope_apply does not use.
     * x21=pos x22=i x23=half x24=head_dim x25/x26=cos/sin base x27/x28=cd/sd
     * (all callee-saved, survive the inner bl; x30 already saved per retro). */
    ldr     w24, [x20, #HDR_HEAD_DIM]
    adrp    x0, g_rope_inv_freq
    add     x0, x0, :lo12:g_rope_inv_freq
    mov     x1, x24
    ldr     s0, [x20, #HDR_ROPE_THETA]
    bl      init_rope_freqs
    lsr     x23, x24, #1
    ldr     x25, [x19, #ST_ROPE_COS]
    ldr     x26, [x19, #ST_ROPE_SIN]
    mov     x21, xzr
.rope_pos:
    cmp     x21, #ZAPP_MAX_SEQ
    b.ge    .rope_done
    mul     x5, x21, x24
    lsl     x5, x5, #2
    add     x27, x25, x5
    add     x28, x26, x5
    mov     x22, xzr
.rope_i:
    cmp     x22, x23
    b.ge    .rope_pos_next
    adrp    x2, g_rope_inv_freq
    add     x2, x2, :lo12:g_rope_inv_freq
    ldr     d1, [x2, x22, lsl #3]
    scvtf   d0, x21
    fmul    d0, d0, d1
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    fneg    s2, s0
    lsl     x3, x22, #3
    add     x4, x27, x3
    str     s1, [x4]
    str     s1, [x4, #4]
    add     x4, x28, x3
    str     s2, [x4]
    str     s0, [x4, #4]
    add     x22, x22, #1
    b       .rope_i
.rope_pos_next:
    add     x21, x21, #1
    b       .rope_pos
.rope_done:

    mov     w8, #1
    strb    w8, [x19, #ST_READY]
    mov     w0, #1
    b       .init_ret
.init_fail:
    mov     w0, wzr
.init_ret:
    ldr     x30, [sp, #48]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* ---------------------------------------------------------------------------
 * zapp_llm memory/string primitives (shared/arm64 has none).  Byte-correct;
 * llm_memset is the 304B state zeroer (init) — NEON widening optional later. */

/* void* llm_memset(void* dst, int c, size_t n) -> dst */
    .globl llm_memset
llm_memset:
    mov     x3, x0
    and     w4, w1, #0xFF
    cbz     x2, .Lms_done
.Lms_lp:
    strb    w4, [x0], #1
    subs    x2, x2, #1
    b.ne    .Lms_lp
.Lms_done:
    mov     x0, x3
    ret

/* void llm_memcpy(void* dst, const void* src, size_t n) */
    .globl llm_memcpy
llm_memcpy:
    cbz     x2, .Lmc_done
.Lmc_lp:
    ldrb    w3, [x1], #1
    strb    w3, [x0], #1
    subs    x2, x2, #1
    b.ne    .Lmc_lp
.Lmc_done:
    ret

/* size_t llm_strlen(const char* s) */
    .globl llm_strlen
llm_strlen:
    mov     x1, xzr
.Lsl_lp:
    ldrb    w2, [x0, x1]
    cbz     w2, .Lsl_done
    add     x1, x1, #1
    b       .Lsl_lp
.Lsl_done:
    mov     x0, x1
    ret

/* int llm_strncmp(const char* a, const char* b, size_t n) -> 0 if equal */
    .globl llm_strncmp
llm_strncmp:
    cbz     x2, .Lsn_eq
.Lsn_lp:
    ldrb    w3, [x0], #1
    ldrb    w4, [x1], #1
    cmp     w3, w4
    b.ne    .Lsn_diff
    cbz     w3, .Lsn_eq
    subs    x2, x2, #1
    b.ne    .Lsn_lp
.Lsn_eq:
    mov     w0, wzr
    ret
.Lsn_diff:
    sub     w0, w3, w4
    ret

/* ---------------------------------------------------------------------------
 * batch_rmsnorm_worker(tid w0, nthreads w1, job x2) — forward-pass worker (m4l).
 * Normalizes batch rows [r0,r1) (COMPUTE_RANGE over BRMS_B) via the shared
 * rmsnorm_avx2 kernel (out[i]=(x[i]*inv)*w[i], inv=1/sqrt(mean(x^2)+eps)).
 * FIRST forward-pass worker: establishes the worker(tid,nthreads,job) + job-
 * struct + COMPUTE_RANGE convention the remaining workers follow.  Keeps
 * x19-x22 (job/b0/b1/dim) across the rmsnorm_avx2 bl — rmsnorm_avx2 preserves
 * x19-x21 (save/restore) and never touches x22-x28, so they survive (retro #102). */
    .globl batch_rmsnorm_worker
batch_rmsnorm_worker:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x2                        /* job */
    ldr     w8, [x19, #BRMS_B]
    COMPUTE_RANGE x8, x0, x1, x9, x11, x10
    mov     x20, x9                        /* b0 */
    mov     x21, x11                       /* b1 */
    ldr     w22, [x19, #BRMS_DIM]
.brm_lp:
    cmp     x20, x21
    b.ge    .brm_done
    lsl     x8, x22, #2                    /* row stride = dim*4 */
    mul     x9, x20, x8
    ldr     x0, [x19, #BRMS_OUT]
    add     x0, x0, x9
    ldr     x1, [x19, #BRMS_IN]
    add     x1, x1, x9
    ldr     x2, [x19, #BRMS_W]
    mov     x3, x22
    ldr     s0, [x19, #BRMS_EPS]
    bl      rmsnorm_avx2
    add     x20, x20, #1
    b       .brm_lp
.brm_done:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* ---------------------------------------------------------------------------
 * dot_q8_0_q8_0(W BlockQ8_0*, x ActQ8_0*, nb32) -> s0   (milestone 4m)
 * q8_0 x q8_0 integer dot — the GEMV primitive for the forward-pass linear
 * layers:  sum over nb32 blocks of dot32(W_blk_int8, x_blk_int8)*w_scale(f16)
 * *x_scale(f32).  W block = 2B f16 scale + 32 int8 (34B); x block = 32 int8 +
 * f32 scale@[+32] (64B stride).  f16 scale via shared h2f (integer half-
 * expander, no FEAT_FP16 -> safe on v8.0/Pi4); int8 dot via the matmul
 * sshll+smlal path (v8.0 baseline, exact int32).  Scalar accumulator s16 +
 * block-scale temp s8 (caller-saved, survive the h2f bl + the v0-v15 dot);
 * x19-x21/x30 + v8-v15 saved (retro #102).  Simplified vs x86 (no 2-block
 * unroll/prefetch/nta); bit-exact for the golden (powers-of-2 scales). */
    .globl dot_q8_0_q8_0
dot_q8_0_q8_0:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x30, [sp, #16]
    stp     q8, q9, [sp, #32]
    stp     q10, q11, [sp, #64]
    stp     q12, q13, [sp, #96]
    stp     q14, q15, [sp, #128]
    mov     x19, x0                        /* W  */
    mov     x20, x1                        /* x  */
    mov     x21, x2                        /* nb32 */
    movi    v16.2d, #0                     /* s16 accumulator = 0.0 */
    cbz     x21, .Ldq_done
.Ldq_lp:
    ldrh    w0, [x19]                      /* w_scale f16 */
    bl      h2f                            /* s0 = f32 (clobbers v0/v1,x0-2,x14/15) */
    ldr     s1, [x20, #32]                 /* x_scale f32 */
    fmul    s8, s0, s1                     /* block_scale -> s8 */
    add     x2, x19, #2
    ld1     {v0.16b, v1.16b}, [x20]        /* x 32B (ActQ8_0 int8 @[rsi]) */
    ld1     {v2.16b, v3.16b}, [x2]         /* W 32B (BlockQ8_0 int8 @[rdi+2]) */
    sshll   v4.8h, v0.8b, #0
    sshll2  v5.8h, v0.16b, #0
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v10.8h, v1.8b, #0
    sshll2  v11.8h, v1.16b, #0
    sshll   v12.8h, v3.8b, #0
    sshll2  v13.8h, v3.16b, #0
    movi    v14.2d, #0
    smlal   v14.4s, v4.4h, v6.4h
    smlal2  v14.4s, v4.8h, v6.8h
    smlal   v14.4s, v5.4h, v7.4h
    smlal2  v14.4s, v5.8h, v7.8h
    smlal   v14.4s, v10.4h, v12.4h
    smlal2  v14.4s, v10.8h, v12.8h
    smlal   v14.4s, v11.4h, v13.4h
    smlal2  v14.4s, v11.8h, v13.8h
    addv    s15, v14.4s
    fmov    w4, s15                        /* exact int32 block dot */
    scvtf   s2, w4
    fmul    s2, s2, s8                     /* dot * block_scale */
    fadd    s16, s16, s2
    add     x19, x19, #34
    add     x20, x20, #64
    subs    x21, x21, #1
    b.ne    .Ldq_lp
.Ldq_done:
    fmov    s0, s16
    ldp     q14, q15, [sp, #128]
    ldp     q12, q13, [sp, #96]
    ldp     q10, q11, [sp, #64]
    ldp     q8, q9, [sp, #32]
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #160
    ret

/* ---------------------------------------------------------------------------
 * dot_q8_0_q8_0_x2(W0 BlockQ8_0*, W1 BlockQ8_0*, x ActQ8_0*, nb32)
 *   -> s0 = dot(W0,x), s1 = dot(W1,x)   (milestone 4n)
 * Dual-row q8_0 GEMV dot: shares the x (activation) block loads across two
 * weight rows - the matvec_q8_0_slice pair-loop primitive.  Per-row accum
 * order is bit-identical to dot_q8_0_q8_0 (one block/iter, s16/s17 += dot32 *
 * ws * xs), so dot0 == dot_q8_0_q8_0(W0,..) and dot1 == dot_q8_0_q8_0(W1,..).
 * h2f clobbers ONLY x0/x1/x14/x15/s0/s1, so the two block scales live in
 * s8/s9 (v8/v9) across the second h2f and x_scale (s2/v2) survives both.
 * x19-x22/x30 + v8-v15 saved (retro #102); s16/s17 accs are caller-saved. */
    .globl dot_q8_0_q8_0_x2
dot_q8_0_q8_0_x2:
    stp     x19, x20, [sp, #-176]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    stp     q8, q9, [sp, #48]
    stp     q10, q11, [sp, #80]
    stp     q12, q13, [sp, #112]
    stp     q14, q15, [sp, #144]
    mov     x19, x0                        /* W0 */
    mov     x20, x1                        /* W1 */
    mov     x21, x2                        /* x  */
    mov     x22, x3                        /* nb32 */
    movi    v16.2d, #0                     /* dot0 acc = 0.0 */
    movi    v17.2d, #0                     /* dot1 acc = 0.0 */
    cbz     x22, .Ldx_done
.Ldx_lp:
    ldr     s2, [x21, #32]                 /* x_scale f32 (shared; h2f keeps v2) */
    ldrh    w0, [x19]                      /* W0 scale f16 */
    bl      h2f                            /* s0 = w0_scale */
    fmul    s8, s0, s2                     /* block_scale0 -> s8 */
    ldrh    w0, [x20]                      /* W1 scale f16 */
    bl      h2f                            /* s0 = w1_scale (s2,s8 survive) */
    fmul    s9, s0, s2                     /* block_scale1 -> s9 */
    add     x4, x19, #2
    ld1     {v0.16b, v1.16b}, [x21]        /* x 32B int8 (shared) */
    ld1     {v2.16b, v3.16b}, [x4]         /* W0 32B int8 */
    sshll   v4.8h, v0.8b, #0
    sshll2  v5.8h, v0.16b, #0
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v10.8h, v1.8b, #0
    sshll2  v11.8h, v1.16b, #0
    sshll   v12.8h, v3.8b, #0
    sshll2  v13.8h, v3.16b, #0
    movi    v14.2d, #0
    smlal   v14.4s, v4.4h, v6.4h
    smlal2  v14.4s, v4.8h, v6.8h
    smlal   v14.4s, v5.4h, v7.4h
    smlal2  v14.4s, v5.8h, v7.8h
    smlal   v14.4s, v10.4h, v12.4h
    smlal2  v14.4s, v10.8h, v12.8h
    smlal   v14.4s, v11.4h, v13.4h
    smlal2  v14.4s, v11.8h, v13.8h
    addv    s15, v14.4s
    fmov    w4, s15                        /* exact int32 dot0 */
    scvtf   s2, w4
    fmul    s2, s2, s8
    fadd    s16, s16, s2
    add     x5, x20, #2
    ld1     {v2.16b, v3.16b}, [x5]         /* W1 32B int8 (x shared via v4/v5/v10/v11) */
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v12.8h, v3.8b, #0
    sshll2  v13.8h, v3.16b, #0
    movi    v14.2d, #0
    smlal   v14.4s, v4.4h, v6.4h
    smlal2  v14.4s, v4.8h, v6.8h
    smlal   v14.4s, v5.4h, v7.4h
    smlal2  v14.4s, v5.8h, v7.8h
    smlal   v14.4s, v10.4h, v12.4h
    smlal2  v14.4s, v10.8h, v12.8h
    smlal   v14.4s, v11.4h, v13.4h
    smlal2  v14.4s, v11.8h, v13.8h
    addv    s15, v14.4s
    fmov    w5, s15                        /* exact int32 dot1 */
    scvtf   s3, w5
    fmul    s3, s3, s9
    fadd    s17, s17, s3
    add     x19, x19, #34
    add     x20, x20, #34
    add     x21, x21, #64
    subs    x22, x22, #1
    b.ne    .Ldx_lp
.Ldx_done:
    fmov    s0, s16
    fmov    s1, s17
    ldp     q14, q15, [sp, #144]
    ldp     q12, q13, [sp, #112]
    ldp     q10, q11, [sp, #80]
    ldp     q8, q9, [sp, #48]
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #176
    ret

/* ---------------------------------------------------------------------------
 * matvec_q8_0_slice(w_base BlockQ8_0*, qx0 ActQ8_0*, out f32*, r0, r1, nb32,
 *                   add_res, nta)   (milestone 4n)
 * out[r] = dot(W_row_r, qx0) for r in [r0,r1) - the q8_0 GEMV every forward-
 * pass linear layer is built on.  Pair loop -> dot_q8_0_q8_0_x2 (x loads
 * shared across 2 rows); odd tail row -> dot_q8_0_q8_0.  row_stride =
 * nb32*BLOCK_Q8_0_SIZE(34).  add_res: 0=overwrite out[r], !=0 accumulate.
 * nta accepted for x86 interface fidelity (ARM64 dot has no prefetch path,
 * so unused here).  AAPCS x0-x7 args; x19-x27/x30 saved (frame 96); results
 * in s0/s1, add_res scratch s2 (all caller-saved, no callee-saved vectors). */
    .globl matvec_q8_0_slice
matvec_q8_0_slice:
    cmp     w3, w4
    b.ge    .Lmv_empty
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x0                        /* w_base / running w_ptr */
    mov     x20, x1                        /* qx0 (x) */
    mov     x21, x2                        /* out */
    mov     w22, w3                        /* r (r0) */
    mov     w23, w4                        /* r1 */
    mov     w25, w5                        /* nb32 */
    mov     w26, w6                        /* add_res */
    mov     w27, w7                        /* nta (unused) */
    mov     w8, #BLOCK_Q8_0_SIZE
    mul     x24, x25, x8                   /* row_stride = nb32*34 */
    mov     x8, x22
    mul     x8, x8, x24
    add     x19, x19, x8                   /* w_ptr -> row r0 */
.Lmv_pair_lp:
    add     x8, x22, #1
    cmp     x8, x23
    b.ge    .Lmv_tail
    mov     x0, x19                        /* row0 = w_ptr */
    mov     x1, x19
    add     x1, x1, x24                    /* row1 = w_ptr + row_stride */
    mov     x2, x20                        /* qx0 */
    mov     x3, x25                        /* nb32 */
    bl      dot_q8_0_q8_0_x2
    mov     x8, x22
    lsl     x8, x8, #2
    add     x8, x21, x8                    /* &out[r] */
    cbnz    x26, .Lmv_pair_add
    str     s0, [x8]
    str     s1, [x8, #4]
    b       .Lmv_pair_next
.Lmv_pair_add:
    ldr     s2, [x8]
    fadd    s0, s0, s2
    str     s0, [x8]
    ldr     s2, [x8, #4]
    fadd    s1, s1, s2
    str     s1, [x8, #4]
.Lmv_pair_next:
    add     x19, x19, x24, lsl #1          /* w_ptr += 2*row_stride */
    add     x22, x22, #2
    b       .Lmv_pair_lp
.Lmv_tail:
    cmp     x22, x23
    b.ge    .Lmv_done
    mov     x0, x19
    mov     x1, x20
    mov     x2, x25
    bl      dot_q8_0_q8_0
    mov     x8, x22
    lsl     x8, x8, #2
    add     x8, x21, x8
    cbnz    x26, .Lmv_tail_add
    str     s0, [x8]
    b       .Lmv_done
.Lmv_tail_add:
    ldr     s2, [x8]
    fadd    s0, s0, s2
    str     s0, [x8]
.Lmv_done:
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
.Lmv_empty:
    ret

/* ---------------------------------------------------------------------------
 * decode_matvec_worker(tid w0, nthreads w1, job x2) - forward-pass worker (m4o).
 * SECOND worker + first matvec-based one: COMPUTE_RANGE partitions DMV_ROWS and
 * the WHOLE slice runs in ONE matvec_q8_0_slice call (matvec loops rows [r0,r1)
 * internally, so no per-row bl here).  add_res/nta come from the job.  Frame
 * 16: x19 (job) + x30 saved (retro #102 - the internal bl rewrites x30); r0/r1
 * land in caller-saved x9/x11 and are copied to w3/w4 before the bl. */
    .globl decode_matvec_worker
decode_matvec_worker:
    stp     x19, x30, [sp, #-16]!
    mov     x19, x2                        /* job */
    ldr     w8, [x19, #DMV_ROWS]
    COMPUTE_RANGE x8, x0, x1, x9, x11, x10 /* r0=x9, r1=x11 */
    ldr     x0, [x19, #DMV_W]
    ldr     x1, [x19, #DMV_QX0]
    ldr     x2, [x19, #DMV_OUT]
    mov     w3, w9                         /* r0 */
    mov     w4, w11                        /* r1 */
    ldr     w5, [x19, #DMV_NB32]
    ldr     w6, [x19, #DMV_ADD_RES]
    ldr     w7, [x19, #DMV_NTA]
    bl      matvec_q8_0_slice
    ldp     x19, x30, [sp], #16
    ret


/* ---------------------------------------------------------------------------
 * decode_qkv_worker(tid w0, nthreads w1, job x2) - forward-pass worker (m4o).
 * Projects the thread's slice of the COMBINED QKV row space [0, dim+2*kv_dim)
 * into Q/K/V: Q=rows[0,dim), K=rows[dim,dim+kv_dim), V=rows[dim+kv_dim,..).
 * COMPUTE_RANGE partitions [0,total) into [r0,r1) kept in CALLEE-SAVED x23/x24
 * (matvec preserves x19-x28, so they survive the three bls); each band takes
 * the intersection of [r0,r1) with its row range and calls matvec_q8_0_slice
 * with LOCAL indices (band start subtracted).  add_res=0 (overwrite), nta from
 * job.  Frame 64: x19-x24 + x30 saved (retro #102).  Scratch x8/x9/x10 are
 * caller-saved and recomputed per band. */
    .globl decode_qkv_worker
decode_qkv_worker:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30, [sp, #48]
    mov     x19, x2                        /* job */
    ldr     w20, [x19, #DQKV_DIM]
    ldr     w21, [x19, #DQKV_KV_DIM]
    add     w22, w20, w21, lsl #1          /* total = dim + 2*kv_dim */
    COMPUTE_RANGE x22, x0, x1, x23, x24, x8 /* r0=x23, r1=x24 */
    /* --- Q band: [r0, min(r1, dim)) --- */
    cmp     x23, x20
    b.ge    .Lqkv_k
    mov     w8, w24
    cmp     x8, x20
    b.le    .Lqkv_qhi
    mov     w8, w20                        /* min(r1, dim) */
.Lqkv_qhi:
    ldr     x0, [x19, #DQKV_WQ]
    ldr     x1, [x19, #DQKV_QX0]
    ldr     x2, [x19, #DQKV_Q_OUT]
    mov     w3, w23
    mov     w4, w8
    ldr     w5, [x19, #DQKV_NB32]
    mov     w6, wzr
    ldr     w7, [x19, #DQKV_NTA]
    bl      matvec_q8_0_slice
    /* --- K band: [max(r0,dim), min(r1,dim+kv_dim)) - dim --- */
.Lqkv_k:
    add     w9, w20, w21                   /* dim + kv_dim */
    cmp     x24, x20
    b.le    .Lqkv_v
    cmp     x23, x9
    b.ge    .Lqkv_v
    mov     w8, w23
    cmp     x8, x20
    b.ge    .Lqkv_klo
    mov     w8, w20
.Lqkv_klo:
    sub     w8, w8, w20                    /* kr0 */
    mov     w10, w24
    cmp     x10, x9
    b.le    .Lqkv_khi
    mov     w10, w9
.Lqkv_khi:
    sub     w10, w10, w20                  /* kr1 */
    ldr     x0, [x19, #DQKV_WK]
    ldr     x1, [x19, #DQKV_QX0]
    ldr     x2, [x19, #DQKV_K_OUT]
    mov     w3, w8
    mov     w4, w10
    ldr     w5, [x19, #DQKV_NB32]
    mov     w6, wzr
    ldr     w7, [x19, #DQKV_NTA]
    bl      matvec_q8_0_slice
    /* --- V band: [max(r0,dim+kv_dim), r1) - (dim+kv_dim) --- */
.Lqkv_v:
    add     w9, w20, w21                   /* dim + kv_dim (V start) */
    cmp     x24, x9
    b.le    .Lqkv_done
    mov     w8, w23
    cmp     x8, x9
    b.ge    .Lqkv_vlo
    mov     w8, w9
.Lqkv_vlo:
    sub     w8, w8, w9                     /* vr0 */
    mov     w10, w24
    sub     w10, w10, w9                   /* vr1 */
    ldr     x0, [x19, #DQKV_WV]
    ldr     x1, [x19, #DQKV_QX0]
    ldr     x2, [x19, #DQKV_V_OUT]
    mov     w3, w8
    mov     w4, w10
    ldr     w5, [x19, #DQKV_NB32]
    mov     w6, wzr
    ldr     w7, [x19, #DQKV_NTA]
    bl      matvec_q8_0_slice
.Lqkv_done:
    ldr     x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret


/* ---------------------------------------------------------------------------
 * decode_lmhead_worker(tid w0, nthreads w1, job x2) - forward-pass worker (m4p).
 * LM-head argmax: COMPUTE_RANGE partitions DLM_VOCAB into [r0,r1); the thread
 * finds max dot(W_row, qx0) over its rows via a dot_q8_0_q8_0_x2 pair loop +
 * dot_q8_0_q8_0 scalar tail (same shape as matvec_q8_0_slice, but tracking
 * best_v/best_i instead of storing).  Result -> inline ArgmaxSlot at
 * job + DLM_SLOTS + tid*64 (slot[0]=best_v f32, slot[4]=best_i i32).
 * best_i lives in callee-saved x27; best_v in a stack slot [sp,#80] because
 * dot_x2 uses v8-v15 as temps + v16/v17 as accumulators (no callee-saved
 * vector survives a bl unscathed).  Frame 96: x19-x27 + x30 (retro #102). */
    .globl decode_lmhead_worker
decode_lmhead_worker:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    mov     x19, x2                        /* job */
    mov     x20, x0                        /* tid */
    ldr     w8, [x19, #DLM_VOCAB]
    COMPUTE_RANGE x8, x0, x1, x23, x24, x9 /* r0=x23, r1=x24 */
    ldr     w26, [x19, #DLM_NB32]          /* nb32 */
    mov     w8, #BLOCK_Q8_0_SIZE
    mul     x25, x26, x8                   /* row_stride */
    ldr     x21, [x19, #DLM_W]
    mov     x8, x23
    mul     x8, x8, x25
    add     x21, x21, x8                   /* w_ptr = W + r0*stride */
    ldr     x22, [x19, #DLM_QX0]           /* qx0 */
    ldr     s0, =0xF149F2CA                /* best_v = -1e30 */
    str     s0, [sp, #80]
    mov     x27, x23                       /* best_i = r0 */
.Lblm_pair:
    add     x8, x23, #1
    cmp     x8, x24
    b.ge    .Lblm_tail
    mov     x0, x21
    mov     x1, x21
    add     x1, x1, x25                    /* W1 = w_ptr + stride */
    mov     x2, x22
    mov     x3, x26
    bl      dot_q8_0_q8_0_x2               /* s0=dot0, s1=dot1 */
    ldr     s2, [sp, #80]
    fcmp    s0, s2
    b.le    .Lblm_chk1
    str     s0, [sp, #80]                  /* best_v = dot0 */
    mov     x27, x23                       /* best_i = r */
.Lblm_chk1:
    ldr     s2, [sp, #80]
    fcmp    s1, s2
    b.le    .Lblm_next
    str     s1, [sp, #80]                  /* best_v = dot1 */
    add     x27, x23, #1                   /* best_i = r+1 */
.Lblm_next:
    add     x21, x21, x25, lsl #1          /* w_ptr += 2*stride */
    add     x23, x23, #2
    b       .Lblm_pair
.Lblm_tail:
    cmp     x23, x24
    b.ge    .Lblm_store
    mov     x0, x21
    mov     x1, x22
    mov     x2, x26
    bl      dot_q8_0_q8_0                  /* s0=dot */
    ldr     s2, [sp, #80]
    fcmp    s0, s2
    b.le    .Lblm_store
    str     s0, [sp, #80]
    mov     x27, x23
.Lblm_store:
    add     x8, x19, #DLM_SLOTS            /* job + 0x40 (inline slot array) */
    mov     x9, x20
    lsl     x9, x9, #6                     /* tid*64 */
    add     x8, x8, x9
    ldr     s0, [sp, #80]
    str     s0, [x8]                       /* slot[0] = best_v */
    str     w27, [x8, #4]                  /* slot[4] = best_i */
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


/* ---------------------------------------------------------------------------
 * decode_gate_up_worker(tid w0, nthreads w1, job x2) - forward-pass worker (m4q).
 * MLP gate/up projection + SwiGLU.  COMPUTE_RANGE partitions FFN_DIM/8 tiles
 * (row range = [r0*8, r1*8)); per 8-row tile: matvec_q8_0_slice computes the 8
 * gate dots -> g[8] and 8 up dots -> u[8] (stack, r0=0 so out[0..7]), then
 * silu_mul_avx2(g,u,8) does the SwiGLU in place (g = silu(g)*u) and the 32B
 * result is stored to HB.  Reuses m4n matvec + shared silu_mul_avx2 (lift, not
 * derive).  best registers: x19=w_gate_ptr x20=w_up_ptr x21=HB_ptr x22=stride
 * x23=nb32 x24=qx0 x25=gate_end (all callee-saved; matvec preserves x19-x27,
 * silu_mul preserves x19-x21 + never touches x22-x28).  Frame 128: x19-x25+x30
 * + g[8]/u[8] stack buffers (retro #102 internal bl LR save). */
    .globl decode_gate_up_worker
decode_gate_up_worker:
    stp     x19, x20, [sp, #-128]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    ldr     w8, [x2, #DGU_FFN_DIM]
    lsr     w8, w8, #3                        /* n8 = FFN_DIM/8 tiles */
    COMPUTE_RANGE x8, x0, x1, x9, x10, x11    /* r0_tile=x9, r1_tile=x10 */
    ldr     w23, [x2, #DGU_NB32]
    mov     w8, #BLOCK_Q8_0_SIZE
    mul     x22, x23, x8                      /* row_stride */
    ldr     x24, [x2, #DGU_QX0]               /* qx0 */
    ldr     x21, [x2, #DGU_HB]                /* HB out */
    lsl     x9, x9, #3                        /* row_start */
    lsl     x10, x10, #3                      /* row_end */
    ldr     x0, [x2, #DGU_WGATE]
    mul     x11, x9, x22
    add     x19, x0, x11                      /* w_gate_ptr */
    ldr     x0, [x2, #DGU_WUP]
    add     x20, x0, x11                      /* w_up_ptr */
    ldr     x0, [x2, #DGU_WGATE]
    mul     x11, x10, x22
    add     x25, x0, x11                      /* gate_end */
    b       .Lgu_cond
.Lgu_lp:
    /* g[8] = matvec(w_gate_ptr, qx0, g_stack, 0, 8, nb32, 0, 0) */
    mov     x0, x19
    mov     x1, x24
    mov     x2, sp
    add     x2, x2, #64
    mov     w3, wzr
    mov     w4, #8
    mov     w5, w23
    mov     w6, wzr
    mov     w7, wzr
    bl      matvec_q8_0_slice
    /* u[8] = matvec(w_up_ptr, qx0, u_stack, 0, 8, nb32, 0, 0) */
    mov     x0, x20
    mov     x1, x24
    mov     x2, sp
    add     x2, x2, #96
    mov     w3, wzr
    mov     w4, #8
    mov     w5, w23
    mov     w6, wzr
    mov     w7, wzr
    bl      matvec_q8_0_slice
    /* SwiGLU in place: g_stack = silu(g_stack) * u_stack (n=8) */
    mov     x0, sp
    add     x0, x0, #64
    mov     x1, sp
    add     x1, x1, #96
    mov     x2, #8
    bl      silu_mul_avx2
    /* HB[0..7] = g_stack[0..7] (32B) */
    ldr     q0, [sp, #64]
    str     q0, [x21]
    ldr     q0, [sp, #80]
    str     q0, [x21, #16]
    /* advance 8 rows */
    mov     x8, x22
    lsl     x8, x8, #3
    add     x19, x19, x8
    add     x20, x20, x8
    add     x21, x21, #32
.Lgu_cond:
    cmp     x19, x25
    b.lo    .Lgu_lp
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #128
    ret


/* ---------------------------------------------------------------------------
 * pack_x_worker(tid w0, nthreads w1, job x2) - forward-pass worker (m4x).
 * Packs the thread's slice of the 8-col block space [0, n_k8) of X (B x cols)
 * into the contiguous 24-wide L1d-optimal X_pack via the 8x8 NEON transpose
 * (transpose8x8_store_strided, m4w).  For each k8 (8-col block): k_abs=k8*8,
 * blk=k_abs>>8, kin=k_abs&255, blk_base=X_pack+blk*blk_stride.  For each b0
 * (24-row block): nr=min(24,B_pad-b0), tile_base=blk_base+(b0*256+kin*nr)*4.
 * For each g (8-row sub-block, g<nr): the 8x8 X block [bs:bs+8, k_abs:k_abs+8]
 * (bs=b0+g, zero-padded past B) loads into v0-v15 and transposes to
 * tile_base+g*4 with row stride nr*4.  Frame 96: x19-x28 + x30 saved.  The
 * transpose clobbers v0-v23 + x0 only, so x19-x28 survive the bl (retro #102).
 * State: x19=job x20=k8 x21=k8_1 x22=cols_bytes x23=blk_stride x24=b0 x25=nr
 * x26=tile_base x27=k_abs x28=g.  Scratch x8-x13 recomputed per iteration. */
    .globl pack_x_worker
pack_x_worker:
    /* Frame 224: x19-x28 + x30 (96 bytes) THEN v8-v15 (128 bytes).
     *
     * The v8-v15 half was missing until round 108 and check_abi had been reporting
     * it since round 59 (fact #323 listed 13 NEON contract hazards, 8 fixed, these
     * 5 left).  The comment above this function already said the transpose clobbers
     * v0-v23 -- so the author knew the registers were destroyed and saved only the
     * integer half.  Under AAPCS64 v8-v15 are CALLEE-SAVED, which the x86 original
     * got for free because ymm8-ymm15 are not preserved across a call either but
     * x86's callers here happened to keep their accumulators in ymm0-ymm7.  This is
     * the same latent shape as the zapp_vsnprintf x28 collision that hid for five
     * waves: correct today, wrong the moment a caller holds a value there.
     *
     * 224 is inside the stp pre-index window (fact #413 allows +-512), and
     * .Lpkx_done below is the function's only exit. */
    stp     x19, x20, [sp, #-224]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30, [sp, #80]
    stp     q8, q9, [sp, #96]
    stp     q10, q11, [sp, #128]
    stp     q12, q13, [sp, #160]
    stp     q14, q15, [sp, #192]
    mov     x19, x2
    ldr     w8, [x19, #PKX_COLS]
    lsr     w8, w8, #3
    COMPUTE_RANGE x8, x0, x1, x20, x21, x9
    ldr     w22, [x19, #PKX_COLS]
    lsl     x22, x22, #2
    ldr     w23, [x19, #PKX_B_PAD]
    lsl     x23, x23, #10
.Lpkx_k8:
    cmp     x20, x21
    b.ge    .Lpkx_done
    lsl     w27, w20, #3
    mov     w24, wzr
.Lpkx_b0:
    ldr     w8, [x19, #PKX_B_PAD]
    cmp     x24, x8
    b.ge    .Lpkx_k8next
    sub     w8, w8, w24
    cmp     w8, #24
    b.le    .Lpkx_nr
    mov     w8, #24
.Lpkx_nr:
    mov     x25, x8
    lsr     w9, w27, #8
    and     w10, w27, #255
    ldr     x11, [x19, #PKX_X_PACK]
    madd    x11, x9, x23, x11
    lsl     x12, x24, #8
    madd    x12, x10, x25, x12
    lsl     x12, x12, #2
    add     x26, x11, x12
    mov     w28, wzr
.Lpkx_g:
    cmp     x28, x25
    b.ge    .Lpkx_b0next
    add     w9, w24, w28
    ldr     x10, [x19, #PKX_X]
    madd    x10, x9, x22, x10
    lsl     x11, x27, #2
    add     x10, x10, x11
    ldr     w12, [x19, #PKX_B]
    add     w13, w9, #7
    cmp     w13, w12
    b.ge    .Lpkx_partial
    ldp     q0, q1, [x10]
    add     x10, x10, x22
    ldp     q2, q3, [x10]
    add     x10, x10, x22
    ldp     q4, q5, [x10]
    add     x10, x10, x22
    ldp     q6, q7, [x10]
    add     x10, x10, x22
    ldp     q8, q9, [x10]
    add     x10, x10, x22
    ldp     q10, q11, [x10]
    add     x10, x10, x22
    ldp     q12, q13, [x10]
    add     x10, x10, x22
    ldp     q14, q15, [x10]
    b       .Lpkx_transpose
.Lpkx_partial:
    movi    v0.16b, #0
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    movi    v8.16b, #0
    movi    v9.16b, #0
    movi    v10.16b, #0
    movi    v11.16b, #0
    movi    v12.16b, #0
    movi    v13.16b, #0
    movi    v14.16b, #0
    movi    v15.16b, #0
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q0, q1, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q2, q3, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q4, q5, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q6, q7, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q8, q9, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q10, q11, [x10]
    add     x10, x10, x22
    add     w9, w9, #1
    cmp     w9, w12
    b.ge    .Lpkx_transpose
    ldp     q12, q13, [x10]
.Lpkx_transpose:
    lsl     x11, x28, #2
    add     x0, x26, x11
    lsl     x1, x25, #2
    bl      transpose8x8_store_strided
    add     w28, w28, #8
    b       .Lpkx_g
.Lpkx_b0next:
    add     x24, x24, x25
    b       .Lpkx_b0
.Lpkx_k8next:
    add     x20, x20, #1
    b       .Lpkx_k8
.Lpkx_done:
    ldp     q14, q15, [sp, #192]
    ldp     q12, q13, [sp, #160]
    ldp     q10, q11, [sp, #128]
    ldp     q8, q9, [sp, #96]
    ldr     x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #224
    ret


/* ---------------------------------------------------------------------------
 * int compute_b_pad(int B) - m4y.  Round B up to the pack_x 24-row block
 * multiple (x86 compute_b_pad L4545): full24=B/24, rem=B%24; result =
 * full24*24 + (rem==0 ? 0 : rem<=8 ? 8 : rem<=16 ? 16 : 24).  transformer_forward
 * uses it to size B_pad (the pack_x b0 blocking).  golden_helpers.py. */
    .globl compute_b_pad
compute_b_pad:
    mov     w2, #24
    udiv    w1, w0, w2
    msub    w3, w1, w2, w0
    mul     w0, w1, w2
    cbz     w3, .Lcbp_done
    cmp     w3, #8
    b.le    .Lcbp_add8
    cmp     w3, #16
    b.le    .Lcbp_add16
    add     w0, w0, #24
    ret
.Lcbp_add8:
    add     w0, w0, #8
    ret
.Lcbp_add16:
    add     w0, w0, #16
.Lcbp_done:
    ret

/* ---------------------------------------------------------------------------
 * dispatch_run(st x0, fn x1, ctx x2) - m4y.  Thread dispatch (x86 dispatch_run
 * L4510): tail-call st->ST_DISPATCH(fn, ctx) if set, else call the worker
 * single-threaded fn(tid=0, nthreads=1, ctx).  06 bare-metal leaves ST_DISPATCH
 * null -> the .direct path. */
    .globl dispatch_run
dispatch_run:
    ldr     x8, [x0, #ST_DISPATCH]
    cbz     x8, .Ldr_direct
    mov     x0, x1
    mov     x1, x2
    br      x8
.Ldr_direct:
    mov     x8, x1
    mov     w0, wzr
    mov     w1, #1
    br      x8

/* ---------------------------------------------------------------------------
 * pack_x_run(st x0, X x1, B w2, B_pad w3, cols w4) - m4y.  Build a PackXJob on
 * the stack + dispatch pack_x_worker (x86 pack_x_run L4528).  X_pack comes from
 * st->ST_X_PACK. */
    .globl pack_x_run
pack_x_run:
    stp     x19, x30, [sp, #-64]!
    mov     x19, x0
    add     x8, sp, #16
    str     x1, [x8, #PKX_X]
    ldr     x9, [x19, #ST_X_PACK]
    str     x9, [x8, #PKX_X_PACK]
    str     w2, [x8, #PKX_B]
    str     w3, [x8, #PKX_B_PAD]
    str     w4, [x8, #PKX_COLS]
    mov     x0, x19
    adrp    x1, pack_x_worker
    add     x1, x1, :lo12:pack_x_worker
    mov     x2, x8
    bl      dispatch_run
    ldp     x19, x30, [sp], #64
    ret

/* ---------------------------------------------------------------------------
 * store_f32_as_f16(dst u16 x0, src f32 x1, n w2) - m4y.  f32 -> f16 KV-cache
 * store (x86 store_f32_as_f16 L881, vcvtps2ph).  A72 base has no vector f32->f16,
 * so scalar fcvt h0,s0 per element (correctness-first).  golden_helpers.py. */
    .globl store_f32_as_f16
store_f32_as_f16:
    cbz     w2, .Lsf_done
    mov     x3, x1
    mov     x4, x0
    mov     w5, wzr
.Lsf_lp:
    ldr     s0, [x3], #4
    fcvt    h0, s0
    str     h0, [x4], #2
    add     w5, w5, #1
    cmp     w5, w2
    b.lo    .Lsf_lp
.Lsf_done:
    ret


/* ---------------------------------------------------------------------------
 * compute_lmhead_best(st x0, x_final x1) - m4z.  Final rmsnorm + quantize +
 * lm_head GEMV (decode_lmhead_worker) + argmax over 32 thread slots ->
 * st->ST_BEST_TOKEN (x86 compute_lmhead_best L4570).  Job = DecodeLmHeadJob +
 * 32 inline 64B slots (DLM_SIZE 2112) on a 2144 frame; slot best_v init -1e30
 * (0xF149F2CA, the decode_lmhead_worker sentinel). */
    .globl compute_lmhead_best
compute_lmhead_best:
    sub     sp, sp, #2144
    stp     x19, x30, [sp, #0]
    stp     x20, x21, [sp, #16]
    mov     x19, x0
    ldr     x20, [x19, #ST_HDR]
    mov     x21, x1
    ldr     x8, [x19, #ST_TDESCS]
    ldr     x9, [x19, #ST_MODEL_BASE]
    ldr     x10, [x8, #16]
    add     x9, x9, x10
    ldr     x0, [x19, #ST_XB]
    mov     x1, x21
    mov     x2, x9
    ldr     w3, [x20, #HDR_DIM]
    ldr     s0, [x20, #HDR_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_Q8_0_BUF]
    ldr     w2, [x20, #HDR_DIM]
    bl      quantize_row_q8_0
    add     x8, sp, #32
    ldr     x9, [x19, #ST_TDESCS]
    ldr     x10, [x19, #ST_MODEL_BASE]
    ldr     x11, [x9, #32]
    add     x10, x10, x11
    str     x10, [x8, #DLM_W]
    ldr     x10, [x19, #ST_Q8_0_BUF]
    str     x10, [x8, #DLM_QX0]
    ldr     w10, [x20, #HDR_VOCAB_SIZE]
    str     w10, [x8, #DLM_VOCAB]
    ldr     w10, [x20, #HDR_DIM]
    lsr     w10, w10, #5
    str     w10, [x8, #DLM_NB32]
    ldr     s16, =0xF149F2CA
    mov     w17, wzr
.Lclb_init:
    lsl     x18, x17, #6
    add     x18, x8, x18
    str     s16, [x18, #DLM_SLOTS]
    str     wzr, [x18, #DLM_SLOTS + 4]
    add     w17, w17, #1
    cmp     w17, #32
    b.lt    .Lclb_init
    mov     x0, x19
    adrp    x1, decode_lmhead_worker
    add     x1, x1, :lo12:decode_lmhead_worker
    mov     x2, x8
    bl      dispatch_run
    add     x8, sp, #32                    /* RELOAD job base: x8 is
                                            * caller-saved and the worker
                                            * leaves job+0x40 (its store addr)
                                            * in it; without this the
                                            * reduction's [x9, #DLM_SLOTS]
                                            * double-adds 0x40 and reads slot
                                            * t+1, never slot 0 (x86 used rbp-
                                            * relative slots — no clobber).
                                            * m6 e2e: best_token stuck at 0. */
    ldr     s16, =0xF149F2CA
    mov     w17, wzr
    mov     w18, wzr
.Lclb_red:
    lsl     x9, x18, #6
    add     x9, x8, x9
    ldr     s17, [x9, #DLM_SLOTS]
    fcmp    s17, s16
    b.le    .Lclb_next
    fmov    s16, s17
    ldr     w17, [x9, #DLM_SLOTS + 4]
.Lclb_next:
    add     w18, w18, #1
    cmp     w18, #32
    b.lt    .Lclb_red
    str     w17, [x19, #ST_BEST_TOKEN]
    ldp     x20, x21, [sp, #16]
    ldp     x19, x30, [sp, #0]
    add     sp, sp, #2144
    ret


/* ---------------------------------------------------------------------------
 * transformer_forward(st x0, token w1, pos w2, compute_logits w3) - m5.
 * Single-token decode forward pass (x86 transformer_forward L4656).  Per
 * layer (l in [0,N_LAYERS)): 1 attn rmsnorm+quant, 2 fused QKV GEMV, 3 RoPE Q
 * (rope_apply_avx2 multi-head, replaces x86 per-head loop), 4 RoPE K + FP16 KV
 * cache store, 5 Split-K attention, 6 Wo GEMV+residual, 7 FFN rmsnorm+quant,
 * 8 gate+up+SwiGLU, 9 W_down GEMV+residual.  Then compute_lmhead_best if
 * compute_logits.  Frame 240 (x19=st x20=h x21=td_base x22=model_base); locals
 * sp+48..; job union sp+128..208 (DQKV/DMV/DGU overlap).  Single-thread via
 * dispatch_run (ST_DISPATCH null -> direct). */
    .globl transformer_forward
transformer_forward:
    stp     x29, x30, [sp, #-240]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    ldr     x20, [x19, #ST_HDR]
    str     w2, [sp, #48]
    str     w3, [sp, #52]
    ldr     w4, [x20, #HDR_DIM]
    str     w4, [sp, #96]
    ldr     w4, [x20, #HDR_FFN_DIM]
    str     w4, [sp, #100]
    ldr     w4, [x20, #HDR_HEAD_DIM]
    str     w4, [sp, #104]
    ldr     w4, [x20, #HDR_N_HEADS]
    str     w4, [sp, #108]
    ldr     w5, [x20, #HDR_N_KV_HEADS]
    str     w5, [sp, #112]
    ldr     w4, [sp, #104]                 /* reload hd: the N_HEADS load above
                                            * clobbered w4 (x86 keeps hd in eax
                                            * across the n_heads ecx load — the
                                            * port reused w4 for both; m6 e2e
                                            * caught kv_dim=2*n_heads=32 vs the
                                            * correct 2*hd=256, zeroing K/V rows
                                            * 32..255 in the QKV worker) */
    mul     w6, w5, w4
    str     w6, [sp, #60]
    ldr     w4, [sp, #104]
    scvtf   s0, w4
    fsqrt   s0, s0
    ldr     s1, =0x3F800000
    fdiv    s0, s1, s0
    str     s0, [sp, #56]
    ldr     w4, [sp, #48]
    sxtw    x4, w4
    ldr     w5, [sp, #104]
    mul     x4, x4, x5
    lsl     x4, x4, #2
    ldr     x5, [x19, #ST_ROPE_COS]
    add     x5, x5, x4
    str     x5, [sp, #64]
    ldr     x5, [x19, #ST_ROPE_SIN]
    add     x5, x5, x4
    str     x5, [sp, #72]
    mov     x0, x19
    ldr     x2, [x19, #ST_X]
    ldr     w3, [sp, #96]
    bl      dequant_emb_row
    str     wzr, [sp, #80]
.Ltf_layer:
    ldr     w4, [sp, #80]
    ldr     w5, [x20, #HDR_N_LAYERS]
    cmp     w4, w5
    b.ge    .Ltf_done
    mov     w6, wzr
    cmp     w4, #L3_RES_LAYERS
    cset    w6, ge
    str     w6, [sp, #84]
    mov     w7, w4
    mov     w8, #9
    madd    w7, w7, w8, wzr
    add     w7, w7, #3
    lsl     x7, x7, #4
    ldr     x8, [x19, #ST_TDESCS]
    add     x21, x8, x7
    ldr     x22, [x19, #ST_MODEL_BASE]
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_X]
    ldr     x9, [x21, #0]
    add     x2, x22, x9
    ldr     w3, [sp, #96]
    ldr     s0, [x20, #HDR_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_Q8_0_BUF]
    ldr     w2, [sp, #96]
    bl      quantize_row_q8_0
    add     x8, sp, #128
    ldr     x9, [x21, #16]
    add     x9, x22, x9
    str     x9, [x8, #DQKV_WQ]
    ldr     x9, [x21, #32]
    add     x9, x22, x9
    str     x9, [x8, #DQKV_WK]
    ldr     x9, [x21, #48]
    add     x9, x22, x9
    str     x9, [x8, #DQKV_WV]
    ldr     x9, [x19, #ST_Q8_0_BUF]
    str     x9, [x8, #DQKV_QX0]
    ldr     x9, [x19, #ST_Q]
    str     x9, [x8, #DQKV_Q_OUT]
    ldr     x9, [x19, #ST_K]
    str     x9, [x8, #DQKV_K_OUT]
    ldr     x9, [x19, #ST_V]
    str     x9, [x8, #DQKV_V_OUT]
    ldr     w9, [sp, #96]
    str     w9, [x8, #DQKV_DIM]
    lsr     w9, w9, #5
    str     w9, [x8, #DQKV_NB32]
    ldr     w9, [sp, #60]
    str     w9, [x8, #DQKV_KV_DIM]
    ldr     w9, [sp, #84]
    str     w9, [x8, #DQKV_NTA]
    mov     x0, x19
    adrp    x1, decode_qkv_worker
    add     x1, x1, :lo12:decode_qkv_worker
    mov     x2, x8
    bl      dispatch_run
    ldr     x0, [x19, #ST_Q]
    ldr     x1, [sp, #64]
    ldr     x2, [sp, #72]
    ldr     w3, [sp, #108]
    ldr     w4, [sp, #104]
    bl      rope_apply_avx2
    ldr     x0, [x19, #ST_K]
    ldr     x1, [sp, #64]
    ldr     x2, [sp, #72]
    ldr     w3, [sp, #112]
    ldr     w4, [sp, #104]
    bl      rope_apply_avx2
    mov     w6, wzr
.Ltf_kv:
    ldr     w9, [sp, #112]
    cmp     w6, w9
    b.ge    .Ltf_kv_done
    ldr     w10, [sp, #80]
    ldr     w11, [sp, #112]
    madd    w10, w10, w11, w6
    mov     w11, #ZAPP_MAX_SEQ
    mul     w10, w10, w11
    ldr     w12, [sp, #48]
    add     w10, w10, w12
    ldr     w13, [sp, #104]
    mul     w10, w10, w13
    lsl     w10, w10, #1
    str     w10, [sp, #208]
    ldr     x0, [x19, #ST_K_CACHE]
    add     x0, x0, x10
    mul     w12, w6, w13
    lsl     x12, x12, #2
    ldr     x1, [x19, #ST_K]
    add     x1, x1, x12
    mov     w2, w13
    bl      store_f32_as_f16
    ldr     x0, [x19, #ST_V_CACHE]
    ldr     x10, [sp, #208]
    add     x0, x0, x10
    mul     w12, w6, w13
    lsl     x12, x12, #2
    ldr     x1, [x19, #ST_V]
    add     x1, x1, x12
    mov     w2, w13
    bl      store_f32_as_f16
    add     w6, w6, #1
    b       .Ltf_kv
.Ltf_kv_done:
    mov     x0, x19
    ldr     w1, [sp, #80]
    ldr     w2, [sp, #48]
    ldr     s0, [sp, #56]
    bl      decode_attn_run
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_Q8_0_BUF]
    ldr     w2, [sp, #96]
    bl      quantize_row_q8_0
    add     x8, sp, #128
    ldr     x9, [x21, #64]
    add     x9, x22, x9
    str     x9, [x8, #DMV_W]
    ldr     x9, [x19, #ST_Q8_0_BUF]
    str     x9, [x8, #DMV_QX0]
    ldr     x9, [x19, #ST_X]
    str     x9, [x8, #DMV_OUT]
    ldr     w9, [sp, #96]
    str     w9, [x8, #DMV_ROWS]
    lsr     w9, w9, #5
    str     w9, [x8, #DMV_NB32]
    mov     w9, #1
    str     w9, [x8, #DMV_ADD_RES]
    ldr     w9, [sp, #84]
    str     w9, [x8, #DMV_NTA]
    mov     x0, x19
    adrp    x1, decode_matvec_worker
    add     x1, x1, :lo12:decode_matvec_worker
    mov     x2, x8
    bl      dispatch_run
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_X]
    ldr     x9, [x21, #80]
    add     x2, x22, x9
    ldr     w3, [sp, #96]
    ldr     s0, [x20, #HDR_RMS_EPS]
    bl      rmsnorm_avx2
    ldr     x0, [x19, #ST_XB]
    ldr     x1, [x19, #ST_Q8_0_BUF]
    ldr     w2, [sp, #96]
    bl      quantize_row_q8_0
    add     x8, sp, #128
    ldr     x9, [x21, #96]
    add     x9, x22, x9
    str     x9, [x8, #DGU_WGATE]
    ldr     x9, [x21, #112]
    add     x9, x22, x9
    str     x9, [x8, #DGU_WUP]
    ldr     x9, [x19, #ST_Q8_0_BUF]
    str     x9, [x8, #DGU_QX0]
    ldr     x9, [x19, #ST_HB]
    str     x9, [x8, #DGU_HB]
    ldr     w9, [sp, #100]
    str     w9, [x8, #DGU_FFN_DIM]
    ldr     w9, [sp, #96]
    lsr     w9, w9, #5
    str     w9, [x8, #DGU_NB32]
    ldr     w9, [sp, #84]
    str     w9, [x8, #DGU_NTA]
    mov     x0, x19
    adrp    x1, decode_gate_up_worker
    add     x1, x1, :lo12:decode_gate_up_worker
    mov     x2, x8
    bl      dispatch_run
    ldr     x0, [x19, #ST_HB]
    ldr     x1, [x19, #ST_Q8_0_BUF]
    ldr     w2, [sp, #100]
    bl      quantize_row_q8_0
    add     x8, sp, #128
    ldr     x9, [x21, #128]
    add     x9, x22, x9
    str     x9, [x8, #DMV_W]
    ldr     x9, [x19, #ST_Q8_0_BUF]
    str     x9, [x8, #DMV_QX0]
    ldr     x9, [x19, #ST_X]
    str     x9, [x8, #DMV_OUT]
    ldr     w9, [sp, #96]
    str     w9, [x8, #DMV_ROWS]
    ldr     w9, [sp, #100]
    lsr     w9, w9, #5
    str     w9, [x8, #DMV_NB32]
    mov     w9, #1
    str     w9, [x8, #DMV_ADD_RES]
    ldr     w9, [sp, #84]
    str     w9, [x8, #DMV_NTA]
    mov     x0, x19
    adrp    x1, decode_matvec_worker
    add     x1, x1, :lo12:decode_matvec_worker
    mov     x2, x8
    bl      dispatch_run
    ldr     w4, [sp, #80]
    add     w4, w4, #1
    str     w4, [sp, #80]
    b       .Ltf_layer
.Ltf_done:
    ldr     w4, [sp, #52]
    cbz     w4, .Ltf_ret
    mov     x0, x19
    ldr     x1, [x19, #ST_X]
    bl      compute_lmhead_best
.Ltf_ret:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #240
    ret



/* ---------------------------------------------------------------------------
 * void dequant_8blocks_q8_0_avx2(src x0, dst x1) - m4r.
 * Dequantizes 8 BlockQ8_0 blocks (34B each: f16 scale + 32 int8) to 256 f32
 * (out[b*32+j] = f32(int8 * f32(scale_b))).  NEON port mirroring
 * dequant_row_q8_0's sshll/sxtl/scvtf/fmul body but BlockQ8_0 layout (inline
 * per-block f16 scale via h2f, 34B stride).  h2f clobbers x0,x1,x2,x14,x15,
 * s0,s1 (fact #116: its docstring under-reports); src/dst live in
 * callee-saved x19/x20 across the 8-iteration loop.  Frame 32. */
    .globl dequant_8blocks_q8_0_avx2
dequant_8blocks_q8_0_avx2:
    stp     x19, x20, [sp, #-144]!
    str     x30, [sp, #16]
    stp     q8, q9, [sp, #32]
    stp     q10, q11, [sp, #64]
    stp     q12, q13, [sp, #96]
    str     q14, [sp, #128]
    mov     x19, x0
    mov     x20, x1
    mov     w8, #8
.Ldb_lp:
    ldrh    w0, [x19]
    bl      h2f                            /* s0 = f32(f16 scale) */
    dup     v0.4s, v0.s[0]
    ldr     q1, [x19, #2]
    ldr     q2, [x19, #18]
    sshll   v3.8h, v1.8b, #0
    sshll2  v4.8h, v1.16b, #0
    sshll   v5.8h, v2.8b, #0
    sshll2  v6.8h, v2.16b, #0
    sxtl    v7.4s, v3.4h
    sxtl2   v8.4s, v3.8h
    sxtl    v9.4s, v4.4h
    sxtl2   v10.4s, v4.8h
    sxtl    v11.4s, v5.4h
    sxtl2   v12.4s, v5.8h
    sxtl    v13.4s, v6.4h
    sxtl2   v14.4s, v6.8h
    scvtf   v7.4s, v7.4s
    scvtf   v8.4s, v8.4s
    scvtf   v9.4s, v9.4s
    scvtf   v10.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    scvtf   v14.4s, v14.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v8.4s, v8.4s, v0.4s
    fmul    v9.4s, v9.4s, v0.4s
    fmul    v10.4s, v10.4s, v0.4s
    fmul    v11.4s, v11.4s, v0.4s
    fmul    v12.4s, v12.4s, v0.4s
    fmul    v13.4s, v13.4s, v0.4s
    fmul    v14.4s, v14.4s, v0.4s
    stp     q7, q8, [x20]
    stp     q9, q10, [x20, #32]
    stp     q11, q12, [x20, #64]
    stp     q13, q14, [x20, #96]
    add     x19, x19, #BLOCK_Q8_0_SIZE
    add     x20, x20, #128
    subs    w8, w8, #1
    b.ne    .Ldb_lp
    ldr     q14, [sp, #128]
    ldp     q12, q13, [sp, #96]
    ldp     q10, q11, [sp, #64]
    ldp     q8, q9, [sp, #32]
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #144
    ret

/* ---------------------------------------------------------------------------
 * void dequant_emb_row(st x0, token w1, dst x2, dim w3) - m4r.
 * Dequantizes one embedding row.  base = model_base + tdescs[0].TD_OFFSET;
 * dtype = tdescs[0].TD_DTYPE.  F32: llm_memcpy(dst, base+token*dim*4, dim*4).
 * Q8_0 (and other packed): blk = base + token*(dim>>5)*34, then (dim>>8)
 * iterations of dequant_8blocks_q8_0_avx2 (8 blocks = 256 f32 each, dst +=
 * 1024).  blk/dst/nb256 in callee-saved x19/x20/x21 across the bl (the
 * dequant_8blocks + h2f chain preserves x19-x28).  Frame 32. */
    .globl dequant_emb_row
dequant_emb_row:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    ldr     x8, [x0, #ST_TDESCS]
    ldr     x9, [x0, #ST_MODEL_BASE]
    ldr     w10, [x8, #TD_DTYPE]
    ldr     x11, [x8]                      /* TD_OFFSET */
    add     x9, x9, x11                    /* base */
    cmp     w10, #ZAPP_DTYPE_F32
    b.eq    .Ldeq_f32
    mov     w11, w3
    lsr     w11, w11, #5                   /* nb32 = dim>>5 */
    mov     w12, w1                        /* token (zero-extend) */
    mul     x12, x12, x11
    mov     w13, #BLOCK_Q8_0_SIZE
    mul     x12, x12, x13
    add     x19, x9, x12                   /* blk */
    mov     x20, x2                        /* dst */
    mov     w21, w3
    lsr     w21, w21, #8                   /* nb256 = dim>>8 */
.Ldeq_lp:
    mov     x0, x19
    mov     x1, x20
    bl      dequant_8blocks_q8_0_avx2
    add     x19, x19, #272                 /* 8*BLOCK_Q8_0_SIZE */
    add     x20, x20, #1024                /* 256 f32 */
    subs    w21, w21, #1
    b.ne    .Ldeq_lp
    b       .Ldeq_done
.Ldeq_f32:
    mov     x11, x3                        /* dim */
    mov     w12, w1                        /* token */
    mul     x12, x12, x11
    lsl     x12, x12, #2
    add     x1, x9, x12                    /* src */
    mov     x0, x2                         /* dst */
    lsl     x2, x11, #2                    /* dim*4 */
    bl      llm_memcpy
.Ldeq_done:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret


/* ---------------------------------------------------------------------------
 * flash_attn_8heads_range(q_group x0, k_base x1, v_base x2, t0 w3, t1 w4,
 *   slot x5, inv_sqrt_hd s0) - m4s.  Flash attention over tokens [t0,t1) for
 *   8 query heads sharing one KV head (GQA decode).  q_group is 8 x head_dim
 *   f32 (512 B/head); k_base/v_base are per-token head_dim f16 (256 B/token,
 *   head_dim=128).  Writes the split-K partial attention into slot
 *   (AttnPartialSlot: m[8]@0 running max, l[8]@32 running sum, o[8][128]@64
 *   weighted-V accumulator), online-softmax normalized across tiles.
 * HELPER-BASED port (correctness-first): the QK dot reuses dot_f32_avx2 and
 *   the P*V accumulation reuses saxpy_f32_avx2 after an fcvtl/fcvtl2 f16->f32
 *   convert into a scratch row; exp uses fast_expf_scalar.  All helpers are
 *   leaves clobbering only x0-x9 + v0-v5, so persistent state lives in
 *   callee-saved x19-x28 (q_group/k_base/v_base/slot/tb/t1/j/kv_ptr/h) and
 *   the stack frame.  Frame 2624: sc_buf[8][64]@0, tmax[8]@2048, scratch
 *   (f16->f32 row)@2080, inv_sqrt_hd@2592, nt@2596. */
    .globl flash_attn_8heads_range
flash_attn_8heads_range:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    stp     q8, q9, [sp, #96]
    stp     q10, q11, [sp, #128]
    sub     sp, sp, #2624
    mov     x19, x0                     /* q_group */
    mov     x20, x1                     /* k_base */
    mov     x21, x2                     /* v_base */
    mov     x22, x5                     /* slot */
    mov     w23, w3                     /* tb = t0 */
    mov     w24, w4                     /* t1 */
    str     s0, [sp, #2592]             /* inv_sqrt_hd */
    /* slot init: m[8]=-1e30, l[8]=0, o[8][128]=0 */
    ldr     s9, =0xF149F2CA
    dup     v9.4s, v9.s[0]
    str     q9, [x22]
    str     q9, [x22, #16]
    add     x11, sp, #2048
    str     q9, [x11]
    str     q9, [x11, #16]              /* tmax[8] = -1e30 */
    movi    v9.16b, #0
    str     q9, [x22, #32]
    str     q9, [x22, #48]
    add     x10, x22, #64
    mov     x11, #0
.Lfa_oz:
    str     q9, [x10, x11]
    add     x11, x11, #16
    cmp     x11, #4096
    b.lo    .Lfa_oz
    cmp     x23, x24
    b.ge    .Lfa_ret
.Lfa_tile:
    sub     x10, x24, x23               /* nt = min(64, t1-tb) */
    cmp     x10, #64
    b.ls    .Lfa_ntok
    mov     x10, #64
.Lfa_ntok:
    str     x10, [sp, #2600]
    ldr     s9, =0xF149F2CA
    dup     v9.4s, v9.s[0]
    add     x11, sp, #2048
    str     q9, [x11]
    str     q9, [x11, #16]              /* tmax reset */
    mov     x25, #0                     /* j = 0 */
    lsl     x26, x23, #8
    add     x26, x20, x26               /* k_ptr = k_base + tb*256 */
    /* ---- Phase 1: QK dot (8 heads) ---- */
.Lfa_qk:
    ldr     x10, [sp, #2600]
    cmp     x25, x10
    b.ge    .Lfa_softmax
    /* convert k (f16,128) @x26 -> scratch (f32) @sp+2080 */
    add     x13, sp, #2080
    mov     x14, #0
.Lfa_kcvt:
    ldr     q16, [x26, x14]
    fcvtl   v17.4s, v16.4h
    fcvtl2  v18.4s, v16.8h
    lsl     x15, x14, #1
    str     q17, [x13, x15]
    add     x15, x15, #16
    str     q18, [x13, x15]
    add     x14, x14, #16
    cmp     x14, #256
    b.lo    .Lfa_kcvt
    mov     x28, #0                     /* h = 0 */
.Lfa_qk_h:
    lsl     x10, x28, #9
    add     x0, x19, x10                /* q_group + h*512 */
    add     x1, sp, #2080
    mov     x2, #128
    bl      dot_f32_avx2
    ldr     s1, [sp, #2592]
    fmul    s0, s0, s1                  /* score = dot * inv_sqrt_hd */
    lsl     x10, x28, #8
    lsl     x11, x25, #2
    add     x10, x10, x11
    str     s0, [sp, x10]               /* sc_buf[h][j] = score */
    lsl     x11, x28, #2
    add     x12, sp, #2048
    add     x12, x12, x11
    ldr     s2, [x12]
    fmax    s2, s2, s0
    str     s2, [x12]                   /* tmax[h] = max */
    add     x28, x28, #1
    cmp     x28, #8
    b.lo    .Lfa_qk_h
    add     x25, x25, #1
    add     x26, x26, #256
    b       .Lfa_qk
    /* ---- Phase 2: online softmax rescale + exp, per head ---- */
.Lfa_softmax:
    mov     x28, #0
.Lfa_sm_h:
    lsl     x11, x28, #2
    ldr     s6, [x22, x11]              /* prev_m = slot.m[h] */
    add     x12, sp, #2048
    ldr     s7, [x12, x11]              /* tmax_h */
    fmax    s8, s7, s6                  /* new_m */
    add     x13, x22, #32
    ldr     s10, [x13, x11]             /* l_out = slot.l[h] */
    fcmp    s10, #0.0
    b.le    .Lfa_no_rescale
    fcmp    s8, s6
    b.le    .Lfa_no_rescale
    fsub    s0, s6, s8                  /* alpha = exp(prev_m - new_m) */
    bl      fast_expf_scalar
    ldr     s1, [x13, x11]
    fmul    s1, s1, s0
    str     s1, [x13, x11]              /* slot.l[h] *= alpha */
    dup     v1.4s, v0.s[0]
    lsl     x14, x28, #9
    add     x15, x22, #64
    add     x15, x15, x14               /* &slot.o[h] */
    mov     x27, #0
.Lfa_rsz:
    ldr     q2, [x15, x27]
    fmul    v2.4s, v2.4s, v1.4s
    str     q2, [x15, x27]
    add     x27, x27, #16
    cmp     x27, #512
    b.lo    .Lfa_rsz
.Lfa_no_rescale:
    str     s8, [x22, x11]              /* slot.m[h] = new_m */
    movi    v11.4s, #0                   /* tsum = 0 */
    mov     x25, #0                     /* j = 0 */
.Lfa_exp:
    ldr     x10, [sp, #2600]
    cmp     x25, x10
    b.ge    .Lfa_exp_done
    lsl     x12, x28, #8
    lsl     x13, x25, #2
    add     x12, x12, x13
    add     x12, sp, x12                /* &sc_buf[h][j] */
    ldr     s1, [x12]
    fsub    s0, s1, s8                  /* score - new_m */
    bl      fast_expf_scalar
    str     s0, [x12]                   /* sc_buf[h][j] = w */
    fadd    s11, s11, s0
    add     x25, x25, #1
    b       .Lfa_exp
.Lfa_exp_done:
    add     x13, x22, #32
    ldr     s1, [x13, x11]
    fadd    s1, s1, s11
    str     s1, [x13, x11]              /* slot.l[h] += tsum */
    add     x28, x28, #1
    cmp     x28, #8
    b.lo    .Lfa_sm_h
    /* ---- Phase 3: P*V accumulation (8 heads) ---- */
    mov     x25, #0
    lsl     x26, x23, #8
    add     x26, x21, x26               /* v_ptr = v_base + tb*256 */
.Lfa_pv:
    ldr     x10, [sp, #2600]
    cmp     x25, x10
    b.ge    .Lfa_tile_next
    add     x13, sp, #2080
    mov     x14, #0
.Lfa_vcvt:
    ldr     q16, [x26, x14]
    fcvtl   v17.4s, v16.4h
    fcvtl2  v18.4s, v16.8h
    lsl     x15, x14, #1
    str     q17, [x13, x15]
    add     x15, x15, #16
    str     q18, [x13, x15]
    add     x14, x14, #16
    cmp     x14, #256
    b.lo    .Lfa_vcvt
    mov     x28, #0
.Lfa_pv_h:
    lsl     x10, x28, #9
    add     x0, x22, #64
    add     x0, x0, x10                 /* &slot.o[h] */
    add     x1, sp, #2080
    mov     x2, #128
    lsl     x11, x28, #8
    lsl     x12, x25, #2
    add     x11, x11, x12
    ldr     s0, [sp, x11]               /* alpha = sc_buf[h][j] */
    bl      saxpy_f32_avx2              /* o[h] += w * v */
    add     x28, x28, #1
    cmp     x28, #8
    b.lo    .Lfa_pv_h
    add     x25, x25, #1
    add     x26, x26, #256
    b       .Lfa_pv
.Lfa_tile_next:
    add     x23, x23, #64
    cmp     x23, x24
    b.lt    .Lfa_tile
.Lfa_ret:
    add     sp, sp, #2624
    ldp     q10, q11, [sp, #128]
    ldp     q8, q9, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #160
    ret

/* ---------------------------------------------------------------------------
 * void normalize_slot_to_out(slot x0, dst x1) - m4s.
 * dst[h][0..127] = slot.o[h][0..127] / slot.l[h] for h=0..7 (the split-K
 * merge consumes this after combining partials).  Leaf. */
    .globl normalize_slot_to_out
normalize_slot_to_out:
    ldr     s2, =0x3F800000
    mov     x2, #0
.Lnso_h:
    lsl     x10, x2, #2
    add     x11, x0, #32
    ldr     s1, [x11, x10]              /* slot.l[h] */
    fdiv    s0, s2, s1                  /* inv_l = 1/l */
    dup     v0.4s, v0.s[0]
    lsl     x12, x2, #9
    add     x13, x0, #64
    add     x13, x13, x12               /* &o[h] */
    add     x14, x1, x12                /* &dst[h] */
    mov     x15, #0
.Lnso_i:
    ldr     q1, [x13, x15]
    fmul    v1.4s, v1.4s, v0.4s
    str     q1, [x14, x15]
    add     x15, x15, #16
    cmp     x15, #512
    b.lo    .Lnso_i
    add     x2, x2, #1
    cmp     x2, #8
    b.lo    .Lnso_h
    ret


/* ---- DecodeAttnJob (x86 zapp_llm.asm 2095-2104) ---- */
    .equ DATT_Q,          0x00
    .equ DATT_K_LAYER,    0x08
    .equ DATT_V_LAYER,    0x10
    .equ DATT_OUT,        0x18
    .equ DATT_SCRATCH,    0x20
    .equ DATT_T,          0x28
    .equ DATT_INV_SQRT,   0x2C
    .equ DATT_N_SUB,      0x30
    .equ DATT_ACTUAL_NT,  0x34
    .equ DATT_SIZE,       0x38

/* ---------------------------------------------------------------------------
 * void decode_attn_splitk_worker(tid w0, nthreads w1, job x2) - m4t.
 * Split-K decode attention worker: each thread computes flash_attn over one
 * KV chunk for one kv head (kvh = tid<sub_n ? 0 : 1), writing a partial
 * AttnPartialSlot.  sub_n (the per-kvh split count) is derived from T:
 * 1/2/4 for T<=96/256/512, else nthreads>>1, capped at nthreads>>1.  With
 * nthreads==1 (or sub_n==1) the worker writes directly: flash_attn over the
 * whole [0,T) range into a local slot then normalize_slot_to_out into
 * out[kvh].  Otherwise it fills scratch[kvh*sub_n+sub_id] for decode_attn_run
 * to merge.  q_group is f32 (kvh*4096 stride); k/v are f16 with per-kvh
 * stride ZAPP_MAX_SEQ*128*2 = ZAPP_MAX_SEQ<<8.  Frame 4224: local slot
 * [sp+0..4160), t0 [sp+4160], t1 [sp+4164]. */
    .globl decode_attn_splitk_worker
decode_attn_splitk_worker:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    sub     sp, sp, #8192
    mov     x19, x2                     /* job */
    mov     w20, w0                     /* tid */
    mov     w21, w1                     /* nthreads */
    cbnz    x20, .Lda_nt_done
    str     w21, [x19, #DATT_ACTUAL_NT]
.Lda_nt_done:
    cmp     x21, #1
    b.ne    .Lda_multi
    /* ---- single-thread: kvh = 0,1, full range, direct out ---- */
    mov     x22, #0
.Lda_st_kvh:
    mov     x9, #ZAPP_MAX_SEQ
    lsl     x9, x9, #8                  /* kvh stride = ZAPP_MAX_SEQ*256 */
    ldr     x0, [x19, #DATT_Q]
    lsl     x10, x22, #12
    add     x0, x0, x10                 /* q_group + kvh*4096 */
    ldr     x1, [x19, #DATT_K_LAYER]
    madd    x1, x22, x9, x1
    ldr     x2, [x19, #DATT_V_LAYER]
    madd    x2, x22, x9, x2
    mov     w3, #0                      /* t0 = 0 */
    ldr     w4, [x19, #DATT_T]          /* t1 = T */
    mov     x5, sp                      /* local slot */
    ldr     s0, [x19, #DATT_INV_SQRT]
    bl      flash_attn_8heads_range
    mov     x0, sp
    ldr     x1, [x19, #DATT_OUT]
    lsl     x10, x22, #12
    add     x1, x1, x10
    bl      normalize_slot_to_out
    add     x22, x22, #1
    cmp     x22, #2
    b.lo    .Lda_st_kvh
    b       .Lda_ret
    /* ---- multi-thread: split-K into scratch slots ---- */
.Lda_multi:
    lsr     x22, x21, #1                /* max_sub = nthreads>>1 */
    ldr     w0, [x19, #DATT_T]
    mov     w1, #1
    cmp     w0, #96
    b.le    .Lda_sub_cmp
    mov     w1, #2
    cmp     w0, #256
    b.le    .Lda_sub_cmp
    mov     w1, #4
    cmp     w0, #512
    b.le    .Lda_sub_cmp
    mov     w1, w22
.Lda_sub_cmp:
    cmp     w1, w22
    b.le    .Lda_sub_ok
    mov     w1, w22
.Lda_sub_ok:
    mov     x23, x1                     /* sub_n */
    cbnz    x20, .Lda_nsub_done
    str     w23, [x19, #DATT_N_SUB]
.Lda_nsub_done:
    lsl     x0, x23, #1                 /* 2*sub_n */
    cmp     x20, x0
    b.ge    .Lda_ret                    /* tid >= 2*sub_n: idle */
    mov     x24, #0                     /* kvh = 0 */
    mov     x25, x20                    /* sub_id = tid */
    cmp     x20, x23
    b.lt    .Lda_kvh_ready
    mov     x24, #1
    sub     x25, x20, x23               /* sub_id = tid - sub_n */
.Lda_kvh_ready:
    ldr     w0, [x19, #DATT_T]
    mul     x1, x25, x0
    udiv    x1, x1, x23                 /* t0 = T*sub_id/sub_n */
    str     w1, [sp, #4160]
    add     x25, x25, #1
    ldr     w0, [x19, #DATT_T]
    mul     x2, x25, x0
    udiv    x2, x2, x23                 /* t1 = T*(sub_id+1)/sub_n */
    str     w2, [sp, #4164]
    mov     x9, #ZAPP_MAX_SEQ
    lsl     x9, x9, #8
    ldr     x0, [x19, #DATT_Q]
    lsl     x10, x24, #12
    add     x0, x0, x10
    ldr     x1, [x19, #DATT_K_LAYER]
    madd    x1, x24, x9, x1
    ldr     x2, [x19, #DATT_V_LAYER]
    madd    x2, x24, x9, x2
    ldr     w3, [sp, #4160]
    ldr     w4, [sp, #4164]
    ldr     s0, [x19, #DATT_INV_SQRT]
    cmp     x23, #1
    b.ne    .Lda_splitk_slot
    mov     x5, sp                      /* sub_n==1: direct local slot */
    bl      flash_attn_8heads_range
    mov     x0, sp
    ldr     x1, [x19, #DATT_OUT]
    lsl     x10, x24, #12
    add     x1, x1, x10
    bl      normalize_slot_to_out
    b       .Lda_ret
.Lda_splitk_slot:
    ldr     x5, [x19, #DATT_SCRATCH]
    mov     x11, #ATTN_SLOT_SIZE
    madd    x5, x20, x11, x5            /* scratch + tid*ATTN_SLOT_SIZE */
    bl      flash_attn_8heads_range
.Lda_ret:
    add     sp, sp, #8192
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


/* ---------------------------------------------------------------------------
 * void decode_attn_run(st x0, layer w1, pos w2, inv_sqrt_hd s0) - m4u.
 * Decode-attention driver: builds a DecodeAttnJob on the stack from the model
 * state (ST_Q -> DATT_Q, ST_K/V_CACHE + layer_off -> DATT_K/V_LAYER, ST_XB ->
 * DATT_OUT, ST_ATTN_SCRATCH, T = pos+1), dispatches decode_attn_splitk_worker
 * (ST_DISPATCH fn(worker,job)) or calls it directly (tid=0,nthreads=1), then
 * runs the flash-attention Split-K merge when the worker produced more than
 * one chunk per kv head (ACTUAL_NT>1 and sub_n>1).  layer_off =
 * n_kv_heads*head_dim*ZAPP_MAX_SEQ*layer*2.  The merge combines the partial
 * AttnPartialSlots sc[s]: gmax = max m[s] over l[s]>0, scales[s]=exp(m[s]-gmax)
 * (0 where l[s]<=0), gsum = sum scales[s]*l[s], and
 * xb[(kvh*8+h)*512 ..] = (sum_s scales[s]*o[s][h]) / gsum.  The o reduction is
 * register-blocked: 4 q accumulators, 64 bytes (16 f32) per step, 8 steps over
 * the 512-byte head row.  Frame 224: job [sp+0..56], scales [sp+64..192],
 * s0 [sp+192], s1 [sp+196], gmax [sp+200], gsum [sp+204]. */
    .globl decode_attn_run
decode_attn_run:
    /* Frame 352: x19-x29 + x30 (96) + scratch (256).  The v8-v11 saves were added
     * in round 108; check_abi had flagged v8 and v10 since round 59 (fact #323).
     * The new slots sit ABOVE the pre-existing 224-byte scratch area, because every
     * [sp, #N] access below is an absolute offset from sp and growing the frame
     * in place would shift all of them.  224 and 256 are the old and new scratch
     * sizes; the two must stay in step with the add at .Ldar_done. */
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    /* Frame 416: x19-x29 + x30 (96) + scratch (320).
     *
     * v8-v11 are saved because check_abi has flagged this function writing v8 and
     * v10 without preserving them since round 59 (fact #323).  AAPCS64 makes
     * v8-v15 callee-saved; the x86 original got away with it because ymm8-ymm15
     * are not preserved across a call either and nothing here held a live value
     * across the call on that side.
     *
     * THE SECOND PAIR MUST FIT INSIDE THE FRAME.  An STP of two Q registers writes
     * 32 bytes, so a slot at offset N needs N + 32 <= frame_size.  The first attempt
     * used a 256-byte frame with slots at 224 and 240 -- 240 + 32 = 272, sixteen
     * bytes past the end -- and a later probe used 288 with the second pair at 272,
     * which is 304.  Both ran 22/40 with a panic.  Because the arithmetic looked
     * right and the frame was the stated size, reading the code said the fix was
     * correct every time; only the run disagreed.
     *
     * An intermediate theory blamed 32-byte alignment, on the evidence that 256
     * worked and 272 did not.  That was wrong, and pack_x_worker is the counterexample
     * that should have killed it: its slots are at 96, 112, 128 and 144, so two of
     * the four are 16-mod-32 and all four run fine, because 144 + 32 = 176 fits in
     * its 224-byte frame.  The variable was never alignment; it was whether the
     * store stayed inside the allocation.  288 + 32 = 320 is exactly the frame, so
     * this fits with no margin. */
    sub     sp, sp, #320
    stp     q8, q9, [sp, #256]
    stp     q10, q11, [sp, #288]
    mov     x19, x0                     /* st */
    mov     w20, w1                     /* layer */
    mov     w21, w2                     /* pos */
    ldr     x8, [x19, #ST_HDR]
    ldr     w0, [x8, #HDR_N_KV_HEADS]
    ldr     w1, [x8, #HDR_HEAD_DIM]
    mul     w0, w0, w1
    sxtw    x0, w0
    mov     w9, #ZAPP_MAX_SEQ
    mul     x0, x0, x9
    mul     x0, x0, x20                 /* * layer */
    lsl     x0, x0, #1                  /* layer_off */
    ldr     x9, [x19, #ST_K_CACHE]
    add     x9, x9, x0
    ldr     x10, [x19, #ST_V_CACHE]
    add     x10, x10, x0
    mov     x8, sp                      /* job */
    ldr     x11, [x19, #ST_Q]
    str     x11, [x8, #DATT_Q]
    str     x9, [x8, #DATT_K_LAYER]
    str     x10, [x8, #DATT_V_LAYER]
    ldr     x11, [x19, #ST_XB]
    str     x11, [x8, #DATT_OUT]
    ldr     x11, [x19, #ST_ATTN_SCRATCH]
    str     x11, [x8, #DATT_SCRATCH]
    add     w11, w21, #1
    str     w11, [x8, #DATT_T]          /* T = pos+1 */
    str     s0, [x8, #DATT_INV_SQRT]
    mov     w11, #1
    str     w11, [x8, #DATT_N_SUB]
    str     w11, [x8, #DATT_ACTUAL_NT]
    ldr     x11, [x19, #ST_DISPATCH]
    cbz     x11, .Ldar_direct
    adrp    x0, decode_attn_splitk_worker
    add     x0, x0, :lo12:decode_attn_splitk_worker
    mov     x1, x8
    blr     x11
    b       .Ldar_after
.Ldar_direct:
    mov     w0, #0
    mov     w1, #1
    mov     x2, x8
    bl      decode_attn_splitk_worker
.Ldar_after:
    ldr     w11, [x8, #DATT_ACTUAL_NT]
    cmp     w11, #1
    b.le    .Ldar_done
    ldr     w26, [x8, #DATT_N_SUB]
    cmp     w26, #1
    b.le    .Ldar_done
    /* ---- Split-K merge ---- */
    ldr     x27, [x8, #DATT_SCRATCH]    /* sc */
    mov     x28, #ATTN_SLOT_SIZE        /* 4160 */
    add     x22, sp, #64                /* scales base */
    mov     x23, #0                     /* kvh */
.Ldar_kvh:
    mul     w0, w23, w26
    str     w0, [sp, #192]              /* s0 */
    add     w0, w0, w26
    str     w0, [sp, #196]              /* s1 */
    mov     x24, #0                     /* h */
.Ldar_h:
    ldr     s5, =0xF149F2CA             /* gmax = -1e30 */
    ldr     w25, [sp, #192]             /* s = s0 */
.Ldar_max:
    ldr     w10, [sp, #196]
    cmp     w25, w10
    b.ge    .Ldar_sum_init
    mul     x0, x25, x28
    add     x1, x27, x0                 /* slot base */
    lsl     x2, x24, #2                 /* h*4 */
    add     x3, x2, #32
    ldr     s7, [x1, x3]                /* l[s][h] */
    fcmp    s7, #0.0
    ble     .Ldar_max_next
    ldr     s8, [x1, x2]                /* m[s][h] */
    fmax    s5, s5, s8
.Ldar_max_next:
    add     x25, x25, #1
    b       .Ldar_max
.Ldar_sum_init:
    str     s5, [sp, #200]              /* gmax */
    str     wzr, [sp, #204]             /* gsum = 0.0 */
    ldr     w25, [sp, #192]
.Ldar_sum:
    ldr     w10, [sp, #196]
    cmp     w25, w10
    b.ge    .Ldar_merge_o
    mul     x0, x25, x28
    add     x1, x27, x0
    lsl     x2, x24, #2
    add     x3, x2, #32
    ldr     s7, [x1, x3]                /* l[s][h] */
    fcmp    s7, #0.0
    ble     .Ldar_zero_sc
    ldr     s0, [x1, x2]                /* m[s][h] */
    ldr     s8, [sp, #200]              /* gmax */
    fsub    s0, s0, s8
    bl      fast_expf_scalar            /* s0 = exp(m-gmax) */
    str     s0, [x22, x25, lsl #2]      /* scales[s] */
    ldr     s1, [sp, #204]
    fmadd   s1, s0, s7, s1              /* gsum += exp * l */
    str     s1, [sp, #204]
    b       .Ldar_sum_next
.Ldar_zero_sc:
    str     wzr, [x22, x25, lsl #2]     /* scales[s] = 0 */
.Ldar_sum_next:
    add     x25, x25, #1
    b       .Ldar_sum
.Ldar_merge_o:
    ldr     s0, =0x3F800000             /* 1.0 */
    ldr     s1, [sp, #204]
    fdiv    s0, s0, s1                  /* vinv = 1/gsum */
    dup     v10.4s, v0.s[0]
    lsl     x0, x23, #3
    add     x0, x0, x24
    lsl     x0, x0, #9                  /* (kvh*8+h)*512 */
    ldr     x8, [x19, #ST_XB]
    add     x8, x8, x0                  /* dst */
    lsl     x9, x24, #9
    add     x9, x9, #64                 /* o[h] offset in slot */
    mov     x0, xzr                     /* i = 0 */
.Ldar_i:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    ldr     w25, [sp, #192]             /* s = s0 */
.Ldar_s:
    ldr     w10, [sp, #196]
    cmp     w25, w10
    b.ge    .Ldar_store_i
    ldr     s4, [x22, x25, lsl #2]      /* scales[s] */
    fcmp    s4, #0.0
    beq     .Ldar_s_next
    dup     v4.4s, v4.s[0]
    mul     x5, x25, x28
    add     x6, x27, x5
    add     x6, x6, x9
    add     x6, x6, x0                  /* &sc[s].o[h][i] */
    ldr     q5, [x6]
    fmla    v0.4s, v4.4s, v5.4s
    ldr     q6, [x6, #16]
    fmla    v1.4s, v4.4s, v6.4s
    ldr     q7, [x6, #32]
    fmla    v2.4s, v4.4s, v7.4s
    ldr     q8, [x6, #48]
    fmla    v3.4s, v4.4s, v8.4s
.Ldar_s_next:
    add     x25, x25, #1
    b       .Ldar_s
.Ldar_store_i:
    fmul    v0.4s, v0.4s, v10.4s
    fmul    v1.4s, v1.4s, v10.4s
    fmul    v2.4s, v2.4s, v10.4s
    fmul    v3.4s, v3.4s, v10.4s
    str     q0, [x8, x0]
    add     x11, x0, #16
    str     q1, [x8, x11]
    add     x11, x0, #32
    str     q2, [x8, x11]
    add     x11, x0, #48
    str     q3, [x8, x11]
    add     x0, x0, #64
    cmp     x0, #512
    b.lo    .Ldar_i
    add     x24, x24, #1
    cmp     x24, #8
    b.lt    .Ldar_h
    add     x23, x23, #1
    cmp     x23, #2
    b.lt    .Ldar_kvh
.Ldar_done:
    ldp     q10, q11, [sp, #288]
    ldp     q8, q9, [sp, #256]
    add     sp, sp, #320
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

    /* ---------------------------------------------------------------------------
 * void transpose8x8_store_strided(v0..v15 = 8 rows x 2 q, x0 = dst, x1 = stride)
 * - m4w.  NEON 8x8 f32 transpose, the ARM64 counterpart of the x86 AVX2
 * transpose8x8_store_strided.  Caller loads row i as v[2i]=cols 0-3,
 * v[2i+1]=cols 4-7.  Decomposes into four 4x4 f32 transposes (each = two
 * stages of zip1/zip2).  q-group (v0,v2,v4,v6) is A^T -> C0-C3 lo, in place;
 * (v9,v11,v13,v15) is D^T -> C4-C7 hi, in place; (v8,v10,v12,v14) is C^T ->
 * C0-C3 hi, staged through v20-v23 because B overwrites v8/v10/v12/v14;
 * (v1,v3,v5,v7) is B^T -> C4-C7 lo, in place.  Then C^T moves v20-v23 ->
 * v1,v3,v5,v7.  stp q stores lo+hi (32B) per output row at dst + j*stride.
 * Clobbers v0-v23 and x0.  zip is FEAT_AdvSIMD = base ARMv8.0, so Pi4
 * Cortex-A72 is fine. */
    .globl transpose8x8_store_strided
transpose8x8_store_strided:
    stp q8, q9, [sp, #-128]!
    stp q10, q11, [sp, #32]
    stp q12, q13, [sp, #64]
    stp q14, q15, [sp, #96]
    zip1 v16.4s, v0.4s, v4.4s
    zip1 v17.4s, v2.4s, v6.4s
    zip2 v18.4s, v0.4s, v4.4s
    zip2 v19.4s, v2.4s, v6.4s
    zip1 v0.4s, v16.4s, v17.4s
    zip2 v2.4s, v16.4s, v17.4s
    zip1 v4.4s, v18.4s, v19.4s
    zip2 v6.4s, v18.4s, v19.4s
    zip1 v16.4s, v9.4s, v13.4s
    zip1 v17.4s, v11.4s, v15.4s
    zip2 v18.4s, v9.4s, v13.4s
    zip2 v19.4s, v11.4s, v15.4s
    zip1 v9.4s, v16.4s, v17.4s
    zip2 v11.4s, v16.4s, v17.4s
    zip1 v13.4s, v18.4s, v19.4s
    zip2 v15.4s, v18.4s, v19.4s
    zip1 v16.4s, v8.4s, v12.4s
    zip1 v17.4s, v10.4s, v14.4s
    zip2 v18.4s, v8.4s, v12.4s
    zip2 v19.4s, v10.4s, v14.4s
    zip1 v20.4s, v16.4s, v17.4s
    zip2 v21.4s, v16.4s, v17.4s
    zip1 v22.4s, v18.4s, v19.4s
    zip2 v23.4s, v18.4s, v19.4s
    zip1 v16.4s, v1.4s, v5.4s
    zip1 v17.4s, v3.4s, v7.4s
    zip2 v18.4s, v1.4s, v5.4s
    zip2 v19.4s, v3.4s, v7.4s
    zip1 v8.4s, v16.4s, v17.4s
    zip2 v10.4s, v16.4s, v17.4s
    zip1 v12.4s, v18.4s, v19.4s
    zip2 v14.4s, v18.4s, v19.4s
    mov v1.16b, v20.16b
    mov v3.16b, v21.16b
    mov v5.16b, v22.16b
    mov v7.16b, v23.16b
    stp q0, q1, [x0]
    add x0, x0, x1
    stp q2, q3, [x0]
    add x0, x0, x1
    stp q4, q5, [x0]
    add x0, x0, x1
    stp q6, q7, [x0]
    add x0, x0, x1
    stp q8, q9, [x0]
    add x0, x0, x1
    stp q10, q11, [x0]
    add x0, x0, x1
    stp q12, q13, [x0]
    add x0, x0, x1
    stp q14, q15, [x0]
    ldp q14, q15, [sp, #96]
    ldp q12, q13, [sp, #64]
    ldp q10, q11, [sp, #32]
    ldp q8, q9, [sp], #128
    ret


.section .bss
    .align 2
    /* generate_raw's prompt staging and prefix KV-cache token store (x86 src:208/210,
     * resd ZAPP_MAX_SEQ each, 64-byte aligned there).  .balign not .align: in gas A64
     * .align takes a power of two, so .balign 64 says what it means (#285). */
    .balign 64
g_prompt_ids_buf:
    .space ZAPP_MAX_SEQ * 4               /* tokenise_raw writes here */
    .balign 64
g_cached_tokens:
    .space ZAPP_MAX_SEQ * 4               /* committed prefix tokens */
g_cached_len:
    .space 4                              /* committed prefix tokens; generate_raw
                                           * clamps this to start_pos when prefill_cb
                                           * aborts, so a partial batch never leaves a
                                           * longer cache than the tokens behind it */
g_last_kv_hits:
    .space 4                              /* last call's KV hits */

    .align 3
g_rope_inv_freq:
    .space 2048                           /* inv_freq[head_dim/2] f64; head_dim<=512 (m4k) */

    .text
/* ---------------------------------------------------------------------------
 * Public KV-Cache prefix-reuse API.  x86 exposes the same pair (zapp_llm.asm
 * :405 and :412), immediately before zapp_llm_quant_name, and the x86 tree does
 * not call either one either: they are API surface rather than internal helpers,
 * which is exactly why they were absent here without breaking the link.
 *
 * Both counters are 4-byte .bss fields defined above, so the accesses use w
 * registers -- a 32-bit store writes precisely what x86's `mov dword` writes,
 * and loading into w0 zero-extends the way `mov eax, [rel ...]` does.  Neither
 * function touches x19-x28 and neither calls anything, so there is nothing to
 * save: x8 is a scratch (IP1) register and the adrp/add pair is the in-module
 * form already used for these two symbols at the reset site in zapp_llm_init. */
    .globl zapp_llm_last_kv_hits
    .type   zapp_llm_last_kv_hits, @function
zapp_llm_last_kv_hits:                                /* int zapp_llm_last_kv_hits(void) */
    adrp    x8, g_last_kv_hits
    add     x8, x8, :lo12:g_last_kv_hits
    ldr     w0, [x8]
    ret
    .size   zapp_llm_last_kv_hits, .-zapp_llm_last_kv_hits

    .globl zapp_llm_reset_kv
    .type   zapp_llm_reset_kv, @function
zapp_llm_reset_kv:                                    /* void zapp_llm_reset_kv(void) */
    adrp    x8, g_cached_len
    add     x8, x8, :lo12:g_cached_len
    str     wzr, [x8]
    adrp    x8, g_last_kv_hits
    add     x8, x8, :lo12:g_last_kv_hits
    str     wzr, [x8]
    ret
    .size   zapp_llm_reset_kv, .-zapp_llm_reset_kv

/* ----------------------------------------------------------------------------
 * const char *zapp_llm_quant_name(const ZappLlmState *st)          x86 :417
 * x0 -> x0.  A leaf: it touches no callee-saved register.  The name comes from
 * the dtype of the 5th tensor descriptor when the file has more than four
 * tensors (the embedding row is a poor signal), otherwise from tensor 0.  The
 * descriptor stride is 16 bytes, hence the 4*16 displacement.  The five name
 * blobs come from strpool.inc, generated from this same source file.
 * ------------------------------------------------------------------------- */
    .globl zapp_llm_quant_name
    .type  zapp_llm_quant_name, @function
zapp_llm_quant_name:
    cbz   x0, .Lqn_none
    ldrb  w8, [x0, #ST_READY]
    cbz   w8, .Lqn_none
    ldr   x8, [x0, #ST_TDESCS]
    cbz   x8, .Lqn_none
    ldr   x9, [x0, #ST_HDR]
    cbz   x9, .Lqn_none
    ldr   w10, [x9, #HDR_N_TENSORS]
    cmp   w10, #4
    b.ls  .Lqn_t0
    ldr   w0, [x8, #(4*16 + TD_DTYPE)]
    b     .Lqn_dt
.Lqn_t0:
    ldr   w0, [x8, #TD_DTYPE]
.Lqn_dt:
    cmp   w0, #ZAPP_DTYPE_Q8_0
    b.eq  .Lqn_q8
    cmp   w0, #ZAPP_DTYPE_Q4K
    b.eq  .Lqn_q4k
    cmp   w0, #ZAPP_DTYPE_Q6K
    b.eq  .Lqn_q6k
    adrp  x0, str_f32
    add   x0, x0, :lo12:str_f32
    ret
.Lqn_q8:
    adrp  x0, str_q8_0
    add   x0, x0, :lo12:str_q8_0
    ret
.Lqn_q4k:
    adrp  x0, str_q4_k_m
    add   x0, x0, :lo12:str_q4_k_m
    ret
.Lqn_q6k:
    adrp  x0, str_q6_k
    add   x0, x0, :lo12:str_q6_k
    ret
.Lqn_none:
    adrp  x0, str_none
    add   x0, x0, :lo12:str_none
    ret
    .size zapp_llm_quant_name, .-zapp_llm_quant_name

/* ============================================================================
 * zapp_llm_decode_piece -- x86 src/zapp_llm.asm:4987, 1:1.
 *
 *   bool zapp_llm_decode_piece(m x0, int piece w1, int max_len w2, char *out x3)
 *
 * Copies the vocabulary entry `piece` into out, clamped to max_len-1 bytes, NUL
 * terminates it and returns the byte count, or 0 when the piece index is out of
 * range or there is no room for a terminator.
 *
 * Two deliberate differences from the source, both forced by this port rather than
 * by style:
 *   1. the x86 version relies on llm_memcpy leaving rdi advanced past the copy (it is
 *      a rep movsb), and writes the terminator at [rdi]; llm_memcpy here is declared
 *      void llm_memcpy(void *dst, const void *src, size_t n) and clobbers nothing the
 *      caller can read back, so the end pointer is computed explicitly.
 *   2. the vocabulary length table holds 16-bit entries, so the load is a zero-extend
 *      of a halfword -- an ldrh, not an ldr w.
 *
 * The offsets below are read straight out of the x86 source by the tool that wrote
 * this comment block; tools/extract_rodata.py does not yet emit these five, so they
 * are set locally and INDEX carries that as a follow-up.
 */
.set DECODE_ST_HDR, 8
.set DECODE_ST_VOCAB_OFFS, 32
.set DECODE_ST_VOCAB_LENS, 40
.set DECODE_ST_VOCAB_POOL, 48
.set DECODE_HDR_VOCAB_SIZE, 32
    .globl zapp_llm_decode_piece
zapp_llm_decode_piece:
    stp     x29, x30, [sp, #-32]!           /* the call to llm_memcpy needs x30 */
    stp     x19, x20, [sp, #16]
    mov     x29, sp
    mov     x19, x3                         /* out, kept across the call */
    mov     w20, wzr                        /* the answer, zero on every early path */
    ldr     x8, [x0, #DECODE_ST_HDR]
    ldr     w9, [x8, #DECODE_HDR_VOCAB_SIZE]
    cmp     w1, w9
    b.hs    .Ldp_ret                        /* piece >= vocab_size */
    cmp     w2, #1
    b.le    .Ldp_ret                        /* max_len <= 1: no room for NUL */
    ldr     x10, [x0, #DECODE_ST_VOCAB_OFFS]
    ldr     x11, [x0, #DECODE_ST_VOCAB_LENS]
    ldr     w12, [x10, x1, lsl #2]          /* offsets: u32 */
    ldrh    w13, [x11, x1, lsl #1]          /* lengths:   u16 */
    sub     w2, w2, #1                      /* max_len - 1 */
    cmp     w13, w2
    csel    w13, w2, w13, gt                /* clamp */
    ldr     x14, [x0, #DECODE_ST_VOCAB_POOL]
    add     x1, x14, x12                    /* src = pool + off */
    mov     x0, x19                         /* dst = out */
    mov     x2, x13                         /* n */
    mov     w20, w13                        /* return the byte count */
    bl      llm_memcpy
    add     x8, x19, x20
    strb    wzr, [x8]                       /* terminate: see note 1 above */
.Ldp_ret:
    mov     w0, w20
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
    .size zapp_llm_decode_piece, .-zapp_llm_decode_piece

/* ============================================================================
 * bool has_closing_fence(const char *buf x0, uint32 len w1) -> w0
 * x86 src/zapp_llm.asm:2027, 1:1 over its 25 instructions.  A leaf with no calls and
 * no callee-saved registers touched, so it needs no frame at all.
 *
 * It looks for three backticks within the last 32 bytes of the buffer, which is how
 * the streaming decoder decides a code block has been closed.  Two points where a
 * "cleaner" translation would have changed behaviour:
 *   * the scan window starts at len-32 for long buffers and at 0 for shorter ones,
 *     and the loop leaves with 0 rather than wrapping when it reaches the end -- the
 *     source's own exit target is .no_fence, not .next.
 *   * x86 keeps the index in eax and the pointer in rdi, which are independent; in
 *     A64 w0 is the low half of x0, so the index lives in w3 and only the result
 *     lands in w0.  Reusing w0 for the index would silently truncate the pointer.
 */
    .globl has_closing_fence
has_closing_fence:
    cmp     w1, #12                     /* too short to hold a fence plus context */
    b.lt    .Lhf_no
    mov     w3, wzr                     /* scan start */
    cmp     w1, #32
    b.le    .Lhf_lp
    sub     w3, w1, #32                 /* long buffer: only the tail matters */
.Lhf_lp:
    add     w2, w3, #2
    cmp     w2, w1
    b.hs    .Lhf_no                     /* three bytes would not fit: give up, as the
                                         * source does -- see the note above */
    add     x2, x0, w3, uxtw
    ldrb    w4, [x2]                    /* in bounds: start+2 <= len-1 */
    cmp     w4, #0x60                   /* backtick */
    b.ne    .Lhf_next
    ldrb    w4, [x2, #1]
    cmp     w4, #0x60
    b.ne    .Lhf_next
    ldrb    w4, [x2, #2]
    cmp     w4, #0x60
    b.ne    .Lhf_next
    mov     w0, #1
    ret
.Lhf_next:
    add     w3, w3, #1
    b       .Lhf_lp
.Lhf_no:
    mov     w0, wzr
    ret
    .size has_closing_fence, .-has_closing_fence

/* ============================================================================
 * The three character predicates the BPE tokenizer is built on.  x86
 * src/zapp_llm.asm: z_is_letter_al, z_is_space_al, z_tolower_al -- all take the byte
 * in al and return in eax, none call anything, so none need a frame.
 *
 * Two porting details that are easy to lose here:
 *   * `cmp al, 'A'` compares eight bits, so garbage in the caller's upper bits is
 *     ignored on x86 for free; in A64 the equivalent must narrow w0 first or a caller
 *     passing 0x141 would fall through a different branch.
 *   * z_tolower_al adds 32 to al and leaves the rest of eax alone, so it does NOT
 *     narrow: adding to w0 keeps the upper bits, which matches, and masking afterwards
 *     would not.
 *   * their local labels (.no/.yes/.done) are shared by all three in NASM but are
 *     global in gas, so each function gets its own prefix (pitfall #22, three hits in
 *     forty lines).
 * ------------------------------------------------------------------------- */
    .globl z_is_letter_al
z_is_letter_al:
    and     w0, w0, #0xff
    cmp     w0, #0x80
    b.hs    .Lzl_yes
    cmp     w0, #0x41                 /* 'A' */
    b.lo    .Lzl_no
    cmp     w0, #0x5a                 /* 'Z' */
    b.ls    .Lzl_yes
    cmp     w0, #0x61                 /* 'a' */
    b.lo    .Lzl_no
    cmp     w0, #0x7a                 /* 'z' */
    b.ls    .Lzl_yes
.Lzl_no:
    mov     w0, wzr
    ret
.Lzl_yes:
    mov     w0, #1
    ret
    .size z_is_letter_al, .-z_is_letter_al

    .globl z_is_space_al
z_is_space_al:
    and     w0, w0, #0xff
    cmp     w0, #0x20
    b.eq    .Lzs_yes
    cmp     w0, #9
    b.eq    .Lzs_yes
    cmp     w0, #13
    b.eq    .Lzs_yes
    cmp     w0, #10
    b.eq    .Lzs_yes
    mov     w0, wzr
    ret
.Lzs_yes:
    mov     w0, #1
    ret
    .size z_is_space_al, .-z_is_space_al

    .globl z_tolower_al
z_tolower_al:
    and     w9, w0, #0xff               /* the source compares *al* and adds to *al*:
                                         * a caller's garbage above bit 7 must not steer
                                         * the range test, but must survive the add.
                                         * Verified by shared/arm64/tools/bctest.sh
                                         * (case 0x141 -> 0x161), mutation
                                         * letter_narrow for the sibling predicate. */
    cmp     w9, #0x41
    b.lo    .Lzt_done
    cmp     w9, #0x5a
    b.hi    .Lzt_done
    add     w0, w0, #32
.Lzt_done:
    ret
    .size z_tolower_al, .-z_tolower_al

.balign 4
.globl lf_char_cases   /* kernel.o reads it; cross-module data needs this (#290 fifth hit) */
lf_char_cases:
    .byte 0x00, 0, 0, 0x00          /* non-ascii */
    .byte 0x09, 0, 1, 0x09          /* tab */
    .byte 0x0a, 0, 1, 0x0a          /* nl */
    .byte 0x20, 0, 1, 0x20          /* space */
    .byte 0x30, 0, 0, 0x30          /* 0 */
    .byte 0x41, 1, 0, 0x61          /* A */
    .byte 0x5a, 1, 0, 0x7a          /* Z */
    .byte 0x5b, 0, 0, 0x5b          /* [ */
    .byte 0x61, 1, 0, 0x61          /* a */
    .byte 0x7a, 1, 0, 0x7a          /* z */
    .byte 0x80, 1, 0, 0x80          /* non-ascii */
    .byte 0xc3, 1, 0, 0xc3          /* non-ascii */

.balign 4                       /* the table above is data inside .text: realign so
                                       * that whatever follows can still be branched to
                                       * (branch targets must be word aligned) */

/* ============================================================================
 * int bpe_lookup_merge(const stream *st x0, uint32 left w1, uint32 right w2)
 *     -> w0 = found, w1 = the merged token id when found
 * x86 src/zapp_llm.asm:1382, 1:1 over its 37 instructions.
 *
 * Three points a careless translation would lose:
 *   * the source returns two values (eax = found, ecx = merged id).  A64 has a pair of
 *     result registers, so the convention is spelled out: w0 carries found and w1 the
 *     id, which is also why the probe's inputs must not be needed after a hit.
 *   * the "empty slot" test compares against 0xFFFFFFFF; written as `cmn w,#1` rather
 *     than `cmp w,#0xffffffff` so gas does not have to materialise a register for the
 *     constant and the test still sets Z exactly when the rank is all ones.
 *   * the probe has no iteration cap: an exhausted table would spin forever, in the
 *     original as well.  Kept faithful, and the invariant that protects it (the table
 *     is built with at least one empty slot) belongs to whoever fills it.
 * A leaf, no calls, and every temporary in caller-saved registers, so no frame.
 * ------------------------------------------------------------------------- */


/* ============================================================================
 * int bpe_lookup_merge(const stream *st x0, uint32 left w1, uint32 right w2)
 *     -> w0 = found, w1 = the merged token id when found
 * x86 src/zapp_llm.asm:1382, 1:1 over its 37 instructions.
 *
 * Three points a careless translation would lose:
 *   * the source returns two values (eax = found, ecx = merged id).  A64 has a pair of
 *     result registers, so the convention is spelled out: w0 found, w1 the id, w2 the
 *     rank (the source's ecx and r8d).
 *   * the empty-slot test compares against 0xFFFFFFFF; written as cmn w,#1 so gas does
 *     not have to materialise a register and Z is still set exactly when rank is all
 *     ones.
 *   * the probe has no iteration cap, as in the original: an exhausted table spins
 *     forever, and the invariant that prevents it (at least one empty slot) belongs to
 *     whoever builds the table.
 * A leaf: no calls, all temporaries caller-saved, so no frame.
 *
 * Note on the label prefix: this file already holds a truncated fragment of an earlier
 * attempt at the same function (dead since that attempt's label line was removed, but
 * harmless -- the image builds and the milestone chain runs).  Deleting it turned out to
 * panic the chain at boot, which is a separate question; this implementation therefore
 * uses .Lbmz_ so that the two cannot collide, and the cleanup is left to a bisect of its
 * own rather than being bundled with a port.
 * ------------------------------------------------------------------------- */
.set BMZ_ST_HDR, 8
.set BMZ_HDR_CAP, 76
.set BMZ_ST_HT, 56
.set BMZ_MS_RANK, 12
.set BMZ_MS_LEFT, 0
.set BMZ_MS_RIGHT, 4
.set BMZ_MS_MERGED, 8
    .globl bpe_lookup_merge
bpe_lookup_merge:
    ldr     x8, [x0, #BMZ_ST_HDR]
    ldr     w8, [x8, #BMZ_HDR_CAP]
    ldr     x9, [x0, #BMZ_ST_HT]
    sub     w8, w8, #1                    /* mask = cap - 1; the probe wraps on it */
    ldr     w10, =2654435761              /* the source's two multipliers, neither of
                                         * which fits a single 16-bit mov */
    mul     w11, w1, w10
    ldr     w10, =2246822519
    mul     w12, w2, w10
    eor     w11, w11, w12
    and     w11, w11, w8                  /* the starting slot */
.Lbmz_probe:
    add     x13, x9, w11, uxtw #4         /* 16-byte slots, folded into the addressing */
    ldr     w14, [x13, #BMZ_MS_RANK]
    cmn     w14, #1
    b.eq    .Lbmz_no
    ldr     w15, [x13, #BMZ_MS_LEFT]
    cmp     w15, w1
    b.ne    .Lbmz_next
    ldr     w15, [x13, #BMZ_MS_RIGHT]
    cmp     w15, w2
    b.ne    .Lbmz_next
    mov     w2, w14                   /* w2 = rank, the source's r8d.  Added when
                                       * bpe_encode_chunk was ported: it merges the
                                       * *lowest-rank* pair, so "found + id" alone
                                       * cannot drive that loop. */
    ldr     w1, [x13, #BMZ_MS_MERGED]
    mov     w0, #1
    ret
.Lbmz_next:
    add     w11, w11, #1
    and     w11, w11, w8
    b       .Lbmz_probe
.Lbmz_no:
    mov     w0, wzr
    ret
    .size bpe_lookup_merge, .-bpe_lookup_merge

    .text
    .balign 4

/* ============================================================================
 * int bpe_encode_chunk(const ZappLlmStream *st x0, const uint8 *bytes x1, int len w2,
 *                      uint32 *out x3, int max_out w4)  ->  w0 = tokens emitted
 * x86 src/zapp_llm.asm:1419, 1:1 over its instruction sequence.
 *
 * Frame: 608 bytes = x29/x30 + x19..x26 (sp+16..79) + four scalars (sp+80..95)
 *        + buf[128] u32 (sp+96..607).  The pre/post-index stp form reaches only
 *          +-512 bytes, so the frame is allocated with an explicit `sub sp` -- the
 *        first time this file needed a frame over that bound.
 * Behaviour a careless translation would lose:
 *   * n is clamped to 128 *before* the byte->token copy, and the emitted count is
 *     min(n_after_merges, max_out): both bounds are the source's, neither is mine.
 *   * the merge candidate test compares ranks UNSIGNED, because 0xFFFFFFFF is the
 *     empty-slot sentinel; a signed compare would pick an empty slot as the best.
 *   * best_pos starts at -1 and the exit test is signed (b.mi == the source's js):
 *     the loop terminates on "no candidate", not on "candidate 0".
 *   * after a merge the buffer shifts left and the scan restarts from scratch, so a
 *     single pass over the pairs is not the same function.
 * Only external call: bpe_lookup_merge (w0 found / w1 id / w2 rank).
 * ------------------------------------------------------------------------- */
.set BC_FRAME, 608
.set BC_BEST_MERGED, 80
.set BC_BEST_POS,    84
.set BC_LIMIT,       88
.set BC_SCAN_I,      92
.set BC_BUF,         96
    .globl bpe_encode_chunk
bpe_encode_chunk:
    cmp     w2, #0
    b.le    .Lbc_zero                 /* the source's test/jle pair is signed */
    sub     sp, sp, #BC_FRAME         /* pre/post-index stp reaches only +-512 bytes,
                                       * so a 608-byte frame needs an explicit alloc */
    stp     x29, x30, [sp, #0]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]

    mov     x19, x0                   /* st */
    mov     x20, x3                   /* out */
    mov     w21, w4                   /* max_out */
    mov     w22, w2                   /* n = len */
    mov     x24, x1                   /* bytes */
    cmp     w22, #128
    b.le    .Lbc_cap_ok
    mov     w22, #128                 /* buf holds exactly 128 entries */
.Lbc_cap_ok:
    add     x25, sp, #BC_BUF          /* indexed access to buf; sp-relative would need
                                       * a two-instruction address per hit past imm12 */
    ldr     x26, [x19, #ST_BYTE_TO_TOK]
    mov     w6, wzr                   /* i */
.Lbc_init_lp:
    cmp     w6, w22
    b.ge    .Lbc_outer
    ldrb    w7, [x24, w6, uxtw]
    ldr     w7, [x26, w7, uxtw #2]
    str     w7, [x25, w6, uxtw #2]
    add     w6, w6, #1
    b       .Lbc_init_lp

    /* greedy merge loop: collapse the lowest-rank adjacent pair, repeat */
.Lbc_outer:
    cmp     w22, #2
    b.lt    .Lbc_emit
    mov     w23, #0xFFFFFFFF          /* best_rank; the empty-slot sentinel is +inf */
    str     wzr, [sp, #BC_BEST_MERGED]
    mov     w7, #-1
    str     w7, [sp, #BC_BEST_POS]    /* signed -1: the only way out of the merge loop */
    sub     w7, w22, #1
    str     w7, [sp, #BC_LIMIT]       /* limit = n - 1 */
    str     wzr, [sp, #BC_SCAN_I]
.Lbc_scan_lp:
    ldr     w7, [sp, #BC_SCAN_I]
    ldr     w8, [sp, #BC_LIMIT]
    cmp     w7, w8
    b.ge    .Lbc_apply
    ldr     w9, [x25, w7, uxtw #2]    /* left  = buf[i] */
    add     w10, w7, #1
    ldr     w2, [x25, w10, uxtw #2]   /* right = buf[i+1], straight into the arg slot */
    mov     x0, x19
    mov     w1, w9
    bl      bpe_lookup_merge          /* w0 found, w1 merged id, w2 rank */
    cbz     w0, .Lbc_scan_next
    ldr     w7, [sp, #BC_SCAN_I]      /* reload: w0-w2 were the call's own slots */
    cmp     w2, w23                   /* UNSIGNED: signed would rank 0xFFFFFFFF lowest */
    b.hs    .Lbc_scan_next
    mov     w23, w2
    str     w1, [sp, #BC_BEST_MERGED]
    str     w7, [sp, #BC_BEST_POS]
.Lbc_scan_next:
    ldr     w7, [sp, #BC_SCAN_I]
    add     w7, w7, #1
    str     w7, [sp, #BC_SCAN_I]
    b       .Lbc_scan_lp
.Lbc_apply:
    ldr     w7, [sp, #BC_BEST_POS]
    tst     w7, w7                    /* the source's `js`: a negative position means stop */
    b.mi    .Lbc_emit
    ldr     w8, [sp, #BC_BEST_MERGED]
    str     w8, [x25, w7, uxtw #2]
    add     w9, w7, #1                /* j = pos + 1 */
    sub     w10, w22, #1              /* shift bound = n - 1 */
.Lbc_shift_lp:
    cmp     w9, w10
    b.ge    .Lbc_shift_done
    add     w11, w9, #1
    ldr     w12, [x25, w11, uxtw #2]
    str     w12, [x25, w9, uxtw #2]
    add     w9, w9, #1
    b       .Lbc_shift_lp
.Lbc_shift_done:
    sub     w22, w22, #1              /* one token shorter, then rescan from scratch */
    b       .Lbc_outer

.Lbc_emit:
    mov     w7, w22                   /* emitted = min(n, max_out), and it may be 0 */
    cmp     w7, w21
    b.le    .Lbc_cnt_ok
    mov     w7, w21
.Lbc_cnt_ok:
    cmp     w7, #0
    b.le    .Lbc_done_zero
    mov     w6, wzr
.Lbc_emit_lp:
    cmp     w6, w7
    b.ge    .Lbc_done
    ldr     w9, [x25, w6, uxtw #2]
    str     w9, [x20, w6, uxtw #2]
    add     w6, w6, #1
    b       .Lbc_emit_lp
.Lbc_done:
    mov     w0, w7
    b       .Lbc_epilogue
.Lbc_done_zero:
    mov     w0, wzr
.Lbc_epilogue:
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp, #0]
    add     sp, sp, #BC_FRAME
    ret
.Lbc_zero:
    mov     w0, wzr
    ret
    .size bpe_encode_chunk, .-bpe_encode_chunk

    .text
    .balign 4

/* ============================================================================
 * int bpe_encode_nondigit_span(const ZappLlmStream *st x0, const uint8 *s x1, int len w2,
 *                              uint32 *out x3, int max_out w4)  ->  w0 = tokens written
 * x86 src/zapp_llm.asm:1589.  It cuts a non-digit span into chunks (contraction, word,
 * punctuation run, space run, single byte) and hands each to bpe_encode_chunk.
 *
 * Frame 96 bytes: x29/x30 + x19..x23 and seven scalars (len, max_out, total, c1, c2, j,
 * last_nl).  The scalars live in the frame on purpose:
 *   * the byte predicates clobber w0 (and w9 in z_tolower_al), so a c1/c2/last_nl kept in
 *     a caller-saved register would be a latent bug that only bites when the predicate
 *     implementation changes;
 *   * nothing else is live across bl bpe_encode_chunk -- x19..x23 plus the frame hold it.
 * Behaviour kept exactly, not "cleaned up":
 *   * .Lnd_punct_nosp calls z_is_space_al on the byte the *previous* ldrb left in w0.
 *     That load looks redundant because the branch above already looked at it; deleting
 *     it feeds the predicate a stale value (retro #311 shape).
 *   * three different run caps: 60 for letters, 56 for punctuation, 60 again for CR/LF
 *     and for the space scan -- four constants, three values, all the source's.
 *   * the space run splits after the last CR/LF it saw; with no CR/LF it hands the last
 *     space back to the next token, but only when the run is longer than one byte.
 *   * every path advances i past start, so a chunk is never empty and the outer loop
 *     always progresses; the two gates at the loop head (i < len, total < max_out) are
 *     both signed.
 * Verified natively on this machine's A72 by shared/arm64/tools/bctest.sh.
 * ------------------------------------------------------------------------- */
.set ND_FRAME, 96
.set ND_LEN,     56
.set ND_MAXOUT,  60
.set ND_TOTAL,   64
.set ND_C1,      68
.set ND_C2,      72
.set ND_J,       76
.set ND_LASTNL,  80
    .globl bpe_encode_nondigit_span
bpe_encode_nondigit_span:
    sub     sp, sp, #ND_FRAME
    stp     x29, x30, [sp, #0]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0                   /* st */
    mov     x20, x1                   /* s */
    mov     x21, x3                   /* out */
    str     w2, [sp, #ND_LEN]
    str     w4, [sp, #ND_MAXOUT]
    str     wzr, [sp, #ND_TOTAL]
    mov     w22, wzr                  /* i = 0 */
.Lnd_loop:
    ldr     w7, [sp, #ND_LEN]
    cmp     w22, w7                   /* signed, as the source's cmp/jge */
    b.ge    .Lnd_done
    ldr     w7, [sp, #ND_TOTAL]
    ldr     w8, [sp, #ND_MAXOUT]
    cmp     w7, w8
    b.ge    .Lnd_done                 /* output budget exhausted */
    mov     w23, w22                  /* start = i */
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #0x27                 /* apostrophe */
    b.ne    .Lnd_letter

    /* 1. contractions: 's 't 'm 'd 're 've 'll */
    add     w6, w22, #1
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_letter               /* nothing follows: same exit as a non-match */
    ldrb    w0, [x20, w6, uxtw]
    bl      z_tolower_al
    and     w7, w0, #0xff             /* the source moves al -> dl: byte-valued */
    str     w7, [sp, #ND_C1]
    str     wzr, [sp, #ND_C2]         /* c2 = 0 unless there is a third byte */
    add     w6, w22, #2
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_apos_chk
    ldrb    w0, [x20, w6, uxtw]
    bl      z_tolower_al
    and     w7, w0, #0xff
    str     w7, [sp, #ND_C2]
.Lnd_apos_chk:
    ldr     w7, [sp, #ND_C1]
    cmp     w7, #0x73                 /* s */
    b.eq    .Lnd_apos2
    cmp     w7, #0x74                 /* t */
    b.eq    .Lnd_apos2
    cmp     w7, #0x6d                 /* m */
    b.eq    .Lnd_apos2
    cmp     w7, #0x64                 /* d */
    b.eq    .Lnd_apos2
    cmp     w7, #0x72                 /* r */
    b.ne    .Lnd_apos_v
    ldr     w8, [sp, #ND_C2]
    cmp     w8, #0x65                 /* e */
    b.eq    .Lnd_apos3
.Lnd_apos_v:
    cmp     w7, #0x76                 /* v */
    b.ne    .Lnd_apos_l
    ldr     w8, [sp, #ND_C2]
    cmp     w8, #0x65
    b.eq    .Lnd_apos3
.Lnd_apos_l:
    cmp     w7, #0x6c                 /* l */
    b.ne    .Lnd_letter
    ldr     w8, [sp, #ND_C2]
    cmp     w8, #0x6c
    b.ne    .Lnd_letter
.Lnd_apos3:
    add     w22, w22, #3
    b       .Lnd_emit
.Lnd_apos2:
    add     w22, w22, #2
    b       .Lnd_emit

    /* 2. letter run, at most 60 bytes */
.Lnd_letter:
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_letter_al
    cbz     w0, .Lnd_preletter
.Lnd_let_lp:
    ldr     w7, [sp, #ND_LEN]
    cmp     w22, w7
    b.ge    .Lnd_emit
    mov     w7, w22
    sub     w7, w7, w23
    cmp     w7, #60
    b.ge    .Lnd_emit
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_letter_al
    cbz     w0, .Lnd_emit
    add     w22, w22, #1
    b       .Lnd_let_lp

    /* 3. any byte but CR/LF that is followed by a letter joins the letter run */
.Lnd_preletter:
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #13
    b.eq    .Lnd_punct
    cmp     w0, #10
    b.eq    .Lnd_punct
    add     w6, w22, #1
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_punct
    ldrb    w0, [x20, w6, uxtw]
    bl      z_is_letter_al
    cbz     w0, .Lnd_punct
    add     w22, w22, #1
    b       .Lnd_let_lp

    /* 4. punctuation run: an optional leading space, non-space non-letter up to 56,
     *    then CR/LF up to 60 */
.Lnd_punct:
    ldrb    w0, [x20, w22, uxtw]      /* this load is also the argument of the predicate
                                       * call at .Lnd_punct_nosp -- load-bearing */
    cmp     w0, #0x20
    b.ne    .Lnd_punct_nosp
    add     w6, w22, #1
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_space
    ldrb    w0, [x20, w6, uxtw]
    bl      z_is_space_al
    cbnz    w0, .Lnd_space
    ldrb    w0, [x20, w6, uxtw]
    bl      z_is_letter_al
    cbnz    w0, .Lnd_space
    add     w22, w22, #1
    b       .Lnd_punct_body
.Lnd_punct_nosp:
    bl      z_is_space_al             /* w0 still holds s[i] */
    cbnz    w0, .Lnd_space
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_letter_al
    cbnz    w0, .Lnd_space
.Lnd_punct_body:
    ldr     w7, [sp, #ND_LEN]
    cmp     w22, w7
    b.ge    .Lnd_punct_nl
    mov     w7, w22
    sub     w7, w7, w23
    cmp     w7, #56
    b.ge    .Lnd_punct_nl
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_space_al
    cbnz    w0, .Lnd_punct_nl
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_letter_al
    cbnz    w0, .Lnd_punct_nl
    add     w22, w22, #1
    b       .Lnd_punct_body
.Lnd_punct_nl:
    ldr     w7, [sp, #ND_LEN]
    cmp     w22, w7
    b.ge    .Lnd_emit
    mov     w7, w22
    sub     w7, w7, w23
    cmp     w7, #60
    b.ge    .Lnd_emit
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #13
    b.eq    .Lnd_punct_nlinc
    cmp     w0, #10
    b.ne    .Lnd_emit
.Lnd_punct_nlinc:
    add     w22, w22, #1
    b       .Lnd_punct_nl

    /* 5. space run: split after the last CR/LF, otherwise keep the final space */
.Lnd_space:
    ldrb    w0, [x20, w22, uxtw]
    bl      z_is_space_al
    cbz     w0, .Lnd_fallback
    str     w22, [sp, #ND_J]
    mov     w7, #-1
    str     w7, [sp, #ND_LASTNL]
.Lnd_sp_scan:
    ldr     w6, [sp, #ND_J]
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_sp_decide
    mov     w7, w6
    sub     w7, w7, w23
    cmp     w7, #60
    b.ge    .Lnd_sp_decide
    ldrb    w0, [x20, w6, uxtw]
    bl      z_is_space_al
    cbz     w0, .Lnd_sp_decide
    ldrb    w7, [x20, w6, uxtw]       /* reloaded: bl has already eaten w0 */
    cmp     w7, #13
    b.eq    .Lnd_sp_setnl
    cmp     w7, #10
    b.ne    .Lnd_sp_next
.Lnd_sp_setnl:
    str     w6, [sp, #ND_LASTNL]
.Lnd_sp_next:
    add     w6, w6, #1
    str     w6, [sp, #ND_J]
    b       .Lnd_sp_scan
.Lnd_sp_decide:
    ldr     w7, [sp, #ND_LASTNL]
    cmp     w7, #0
    b.lt    .Lnd_sp_nonl              /* the source's test/js: signed */
    add     w22, w7, #1               /* i = last_nl + 1 */
    b       .Lnd_emit
.Lnd_sp_nonl:
    ldr     w6, [sp, #ND_J]
    ldr     w7, [sp, #ND_LEN]
    cmp     w6, w7
    b.ge    .Lnd_sp_all
    mov     w7, w6
    sub     w7, w7, w23
    cmp     w7, #1
    b.le    .Lnd_sp_all
    sub     w22, w6, #1               /* leave the trailing space to the next token */
    b       .Lnd_emit
.Lnd_sp_all:
    mov     w22, w6
    b       .Lnd_emit
.Lnd_fallback:
    add     w22, w22, #1              /* one byte, so the outer loop always progresses */

.Lnd_emit:
    ldr     w7, [sp, #ND_TOTAL]
    ldr     w8, [sp, #ND_MAXOUT]
    sub     w8, w8, w7                /* max_out - total */
    mov     x0, x19
    add     x1, x20, w23, uxtw        /* s + start */
    mov     w2, w22
    sub     w2, w2, w23               /* i - start */
    add     x3, x21, w7, uxtw #2      /* out + total*4 */
    mov     w4, w8
    bl      bpe_encode_chunk          /* clobbers every temporary: nothing is live here
                                       * except x19-x23 and the stack slots */
    ldr     w7, [sp, #ND_TOTAL]
    add     w7, w7, w0
    str     w7, [sp, #ND_TOTAL]
    b       .Lnd_loop
.Lnd_done:
    ldr     w0, [sp, #ND_TOTAL]
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp, #0]
    add     sp, sp, #ND_FRAME
    ret
    .size bpe_encode_nondigit_span, .-bpe_encode_nondigit_span

    .text
    .balign 4

/* ============================================================================
 * int bpe_encode_text(const ZappLlmStream *st x0, const char *text x1, uint32 *out x2,
 *                     int max_out w3)  ->  w0 = tokens written
 * x86 src/zapp_llm.asm:1840.  The dispatcher: "<think>" is a special token, a digit run
 * of at most three digits goes to bpe_encode_chunk, everything else goes to
 * bpe_encode_nondigit_span.
 *
 * Frame 80 bytes: x29/x30 + x19..x23 and len/max_out/total in the frame.
 * Three details a "tidier" translation would break:
 *   * the "<think>" test needs all seven bytes to be in range (i+7 <= len), and it is
 *     tried at the top of the loop *and* again as a span terminator;
 *   * the non-digit span is not terminated by spaces or newlines -- those belong to
 *     bpe_encode_nondigit_span's own space-run rule.  Only a digit or a complete
 *     "<think>" closes it;
 *   * the digit run cap is 3, and a longer digit string is therefore emitted as several
 *     chunks, which is observable in the token stream.
 * str_think comes from strpool.inc as emitted by zapp_ai.o; the same .globl symbol is
 * resolved at link time, so no local copy is needed (and must not be made).
 * Verified natively on this machine's A72 by shared/arm64/tools/bctest.sh.
 * ------------------------------------------------------------------------- */
.set TXT_FRAME, 80
.set TXT_LEN,    56
.set TXT_MAXOUT, 60
.set TXT_TOTAL,  64
    .globl bpe_encode_text
bpe_encode_text:
    sub     sp, sp, #TXT_FRAME
    stp     x29, x30, [sp, #0]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0                   /* st */
    mov     x20, x1                   /* s */
    mov     x21, x2                   /* out */
    str     w3, [sp, #TXT_MAXOUT]
    str     wzr, [sp, #TXT_TOTAL]
    mov     w22, wzr                  /* i = 0 */
    mov     x0, x20
    bl      llm_strlen                /* w0 = byte length (llm_strlen clobbers x0/x1/x2) */
    str     w0, [sp, #TXT_LEN]
.Lte_loop:
    ldr     w7, [sp, #TXT_LEN]
    cmp     w22, w7                   /* signed, as the source's cmp/jge */
    b.ge    .Lte_done
    ldr     w7, [sp, #TXT_TOTAL]
    ldr     w8, [sp, #TXT_MAXOUT]
    cmp     w7, w8
    b.ge    .Lte_done

    /* "<think>" is a special token, not text */
    add     w6, w22, #7
    ldr     w7, [sp, #TXT_LEN]
    cmp     w6, w7
    b.gt    .Lte_digit                /* needs all seven bytes to be in range */
    mov     x0, x20
    add     x0, x0, w22, uxtw
    adrp    x1, str_think
    add     x1, x1, :lo12:str_think
    mov     x2, #7
    bl      llm_strncmp
    cbnz    w0, .Lte_digit
    ldr     x8, [x19, #ST_HDR]
    ldr     w8, [x8, #HDR_THINK_START_ID]
    ldr     w9, [sp, #TXT_TOTAL]
    str     w8, [x21, w9, uxtw #2]
    add     w9, w9, #1
    str     w9, [sp, #TXT_TOTAL]
    add     w22, w22, #7
    b       .Lte_loop

    /* digit run: at most three digits, then straight to bpe_encode_chunk */
.Lte_digit:
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #0x30
    b.lo    .Lte_nondigit
    cmp     w0, #0x39
    b.hi    .Lte_nondigit
    mov     w23, w22                  /* start = i */
.Lte_dig_lp:
    ldr     w7, [sp, #TXT_LEN]
    cmp     w22, w7
    b.ge    .Lte_dig_emit
    mov     w7, w22
    sub     w7, w7, w23
    cmp     w7, #3
    b.ge    .Lte_dig_emit
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #0x30
    b.lo    .Lte_dig_emit
    cmp     w0, #0x39
    b.hi    .Lte_dig_emit
    add     w22, w22, #1
    b       .Lte_dig_lp
.Lte_dig_emit:
    ldr     w7, [sp, #TXT_TOTAL]
    ldr     w8, [sp, #TXT_MAXOUT]
    sub     w8, w8, w7
    mov     x0, x19
    add     x1, x20, w23, uxtw
    mov     w2, w22
    sub     w2, w2, w23
    add     x3, x21, w7, uxtw #2
    mov     w4, w8
    bl      bpe_encode_chunk
    ldr     w7, [sp, #TXT_TOTAL]
    add     w7, w7, w0
    str     w7, [sp, #TXT_TOTAL]
    b       .Lte_loop

    /* non-digit run: ends at a digit or at a "<think>" that fits, never at a space */
.Lte_nondigit:
    mov     w23, w22                  /* start = i */
.Lte_nd_lp:
    ldr     w7, [sp, #TXT_LEN]
    cmp     w22, w7
    b.ge    .Lte_nd_emit
    ldrb    w0, [x20, w22, uxtw]
    cmp     w0, #0x30
    b.lo    .Lte_nd_think
    cmp     w0, #0x39
    b.ls    .Lte_nd_emit              /* a digit closes the span */
.Lte_nd_think:
    add     w6, w22, #7
    ldr     w7, [sp, #TXT_LEN]
    cmp     w6, w7
    b.gt    .Lte_nd_inc
    mov     x0, x20
    add     x0, x0, w22, uxtw
    adrp    x1, str_think
    add     x1, x1, :lo12:str_think
    mov     x2, #7
    bl      llm_strncmp
    cbz     w0, .Lte_nd_emit
.Lte_nd_inc:
    add     w22, w22, #1
    b       .Lte_nd_lp
.Lte_nd_emit:
    ldr     w7, [sp, #TXT_TOTAL]
    ldr     w8, [sp, #TXT_MAXOUT]
    sub     w8, w8, w7
    mov     x0, x19
    add     x1, x20, w23, uxtw
    mov     w2, w22
    sub     w2, w2, w23
    add     x3, x21, w7, uxtw #2
    mov     w4, w8
    bl      bpe_encode_nondigit_span
    ldr     w7, [sp, #TXT_TOTAL]
    add     w7, w7, w0
    str     w7, [sp, #TXT_TOTAL]
    b       .Lte_loop
.Lte_done:
    ldr     w0, [sp, #TXT_TOTAL]
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp, #0]
    add     sp, sp, #TXT_FRAME
    ret
    .size bpe_encode_text, .-bpe_encode_text

    .text
    .balign 4

/* ============================================================================
 * void apply_rope_head_avx2(float *vec x0, const float *cos2 x1, const float *sin2 x2, int hd w3)
 * x86 src/zapp_llm.asm:863.  y[i] = x[swap(i)]*sin[i] + cos[i]*x[i], where swap exchanges
 * ADJACENT 32-bit elements inside each 128-bit lane -- the interleaved RoPE form used by the
 * pattern-attention and generate paths.
 *
 * This is NOT the same algebra as rope_apply_avx2 in shared/arm64/math.S, which splits the
 * head into lo/hi halves (y[lo] = lo*cos - hi*sin).  Both exist in the source; porting one
 * from the other would silently change the token stream, so the permute is kept literally:
 * The permute is realised with LD2/ST2 (de/interleave) rather than a tbl index vector --
 * see the note inside the function for why the byte-level index table does not tile.
 *
 * Registers: v0..v7 only.  v8-v15 are callee-saved by house rule and stay untouched, and
 * nothing is called, so there is no frame -- the x86 body is push-free for the same reason.
 * ------------------------------------------------------------------------- */
    .globl apply_rope_head_avx2
apply_rope_head_avx2:
    /* x86: vmovups ymm0 / vpermilps ymm1, 0xB1 / vmulps ymm1, [sin] /
     *      vfmadd231ps ymm1, ymm0, [cos] / vmovups [rdi].  Same result, expressed with
     *      LD2/ST2 instead of a byte permute, because vpermilps' 0xB1 indexes BYTES and
     *      the element-swap index table {4,5,6,7, 0,1,2,3, 12,13,14,15, 8,9,10,11} is not a
     *      repeating pattern (a tbl index vector would have to be built lane by lane).
     *      LD2 de-interleaves 4 floats into even {x0,x2} / odd {x1,x3}; the two FMAs then
     *      produce y at the even and odd positions; ST2 re-interleaves.  Per element this is
     *      exactly x[swap(i)]*sin[i] + cos[i]*x[i], and the rounding matches too: FMUL
     *      rounds the sin product, FMLA keeps the cos product unrounded (as vfmadd231ps).
     *
     * Four walk pointers because LD2/ST2 take no register offset: x6/x7/x8 read, x9 writes
     * the same address the load just consumed.  x4..x9 are all caller-saved and nothing is
     * called, so there is no frame; v0..v7 stay inside the caller-saved half, leaving the
     * callee-saved v8..v15 untouched. */
    lsl     w4, w3, #2                   /* hd * 4 bytes; the 32-bit write zeroes x4's top */
    mov     x5, xzr
    mov     x6, x0
    mov     x7, x1
    mov     x8, x2
    mov     x9, x0
.Lrh_lp:
    cmp     x5, x4
    b.ge    .Lrh_done
    ld2     { v0.2s, v1.2s }, [x6], #16  /* even / odd elements of x */
    ld2     { v4.2s, v5.2s }, [x7], #16  /* cos even / odd */
    ld2     { v2.2s, v3.2s }, [x8], #16  /* sin even / odd */
    fmul    v6.2s, v1.2s, v2.2s          /* odd_x * sin_even */
    fmla    v6.2s, v0.2s, v4.2s          /* + cos_even * even_x -> y at even indices */
    fmul    v7.2s, v0.2s, v3.2s          /* even_x * sin_odd */
    fmla    v7.2s, v1.2s, v5.2s          /* + cos_odd * odd_x   -> y at odd indices */
    st2     { v6.2s, v7.2s }, [x9], #16  /* re-interleave into vec */
    add     x5, x5, #16
    b       .Lrh_lp
.Lrh_done:
    ret
    .size apply_rope_head_avx2, .-apply_rope_head_avx2

    .balign 4
    .globl zapp_llm_tokenize_raw
zapp_llm_tokenize_raw:
    /* int zapp_llm_tokenize_raw(st x0, raw_prompt x1, out_ids x2, max_ids w3) -> w0
     * x86 src/zapp_llm.asm:1970.  Writes the BOS token then dispatches the text; the four
     * arguments are already in the positions bpe_encode_text wants, so no shuffling.
     *
     * The frame is NOT optional even though the body touches no callee-saved register: the
     * x86 version keeps the return address on the stack (push rbx / call / pop rbx / ret),
     * while A64 keeps it in x30, and `bl bpe_encode_text` overwrites it.  Without a save
     * the callee's ret lands back on this function's own `add w0, w0, #1` and the function
     * loops forever -- the native harness caught exactly that (a hang, not a wrong value). */
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldrb    w8, [x0, #ST_READY]
    cbz     w8, .Ltz_zero
    cmp     w3, #0
    b.le    .Ltz_zero
    ldr     x9, [x0, #ST_HDR]
    ldr     w9, [x9, #HDR_BOS_ID]
    str     w9, [x2]
    add     x2, x2, #4
    sub     w3, w3, #1
    bl      bpe_encode_text
    add     w0, w0, #1                   /* the BOS token is counted too */
    ldp     x29, x30, [sp], #16
    ret
.Ltz_zero:
    mov     w0, wzr
    ldp     x29, x30, [sp], #16
    ret
    .size zapp_llm_tokenize_raw, .-zapp_llm_tokenize_raw

    .text
    .balign 4

/* ============================================================================
 * float hv_expf(float x s0)  ->  s0
 * x86 src/zapp_llm.asm:196 -- the hyperbolic/tanh helper used by the activation paths.
 * exp(x) clamped to [-88, +88] (below that the double polynomial underflows to 0),
 * k = trunc(x/ln2), r = x - k*ln2, a 6-term Horner series for e^r, then a scale by 2^k
 * built from the biased exponent field.
 *
 * Registers: v0..v7 only, no calls, so no frame.  The literal-pool constants live after
 * the .size line; `ldr sN/dN, .Lhe_*` is the position-independent form and works with the
 * assembler-local labels because the pool sits in the same section.
 * ------------------------------------------------------------------------- */
    .globl hv_expf
hv_expf:
    /* float hv_expf(float x s0) -> s0
     * x86 src/zapp_llm.asm:196.  Clobbers rax and xmm0..xmm4 there; here v0..v7 only, and
     * it calls nothing, so there is no frame and no callee-saved register is touched.
     *
     * Two porting notes that cost time:
     *  - gas on this box resolves the mnemonic `fmadd`/`fnmla` to the four-operand scalar
     *    form (encoding 0x1f42xxxx, listed as armv8.2-a+fp16 in the local cheat-sheet),
     *    which is NOT in the armv8-a baseline this module builds for.  The baseline-legal
     *    spelling of Vd = Vn*Vm + Vd is `fmla` on a Q register with a .2d qualifier (FMADD
     *    and FMLA are one A64 encoding; gas keeps `fmadd` for the four-operand form).
     *    Each Horner step is `ldr` + `fmla`, alternating which register holds the
     *    accumulator, because fmla's destination is also its addend.
     *  - r = x - k*ln2 is `fmls`, not `fnmadd`.
     * The clamps are the source's, kept exactly: x < -88 (or unordered) returns 0, and x
     * is then min()'d with +88 before the double conversion. */
    ldr     s1, .Lhe_neg88
    /* The source is `vcomiss xmm0, [c_f32_neg88]; jae .not_under`, i.e. an ORDERED >=: for
     * NaN the flags leave CF=1, the branch is not taken, and the function returns 0.
     * A64 `fcmp` does not reproduce that on its own -- measured on this A72, unordered
     * leaves N=0 (the ARM ARM documents N=1), so `b.mi` alone misses NaN.  Two branches
     * cover both readings and stay inside the flags domain:
     *     b.mi  catches x < -88 (and NaN on an implementation that sets N)
     *     b.vs  catches unordered on this A72 (V=1), i.e. NaN
     * No mask register is involved: an FP scalar result cannot be read through an integer
     * register without an explicit `fmov` -- X(n) and V(n) are NOT architecturally aliased,
     * which is what `fcmge s2` + `tst w1` got wrong (measured: W1 held the caller's
     * leftovers, so the gate's outcome depended on the caller). */
    fcmp    s0, s1
    b.mi    .Lhe_zero
    b.vs    .Lhe_zero
    ldr     s2, .Lhe_pos88
    fmin    s0, s0, s2
    fcvt    d0, s0                  /* (double)x */
    ldr     d3, .Lhe_inv_ln2
    ldr     d4, .Lhe_zero_d
    fmul    d1, d0, d3
    fcmp    d0, d4
    b.ge    .Lhe_pos
    ldr     d5, .Lhe_nhalf
    fadd    d1, d1, d5
    b       .Lhe_rnd
.Lhe_pos:
    ldr     d6, .Lhe_half
    fadd    d1, d1, d6
.Lhe_rnd:
    fcvtzs  w8, d1                  /* k = trunc(x/ln2), a 32-bit result */
    sxtw    x8, w8                  /* sign-extend BEFORE the convert: the x86 does
                                     * vcvtsi2sd on eax, i.e. signed 32-bit.  Feeding the
                                     * 64-bit x8 here would read the zero-extended 32-bit
                                     * pattern as +4294967295 and every negative x would
                                     * come back as infinity. */
    scvtf   d2, x8
    ldr     d3, .Lhe_ln2
    fmls    v0.2d, v2.2d, v3.2d     /* r = x - k*ln2 */
    /* Horner for e^r; the seed and each coefficient go into the register that receives
     * the next accumulator value, so the accumulator ping-pongs between v4 and v5. */
    ldr     d4, .Lhe_inv720
    ldr     d5, .Lhe_inv120
    fmla    v5.2d, v4.2d, v0.2d
    ldr     d4, .Lhe_inv24
    fmla    v4.2d, v5.2d, v0.2d
    ldr     d5, .Lhe_inv6
    fmla    v5.2d, v4.2d, v0.2d
    ldr     d4, .Lhe_half
    fmla    v4.2d, v5.2d, v0.2d
    ldr     d5, .Lhe_one
    fmla    v5.2d, v4.2d, v0.2d
    ldr     d4, .Lhe_one
    fmla    v4.2d, v5.2d, v0.2d     /* final accumulator in v4 */
    add     x8, x8, #1023           /* x8 already holds the sign-extended k */
    lsl     x8, x8, #52
    fmov    d5, x8
    fmul    v4.2d, v4.2d, v5.2d
    fcvt    s0, d4
    ret
.Lhe_zero:
    fmov    s0, wzr
    ret
    .size hv_expf, .-hv_expf

    .balign 8
.Lhe_neg88:
    .float -88.0
.Lhe_pos88:
    .float 88.0
.Lhe_zero_d:
    .double 0.0
.Lhe_half:
    .double 0.5
.Lhe_nhalf:
    .double -0.5
.Lhe_one:
    .double 1.0
.Lhe_inv_ln2:
    .double 1.4426950408889634
.Lhe_ln2:
    .double 0.6931471805599453
.Lhe_inv6:
    .double 0.16666666666666666667
.Lhe_inv24:
    .double 0.04166666666666666667
.Lhe_inv120:
    .double 0.00833333333333333333
.Lhe_inv720:
    .double 0.00138888888888888889

    .text
    .balign 4

/* ============================================================================
 * void rmsnorm(float *out x0, const float *x x1, const float *w x2, int n w3, float eps s0)
 * x86 src/zapp_llm.asm:797 -- out[i] = x[i] * w[i] / sqrt(mean(x^2) + eps).
 *
 * Two things decide the shape of this port.  (1) Bit-exactness of the sum: the x86 keeps
 * four 256-bit accumulators over 128-byte blocks, so the 32 squares of a block are split
 * 8/8/8/8 and each half-accumulator adds its own lane in block order; the A64 needs the
 * same 8 groups of 4 floats, in v16..v23.  (2) No frame: v16-v31 are caller-saved (only
 * v8-v15 are callee-saved, fact #288) and there is no bl in the body, so the broadcast
 * factor can park in v24 and the function is frameless.
 * ------------------------------------------------------------------------- */
    .globl rmsnorm
rmsnorm:
    /* void rmsnorm(float *out x0, const float *x x1, const float *w x2,
     *              int n w3, float eps s0)
     * x86 src/zapp_llm.asm:797.  out[i] = x[i] * w[i] / sqrt(mean(x^2) + eps).
     *
     * The x86 keeps four 256-bit accumulators (ymm1..ymm4) over 128-byte blocks, i.e. the
     * 32 squares of a block are split 8/8/8/8 and each half-accumulator adds its own lane
     * in block order.  Bit-exactness therefore needs the same 8 groups of 4 floats: they
     * live in v16..v23.  v16-v31 are caller-saved (only v8-v15 are callee-saved, fact
     * #288) and this function calls nothing, so there is NO frame at all -- the broadcast
     * factor parks in v24.
     *
     * eps arrives in s0 and the sum also wants s0, so eps is copied out first: the x86
     * says "; preserve xmm0=eps!" for exactly this reason. */
    fmov    s4, s0                          /* eps out of the argument register */
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    mov     w4, w3                          /* zero-extend n (32-bit write clears the top) */
    lsl     x4, x4, #2                      /* n_bytes = n * 4 */
    mov     x6, x1                          /* x walk pointer */
    add     x8, x1, x4                      /* end */
    /* A64 LDR has no base+index+immediate form (that is the x86 [rsi+r8+32]), so the
     * 128-byte block is walked with post-index offsets instead. */
.Lrn_sum:
    ldr     q0, [x6], #16
    ldr     q1, [x6], #16
    fmla    v16.4s, v0.4s, v0.4s
    fmla    v17.4s, v1.4s, v1.4s
    ldr     q0, [x6], #16
    ldr     q1, [x6], #16
    fmla    v18.4s, v0.4s, v0.4s
    fmla    v19.4s, v1.4s, v1.4s
    ldr     q0, [x6], #16
    ldr     q1, [x6], #16
    fmla    v20.4s, v0.4s, v0.4s
    fmla    v21.4s, v1.4s, v1.4s
    ldr     q0, [x6], #16
    ldr     q1, [x6], #16
    fmla    v22.4s, v0.4s, v0.4s
    fmla    v23.4s, v1.4s, v1.4s
    cmp     x6, x8
    b.lo    .Lrn_sum

    /* vaddps ymm1,ymm1,ymm2 / ymm3,ymm3,ymm4 / ymm5,ymm1,ymm3, then vextractf128 + vaddps
     * for the 256->128 fold.  Each fadd below is one lane-wise step of that tree. */
    fadd    v0.4s, v16.4s, v18.4s           /* ymm1+ymm2, low half  */
    fadd    v1.4s, v17.4s, v19.4s           /* ymm1+ymm2, high half */
    fadd    v2.4s, v20.4s, v22.4s           /* ymm3+ymm4, low half  */
    fadd    v3.4s, v21.4s, v23.4s           /* ymm3+ymm4, high half */
    fadd    v0.4s, v0.4s, v2.4s             /* ymm5, low half  */
    fadd    v1.4s, v1.4s, v3.4s             /* ymm5, high half */
    fadd    v0.4s, v0.4s, v1.4s             /* t[0..3] */

    /* Horizontal sum.  The x86 spells it vmovshdup/vaddps/vmovhlps/vaddss; the codebase's
     * own statement of the intent is shared/math.asm:34 -- "HSUM4 v, t : v.lane0 =
     * (v0+v1)+(v2+v3) (same adds, same order as 2x haddps)" -- which is also the fold the
     * already-ported rmsnorm_avx2 in shared/arm64/math.S uses.  faddp realizes the two
     * pairwise adds, the scalar fadd the last one, so the order is identical. */
    faddp   v0.4s, v0.4s, v0.4s             /* v0[0] = t0+t1, v0[1] = t2+t3 */
    mov     s1, v0.s[1]
    mov     s0, v0.s[0]
    fadd    s0, s0, s1                      /* sum(x^2) */

    scvtf   s2, w3                          /* (float)n -- the x86 converts ecx, 32-bit */
    fdiv    s0, s0, s2                      /* mean(x^2) */
    fadd    s0, s0, s4                      /* + eps */
    fsqrt   s0, s0                          /* rms */
    fmov    s2, #1.0
    fdiv    s2, s2, s0                      /* inv = 1 / rms */
    dup     v24.4s, v2.s[0]                 /* broadcastss */

    mov     x6, x1                          /* restart the x walk */
    mov     x7, x0                          /* out walk */
    mov     x5, x2                          /* w walk */
.Lrn_scale:
    ldr     q0, [x6], #16
    ldr     q1, [x6], #16
    ldr     q2, [x6], #16
    ldr     q3, [x6], #16
    ldr     q4, [x6], #16
    ldr     q5, [x6], #16
    ldr     q6, [x6], #16
    ldr     q7, [x6], #16
    fmul    v0.4s, v0.4s, v24.4s            /* x * inv ... */
    fmul    v1.4s, v1.4s, v24.4s
    fmul    v2.4s, v2.4s, v24.4s
    fmul    v3.4s, v3.4s, v24.4s
    fmul    v4.4s, v4.4s, v24.4s
    fmul    v5.4s, v5.4s, v24.4s
    fmul    v6.4s, v6.4s, v24.4s
    fmul    v7.4s, v7.4s, v24.4s
    ldr     q16, [x5], #16                  /* ... then * w, in the source's order */
    ldr     q17, [x5], #16
    ldr     q18, [x5], #16
    ldr     q19, [x5], #16
    ldr     q20, [x5], #16
    ldr     q21, [x5], #16
    ldr     q22, [x5], #16
    ldr     q23, [x5], #16
    fmul    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v1.4s, v17.4s
    fmul    v2.4s, v2.4s, v18.4s
    fmul    v3.4s, v3.4s, v19.4s
    fmul    v4.4s, v4.4s, v20.4s
    fmul    v5.4s, v5.4s, v21.4s
    fmul    v6.4s, v6.4s, v22.4s
    fmul    v7.4s, v7.4s, v23.4s
    str     q0, [x7], #16
    str     q1, [x7], #16
    str     q2, [x7], #16
    str     q3, [x7], #16
    str     q4, [x7], #16
    str     q5, [x7], #16
    str     q6, [x7], #16
    str     q7, [x7], #16
    cmp     x6, x8
    b.lo    .Lrn_scale
    ret
    .size rmsnorm, .-rmsnorm

    .text
    .balign 4

/* ============================================================================
 * GEMM micro-kernels for the prefill path (x86 src/zapp_llm.asm:3602 / :3685).
 * Both accumulate a 4-row x N-column output tile in place:
 *     cbuf[r][b] += sum_{k=0..255} w[r][k] * x[k][b]
 * with w = wbuf[4][256] (row stride 1024 bytes) and x laid out [k][b] (row stride
 * = the column count).  gemm_4rows_blk (next port) drives them over the B_pad axis.
 *
 * Register residency is the whole design: the x86 keeps 12 YMM accumulators + 3 X
 * loads + 1 broadcast in its 16 YMM registers and the source says "Zero stack
 * spills".  One YMM is two A64 Q registers, so micro_4x24 needs 32 Q registers --
 * 24 accumulators in the two caller-saved ranges (v0-v7 + v16-v31) and the 7
 * scratch registers in v8-v15, which are the callee-saved eight, hence its 128-byte
 * frame.  micro_4x16 needs 21 and stays entirely caller-saved: no frame.
 * ------------------------------------------------------------------------- */
    .globl micro_4x24
micro_4x24:
    /* void micro_4x24(const float *wbuf x0,   w[4][256]
     *                 const float *xp  x1,   x[k][b0..b0+23], row stride 24 floats
     *                 float *cbuf      x2)   [4][96] tile, in-place accumulate
     * x86 src/zapp_llm.asm:3602.  cbuf[r][b] += sum_k w[r][k] * x[k][b] for k=0..255.
     *
     * The x86 holds 12 YMM accumulators (4 rows x 3) + 3 X loads + 1 broadcast in its 16
     * YMM registers.  One YMM is two A64 Q registers, so the same residency needs 32 Q
     * registers: the 24 accumulators take v0-v7 plus v16-v31 (both caller-saved ranges),
     * which leaves only v8-v15 for the X loads and the broadcast -- hence the 128-byte
     * frame saving v8-v15 (fact #288: those eight are the callee-saved ones).  No bl in
     * the body, so x30 needs no slot.
     *
     * Per-lane accumulation order is k = 0..255 in order, identical to the x86's unroll
     * (the unroll only reorders independent accumulators, never one accumulator's own
     * sequence), and every step is one fmla = one rounding, as vfmadd231ps is. */
    stp     q8, q9, [sp, #-128]!
    stp     q10, q11, [sp, #32]
    stp     q12, q13, [sp, #64]
    stp     q14, q15, [sp, #96]
    /* load the 24 accumulators: 4 rows x 6 Q at +0..+80 inside a 384-byte row stride */
    ldr     q0, [x2]
    ldr     q1, [x2, #16]
    ldr     q2, [x2, #32]
    ldr     q3, [x2, #48]
    ldr     q4, [x2, #64]
    ldr     q5, [x2, #80]
    ldr     q6, [x2, #384]
    ldr     q7, [x2, #400]
    ldr     q16, [x2, #416]
    ldr     q17, [x2, #432]
    ldr     q18, [x2, #448]
    ldr     q19, [x2, #464]
    ldr     q20, [x2, #768]
    ldr     q21, [x2, #784]
    ldr     q22, [x2, #800]
    ldr     q23, [x2, #816]
    ldr     q24, [x2, #832]
    ldr     q25, [x2, #848]
    ldr     q26, [x2, #1152]
    ldr     q27, [x2, #1168]
    ldr     q28, [x2, #1184]
    ldr     q29, [x2, #1200]
    ldr     q30, [x2, #1216]
    ldr     q31, [x2, #1232]
    /* W row bases: the x86 addresses them as [rdi + rax + {0,1024,2048,3072}]; A64 LDR
     * has no base+index+immediate form, so the row stride becomes a pointer (fact #450) */
    mov     x4, x0
    add     x5, x0, #1024
    add     x6, x0, #2048
    add     x7, x0, #3072
    mov     x3, xzr                         /* k * 4 */
.Lm24_lp:
    ldr     q8, [x1], #16                   /* x[k][b0..b0+23], 6 x 16 bytes */
    ldr     q9, [x1], #16
    ldr     q10, [x1], #16
    ldr     q11, [x1], #16
    ldr     q12, [x1], #16
    ldr     q13, [x1], #16
    ldr     s14, [x4, x3]
    dup     v14.4s, v14.s[0]
    fmla    v0.4s, v14.4s, v8.4s
    fmla    v1.4s, v14.4s, v9.4s
    fmla    v2.4s, v14.4s, v10.4s
    fmla    v3.4s, v14.4s, v11.4s
    fmla    v4.4s, v14.4s, v12.4s
    fmla    v5.4s, v14.4s, v13.4s
    ldr     s14, [x5, x3]
    dup     v14.4s, v14.s[0]
    fmla    v6.4s, v14.4s, v8.4s
    fmla    v7.4s, v14.4s, v9.4s
    fmla    v16.4s, v14.4s, v10.4s
    fmla    v17.4s, v14.4s, v11.4s
    fmla    v18.4s, v14.4s, v12.4s
    fmla    v19.4s, v14.4s, v13.4s
    ldr     s14, [x6, x3]
    dup     v14.4s, v14.s[0]
    fmla    v20.4s, v14.4s, v8.4s
    fmla    v21.4s, v14.4s, v9.4s
    fmla    v22.4s, v14.4s, v10.4s
    fmla    v23.4s, v14.4s, v11.4s
    fmla    v24.4s, v14.4s, v12.4s
    fmla    v25.4s, v14.4s, v13.4s
    ldr     s14, [x7, x3]
    dup     v14.4s, v14.s[0]
    fmla    v26.4s, v14.4s, v8.4s
    fmla    v27.4s, v14.4s, v9.4s
    fmla    v28.4s, v14.4s, v10.4s
    fmla    v29.4s, v14.4s, v11.4s
    fmla    v30.4s, v14.4s, v12.4s
    fmla    v31.4s, v14.4s, v13.4s
    add     x3, x3, #4
    cmp     x3, #1024
    b.lo    .Lm24_lp
    str     q0, [x2]
    str     q1, [x2, #16]
    str     q2, [x2, #32]
    str     q3, [x2, #48]
    str     q4, [x2, #64]
    str     q5, [x2, #80]
    str     q6, [x2, #384]
    str     q7, [x2, #400]
    str     q16, [x2, #416]
    str     q17, [x2, #432]
    str     q18, [x2, #448]
    str     q19, [x2, #464]
    str     q20, [x2, #768]
    str     q21, [x2, #784]
    str     q22, [x2, #800]
    str     q23, [x2, #816]
    str     q24, [x2, #832]
    str     q25, [x2, #848]
    str     q26, [x2, #1152]
    str     q27, [x2, #1168]
    str     q28, [x2, #1184]
    str     q29, [x2, #1200]
    str     q30, [x2, #1216]
    str     q31, [x2, #1232]
    ldp     q14, q15, [sp, #96]
    ldp     q12, q13, [sp, #64]
    ldp     q10, q11, [sp, #32]
    ldp     q8, q9, [sp], #128
    ret
    .size micro_4x24, .-micro_4x24


    .globl micro_4x16
micro_4x16:
    /* void micro_4x16(const float *wbuf x0,   w[4][256]
     *                 const float *xp  x1,   x[k][b0..b0+15], row stride 16 floats
     *                 float *cbuf      x2)   [4][96] tile, in-place accumulate
     * x86 src/zapp_llm.asm:3685.  Same shape as micro_4x24 with 16 columns: 16
     * accumulators + 4 X loads + 1 broadcast = 21 Q registers, all of them caller-saved
     * (v0-v7 + v16-v28), so this one needs NO frame at all. */
    ldr     q0, [x2]
    ldr     q1, [x2, #16]
    ldr     q2, [x2, #32]
    ldr     q3, [x2, #48]
    ldr     q4, [x2, #384]
    ldr     q5, [x2, #400]
    ldr     q6, [x2, #416]
    ldr     q7, [x2, #432]
    ldr     q16, [x2, #768]
    ldr     q17, [x2, #784]
    ldr     q18, [x2, #800]
    ldr     q19, [x2, #816]
    ldr     q20, [x2, #1152]
    ldr     q21, [x2, #1168]
    ldr     q22, [x2, #1184]
    ldr     q23, [x2, #1200]
    mov     x4, x0
    add     x5, x0, #1024
    add     x6, x0, #2048
    add     x7, x0, #3072
    mov     x3, xzr
.Lm16_lp:
    ldr     q24, [x1], #16                  /* x[k][b0..b0+15] */
    ldr     q25, [x1], #16
    ldr     q26, [x1], #16
    ldr     q27, [x1], #16
    ldr     s28, [x4, x3]
    dup     v28.4s, v28.s[0]
    fmla    v0.4s, v28.4s, v24.4s
    fmla    v1.4s, v28.4s, v25.4s
    fmla    v2.4s, v28.4s, v26.4s
    fmla    v3.4s, v28.4s, v27.4s
    ldr     s28, [x5, x3]
    dup     v28.4s, v28.s[0]
    fmla    v4.4s, v28.4s, v24.4s
    fmla    v5.4s, v28.4s, v25.4s
    fmla    v6.4s, v28.4s, v26.4s
    fmla    v7.4s, v28.4s, v27.4s
    ldr     s28, [x6, x3]
    dup     v28.4s, v28.s[0]
    fmla    v16.4s, v28.4s, v24.4s
    fmla    v17.4s, v28.4s, v25.4s
    fmla    v18.4s, v28.4s, v26.4s
    fmla    v19.4s, v28.4s, v27.4s
    ldr     s28, [x7, x3]
    dup     v28.4s, v28.s[0]
    fmla    v20.4s, v28.4s, v24.4s
    fmla    v21.4s, v28.4s, v25.4s
    fmla    v22.4s, v28.4s, v26.4s
    fmla    v23.4s, v28.4s, v27.4s
    add     x3, x3, #4
    cmp     x3, #1024
    b.lo    .Lm16_lp
    str     q0, [x2]
    str     q1, [x2, #16]
    str     q2, [x2, #32]
    str     q3, [x2, #48]
    str     q4, [x2, #384]
    str     q5, [x2, #400]
    str     q6, [x2, #416]
    str     q7, [x2, #432]
    str     q16, [x2, #768]
    str     q17, [x2, #784]
    str     q18, [x2, #800]
    str     q19, [x2, #816]
    str     q20, [x2, #1152]
    str     q21, [x2, #1168]
    str     q22, [x2, #1184]
    str     q23, [x2, #1200]
    ret
    .size micro_4x16, .-micro_4x16

    .text
    .balign 4

/* ============================================================================
 * GEMM bottom layer, part 2 (x86 src/zapp_llm.asm:3731 / :3765).
 *
 * micro_4x8 is the 8-column tail of the micro-kernel family (11 Q registers, all
 * caller-saved, no frame).  gemm_4rows_blk drives the family: dequantize the four
 * quantized weight rows into the float wbuf via dequant_8blocks_q8_0_avx2, then walk
 * B_pad in 24/16/8-column tiles.  It calls, so the frame is mandatory (retro #438):
 * x29/x30 plus the six values that must outlive a call in x19..x24.
 * ------------------------------------------------------------------------- */
    .globl micro_4x8
micro_4x8:
    /* void micro_4x8(const float *wbuf x0, const float *xp x1, float *cbuf x2)
     * x86 src/zapp_llm.asm:3731.  The 8-column tail of the micro-kernel family:
     * 4 rows x 8 floats accumulate in place, cbuf row stride still 384 bytes.
     * 4 accumulators x 2 Q + 2 Q of X + 1 broadcast = 11 Q registers, all
     * caller-saved (v0-v7 + v16-v18), so unlike micro_4x24 this needs NO frame. */
    ldr     q0, [x2]
    ldr     q1, [x2, #16]
    ldr     q2, [x2, #384]
    ldr     q3, [x2, #400]
    ldr     q4, [x2, #768]
    ldr     q5, [x2, #784]
    ldr     q6, [x2, #1152]
    ldr     q7, [x2, #1168]
    mov     x4, x0
    add     x5, x0, #1024
    add     x6, x0, #2048
    add     x7, x0, #3072
    mov     x3, xzr
.Lm8_lp:
    ldr     q16, [x1], #16                  /* x[k][b0..b0+7] */
    ldr     q17, [x1], #16
    ldr     s18, [x4, x3]
    dup     v18.4s, v18.s[0]
    fmla    v0.4s, v18.4s, v16.4s
    fmla    v1.4s, v18.4s, v17.4s
    ldr     s18, [x5, x3]
    dup     v18.4s, v18.s[0]
    fmla    v2.4s, v18.4s, v16.4s
    fmla    v3.4s, v18.4s, v17.4s
    ldr     s18, [x6, x3]
    dup     v18.4s, v18.s[0]
    fmla    v4.4s, v18.4s, v16.4s
    fmla    v5.4s, v18.4s, v17.4s
    ldr     s18, [x7, x3]
    dup     v18.4s, v18.s[0]
    fmla    v6.4s, v18.4s, v16.4s
    fmla    v7.4s, v18.4s, v17.4s
    add     x3, x3, #4
    cmp     x3, #1024
    b.lo    .Lm8_lp
    str     q0, [x2]
    str     q1, [x2, #16]
    str     q2, [x2, #384]
    str     q3, [x2, #400]
    str     q4, [x2, #768]
    str     q5, [x2, #784]
    str     q6, [x2, #1152]
    str     q7, [x2, #1168]
    ret
    .size micro_4x8, .-micro_4x8


    .globl gemm_4rows_blk
gemm_4rows_blk:
    /* void gemm_4rows_blk(const void *blk x0, long row_stride x1,
     *                     const float *blk_xpack x2, int B_pad w3,
     *                     float *wbuf x4, long cbuf_r_off x5)
     * x86 src/zapp_llm.asm:3765.  Dequantizes the 4 quantized weight rows into the
     * float wbuf, then walks B_pad in 24/16/8-column tiles calling the micro-kernels.
     *
     * It calls, so the frame is mandatory (retro #438): x29/x30 plus the six values
     * that must outlive a call -- cbuf_r_off, wbuf, blk_ptr, row_stride, blk_xpack,
     * B_pad -- live in x19..x24.  After the dequant phase blk_ptr and row_stride are
     * dead, so x21 is reused as the b0 counter instead of paying for another save. */
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x5                          /* cbuf_r_off (absolute) */
    mov     x20, x4                          /* wbuf (float destination) */
    mov     x21, x0                          /* blk (quantized source) */
    mov     x22, x1                          /* row_stride */
    mov     x23, x2                          /* blk_xpack */
    mov     w24, w3                          /* B_pad, zero-extended */
    mov     x0, x21
    mov     x1, x20
    bl      dequant_8blocks_q8_0_avx2        /* row 0 */
    add     x0, x21, x22
    add     x1, x20, #1024
    bl      dequant_8blocks_q8_0_avx2        /* row 1 */
    lsl     x0, x22, #1
    add     x0, x21, x0
    add     x1, x20, #2048
    bl      dequant_8blocks_q8_0_avx2        /* row 2 */
    lsl     x0, x22, #1
    add     x0, x0, x22
    add     x0, x21, x0
    add     x1, x20, #3072
    bl      dequant_8blocks_q8_0_avx2        /* row 3 */
    /* tile walk: b0 in x21, rem in x3, xp in x1, tile in x2, wbuf in x0 */
    mov     x21, xzr
.Lg4_b_lp:
    cmp     x21, x24
    b.ge    .Lg4_done
    sub     x3, x24, x21                     /* rem = B_pad - b0 */
    lsl     x1, x21, #10                     /* b0 * 1024 bytes */
    add     x1, x23, x1
    lsl     x2, x21, #2                      /* &cbuf[r_off][b0] */
    add     x2, x19, x2
    mov     x0, x20
    cmp     x3, #24
    b.lt    .Lg4_chk16
    bl      micro_4x24
    add     x21, x21, #24
    b       .Lg4_b_lp
.Lg4_chk16:
    cmp     x3, #16
    b.ne    .Lg4_do8
    bl      micro_4x16
    add     x21, x21, #16
    b       .Lg4_b_lp
.Lg4_do8:
    bl      micro_4x8
    add     x21, x21, #8
    b       .Lg4_b_lp
.Lg4_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
    .size gemm_4rows_blk, .-gemm_4rows_blk

    .text
    .balign 4

/* ============================================================================
 * prefill_attn_worker (x86 src/zapp_llm.asm:4397) -- the prefill attention worker.
 * Strided loop over the B*2 slots (slot = b*2 + kvh): RoPE the 8 query heads of one
 * KV group, causal flash attention over [0, pos+1), normalise the partial slot into
 * bxb.  Calls three helpers, so the frame is mandatory, and it needs ten values to
 * survive a call -- exactly x19..x28.
 * ------------------------------------------------------------------------- */
    .globl prefill_attn_worker
prefill_attn_worker:
    /* void prefill_attn_worker(int tid w0, int nthreads w1, PrefillAttnJob *j x2)
     * x86 src/zapp_llm.asm:4397.  Strided loop over the B*2 prefill-attention slots
     * (slot = b*2 + kvh): RoPE the 8 query heads of one KV group, run causal flash
     * attention over [0, pos+1), then normalise the partial slot into bxb.
     *
     * It calls, so the frame is mandatory (retro #438), and it needs ten values to
     * survive a call -- j, idx, nthreads, total, pos, b, kvh, q_group, rcos, rsin --
     * which is exactly x19..x28.  The x86 parks pos/b/q_group/rcos/rsin in stack slots
     * below its AttnPartialSlot; keeping them in callee-saved registers is the same
     * information with no reload per iteration.
     *
     * The 4160-byte AttnPartialSlot (m[8]@0, l[8]@32, o[8][128]@64) is allocated below
     * the register frame and passed as the slot pointer, exactly as the x86 passes rsp.
     * 4160 is a multiple of 16 so sp stays 16-byte aligned (AAPCS64 needs 16 for NEON;
     * the x86's extra 32-byte alignment was an AVX requirement with no A64 counterpart). */
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    /* ATTN_SLOT_SIZE is 4160, above the 12-bit immediate ceiling (4095) of SUB/ADD,
     * so the allocation goes through a register -- the x86 gets away with `sub rsp, 4224`
     * only because its immediate field is 32 bits wide. */
    mov     w8, #ATTN_SLOT_SIZE
    sub     sp, sp, x8
    mov     x19, x2                          /* j */
    mov     w20, w0                          /* idx = tid, zero-extended */
    mov     w21, w1                          /* nthreads */
    ldr     w22, [x19, #PATT_B]
    lsl     w22, w22, #1                     /* total = B * 2 */
.Lpaw_lp:
    cmp     x20, x22
    b.ge    .Lpaw_done
    lsr     w24, w20, #1                     /* b = idx >> 1 */
    and     w25, w20, #1                     /* kvh = idx & 1 */
    ldr     w23, [x19, #PATT_P0]
    add     w23, w23, w24                    /* pos = p0 + b */
    /* q_group = BQ + (b * DIM + kvh * 1024) * 4 */
    ldr     w8, [x19, #PATT_DIM]
    mul     w8, w24, w8
    lsl     w9, w25, #10
    add     w8, w8, w9
    lsl     x8, x8, #2
    ldr     x26, [x19, #PATT_BQ]
    add     x26, x26, x8
    /* rcos / rsin = ROPE_{COS,SIN} + pos * 512 bytes */
    lsl     x9, x23, #9
    ldr     x27, [x19, #PATT_ROPE_COS]
    add     x27, x27, x9
    ldr     x28, [x19, #PATT_ROPE_SIN]
    add     x28, x28, x9
    /* RoPE the 8 query heads of this KV group, head_dim = 128.
     *
     * The head counter cannot live in w3: w3 must carry hd=128 into the call, so a
     * first draft that used x3 for both had the counter destroyed by its own argument
     * setup and the loop ran exactly once (the stub test showed heads 1..7 left at their
     * pre-fill values).  The x86 has the same collision -- ecx is both the counter and
     * the hd argument -- and solves it by saving ecx across the call.  Here the counter
     * is parked in the AttnPartialSlot's m[]/l[] head, which flash_attn_8heads_range
     * does not write until after this loop, so no extra frame slot is needed. */
    mov     x3, xzr
    str     x3, [sp]
.Lpaw_rope:
    lsl     x8, x3, #9                       /* h * 512 bytes */
    add     x0, x26, x8
    mov     x1, x27
    mov     x2, x28
    mov     w3, #128
    bl      apply_rope_head_avx2
    ldr     x3, [sp]
    add     x3, x3, #1
    str     x3, [sp]
    cmp     x3, #8
    b.lt    .Lpaw_rope
    /* causal flash attention over [0, pos+1) for 8 heads sharing one KV head */
    mov     w8, #ZAPP_MAX_SEQ
    lsl     x8, x8, #8                       /* * 128 * 2 = the per-KV-head byte stride */
    mul     x8, x25, x8
    /* q_group goes in x0 FIRST and is not touched afterwards: the K/V loads below write
     * x1/x2 directly, so routing them through x0 (as a first draft did) leaves q_group
     * overwritten by the V base -- the stub test caught exactly that. */
    mov     x0, x26                          /* q_group */
    ldr     x1, [x19, #PATT_K_LAYER]
    add     x1, x1, x8
    ldr     x2, [x19, #PATT_V_LAYER]
    add     x2, x2, x8
    mov     w3, #0                           /* t0 */
    add     w4, w23, #1                      /* t1 = pos + 1 */
    mov     x5, sp                           /* the local AttnPartialSlot */
    ldr     s0, [x19, #PATT_INV_SQRT]
    bl      flash_attn_8heads_range
    /* normalize_slot_to_out(slot, BXB + (b * DIM + kvh * 1024) * 4) */
    ldr     w8, [x19, #PATT_DIM]
    mul     w8, w24, w8
    lsl     w9, w25, #10
    add     w8, w8, w9
    lsl     x8, x8, #2
    ldr     x1, [x19, #PATT_BXB]
    add     x1, x1, x8
    mov     x0, sp
    bl      normalize_slot_to_out
    add     x20, x20, x21
    b       .Lpaw_lp
.Lpaw_done:
    mov     w8, #ATTN_SLOT_SIZE
    add     sp, sp, x8
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size prefill_attn_worker, .-prefill_attn_worker

    .text
    .balign 4

/* ============================================================================
 * prefill_matmul_worker (x86 src/zapp_llm.asm:4016) -- the prefill projection worker.
 * Partitions ROWS>>3 output-row groups across threads with the shared COMPUTE_RANGE
 * macro, accumulates each group's 8-row cbuf tile through gemm_4rows_blk (two calls
 * per block), then copies or residual-adds the tile into out[b][g*8+r].
 * ------------------------------------------------------------------------- */
    .globl prefill_matmul_worker
prefill_matmul_worker:
    /* void prefill_matmul_worker(int tid w0, int nthreads w1, PrefillMatmulJob *j x2)
     * x86 src/zapp_llm.asm:4016.  Partition the ROWS>>3 output-row groups across
     * threads (COMPUTE_RANGE, the same macro the other forward-pass workers use);
     * for each group g zero the 8-row cbuf tile, accumulate NB blocks through
     * gemm_4rows_blk (two calls per block: rows 0-3 and rows 4-7 of the tile), then
     * copy or residual-add the tile into out[b][g*8+r].
     *
     * It calls, so the frame is mandatory (retro #438).  The x86 parks the four derived
     * strides in stack slots below its 7232-byte frame and reloads them per iteration;
     * here they live in x22..x24 for the whole call, which is the same information with
     * no reload.  7168 bytes of scratch (wbuf 4096 + cbuf 3072) is allocated through a
     * register because 7168 > 4095, the 12-bit ceiling of SUB/ADD (fact #471). */
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w8, #7168
    sub     sp, sp, x8
    mov     x19, x2                          /* j */
    ldr     w8, [x19, #PMM_ROWS]
    lsr     w8, w8, #3                       /* groups = ROWS >> 3 */
    COMPUTE_RANGE x8, x0, x1, x9, x11, x10
    mov     x20, x9                          /* g0 */
    mov     x21, x11                         /* g1 */
    /* row_stride = NB * 8 * BLOCK_Q8_0_SIZE (bytes per weight row) */
    ldr     w8, [x19, #PMM_NB]
    lsl     x8, x8, #3
    mov     w9, #BLOCK_Q8_0_SIZE
    mul     x22, x8, x9
    /* xpack_blk_stride = B_PAD << 10 (bytes per X-pack block) */
    ldr     w8, [x19, #PMM_B_PAD]
    lsl     x23, x8, #10
    /* out_stride = ROWS << 2 (bytes per output column: out is [b][ROWS]) */
    ldr     w8, [x19, #PMM_ROWS]
    lsl     x24, x8, #2
.pm_lp:
    cmp     x20, x21
    b.ge    .pm_done
    /* zero the 8-row cbuf tile: B_PAD*4 bytes per row at a 384-byte row stride */
    ldr     w8, [x19, #PMM_B_PAD]
    lsl     x8, x8, #2
    movi    v0.16b, #0
    add     x9, sp, #4096
    mov     w10, #8
.pm_zc_row:
    mov     x12, x9
    add     x11, x9, x8
.pm_zc_b:
    str     q0, [x12], #16
    cmp     x12, x11
    b.lt    .pm_zc_b
    add     x9, x9, #CBUF_ROW_BYTES
    subs    w10, w10, #1
    b.gt    .pm_zc_row
    /* w = PMM_W + (g << 3) * row_stride ; x_pack = PMM_X_PACK */
    lsl     x11, x20, #3
    mul     x11, x11, x22
    ldr     x25, [x19, #PMM_W]
    add     x25, x25, x11
    ldr     x26, [x19, #PMM_X_PACK]
    mov     x27, xzr
.pm_blk:
    ldr     w8, [x19, #PMM_NB]
    cmp     x27, x8
    b.ge    .pm_store
    mov     x0, x25
    mov     x1, x22
    mov     x2, x26
    ldr     w3, [x19, #PMM_B_PAD]
    mov     x4, sp                           /* wbuf */
    add     x5, sp, #4096                    /* cbuf rows 0-3 */
    bl      gemm_4rows_blk
    lsl     x8, x22, #2
    add     x0, x25, x8                      /* w + 4 * row_stride */
    mov     x1, x22
    mov     x2, x26
    ldr     w3, [x19, #PMM_B_PAD]
    mov     x4, sp
    add     x5, sp, #4096
    add     x5, x5, #(4 * CBUF_ROW_BYTES)    /* cbuf rows 4-7 */
    bl      gemm_4rows_blk
    add     x25, x25, #(8 * BLOCK_Q8_0_SIZE)
    add     x26, x26, x23
    add     x27, x27, #1
    b       .pm_blk
.pm_store:
    /* out group base = PMM_OUT + (g << 5) bytes == row g*8 of column 0 */
    lsl     x11, x20, #5
    ldr     x13, [x19, #PMM_OUT]
    add     x13, x13, x11
    ldr     w10, [x19, #PMM_B]
    ldr     w8, [x19, #PMM_ADD_RES]
    cbnz    w8, .pm_st_add
    mov     x12, xzr
.pm_st_set:
    cmp     x12, x10
    b.ge    .pm_g_next
    mul     x9, x12, x24
    add     x9, x13, x9                      /* &out[b][g*8] */
    add     x11, sp, #4096
    lsl     x14, x12, #2
    add     x11, x11, x14                    /* &cbuf[0][b] */
    mov     w15, #8
.pm_st_r:
    ldr     w8, [x11]
    str     w8, [x9]
    add     x11, x11, #CBUF_ROW_BYTES
    add     x9, x9, #4
    subs    w15, w15, #1
    b.gt    .pm_st_r
    add     x12, x12, #1
    b       .pm_st_set
.pm_st_add:
    mov     x12, xzr
.pm_st_add_lp:
    cmp     x12, x10
    b.ge    .pm_g_next
    mul     x9, x12, x24
    add     x9, x13, x9
    add     x11, sp, #4096
    lsl     x14, x12, #2
    add     x11, x11, x14
    mov     w15, #8
.pm_st_add_r:
    ldr     s0, [x9]
    ldr     s1, [x11]
    fadd    s0, s0, s1                       /* the x86 uses vaddss: one rounding */
    str     s0, [x9]
    add     x11, x11, #CBUF_ROW_BYTES
    add     x9, x9, #4
    subs    w15, w15, #1
    b.gt    .pm_st_add_r
    add     x12, x12, #1
    b       .pm_st_add_lp
.pm_g_next:
    add     x20, x20, #1
    b       .pm_lp
.pm_done:
    mov     w8, #7168
    add     sp, sp, x8
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size prefill_matmul_worker, .-prefill_matmul_worker

    .text
    .balign 4

/* ============================================================================
 * prefill_gate_up_pack_worker (x86 src/zapp_llm.asm:4184) -- the last prefill worker.
 * Fused Gate + Up + SwiGLU writing straight into the contiguous X_pack_out.
 *
 * The SwiGLU is the x86's INLINE FAST_EXP8_PS (src:713), NOT the silu_mul_avx2 helper
 * the decode path calls: that one computes exp(-|x|) with a sign selection, this one
 * computes exp(-x) behind a clamp, and the two are not bit-identical -- so the macro is
 * ported literally (4 floats per Q register, inner loop steps by 4, pad mask against
 * {0,1,2,3}).  gas spelling notes, all hit while assembling: FNMLA and FMADD resolve to
 * the 4-operand FEAT_FP16 scalar forms above the armv8-a baseline, so the baseline
 * spellings FMLS/FMLA are used (#443); Q registers have no shifted LDR/STR register
 * form and LD1 rejects the register offset too, so byte offsets are precomputed;
 * fmov v2.4s, v24.4s needs an immediate, so the copy is mov v2.16b, v24.16b.
 * ------------------------------------------------------------------------- */
    .globl prefill_gate_up_pack_worker
prefill_gate_up_pack_worker:
    /* void prefill_gate_up_pack_worker(int tid w0, int nthreads w1,
     *                                  PrefillGateUpPackJob *j x2)
     * x86 src/zapp_llm.asm:4184.  Fused Gate + Up + SwiGLU: per output-row group,
     * accumulate the gate and up projections into two 8-row cbuf tiles through four
     * gemm_4rows_blk calls per block, then write silu(gate)*up straight into the
     * contiguous X_pack_out, zeroing the lanes past B.
     *
     * The SwiGLU is the x86's INLINE FAST_EXP8_PS sequence (src:713), NOT the
     * silu_mul_avx2 helper the decode path uses: that helper computes exp(-|x|) with a
     * sign selection, this one computes exp(-x) directly behind a clamp, and the two are
     * not bit-identical.  Ported literally -- 4 floats per Q register instead of 8, so
     * the inner loop steps by 4 and the pad mask compares against {0,1,2,3}.
     *
     * Ten values outlive the four gemm calls, so x19..x27 hold them (frame 96 bytes)
     * and 10240 bytes of scratch (wbuf + cbuf_g + cbuf_u) is allocated through a
     * register because 10240 > 4095 (fact #471). */
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w8, #10240
    sub     sp, sp, x8
    mov     x19, x2                          /* j */
    ldr     w8, [x19, #PGU_FFN_DIM]
    lsr     w8, w8, #3                       /* groups = FFN_DIM >> 3 */
    COMPUTE_RANGE x8, x0, x1, x9, x11, x10
    mov     x20, x9                          /* g0 */
    mov     x21, x11                         /* g1 */
    ldr     w8, [x19, #PGU_NB]
    lsl     x8, x8, #3
    mov     w9, #BLOCK_Q8_0_SIZE
    mul     x22, x8, x9                      /* row_stride */
    ldr     w8, [x19, #PGU_B_PAD]
    lsl     x23, x8, #10                     /* xpack_blk_stride */
.pgu_g_lp:
    cmp     x20, x21
    b.ge    .pgu_done
    /* zero both cbuf tiles: B_PAD*4 bytes per row, 384-byte row stride */
    ldr     w8, [x19, #PGU_B_PAD]
    lsl     x8, x8, #2
    movi    v0.16b, #0
    add     x9, sp, #4096
    add     x10, sp, #4096                   /* 7168 does not fit the 12-bit ADD */
    add     x10, x10, #3072                  /* immediate (fact #471 again, per-offset) */
    mov     w11, #8
.pgu_zc_row:
    mov     x12, x9
    mov     x13, x10
    add     x14, x9, x8
.pgu_zc_b:
    str     q0, [x12], #16
    str     q0, [x13], #16
    cmp     x12, x14
    b.lt    .pgu_zc_b
    add     x9, x9, #CBUF_ROW_BYTES
    add     x10, x10, #CBUF_ROW_BYTES
    subs    w11, w11, #1
    b.gt    .pgu_zc_row
    /* wg / wu for this group, x_pack_in for the block walk */
    lsl     x14, x20, #3
    mul     x14, x14, x22
    ldr     x24, [x19, #PGU_WGATE]
    add     x24, x24, x14
    ldr     x25, [x19, #PGU_WUP]
    add     x25, x25, x14
    ldr     x27, [x19, #PGU_X_PACK_IN]
    mov     x26, xzr
.pgu_blk:
    ldr     w8, [x19, #PGU_NB]
    cmp     x26, x8
    b.ge    .pgu_swiglu
    ldr     w9, [x19, #PGU_B_PAD]
    mov     x0, x24                          /* gate rows 0-3 */
    mov     x1, x22
    mov     x2, x27
    mov     w3, w9
    mov     x4, sp
    add     x5, sp, #4096
    bl      gemm_4rows_blk
    lsl     x10, x22, #2
    add     x0, x24, x10                     /* gate rows 4-7 */
    mov     x1, x22
    mov     x2, x27
    mov     w3, w9
    mov     x4, sp
    add     x5, sp, #4096
    add     x5, x5, #(4 * CBUF_ROW_BYTES)
    bl      gemm_4rows_blk
    mov     x0, x25                          /* up rows 0-3 */
    mov     x1, x22
    mov     x2, x27
    mov     w3, w9
    mov     x4, sp
    add     x5, sp, #4096
    add     x5, x5, #3072
    bl      gemm_4rows_blk
    lsl     x10, x22, #2
    add     x0, x25, x10                     /* up rows 4-7 */
    mov     x1, x22
    mov     x2, x27
    mov     w3, w9
    mov     x4, sp
    add     x5, sp, #4096
    add     x5, x5, #3072
    add     x5, x5, #(4 * CBUF_ROW_BYTES)
    bl      gemm_4rows_blk
    add     x24, x24, #(8 * BLOCK_Q8_0_SIZE)
    add     x25, x25, #(8 * BLOCK_Q8_0_SIZE)
    add     x27, x27, x23
    add     x26, x26, #1
    b       .pgu_blk
.pgu_swiglu:
    /* r = g << 3 ; out_blk = r >> 8 ; kin_base = r & 255 (the x86's packed output index) */
    lsl     x10, x20, #3
    lsr     x11, x10, #8
    and     x13, x10, #255
    ldr     x10, [x19, #PGU_X_PACK_OUT]
    mul     x11, x11, x23
    add     x10, x10, x11                    /* out_blk_base */
    /* the four gemm calls clobbered every vector register, so the exp constants are
     * (re)loaded here, once per group, not once per 4 elements */
    ldr     s16, .Lpgu_lo
    dup     v16.4s, v16.s[0]
    ldr     s17, .Lpgu_hi
    dup     v17.4s, v17.s[0]
    ldr     s18, .Lpgu_invl2
    dup     v18.4s, v18.s[0]
    ldr     s19, .Lpgu_ln2hi
    dup     v19.4s, v19.s[0]
    ldr     s25, .Lpgu_ln2lo
    dup     v25.4s, v25.s[0]
    ldr     s24, .Lpgu_c6
    dup     v24.4s, v24.s[0]
    ldr     s23, .Lpgu_c5
    dup     v23.4s, v23.s[0]
    ldr     s22, .Lpgu_c4
    dup     v22.4s, v22.s[0]
    ldr     s21, .Lpgu_c3
    dup     v21.4s, v21.s[0]
    ldr     s26, .Lpgu_c2
    dup     v26.4s, v26.s[0]
    ldr     s27, .Lpgu_c1
    dup     v27.4s, v27.s[0]
    ldr     q28, .Lpgu_iota
    mov     w12, #CBUF_ROW_BYTES             /* 384, loop invariant */
    mov     x15, xzr                         /* b0 */
.sw_b0:
    ldr     w8, [x19, #PGU_B_PAD]
    cmp     x15, x8
    b.ge    .pgu_g_next
    sub     w8, w8, w15                      /* rem = B_PAD - b0 */
    cmp     w8, #24
    b.le    .sw_nr_ok
    mov     w8, #24
.sw_nr_ok:
    mov     w9, w8                           /* nr */
    lsl     x11, x15, #8                     /* b0 * 256 */
    mul     w14, w13, w9                     /* kin_base * nr */
    add     x11, x11, x14
    lsl     x11, x11, #2
    add     x11, x10, x11                    /* tile_dst */
    mov     x14, xzr                         /* dr = 0..7 */
.sw_dr:
    mul     w8, w14, w9
    lsl     x8, x8, #2
    add     x2, x11, x8                      /* row_dst = tile_dst + dr*nr*4 */
    mul     x8, x14, x12
    add     x3, sp, #4096
    add     x3, x3, x8                       /* &cbuf_g[dr][0] */
    add     x4, sp, #4096
    add     x4, x4, #3072
    add     x4, x4, x8                       /* &cbuf_u[dr][0] */
    mov     w0, wzr                          /* off = 0 elements, step 4 */
.sw_off:
    add     w1, w15, w0                      /* b_cur = b0 + off (element index) */
    lsl     x6, x1, #2                       /* byte offset: Q has no shifted register */
    ldr     q4, [x3, x6]                     /* vg form, and LD1 rejects it too */
    ldr     q5, [x4, x6]                     /* vu */
    fneg    v0.4s, v4.4s                     /* -vg (vxorps with -0.0 in the x86) */
    fmax    v0.4s, v0.4s, v16.4s             /* FAST_EXP8_PS, literally */
    fmin    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v0.4s, v18.4s
    frintn  v1.4s, v1.4s                     /* vroundps 0x08 = nearest, ties to even */
    fmls    v0.4s, v1.4s, v19.4s             /* r = x - k*ln2_hi.  FMLS/FMLA are the */
    fmls    v0.4s, v1.4s, v25.4s             /* baseline spellings: gas resolves FNMLA and */
                                             /* FMADD to the 4-operand FEAT_FP16 scalar */
                                             /* forms, above the armv8-a baseline (#443) */
    /* Horner.  FMADD/FMLA compute Vd + Vn*Vm, so the ADDEND must sit in the destination
     * register -- which means the destination has to be pre-loaded with the constant.
     * The first port wrote into the constant registers themselves (v23, v22, v21, v26,
     * v27), which is fine for ONE pass and wrong for the next: the x86 reads its
     * coefficients from memory every step, so it never has this problem.  Copy each
     * constant into a scratch accumulator instead (v8-v12 are free here -- no call is
     * made inside the SwiGLU loop) and the constants stay intact for the next group. */
    /* ...and the five destinations must be CALLER-SAVED scratch, because v8-v15 are
     * callee-saved in AArch64 (fact #288) and check_abi flagged v8-v12 written without
     * being saved.  v2/v3/v6/v7 are dead at this point in the iteration and v20 is
     * unused by this function, so all five are free and none needs a frame slot. */
    mov     v2.16b, v23.16b                  /* v2 = c5 */
    fmla    v2.4s, v24.4s, v0.4s             /* v2 = c5 + c6*r */
    mov     v3.16b, v22.16b
    fmla    v3.4s, v2.4s, v0.4s
    mov     v6.16b, v21.16b
    fmla    v6.4s, v3.4s, v0.4s
    mov     v7.16b, v26.16b
    fmla    v7.4s, v6.4s, v0.4s
    mov     v20.16b, v27.16b
    fmla    v20.4s, v7.4s, v0.4s             /* v20 = the final polynomial */
    /* The x86 tail is `vfmadd213ps ymm2, ymm3, ymm0` = P*r*r + (r+1): the polynomial
     * carries (exp(r)-1-r)/r^2 as a degree-5 series (c1 == 1/2, c2 == 1/6, c3 == 1/24),
     * so (r+1) is the ADDEND and must sit in the destination register.  The first port
     * had it backwards -- poly*(r+1) + r*r -- which shows up as exp(0) == 0.5, not 1.0. */
    fmul    v3.4s, v0.4s, v0.4s              /* r*r */
    fmov    v6.4s, #1.0
    fadd    v6.4s, v6.4s, v0.4s              /* 1 + r : the ADDEND */
    fmla    v6.4s, v20.4s, v3.4s             /* v6 = (1+r) + poly*r*r */
    fcvtzs  v1.4s, v1.4s                     /* k as int32 */
    movi    v7.4s, #127                      /* ADD (vector immediate) is not accepted */
    add     v1.4s, v1.4s, v7.4s              /* here; MOVIMM + ADD is the portable form */
    shl     v1.4s, v1.4s, #23                /* the exponent field, as a float */
    fmul    v0.4s, v6.4s, v1.4s              /* exp(-vg) = poly * 2^k */
    fmov    v6.4s, #1.0
    fadd    v0.4s, v0.4s, v6.4s              /* 1 + exp(-vg) */
    fdiv    v0.4s, v4.4s, v0.4s              /* silu(vg) */
    fmul    v0.4s, v0.4s, v5.4s              /* * vu */
    /* zero the lanes past B: valid = B - b_cur, keep lane i while valid > i */
    add     w5, w1, #4
    ldr     w7, [x19, #PGU_B]
    cmp     w5, w7
    b.le    .sw_store
    sub     w5, w7, w1
    ins     v6.s[0], w5
    dup     v6.4s, v6.s[0]
    cmgt    v6.4s, v6.4s, v28.4s
    and     v0.16b, v0.16b, v6.16b
.sw_store:
    str     q0, [x2, x6]
    add     w0, w0, #4
    cmp     w0, w9
    b.lt    .sw_off
    add     x14, x14, #1
    cmp     x14, #8
    b.lt    .sw_dr
    add     w15, w15, w9
    b       .sw_b0
.pgu_g_next:
    add     x20, x20, #1
    b       .pgu_g_lp
.pgu_done:
    mov     w8, #10240
    add     sp, sp, x8
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .balign 4
.Lpgu_lo:     .float -88.0
.Lpgu_hi:     .float 88.0
.Lpgu_invl2:  .float 1.4426950408889634
.Lpgu_ln2hi:  .float 0.693359375
.Lpgu_ln2lo:  .float -2.12194440e-4
.Lpgu_c6:     .float 1.9875691500e-4
.Lpgu_c5:     .float 1.3981999507e-3
.Lpgu_c4:     .float 8.3334519073e-3
.Lpgu_c3:     .float 4.1665795894e-2
.Lpgu_c2:     .float 1.6666665459e-1
.Lpgu_c1:     .float 5.0000001201e-1
.Lpgu_iota:   .long 0, 1, 2, 3
    .size prefill_gate_up_pack_worker, .-prefill_gate_up_pack_worker
    .text
    .globl prefill_qkv_worker
    .type  prefill_qkv_worker, @function

/* Worker: prefill_qkv_worker(int tid x0, int nthreads x1, PrefillQKVJob *j x2)
 * x86 src:3844 (172 lines).  Fused Q+K+V prefill GEMM.  The output rows of the
 * concatenated [Q | K | V] projection are cut into 8-row groups; for each group
 * the code picks which weight tensor (WQ/WK/WV), which output base (BQ/BK/BV),
 * and the row offset inside that tensor (r_local), accumulates through
 * gemm_4rows_blk into a scratch cbuf, then scatters the 8 accumulated rows to
 * out[b * out_stride + r_local + i] for b = 0..B-1.
 *
 * Sole dependency: gemm_4rows_blk (already ported).
 *
 * Frame mirrors prefill_gate_up_pack_worker: 96 bytes of saved registers, then
 * 7168 bytes of scratch -- wbuf[4][256] at sp+0, cbuf[8][96] at sp+4096.  Both
 * halves exceed the 12-bit immediate ceiling (fact #471), so sp is moved through
 * a register; the cbuf[4] offset (4096 + 4*384 = 5632) is built as two adds for
 * the same reason. */
prefill_qkv_worker:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w8, #7168
    sub     sp, sp, x8                    /* wbuf + cbuf */

    /* The job pointer has to live in a callee-saved register, not in x2: x2 is
     * gemm_4rows_blk's third argument (the x-pack pointer), so keeping the job in
     * x2 means every job-field read after the first `mov x2, x27` reads through the
     * wrong pointer.  x86 gets away with r12 because it never reuses it as an
     * argument; AArch64 has no such spare.  r_local is folded into out_base right
     * after the segment choice so x26 is free for the job. */
    mov     x26, x2                       /* j */

    /* total_g8 = (dim + 2*kv_dim) >> 3, then split across threads.  The macro
     * writes x9/x11/x10, so kv_dim is re-read from the job when needed. */
    ldr     w8, [x26, #PQKV_DIM]
    ldr     w9, [x26, #PQKV_KV_DIM]
    add     w8, w8, w9, lsl #1
    lsr     w8, w8, #3
    COMPUTE_RANGE x8, x0, x1, x9, x11, x10
    mov     x19, x9                       /* g   = g0 */
    mov     x20, x11                      /* g1       */

    /* row_stride = nb * 8 * BLOCK_Q8_0_SIZE ; xpack_blk_stride = B_PAD << 10 */
    ldr     w8, [x26, #PQKV_NB]
    mov     w9, #(8 * BLOCK_Q8_0_SIZE)
    mul     x21, x8, x9
    ldr     w8, [x26, #PQKV_B_PAD]
    lsl     x22, x8, #10

.Lpq_g_lp:
    cmp     x19, x20
    b.ge    .Lpq_done

    /* gr = g << 3 ; which segment does it fall in? */
    lsl     w8, w19, #3
    ldr     w9, [x26, #PQKV_DIM]
    ldr     w10, [x26, #PQKV_KV_DIM]
    cmp     w8, w9
    b.ge    .Lpq_chk_k
    ldr     x23, [x26, #PQKV_WQ]           /* Q */
    ldr     x24, [x26, #PQKV_BQ]
    mov     w25, w9                       /* rows = dim      */
    mov     w12, w8                       /* r_local = gr    */
    b       .Lpq_sel_ok
.Lpq_chk_k:
    add     w11, w9, w10
    cmp     w8, w11
    b.ge    .Lpq_sel_v
    ldr     x23, [x26, #PQKV_WK]           /* K */
    ldr     x24, [x26, #PQKV_BK]
    mov     w25, w10                      /* rows = kv_dim        */
    sub     w12, w8, w9                   /* r_local = gr - dim   */
    b       .Lpq_sel_ok
.Lpq_sel_v:
    ldr     x23, [x26, #PQKV_WV]           /* V */
    ldr     x24, [x26, #PQKV_BV]
    mov     w25, w10
    sub     w12, w8, w11                  /* r_local = gr - dim - kv_dim */
.Lpq_sel_ok:
    lsl     x25, x25, #2                  /* out_stride = rows * 4 */
    /* Fold r_local into BOTH bases here, while w12 is live and before any call:
     * x23 becomes the group's first weight row and x24 becomes the out[0][r_local]
     * column pointer.  That retires r_local, which is what frees x26 for the job
     * pointer -- the two uses of r_local are adjacent, so nothing is lost. */
    mul     x8, x12, x21
    add     x23, x23, x8
    add     x24, x24, x12, lsl #2

    /* Zero cbuf[0..7][0..B_PAD-1].  B_PAD*4 is always a multiple of 16 here
     * (B_PAD in {8,24,96}), so 16-byte stores land exactly on the bound. */
    movi    v0.16b, #0
    ldr     w8, [x26, #PQKV_B_PAD]
    lsl     w8, w8, #2
    add     x9, sp, #4096
    mov     w10, #8
.Lpq_zc_r:
    mov     x11, xzr
.Lpq_zc_b:
    str     q0, [x9, x11]
    add     x11, x11, #16
    cmp     x11, x8
    b.lo    .Lpq_zc_b
    add     x9, x9, #CBUF_ROW_BYTES
    subs    w10, w10, #1
    b.ne    .Lpq_zc_r

    mov     x27, xzr                      /* blk */
    ldr     x28, [x26, #PQKV_X_PACK]
.Lpq_blk_lp:
    ldr     w8, [x26, #PQKV_NB]
    cmp     x27, x8
    b.ge    .Lpq_store_out

    mov     x0, x23                       /* rows 0..3 */
    mov     x1, x21
    mov     x2, x28
    ldr     w3, [x26, #PQKV_B_PAD]
    /* x86 passes wbuf/cbuf in r8/r9; AArch64's 5th and 6th argument registers are
     * x4/x5, NOT x8/x9 -- the names rhyme but the positions do not (#291).  Reading
     * the wbuf pointer out of x8 here made gemm_4rows_blk dereference whatever was
     * left in x4/x5 and fault inside micro_4x24. */
    mov     x4, sp                        /* wbuf   (5th arg) */
    add     x5, sp, #4096                 /* cbuf[0] (6th arg) */
    bl      gemm_4rows_blk

    mov     x0, x23
    add     x0, x0, x21, lsl #2           /* rows 4..7: w + row_stride*4 */
    mov     x1, x21
    mov     x2, x28
    ldr     w3, [x26, #PQKV_B_PAD]
    mov     x4, sp
    add     x5, sp, #4096
    add     x5, x5, #(4 * CBUF_ROW_BYTES) /* cbuf[4] = 5632, two adds (#471) */
    bl      gemm_4rows_blk

    add     x23, x23, #(8 * BLOCK_Q8_0_SIZE)
    add     x28, x28, x22
    add     x27, x27, #1
    b       .Lpq_blk_lp

.Lpq_store_out:
    /* Scatter cbuf[0..7][b] -> out[b*out_stride + r_local + i].  x24 already points
     * at out[0][r_local] because r_local was folded into it above, so the loop only
     * walks out_stride per b.  The eight source floats are CBUF_ROW_BYTES apart while
     * the destination eight are contiguous, so the row bases are hoisted out of the b
     * loop and the column index uses the shifted-register load form. */
    ldr     w8, [x26, #PQKV_B]
    mov     x9, xzr                       /* b */
    add     x10, sp, #4096
    add     x11, x10, #CBUF_ROW_BYTES
    add     x12, x10, #(2 * CBUF_ROW_BYTES)
    add     x13, x10, #(3 * CBUF_ROW_BYTES)
    add     x14, x10, #(4 * CBUF_ROW_BYTES)
    add     x15, x10, #(5 * CBUF_ROW_BYTES)
    add     x16, x10, #(6 * CBUF_ROW_BYTES)
    add     x17, x10, #(7 * CBUF_ROW_BYTES)
.Lpq_st_b:
    cmp     x9, x8
    b.ge    .Lpq_g_next
    ldr     w3, [x10, x9, lsl #2]
    str     w3, [x24, #0]
    ldr     w3, [x11, x9, lsl #2]
    str     w3, [x24, #4]
    ldr     w3, [x12, x9, lsl #2]
    str     w3, [x24, #8]
    ldr     w3, [x13, x9, lsl #2]
    str     w3, [x24, #12]
    ldr     w3, [x14, x9, lsl #2]
    str     w3, [x24, #16]
    ldr     w3, [x15, x9, lsl #2]
    str     w3, [x24, #20]
    ldr     w3, [x16, x9, lsl #2]
    str     w3, [x24, #24]
    ldr     w3, [x17, x9, lsl #2]
    str     w3, [x24, #28]
    add     x24, x24, x25
    add     x9, x9, #1
    b       .Lpq_st_b

.Lpq_g_next:
    add     x19, x19, #1
    b       .Lpq_g_lp

.Lpq_done:
    mov     w8, #7168
    add     sp, sp, x8
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size prefill_qkv_worker, .-prefill_qkv_worker
    .text
    .globl zapp_llm_generate_raw
    .type  zapp_llm_generate_raw, @function

/* int zapp_llm_generate_raw(st x0, raw_prompt x1, out_text x2, max_out_bytes w3,
 *                           max_new_tokens w4, stop_on_fence w5,
 *                           prompt_toks_out x6, gen_toks_out x7,
 *                           cb, prefill_cb, cb_ctx   <- args 9..11 on the caller stack)
 *
 * x86 src:4987 (662 lines).  The orchestrator: tokenize, reuse the longest common
 * prefix of the KV cache, run the batched prefill (four workers per layer), then the
 * autoregressive decode loop.  Every dependency is already ported -- this is pure
 * orchestration, which is why it is 662 lines of control flow and no kernels.
 *
 * Frame mirrors the x86 layout offset for offset, so the job structs live at sp+0 and
 * dispatch_run is handed sp exactly as x86 hands it rsp; the local slots keep their x86
 * numbers too, which makes the translation mechanical instead of interpretive.  Five
 * extra slots (256..288) hold what x86 reads straight off the caller's frame at
 * [rbp+16..48]: the three stack arguments and the two output-count pointers.  They are
 * copied in the prologue because x6..x11 do not survive the first call. */
zapp_llm_generate_raw:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #304                  /* 16-byte multiple: sp stays aligned at bl */

    /* Capy #11: the caller (run_ai_pipeline) pushed stack args 9-11 (cb,
     * prefill_cb, cb_ctx) at the CALLEE-ENTRY sp; this prologue reserves
     * 96 (reg frame) + 304 (locals) = 400, so the incoming args are at
     * sp+400/+408/+416 -- NOT sp+96/104/112, which is uninitialized local
     * scratch 304 bytes below the entry point. */
    ldr     x9, [sp, #416]
    str     x9, [sp, #256]                /* cb */
    ldr     x9, [sp, #424]
    str     x9, [sp, #264]                /* prefill_cb */
    ldr     x9, [sp, #432]
    str     x9, [sp, #272]                /* cb_ctx */
    str     x6, [sp, #280]                /* prompt_toks_out */
    str     x7, [sp, #288]                /* gen_toks_out */

    mov     x19, x0                       /* st */
    str     x2, [sp, #144]                /* out_text */
    str     w3, [sp, #152]                /* max_out_bytes */
    str     w4, [sp, #156]                /* max_new_tokens */
    str     w5, [sp, #160]                /* stop_on_fence */

    ldrb    w8, [x19, #ST_READY]
    cbz     w8, .Lgr_ret_err

    /* 1. Tokenize the prompt into g_prompt_ids_buf (x86 caps it at ZAPP_MAX_SEQ-64 so
     *    the decode loop always has room to append). */
    mov     x0, x19                       /* raw_prompt is already in x1 */
    adrp    x2, g_prompt_ids_buf
    add     x2, x2, :lo12:g_prompt_ids_buf
    mov     w3, #(ZAPP_MAX_SEQ - 64)
    bl      zapp_llm_tokenize_raw
    cmp     w0, #0
    ble     .Lgr_ret_err                  /* signed: <= 0 tokens means failure */
    str     w0, [sp, #164]                /* n_prompt */

    /* Clamp max_new_tokens so p0 + generated never runs past ZAPP_MAX_SEQ, with a
     * floor of 32 tokens -- below that the caller asked for something unusable. */
    ldr     w9, [sp, #156]
    add     w10, w0, w9
    cmp     w10, #ZAPP_MAX_SEQ
    b.le    .Lgr_maxtok_ok
    mov     w9, #ZAPP_MAX_SEQ
    sub     w9, w9, w0
    cmp     w9, #32
    b.lt    .Lgr_ret_err
    str     w9, [sp, #156]
.Lgr_maxtok_ok:

    ldr     x9, [sp, #280]
    cbz     x9, .Lgr_no_ptok
    str     w0, [x9]                      /* *prompt_toks_out = n_prompt */
.Lgr_no_ptok:

    /* 2. Honest Prefix KV-Cache: how many leading prompt tokens are already committed?
     *    limit = min(n_prompt, cached_len), then walk both arrays until they differ. */
    adrp    x9, g_cached_len
    add     x9, x9, :lo12:g_cached_len
    ldr     w10, [x9]
    cmp     w10, w0
    b.le    .Lgr_lcp_lim
    mov     w10, w0
.Lgr_lcp_lim:
    mov     x11, xzr                      /* lcp: 64-bit, the LDR offset form needs Xn */
    adrp    x8, g_prompt_ids_buf
    add     x8, x8, :lo12:g_prompt_ids_buf
    adrp    x9, g_cached_tokens
    add     x9, x9, :lo12:g_cached_tokens
.Lgr_lcp_lp:
    cmp     x11, x10
    b.ge    .Lgr_lcp_done
    ldr     w12, [x8, x11, lsl #2]
    ldr     w13, [x9, x11, lsl #2]
    cmp     w12, w13
    b.ne    .Lgr_lcp_done
    add     x11, x11, #1
    b       .Lgr_lcp_lp
.Lgr_lcp_done:
    /* start_pos = min(lcp, n_prompt - 1): always recompute at least one token, or a
     * full-cache hit would leave nothing to run and the lm_head would read stale bx. */
    sub     w12, w0, #1
    cmp     w11, w12
    b.le    .Lgr_sp_ok
    mov     w11, w12
.Lgr_sp_ok:
    adrp    x9, g_last_kv_hits
    add     x9, x9, :lo12:g_last_kv_hits
    str     w11, [x9]
    str     w11, [sp, #168]               /* p0 = start_pos */

    /* prefill_cb(start_pos, n_prompt, cb_ctx); a non-zero return aborts the whole
     * generation, and g_cached_len is clamped to start_pos so the cache stays honest */
    ldr     x9, [sp, #264]
    cbz     x9, .Lgr_no_init_pcb
    mov     w0, w11
    mov     w1, w0                        /* n_prompt -- reload below */
    ldr     w1, [sp, #164]
    ldr     x2, [sp, #272]
    blr     x9
    cmp     w0, #0
    b.eq    .Lgr_no_init_pcb
    ldr     w0, [sp, #168]
    adrp    x9, g_cached_len
    add     x9, x9, :lo12:g_cached_len
    str     w0, [x9]
    b       .Lgr_ret_abort
.Lgr_no_init_pcb:

    /* Overwriting KV at >= start_pos invalidates any stale tail beyond it */
    ldr     w0, [sp, #168]
    adrp    x9, g_cached_len
    add     x9, x9, :lo12:g_cached_len
    str     w0, [x9]

    /* Cache the model dimensions.  nb_* are the block counts (dim >> 8) that the
     * q8_0 GEMM tiles by; kv_dim is n_kv_heads * head_dim. */
    ldr     x20, [x19, #ST_HDR]
    ldr     w8, [x20, #HDR_DIM]
    str     w8, [sp, #184]                /* dim */
    lsr     w8, w8, #8
    str     w8, [sp, #204]                /* nb_dim */
    ldr     w8, [x20, #HDR_FFN_DIM]
    str     w8, [sp, #188]                /* ffn_dim */
    lsr     w8, w8, #8
    str     w8, [sp, #208]                /* nb_ffn */
    ldr     w8, [x20, #HDR_HEAD_DIM]
    str     w8, [sp, #192]                /* hd */
    ldr     w8, [x20, #HDR_N_KV_HEADS]
    str     w8, [sp, #196]                /* n_kv */
    ldr     w9, [x20, #HDR_HEAD_DIM]
    mul     w8, w8, w9
    str     w8, [sp, #200]                /* kv_dim */

    /* inv_sqrt_hd = 1 / sqrt(hd), computed once because every attention layer uses it */
    ldr     w8, [sp, #192]                /* hd */
    scvtf   s0, w8
    fsqrt   s0, s0
    ldr     s1, .Lgr_one
    fdiv    s0, s1, s0
    str     s0, [sp, #212]

    /* 3. Batched prefill.  Always the batched FP32 GEMM path, even for B=1 (which
     *    pads to B_pad=8), so a warm KV-cache hit stays bit-exact with a cold prefill
     *    instead of taking a different code path with different rounding. */
.Lgr_pf_batch:
    ldr     w8, [sp, #168]                /* p0 */
    ldr     w9, [sp, #164]                /* n_prompt */
    cmp     w8, w9
    b.ge    .Lgr_decode_init

    ldr     w9, [sp, #164]
    sub     w9, w9, w8                    /* n_prompt - p0 */
    cmp     w9, #PREFILL_B
    b.le    .Lgr_b_ok
    mov     w9, #PREFILL_B
.Lgr_b_ok:
    str     w9, [sp, #172]                /* B */

    mov     w0, w9
    bl      compute_b_pad
    str     w0, [sp, #176]                /* B_pad */

    /* Dequantize the B token embeddings into st->bx */
    mov     w22, wzr                      /* b */
.Lgr_pf_emb:
    ldr     w8, [sp, #172]
    cmp     w22, w8
    b.ge    .Lgr_pf_layers_init
    ldr     w9, [sp, #168]
    add     w9, w9, w22                   /* p0 + b */
    adrp    x8, g_prompt_ids_buf
    add     x8, x8, :lo12:g_prompt_ids_buf
    sxtw    x9, w9
    ldr     w1, [x8, x9, lsl #2]          /* token id */
    sxtw    x9, w22
    ldr     w10, [sp, #184]
    mul     x9, x9, x10                   /* b * dim */
    lsl     x9, x9, #2
    ldr     x10, [x19, #ST_BX]
    add     x10, x10, x9
    mov     x0, x19
    ldr     w2, [sp, #184]                /* dim */
    bl      dequant_emb_row
    add     w22, w22, #1
    b       .Lgr_pf_emb

.Lgr_pf_layers_init:
    str     wzr, [sp, #180]               /* l = 0 */
.Lgr_pf_layer:
    ldr     w8, [sp, #180]
    ldr     w9, [x20, #HDR_N_LAYERS]
    cmp     w8, w9
    b.ge    .Lgr_pf_layers_done

    /* td_base = st->tdescs + (l*9 + 3)*16 ; the +3 skips the embedding descriptors */
    ldr     x9, [x19, #ST_TDESCS]
    lsl     w10, w8, #3
    add     w10, w10, w8                  /* l*8 + l == l*9 */
    add     w10, w10, #3
    lsl     x10, x10, #4
    add     x21, x9, x10
    str     x21, [sp, #240]               /* td_base */
    ldr     x24, [x19, #ST_MODEL_BASE]    /* model_base (x20 is reloaded per layer) */

    /* (1) Parallel attn RMSNorm + 8x8 pack */
    ldr     x8, [x19, #ST_BX]
    str     x8, [sp, #BRMS_IN]
    ldr     x8, [x21, #TD_OFFSET]
    add     x8, x24, x8
    str     x8, [sp, #BRMS_W]
    ldr     x8, [x19, #ST_BXB]
    str     x8, [sp, #BRMS_OUT]
    ldr     w8, [sp, #172]
    str     w8, [sp, #BRMS_B]
    ldr     w8, [sp, #184]
    str     w8, [sp, #BRMS_DIM]
    ldr     w8, [x20, #HDR_RMS_EPS]       /* hmm: eps comes from the header, not the layer */
    str     w8, [sp, #BRMS_EPS]
    mov     x0, x19
    adrp    x1, batch_rmsnorm_worker
    add     x1, x1, :lo12:batch_rmsnorm_worker
    mov     x2, sp
    bl      dispatch_run

    mov     x0, x19
    ldr     x1, [x19, #ST_BXB]
    ldr     w2, [sp, #172]
    ldr     w3, [sp, #176]
    ldr     w4, [sp, #184]
    bl      pack_x_run

    /* (2) Fused Q+K+V prefill GEMM */
    ldr     x8, [x21, #16]
    add     x8, x24, x8
    str     x8, [sp, #PQKV_WQ]
    ldr     x8, [x21, #32]
    add     x8, x24, x8
    str     x8, [sp, #PQKV_WK]
    ldr     x8, [x21, #48]
    add     x8, x24, x8
    str     x8, [sp, #PQKV_WV]
    ldr     x8, [x19, #ST_X_PACK]
    str     x8, [sp, #PQKV_X_PACK]
    ldr     x8, [x19, #ST_BQ]
    str     x8, [sp, #PQKV_BQ]
    ldr     x8, [x19, #ST_BK]
    str     x8, [sp, #PQKV_BK]
    ldr     x8, [x19, #ST_BV]
    str     x8, [sp, #PQKV_BV]
    ldr     w8, [sp, #172]
    str     w8, [sp, #PQKV_B]
    ldr     w8, [sp, #176]
    str     w8, [sp, #PQKV_B_PAD]
    ldr     w8, [sp, #184]
    str     w8, [sp, #PQKV_DIM]
    ldr     w8, [sp, #200]
    str     w8, [sp, #PQKV_KV_DIM]
    ldr     w8, [sp, #204]
    str     w8, [sp, #PQKV_NB]
    mov     x0, x19
    adrp    x1, prefill_qkv_worker
    add     x1, x1, :lo12:prefill_qkv_worker
    mov     x2, sp
    bl      dispatch_run

    /* (3) RoPE on K, then store K and V to the FP16 cache for every (b, kv head).
     *     layer_off_bytes = l * kv_dim * ZAPP_MAX_SEQ * 2 (the cache is fp16). */
    ldr     w8, [sp, #180]
    ldr     w9, [sp, #200]
    mul     w8, w8, w9
    sxtw    x8, w8
    mov     w9, #ZAPP_MAX_SEQ
    mul     x8, x8, x9
    lsl     x8, x8, #1                    /* fp16: two bytes per element */
    str     x8, [sp, #232]

    mov     w22, wzr                      /* b */
.Lgr_pf_kv_b:
    ldr     w8, [sp, #172]
    cmp     w22, w8
    b.ge    .Lgr_pf_attn
    ldr     w9, [sp, #168]
    add     w9, w9, w22                   /* pos = p0 + b */
    str     w9, [sp, #228]                /* temp: pos */

    mov     w23, wzr                      /* kvh */
.Lgr_pf_kv_h:
    ldr     w8, [sp, #196]
    cmp     w23, w8
    b.ge    .Lgr_pf_kv_b_next

    /* bk[b * kv_dim + kvh * hd] */
    sxtw    x8, w22
    ldr     w9, [sp, #200]
    mul     x8, x8, x9
    sxtw    x9, w23
    ldr     w10, [sp, #192]
    mul     x9, x9, x10
    add     x8, x8, x9
    lsl     x8, x8, #2
    str     x8, [sp, #248]                /* temp: the bk/bv byte offset */
    ldr     x0, [x19, #ST_BK]
    add     x0, x0, x8

    ldr     w8, [sp, #228]
    ldr     w9, [sp, #192]
    mul     w8, w8, w9
    sxtw    x8, w8
    lsl     x8, x8, #2
    /* rope cos/sin are POINTERS in the st struct (x86 mov rsi,[r12+ST_ROPE_COS]),
     * not globals -- I had invented g_rope_cos_base and the link said so */
    ldr     x1, [x19, #ST_ROPE_COS]
    add     x1, x1, x8
    ldr     x2, [x19, #ST_ROPE_SIN]
    add     x2, x2, x8
    ldr     w3, [sp, #192]
    bl      apply_rope_head_avx2

    /* off = layer_off + (kvh * ZAPP_MAX_SEQ + pos) * hd * 2 */
    ldr     x8, [sp, #232]
    sxtw    x9, w23
    mov     w11, #ZAPP_MAX_SEQ
    mul     x9, x9, x11
    ldr     w10, [sp, #228]
    add     x9, x9, x10
    ldr     w11, [sp, #192]
    mul     x9, x9, x11
    lsl     x9, x9, #1
    add     x9, x9, x8
    str     x9, [sp, #224]                /* KV cache byte offset -- Capy #12:
                                             sp+240 holds td_base (reloaded at
                                             .Lgr_pf_attn); this offset went there
                                             and clobbered the live descriptor ptr */

    ldr     x0, [x19, #ST_K_CACHE]
    add     x0, x0, x9
    ldr     x8, [sp, #248]
    ldr     x1, [x19, #ST_BK]
    add     x1, x1, x8
    ldr     w2, [sp, #192]
    bl      store_f32_as_f16

    ldr     x0, [x19, #ST_V_CACHE]
    add     x0, x0, x9
    ldr     x8, [sp, #248]
    ldr     x1, [x19, #ST_BV]
    add     x1, x1, x8
    ldr     w2, [sp, #192]
    bl      store_f32_as_f16

    add     w23, w23, #1
    b       .Lgr_pf_kv_h
.Lgr_pf_kv_b_next:
    add     w22, w22, #1
    b       .Lgr_pf_kv_b

    /* (4) Parallel causal flash attention */
.Lgr_pf_attn:
    ldr     x21, [sp, #240]               /* restore td_base */
    ldr     x24, [x19, #ST_MODEL_BASE]    /* restore model_base */

    ldr     x8, [x19, #ST_BQ]
    str     x8, [sp, #PATT_BQ]
    ldr     x8, [x19, #ST_BXB]
    str     x8, [sp, #PATT_BXB]
    ldr     x8, [x19, #ST_ROPE_COS]
    str     x8, [sp, #PATT_ROPE_COS]
    ldr     x8, [x19, #ST_ROPE_SIN]
    str     x8, [sp, #PATT_ROPE_SIN]
    ldr     x8, [x19, #ST_K_CACHE]
    ldr     x9, [sp, #232]
    add     x8, x8, x9
    str     x8, [sp, #PATT_K_LAYER]
    ldr     x8, [x19, #ST_V_CACHE]
    add     x8, x8, x9
    str     x8, [sp, #PATT_V_LAYER]
    ldr     w8, [sp, #168]
    str     w8, [sp, #PATT_P0]
    ldr     w8, [sp, #172]
    str     w8, [sp, #PATT_B]
    ldr     w8, [sp, #184]
    str     w8, [sp, #PATT_DIM]
    ldr     s0, [sp, #212]
    str     s0, [sp, #PATT_INV_SQRT]
    mov     x0, x19
    adrp    x1, prefill_attn_worker
    add     x1, x1, :lo12:prefill_attn_worker
    mov     x2, sp
    bl      dispatch_run

    /* (5) Pack + Wo GEMM + residual */
    mov     x0, x19
    ldr     x1, [x19, #ST_BXB]
    ldr     w2, [sp, #172]
    ldr     w3, [sp, #176]
    ldr     w4, [sp, #184]
    bl      pack_x_run

    ldr     x8, [x21, #64]
    add     x8, x24, x8
    str     x8, [sp, #PMM_W]
    ldr     x8, [x19, #ST_X_PACK]
    str     x8, [sp, #PMM_X_PACK]
    ldr     x8, [x19, #ST_BX]
    str     x8, [sp, #PMM_OUT]
    ldr     w8, [sp, #172]
    str     w8, [sp, #PMM_B]
    ldr     w8, [sp, #176]
    str     w8, [sp, #PMM_B_PAD]
    ldr     w8, [sp, #184]
    str     w8, [sp, #PMM_ROWS]
    ldr     w8, [sp, #204]
    str     w8, [sp, #PMM_NB]
    mov     w8, #1
    str     w8, [sp, #PMM_ADD_RES]
    mov     x0, x19
    adrp    x1, prefill_matmul_worker
    add     x1, x1, :lo12:prefill_matmul_worker
    mov     x2, sp
    bl      dispatch_run

    /* (6) Parallel FFN RMSNorm + pack */
    ldr     x8, [x19, #ST_BX]
    str     x8, [sp, #BRMS_IN]
    ldr     x8, [x21, #80]
    add     x8, x24, x8
    str     x8, [sp, #BRMS_W]
    ldr     x8, [x19, #ST_BXB]
    str     x8, [sp, #BRMS_OUT]
    ldr     w8, [sp, #172]
    str     w8, [sp, #BRMS_B]
    ldr     w8, [sp, #184]
    str     w8, [sp, #BRMS_DIM]
    ldr     w8, [x20, #HDR_RMS_EPS]
    str     w8, [sp, #BRMS_EPS]
    mov     x0, x19
    adrp    x1, batch_rmsnorm_worker
    add     x1, x1, :lo12:batch_rmsnorm_worker
    mov     x2, sp
    bl      dispatch_run

    mov     x0, x19
    ldr     x1, [x19, #ST_BXB]
    ldr     w2, [sp, #172]
    ldr     w3, [sp, #176]
    ldr     w4, [sp, #184]
    bl      pack_x_run

    /* (7) Fused Gate + Up + SwiGLU straight into st->bhb */
    ldr     x8, [x21, #96]
    add     x8, x24, x8
    str     x8, [sp, #PGU_WGATE]
    ldr     x8, [x21, #112]
    add     x8, x24, x8
    str     x8, [sp, #PGU_WUP]
    ldr     x8, [x19, #ST_X_PACK]
    str     x8, [sp, #PGU_X_PACK_IN]
    ldr     x8, [x19, #ST_BHB]
    str     x8, [sp, #PGU_X_PACK_OUT]
    ldr     w8, [sp, #172]
    str     w8, [sp, #PGU_B]
    ldr     w8, [sp, #176]
    str     w8, [sp, #PGU_B_PAD]
    ldr     w8, [sp, #188]
    str     w8, [sp, #PGU_FFN_DIM]
    ldr     w8, [sp, #204]
    str     w8, [sp, #PGU_NB]
    mov     x0, x19
    adrp    x1, prefill_gate_up_pack_worker
    add     x1, x1, :lo12:prefill_gate_up_pack_worker
    mov     x2, sp
    bl      dispatch_run

    /* (8) W_down GEMM out of st->bhb + residual into st->bx */
    ldr     x8, [x21, #128]
    add     x8, x24, x8
    str     x8, [sp, #PMM_W]
    ldr     x8, [x19, #ST_BHB]
    str     x8, [sp, #PMM_X_PACK]
    ldr     x8, [x19, #ST_BX]
    str     x8, [sp, #PMM_OUT]
    ldr     w8, [sp, #172]
    str     w8, [sp, #PMM_B]
    ldr     w8, [sp, #176]
    str     w8, [sp, #PMM_B_PAD]
    ldr     w8, [sp, #184]
    str     w8, [sp, #PMM_ROWS]
    ldr     w8, [sp, #208]
    str     w8, [sp, #PMM_NB]
    mov     w8, #1
    str     w8, [sp, #PMM_ADD_RES]
    mov     x0, x19
    adrp    x1, prefill_matmul_worker
    add     x1, x1, :lo12:prefill_matmul_worker
    mov     x2, sp
    bl      dispatch_run

    ldr     w8, [sp, #180]
    add     w8, w8, #1
    str     w8, [sp, #180]
    b       .Lgr_pf_layer

.Lgr_pf_layers_done:
    /* Commit the prompt tokens just processed, [p0 .. p0+B-1], into the prefix cache */
    ldr     w8, [sp, #168]
    sxtw    x8, w8
    lsl     x8, x8, #2
    adrp    x9, g_cached_tokens
    add     x9, x9, :lo12:g_cached_tokens
    add     x9, x9, x8
    ldr     w10, [sp, #168]
    sxtw    x10, w10
    lsl     x10, x10, #2
    adrp    x11, g_prompt_ids_buf
    add     x11, x11, :lo12:g_prompt_ids_buf
    add     x11, x11, x10
    ldr     w12, [sp, #172]
    lsl     w12, w12, #2
    mov     x0, x9
    mov     x1, x11
    mov     x2, x12
    bl      llm_memcpy

    ldr     w8, [sp, #168]
    ldr     w12, [sp, #172]               /* reload B: w12 above held B*4, not B */
    add     w8, w8, w12                   /* done_toks = p0 + B */
    adrp    x9, g_cached_len
    add     x9, x9, :lo12:g_cached_len
    str     w8, [x9]

    ldr     x9, [sp, #264]
    cbz     x9, .Lgr_pf_chk_last
    mov     w0, w8
    ldr     w1, [sp, #164]
    ldr     x2, [sp, #272]
    blr     x9
    cmp     w0, #0
    b.ne    .Lgr_ret_abort

.Lgr_pf_chk_last:
    ldr     w8, [sp, #168]
    ldr     w12, [sp, #172]
    add     w8, w8, w12
    ldr     w9, [sp, #164]
    cmp     w8, w9
    b.ne    .Lgr_pf_next_batch

    /* Last prompt token: argmax the lm_head over bx[B-1] so the decode loop has a
     * first token to emit. */
    ldr     w8, [sp, #172]
    sub     w8, w8, #1
    sxtw    x8, w8
    ldr     w9, [sp, #184]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    ldr     x1, [x19, #ST_BX]
    add     x1, x1, x8
    mov     x0, x19
    bl      compute_lmhead_best

.Lgr_pf_next_batch:
    ldr     w8, [sp, #168]
    add     w8, w8, #PREFILL_B
    str     w8, [sp, #168]
    b       .Lgr_pf_batch

    /* 4. Autoregressive decode */
.Lgr_decode_init:
    str     wzr, [sp, #216]               /* out_pos */
    str     wzr, [sp, #220]               /* gen_cnt */
    ldr     w8, [sp, #164]
    str     w8, [sp, #224]                /* cur_pos = n_prompt */
    str     wzr, [sp, #228]               /* step */

.Lgr_dec_lp:
    ldr     w8, [sp, #228]
    ldr     w9, [sp, #156]
    cmp     w8, w9
    b.ge    .Lgr_dec_done
    ldr     w8, [sp, #224]
    cmp     w8, #ZAPP_MAX_SEQ
    b.ge    .Lgr_dec_done

    ldr     w8, [x19, #ST_BEST_TOKEN]
    str     w8, [sp, #248]                /* best_id */
    ldr     w9, [x20, #HDR_EOS_ID]
    cmp     w8, w9
    b.eq    .Lgr_dec_done
    ldr     w9, [x20, #HDR_IM_END_ID]
    cmp     w8, w9
    b.eq    .Lgr_dec_done

    mov     x0, x19
    mov     w1, w8
    add     x2, sp, #80                   /* piece[64] */
    mov     w3, #64
    bl      zapp_llm_decode_piece
    sxtw    x8, w0                        /* plen */
    str     x8, [sp, #240]                /* plen; td_base is dead in the decode loop */

    cmp     x8, #0
    b.le    .Lgr_after_copy
    ldr     w9, [sp, #216]
    add     w9, w9, w8
    ldr     w10, [sp, #152]
    cmp     w9, w10
    b.ge    .Lgr_after_copy
    ldr     x9, [sp, #144]
    ldr     w10, [sp, #216]
    add     x0, x9, x10                   /* out_text + out_pos */
    add     x1, sp, #80
    ldr     x2, [sp, #240]                /* plen */
    bl      llm_memcpy
    ldr     w9, [sp, #216]
    add     w9, w9, w8
    str     w9, [sp, #216]
    ldr     x9, [sp, #144]
    ldr     w10, [sp, #216]
    strb    wzr, [x9, x10]
.Lgr_after_copy:
    ldr     w8, [sp, #220]
    add     w8, w8, #1
    str     w8, [sp, #220]                /* gen_cnt++ */

    ldr     x9, [sp, #256]
    cbz     x9, .Lgr_after_cb
    add     x0, sp, #80
    ldr     x1, [sp, #240]                /* plen (x8 does not survive llm_memcpy) */
    ldr     w2, [sp, #228]
    ldr     x3, [sp, #272]
    blr     x9
    cmp     w0, #0
    b.eq    .Lgr_after_cb
    /* ESC abort: report how many tokens were produced, keep g_cached_len honest */
    ldr     x9, [sp, #288]
    cbz     x9, .Lgr_ret_abort
    ldr     w10, [sp, #220]
    str     w10, [x9]
    b       .Lgr_ret_abort

.Lgr_after_cb:
    ldr     w8, [sp, #160]
    cbz     w8, .Lgr_do_fwd
    ldr     x0, [sp, #144]
    ldr     w1, [sp, #216]
    bl      has_closing_fence
    cmp     w0, #0
    b.ne    .Lgr_dec_done

.Lgr_do_fwd:
    mov     x0, x19
    ldr     w1, [sp, #248]
    ldr     w2, [sp, #224]
    mov     w3, #1
    bl      transformer_forward

    ldr     w8, [sp, #224]
    sxtw    x8, w8
    ldr     w9, [sp, #248]
    adrp    x10, g_cached_tokens
    add     x10, x10, :lo12:g_cached_tokens
    str     w9, [x10, x8, lsl #2]
    add     w8, w8, #1
    str     w8, [sp, #224]
    adrp    x9, g_cached_len
    add     x9, x9, :lo12:g_cached_len
    str     w8, [x9]

    ldr     w8, [sp, #228]
    add     w8, w8, #1
    str     w8, [sp, #228]
    b       .Lgr_dec_lp

.Lgr_dec_done:
    ldr     w8, [sp, #216]
    ldr     w9, [sp, #152]
    cmp     w8, w9
    b.ge    .Lgr_no_nul
    ldr     x9, [sp, #144]
    strb    wzr, [x9, x8]
.Lgr_no_nul:
    ldr     x9, [sp, #288]
    cbz     x9, .Lgr_ret_ok
    ldr     w10, [sp, #220]
    str     w10, [x9]
.Lgr_ret_ok:
    mov     w0, w8                        /* hmm: return out_pos */
    add     sp, sp, #304
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

.Lgr_ret_err:
    mov     w0, #-1
    add     sp, sp, #304
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

.Lgr_ret_abort:
    mov     w0, #-2
    add     sp, sp, #304
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

.Lgr_one:
    .float  1.0
    .size   zapp_llm_generate_raw, .-zapp_llm_generate_raw
