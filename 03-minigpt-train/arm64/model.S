/* arm64 model.S — port of 03-minigpt-train/model.asm (Phase 3, wave 3).
 *
 * Same g_trn field layout as the x86 port (trainer_constants.S is a mechanical
 * mirror), so a memory dump of the struct is directly comparable between the
 * two implementations. All heavy lifting delegates to the tested tp_* kernels;
 * this file is bookkeeping: offsets, arena cursors, and call marshalling.
 *
 * Local-slot convention: x86 [rsp + N] maps to arm64 [sp, #N + 128] — the
 * 128-byte delta is the callee-saved stash area (four pairs, x19-x24 + x29/x30
 * plus slack) that the x86 pushes occupied instead. Outgoing-arg slots that
 * x86 filled at [rsp + 0..47] become extra register arguments here (the arm64
 * ABI carries eight), so no stack marsh exists.
 */
    .include "trainer_constants.S"

    .set MF_ONE,      0    /* f32 1.0 */
    .set MF_INIT_STD, 4    /* f32 0.02 */
    .set MF_CLIP_EPS, 8    /* f32 1e-6 */
    .set MD_ONE,      16   /* f64 1.0 */
    .set MD_BETA1,    24   /* f64 0.9 */
    .set MD_BETA2,    32   /* f64 0.999 */

    .bss
    .balign 64
    .globl g_trn
g_trn:
    .zero TRN_SIZE
sample_tok_buf:
    .zero 8192*4

    .section .rodata
    .balign 16
mc_block:                       /* MF_* then padding to MD_* */
    .float 1.0
    .float 0.02
    .float 0.000001                /* 1e-6f */
    .float 0
    .double 1.0
    .double 0.9
    .double 0.999

    .text

/* ------------------------------------------------------------------
 * int64 gpt_init_layout(void)  — 0 ok, -1 fail
 * ------------------------------------------------------------------ */
    .globl gpt_init_layout
gpt_init_layout:
    stp     x29, x30, [sp, #-256]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    /* locals mirror x86 [rsp+N] at [sp,#N+128]; slots:
       128 = scratch/err, 136 = block size r14 */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    /* head_dim = dim / heads */
    ldr     x0, [x19, #TRN_DIM]
    ldr     x1, [x19, #TRN_HEADS]
    udiv    x0, x0, x1
    str     x0, [x19, #TRN_HEAD_DIM]
    /* att_scale = 1 / sqrt(head_dim) */
    scvtf   s0, x0
    fsqrt   s0, s0
    adrp    x8, mc_block
    add     x8, x8, :lo12:mc_block
    ldr     s1, [x8, #MF_ONE]
    fdiv    s1, s1, s0
    str     s1, [x19, #TRN_ATT_SCALE]
    /* BT = B*T */
    ldr     x0, [x19, #TRN_BATCH]
    ldr     x1, [x19, #TRN_SEQ]
    mul     x0, x0, x1
    str     x0, [x19, #TRN_BT]
    /* per-layer float-offset chain (r12=D r13=FF r14=D*D r15=D*FF) */
    ldr     x12, [x19, #TRN_DIM]
    ldr     x13, [x19, #TRN_HIDDEN]
    mul     x14, x12, x12
    mul     x15, x12, x13
    str     xzr, [x19, #TRN_LOFF_LN1]
    str     x12, [x19, #TRN_LOFF_WQ]
    add     x0, x12, x14
    str     x0, [x19, #TRN_LOFF_WK]
    add     x0, x0, x14
    str     x0, [x19, #TRN_LOFF_WV]
    add     x0, x0, x14
    str     x0, [x19, #TRN_LOFF_WO]
    add     x0, x0, x14
    str     x0, [x19, #TRN_LOFF_LN2]
    add     x0, x0, x12
    str     x0, [x19, #TRN_LOFF_WGATE]
    add     x0, x0, x15
    str     x0, [x19, #TRN_LOFF_WUP]
    add     x0, x0, x15
    str     x0, [x19, #TRN_LOFF_WDOWN]
    add     x0, x0, x15
    str     x0, [x19, #TRN_LAYER_PARAMS]   /* x0 = layer_params */
    /* global param offsets */
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x12   /* V*D */
    str     x1, [x19, #TRN_POFF_LAYERS]
    ldr     x2, [x19, #TRN_LAYERS]
    mul     x0, x0, x2
    add     x0, x0, x1
    str     x0, [x19, #TRN_POFF_FINAL_LN]
    add     x0, x0, x12
    str     x0, [x19, #TRN_POFF_LM_HEAD]
    add     x0, x0, x1   /* + V*D */
    str     x0, [x19, #TRN_N_PARAMS]
    /* param arena */
    lsl     x0, x0, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [sp, #136]   /* block size */
    ldr     x1, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x1, 1f
    lsl     x0, x0, #2
1:  str     x0, [x19, #TRN_PARAM_ARENA_SZ]
    bl      sys_mmap_anon
    cbz     x0, .gil_err
    tst     x0, #0x8000000000000000
    b.ne    .gil_err
    str     x0, [x19, #TRN_PARAM_ARENA]
    str     x0, [x19, #TRN_PARAMS]
    ldr     x1, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x1, .gil_pd
    ldr     x2, [sp, #136]
    add     x0, x0, x2
    str     x0, [x19, #TRN_GRADS]
    add     x0, x0, x2
    str     x0, [x19, #TRN_OPT_M]
    add     x0, x0, x2
    str     x0, [x19, #TRN_OPT_V]
.gil_pd:
    /* b1_pow = b2_pow = 1.0 */
    adrp    x8, mc_block
    add     x8, x8, :lo12:mc_block
    ldr     d0, [x8, #MD_ONE]
    str     d0, [x19, #TRN_B1_POW]
    str     d0, [x19, #TRN_B2_POW]
    /* BT = SEQ*BATCH (x86 model.asm:106 counterpart) */
    ldr     x8, [x19, #TRN_SEQ]
    ldr     x10, [x19, #TRN_BATCH]
    mul     x8, x8, x10
    str     x8, [x19, #TRN_BT]
    /* per-layer activation offsets (cursor x0) */
    ldr     x8, [x19, #TRN_BT]   /* BT */
    mov     x9, x8
    ldr     x10, [x19, #TRN_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2   /* r9 = BT*D*4 */
    mov     x10, x8
    ldr     x11, [x19, #TRN_HIDDEN]
    mul     x10, x10, x11
    lsl     x10, x10, #2   /* r10 = BT*FF*4 */
    lsl     x11, x8, #2   /* r11 = BT*4 */
    mov     x0, xzr
    /* ALLOC_LOFF macro body, inlined */
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_LN1_INV]
    add     x0, x0, x11
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_Q]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_K]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_V]
    add     x0, x0, x9
    /* probs = B*H*T*T*4 */
    ldr     x1, [x19, #TRN_BATCH]
    ldr     x2, [x19, #TRN_HEADS]
    mul     x1, x1, x2
    ldr     x2, [x19, #TRN_SEQ]
    mul     x1, x1, x2
    mul     x1, x1, x2
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_PROBS]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_ATT_OUT]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_X_MID]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_LN2_INV]
    add     x0, x0, x11
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_GATE]
    add     x0, x0, x10
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_UP]
    add     x0, x0, x10
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_OFF_ACT]
    add     x0, x0, x10
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_LACT_STRIDE]
    /* activation arena cursor (x0 again, fresh from zero) */
    mov     x0, xzr
    /* layer_x: (L+1)*BT*D*4 */
    ldr     x1, [x19, #TRN_LAYERS]
    add     x1, x1, #1
    mul     x1, x1, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_LAYER_X]
    add     x0, x0, x1
    /* LACT: L*stride */
    ldr     x1, [x19, #TRN_LAYERS]
    ldr     x2, [x19, #TRN_LACT_STRIDE]
    mul     x1, x1, x2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_LACT]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_FINAL_OUT]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_FINAL_INV]
    add     x0, x0, x11
    /* logits BT*V*4 */
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x8, x1
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_LOGITS]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_LOSSES]
    add     x0, x0, x11
    /* buf_wt: max(D*D, D*FF, V*D)*4 */
    mul     x1, x12, x12
    mov     x2, x15
    cmp     x2, x1
    csel    x1, x2, x1, hi
    ldr     x2, [x19, #TRN_VOCAB]
    mul     x2, x2, x12
    cmp     x2, x1
    csel    x1, x2, x1, hi
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_WT]
    add     x0, x0, x1
    /* bwd scratch */
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DX]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DTMP]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DQ]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DK]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DV]
    add     x0, x0, x9
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DGATE]
    add     x0, x0, x10
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DUP]
    add     x0, x0, x10
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_DACT]
    add     x0, x0, x10
    /* rope bufs: inv_freq hd*4 (=(hd/2)*8), cos/sin T*(hd/2)*4 */
    ldr     x1, [x19, #TRN_HEAD_DIM]
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_INV_FREQ]
    add     x0, x0, x1
    lsr     x1, x1, #3   /* (hd/2) */
    ldr     x2, [x19, #TRN_SEQ]
    mul     x1, x1, x2
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_ROPE_COS]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_ROPE_SIN]
    add     x0, x0, x1
    ldr     x1, [x19, #TRN_BT]
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_BATCH_X]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_BATCH_Y]
    add     x0, x0, x1
    ldr     x1, [x19, #TRN_VOCAB]
    lsl     x1, x1, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_BUF_SAMPLE_P]
    add     x0, x0, x1
    add     x0, x0, #63
    and     x0, x0, #-64
    str     x0, [x19, #TRN_ACT_ARENA_SZ]
    mov     x20, x0
    bl      sys_mmap_anon
    cbz     x0, .gil_err
    tst     x0, #0x8000000000000000
    b.ne    .gil_err
    str     x0, [x19, #TRN_ACT_ARENA]
    /* relocate BUF_LAYER_X, BUF_LACT, then 19 ptrs FINAL_OUT..SAMPLE_P */
    ldr     x1, [x19, #TRN_BUF_LAYER_X]
    add     x1, x1, x0
    str     x1, [x19, #TRN_BUF_LAYER_X]
    ldr     x1, [x19, #TRN_BUF_LACT]
    add     x1, x1, x0
    str     x1, [x19, #TRN_BUF_LACT]
    add     x2, x19, #TRN_BUF_FINAL_OUT
    mov     x3, #19
1:  ldr     x1, [x2]
    add     x1, x1, x0
    str     x1, [x2]
    add     x2, x2, #8
    subs    x3, x3, #1
    b.ne    1b
    /* NOTE: the x86 19-pointer reloc loop covers FINAL_OUT..SAMPLE_P
       (fields 352..496 = (496-352)/8+1 = 19). BUF_DX..BUF_DACT sit at
       504..568?? no — they are inside the relocated window; verified in
       trainer_constants: FINAL_OUT=352, SAMPLE_P=496 -> 19 fields. */
    /* init_rope_freqs(inv_freq, hd, s0=theta) */
    ldr     x0, [x19, #TRN_BUF_INV_FREQ]
    ldr     x1, [x19, #TRN_HEAD_DIM]
    ldr     s0, [x19, #TRN_ROPE_THETA]
    bl      init_rope_freqs
    /* cos/sin table loop */
    ldr     x21, [x19, #TRN_HEAD_DIM]
    lsr     x21, x21, #1   /* half */
    mov     x22, x21, lsl #2   /* half_bytes */
    mov     x23, xzr   /* t */
2:  ldr     x1, [x19, #TRN_SEQ]
    cmp     x23, x1
    b.ge    3f
    mul     x2, x23, x22
    ldr     x0, [x19, #TRN_BUF_ROPE_COS]
    add     x0, x0, x2
    ldr     x1, [x19, #TRN_BUF_ROPE_SIN]
    add     x1, x1, x2
    ldr     x2, [x19, #TRN_BUF_INV_FREQ]
    mov     x3, x21
    mov     x4, x23
    bl      compute_rope_cs
    add     x23, x23, #1
    b       2b
3:  mov     x0, xzr
    b       .gil_ret
.gil_err:
    mov     x0, #-1
.gil_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #256
    ret

/* ------------------------------------------------------------------
 * void gpt_init_weights(void)
 * ------------------------------------------------------------------ */
    .globl gpt_init_weights
gpt_init_weights:
    stp     x29, x30, [sp, #-192]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    /* locals (x86 [rsp+N] -> [sp,#N+128]): 128 = std_res f32,
       136 = layer idx, 144 = layer base ptr */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    adrp    x8, mc_block
    add     x8, x8, :lo12:mc_block
    ldr     x12, [x19, #TRN_DIM]
    ldr     x13, [x19, #TRN_HIDDEN]
    mul     x14, x12, x12
    mul     x15, x12, x13
    /* std_res = 0.02 / sqrt(2L) */
    ldr     x0, [x19, #TRN_LAYERS]
    add     x0, x0, x0
    scvtf   s0, x0
    fsqrt   s0, s0
    ldr     s1, [x8, #MF_INIT_STD]
    fdiv    s1, s1, s0
    str     s1, [sp, #128]
    add     x20, x19, #TRN_RNG                  /* &rng state — kept in a
                                                   callee reg: init_* eat x0-x3 */
    /* 1. tok_emb */
    ldr     x0, [x19, #TRN_PARAMS]
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x12
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    /* 2. layers */
    str     xzr, [sp, #136]
.giw_lp:
    ldr     x0, [sp, #136]
    ldr     x1, [x19, #TRN_LAYERS]
    cmp     x0, x1
    b.ge    .giw_final
    ldr     x2, [x19, #TRN_LAYER_PARAMS]
    mul     x0, x0, x2
    ldr     x3, [x19, #TRN_POFF_LAYERS]
    add     x0, x0, x3
    lsl     x0, x0, #2
    ldr     x1, [x19, #TRN_PARAMS]
    add     x0, x0, x1
    str     x0, [sp, #144]
    /* ln1 = ones */
    mov     x1, x12
    bl      init_ones_f32
    /* wq/wk/wv std 0.02; wo std_res */
    ldr     x0, [x19, #TRN_LOFF_WQ]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x14
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [x19, #TRN_LOFF_WK]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x14
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [x19, #TRN_LOFF_WV]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x14
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [x19, #TRN_LOFF_WO]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x14
    ldr     s0, [sp, #128]
    mov     x2, x20
    bl      init_normal_f32
    /* ln2 = ones */
    ldr     x0, [x19, #TRN_LOFF_LN2]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x12
    bl      init_ones_f32
    /* wgate/wup std 0.02, wdown std_res */
    ldr     x0, [x19, #TRN_LOFF_WGATE]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x15
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [x19, #TRN_LOFF_WUP]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x15
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [x19, #TRN_LOFF_WDOWN]
    lsl     x0, x0, #2
    ldr     x1, [sp, #144]
    add     x0, x0, x1
    mov     x1, x15
    ldr     s0, [sp, #128]
    mov     x2, x20
    bl      init_normal_f32
    ldr     x0, [sp, #136]
    add     x0, x0, #1
    str     x0, [sp, #136]
    b       .giw_lp
.giw_final:
    /* final_ln ones */
    ldr     x0, [x19, #TRN_POFF_FINAL_LN]
    lsl     x0, x0, #2
    ldr     x1, [x19, #TRN_PARAMS]
    add     x0, x0, x1
    mov     x1, x12
    bl      init_ones_f32
    /* lm_head normal */
    ldr     x0, [x19, #TRN_POFF_LM_HEAD]
    lsl     x0, x0, #2
    ldr     x1, [x19, #TRN_PARAMS]
    add     x0, x0, x1
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x12
    ldr     s0, [x8, #MF_INIT_STD]
    mov     x2, x20
    bl      init_normal_f32
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #192
    ret

/* ------------------------------------------------------------------
 * void gpt_free(void)
 * ------------------------------------------------------------------ */
    .globl gpt_free
gpt_free:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    ldr     x0, [x19, #TRN_ACT_ARENA]
    cbz     x0, 1f
    ldr     x1, [x19, #TRN_ACT_ARENA_SZ]
    bl      sys_munmap
1:  ldr     x0, [x19, #TRN_PARAM_ARENA]
    cbz     x0, 2f
    ldr     x1, [x19, #TRN_PARAM_ARENA_SZ]
    bl      sys_munmap
2:  ldr     x0, [x19, #TRN_TOK_IDS]
    cbz     x0, 3f
    ldr     x1, [x19, #TRN_DATA_SIZE]
    bl      sys_munmap
3:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

/* ------------------------------------------------------------------
 * float gpt_forward(x_toks x0, y_toks x1, cur_B x2, cur_T x3,
 *                   compute_loss x4, write_dlogits x5) -> s0
 * locals: x86 [rsp+N] -> [sp,#N+128] (32=x,40=y,48=B,56=T,64=BT,
 *         72=loss,80=wdl,88=xstride,96=l,104=w,112=a,120=xin,128=xout)
 * ------------------------------------------------------------------ */
    .globl gpt_forward
gpt_forward:
    stp     x29, x30, [sp, #-352]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     x20, x21, [sp, #96]
    stp     x14, x15, [sp, #112]
    /* local base 128; frame needs 128+136 = 264 -> 272 (16-align) */
    stur x0, [sp, #128]              /* x_toks  (x86 rsp+32) */
    stur x1, [sp, #136]              /* y_toks */
    stur x2, [sp, #144]              /* cur_B */
    stur x3, [sp, #152]              /* cur_T */
    mul     x9, x2, x3
    stur x9, [sp, #160]              /* cur_BT */
    stur x4, [sp, #168]              /* compute_loss */
    stur x5, [sp, #176]              /* write_dlogits */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    ldr     x20, [x19, #TRN_DIM]
    ldr     x21, [x19, #TRN_HIDDEN]
    ldr     x9, [x19, #TRN_BT]
    mul     x9, x9, x20
    lsl     x9, x9, #2
    stur x9, [sp, #184]              /* layer_x_stride */
    /* 1. embedding lookup */
    ldur x8, [sp, #128]              /* x_toks */
    ldr     x9, [x19, #TRN_PARAMS]      /* tok_emb */
    ldr     x10, [x19, #TRN_BUF_LAYER_X]
    ldur x11, [sp, #160]             /* cur_BT */
    mov     x14, x20, lsl #2            /* D_bytes */
    mov     x15, xzr
.gf_emb:
    cmp     x15, x11
    b.ge    .gf_emb_done
    ldr     w0, [x8, x15, lsl #2]       /* tid */
    mul     x0, x0, x14
    add     x1, x9, x0                  /* src */
    mov     x2, xzr                     /* byte cursor */
2:  cmp     x2, x14
    b.ge    3f
    ldr     q0, [x1, x2]
    str     q0, [x10, x2]
    add     x2, x2, #16
    b       2b
3:  add     x10, x10, x14
    add     x15, x15, #1
    b       .gf_emb
.gf_emb_done:
    /* 2. layer loop */
    stur    xzr, [sp, #192]             /* l (x86 rsp+96 -> sp+192) */
.gf_lp:
    ldur x0, [sp, #192]
    ldr     x1, [x19, #TRN_LAYERS]
    cmp     x0, x1
    b.ge    .gf_layers_done
    /* cur_layer_w (x86 104 -> sp+232) */
    ldr     x2, [x19, #TRN_LAYER_PARAMS]
    mul     x2, x0, x2
    ldr     x3, [x19, #TRN_POFF_LAYERS]
    add     x2, x2, x3
    lsl     x2, x2, #2
    ldr     x3, [x19, #TRN_PARAMS]
    add     x2, x2, x3
    stur x2, [sp, #200]
    /* cur_layer_a (112 -> 240) */
    ldr     x3, [x19, #TRN_LACT_STRIDE]
    mul     x4, x0, x3
    ldr     x3, [x19, #TRN_BUF_LACT]
    add     x4, x4, x3
    stur x4, [sp, #208]
    /* x_in (120 -> 248), x_out (128 -> 256) */
    ldur x3, [sp, #184]
    mul     x5, x0, x3
    ldr     x6, [x19, #TRN_BUF_LAYER_X]
    add     x5, x5, x6
    stur x5, [sp, #216]
    add     x5, x5, x3
    stur x5, [sp, #224]
    mov     x27, x4                     /* cur_a */
    mov     x26, x2                     /* cur_w */
    /* 2a. rmsnorm fwd: (ln1_out, ln1_inv, x_in, W_ln1, BT, D, s0=eps) */
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_OFF_LN1_INV]
    add     x1, x27, x9
    ldur x2, [sp, #216]
    mov     x3, x26                     /* W_ln1 at LOFF 0 */
    ldur x4, [sp, #160]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    /* helper macro-ish: NT gemm with weight LOFF in x9-float */
    .set GF_LN1O, 0
    /* 2b. Q = ln1_out @ Wq^T */
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WQ]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x9, [x19, #TRN_OFF_Q]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    /* 2c. K */
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WK]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x9, [x19, #TRN_OFF_K]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    /* 2d. V */
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WV]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x9, [x19, #TRN_OFF_V]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    /* 2e. rope Q, rope K (is_bwd=0) */
    ldr     x9, [x19, #TRN_OFF_Q]
    add     x0, x27, x9
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldur x3, [sp, #144]
    ldur x4, [sp, #152]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x6, [x19, #TRN_HEAD_DIM]
    mov     x7, xzr
    bl      tp_rope_batch
    ldr     x9, [x19, #TRN_OFF_K]
    add     x0, x27, x9
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldur x3, [sp, #144]
    ldur x4, [sp, #152]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x6, [x19, #TRN_HEAD_DIM]
    mov     x7, xzr
    bl      tp_rope_batch
    /* 2f. mha_fwd(q,k,v,probs,att_out,B,T,H,hd,scale) */
    ldr     x9, [x19, #TRN_OFF_Q]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_OFF_K]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_OFF_V]
    add     x2, x27, x9
    ldr     x9, [x19, #TRN_OFF_PROBS]
    add     x3, x27, x9
    ldr     x9, [x19, #TRN_OFF_ATT_OUT]
    add     x4, x27, x9
    ldur x5, [sp, #144]              /* B */
    ldur x6, [sp, #152]              /* T */
    ldr     x7, [x19, #TRN_HEADS]
    ldr     x8, [x19, #TRN_HEAD_DIM]
    ldr     s0, [x19, #TRN_ATT_SCALE]
    bl      tp_mha_fwd
    /* 2g. O-proj -> DTMP; x_mid = x_in + DTMP */
    ldr     x9, [x19, #TRN_OFF_ATT_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WO]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    ldr     x9, [x19, #TRN_OFF_X_MID]
    add     x0, x27, x9
    ldur x1, [sp, #216]
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur x3, [sp, #160]
    mul     x3, x3, x20
    bl      vec_add3_f32_avx2
    /* 2h. ln2 rmsnorm */
    ldr     x9, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_OFF_LN2_INV]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_OFF_X_MID]
    add     x2, x27, x9
    ldr     x9, [x19, #TRN_LOFF_LN2]
    lsl     x9, x9, #2
    add     x3, x26, x9
    ldur x4, [sp, #160]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    /* 2i. gate, up */
    ldr     x9, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WGATE]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x9, [x19, #TRN_OFF_GATE]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mov     x4, x21
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    ldr     x9, [x19, #TRN_OFF_LN2_OUT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WUP]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x9, [x19, #TRN_OFF_UP]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mov     x4, x21
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    /* 2j. swiglu fwd: act = silu(gate)*up, n = BT*FF */
    ldr     x9, [x19, #TRN_OFF_ACT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_OFF_GATE]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_OFF_UP]
    add     x2, x27, x9
    ldur x3, [sp, #160]
    mul     x3, x3, x21
    bl      tp_swiglu_fwd
    /* 2k. down -> DTMP; x_out = x_mid + DTMP */
    ldr     x9, [x19, #TRN_OFF_ACT]
    add     x0, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WDOWN]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur x3, [sp, #160]
    mov     x4, x20
    mov     x5, x21
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    ldur x0, [sp, #224]
    ldr     x9, [x19, #TRN_OFF_X_MID]
    add     x1, x27, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur x3, [sp, #160]
    mul     x3, x3, x20
    bl      vec_add3_f32_avx2
    ldur x0, [sp, #192]
    add     x0, x0, #1
    stur x0, [sp, #192]
    b       .gf_lp
.gf_layers_done:
    /* 3. final rmsnorm(layer_x[L]) */
    ldr     x0, [x19, #TRN_LAYERS]
    ldur x1, [sp, #184]
    mul     x0, x0, x1
    ldr     x1, [x19, #TRN_BUF_LAYER_X]
    add     x0, x0, x1                  /* x_in = layer_x[L] */
    ldr     x2, [x19, #TRN_POFF_FINAL_LN]
    lsl     x2, x2, #2
    ldr     x3, [x19, #TRN_PARAMS]
    add     x3, x3, x2                  /* W_final_ln */
    mov     x9, x0                      /* save x (x0 slot reused) */
    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x1, [x19, #TRN_BUF_FINAL_INV]
    mov     x2, x9
    ldur x4, [sp, #160]
    mov     x5, x20
    ldr     s0, [x19, #TRN_RMS_EPS]
    bl      tp_rmsnorm_fwd
    /* 4. logits = final_out @ lm_head^T */
    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x9, [x19, #TRN_POFF_LM_HEAD]
    lsl     x9, x9, #2
    ldr     x1, [x19, #TRN_PARAMS]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_BUF_LOGITS]
    ldur x3, [sp, #160]
    ldr     x4, [x19, #TRN_VOCAB]
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    ldr     x7, [x19, #TRN_BUF_WT]
    bl      tp_sgemm_nt
    /* 5. cross-entropy */
    ldur x8, [sp, #168]
    cbz     x8, .gf_ret0
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_LOSSES]
    ldur x2, [sp, #136]              /* y_toks */
    ldur x3, [sp, #160]
    ldr     x4, [x19, #TRN_VOCAB]
    ldur x5, [sp, #176]
    bl      tp_cross_entropy_fwd_bwd
    b       .gf_ret
.gf_ret0:
    fmov    s0, wzr
.gf_ret:
    ldp     x14, x15, [sp, #112]
    ldp     x20, x21, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #352
    ret

/* ------------------------------------------------------------------
 * void gpt_backward(x_toks x0)
 * locals x86 [rsp+N] -> [sp,#N+96]: 152=x,160=BT,168=stride,176=l,
 *                                    184=cur_w,192=cur_dw,200=cur_a,208=xin
 * frame: 6 pairs (96) + 208 slack -> 288
 * ------------------------------------------------------------------ */
    .globl gpt_backward
gpt_backward:
    stp     x29, x30, [sp, #-352]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     x20, x21, [sp, #96]
    stp     x14, x15, [sp, #112]
    stur    x0, [sp, #152]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    ldr     x20, [x19, #TRN_DIM]
    ldr     x21, [x19, #TRN_HIDDEN]
    ldr     x9, [x19, #TRN_BT]
    stur    x9, [sp, #160]
    mul     x9, x9, x20
    lsl     x9, x9, #2
    stur    x9, [sp, #168]
    /* 0. zero grads */
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      zero_f32_avx2
    /* 1a. dW_lm += dlogits^T @ final_out (M=V,N=D,K=BT, flags=TA|B1=3) */
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x9, [x19, #TRN_POFF_LM_HEAD]
    lsl     x9, x9, #2
    ldr     x2, [x19, #TRN_GRADS]
    add     x2, x2, x9
    ldr     x3, [x19, #TRN_VOCAB]
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    /* 1b. DTMP = dlogits @ W_lm (M=BT,N=D,K=V, beta0) */
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x9, [x19, #TRN_POFF_LM_HEAD]
    lsl     x9, x9, #2
    ldr     x1, [x19, #TRN_PARAMS]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    ldr     x5, [x19, #TRN_VOCAB]
    mov     x6, #SGEMM_BETA_ZERO
    bl      tp_sgemm
    /* 2. final rmsnorm bwd: (dx, dw, dy, x, inv, w, N, D) */
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x9, [x19, #TRN_POFF_FINAL_LN]
    lsl     x9, x9, #2
    mov     x10, x9
    ldr     x11, [x19, #TRN_GRADS]
    add     x1, x11, x9                 /* dw */
    ldr     x11, [x19, #TRN_PARAMS]
    add     x5, x11, x9                 /* w */
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x9, [x19, #TRN_LAYERS]
    ldur    x11, [sp, #168]
    mul     x9, x9, x11                 /* layer_x[L] */
    ldr     x11, [x19, #TRN_BUF_LAYER_X]
    add     x3, x9, x11
    ldr     x4, [x19, #TRN_BUF_FINAL_INV]
    ldur    x6, [sp, #160]
    mov     x7, x20
    bl      tp_rmsnorm_bwd
    /* 3. reverse layer loop */
    ldr     x9, [x19, #TRN_LAYERS]
    sub     x9, x9, #1
    stur    x9, [sp, #176]
.gb_lp:
    ldur    x0, [sp, #176]
    cmp     x0, #0
    b.lt    .gb_after_layers
    /* cur_w 184, cur_dw 192, cur_a 200, cur_xin 208 */
    ldr     x2, [x19, #TRN_LAYER_PARAMS]
    mul     x2, x0, x2
    ldr     x3, [x19, #TRN_POFF_LAYERS]
    add     x2, x2, x3
    lsl     x2, x2, #2
    mov     x9, x2
    ldr     x10, [x19, #TRN_PARAMS]
    add     x10, x10, x2
    stur    x10, [sp, #184]
    ldr     x11, [x19, #TRN_GRADS]
    add     x11, x11, x9
    stur    x11, [sp, #192]
    ldr     x10, [x19, #TRN_LACT_STRIDE]
    mul     x10, x0, x10
    ldr     x11, [x19, #TRN_BUF_LACT]
    add     x10, x10, x11
    stur    x10, [sp, #200]
    ldur    x10, [sp, #168]
    mul     x0, x0, x10
    ldr     x11, [x19, #TRN_BUF_LAYER_X]
    add     x0, x0, x11
    stur    x0, [sp, #208]
    ldur    x27, [sp, #200]
    ldur    x26, [sp, #184]
    ldur    x28, [sp, #192]
    /* 3a MLP bwd — dW_down += DX^T @ act (M=D,N=FF,K=BT,TA|B1) */
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x9, [x19, #TRN_OFF_ACT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WDOWN]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x20
    mov     x4, x21
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    /* DTMP = DX @ W_down (M=BT,N=FF,K=D,B0) */
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x9, [x19, #TRN_LOFF_WDOWN]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DACT]
    ldur    x3, [sp, #160]
    mov     x4, x21
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    bl      tp_sgemm
    /* swiglu bwd (dg, du, da, gate, up, n=BT*FF) */
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x1, [x19, #TRN_BUF_DUP]
    ldr     x2, [x19, #TRN_BUF_DACT]
    ldr     x9, [x19, #TRN_OFF_GATE]
    add     x3, x27, x9
    ldr     x9, [x19, #TRN_OFF_UP]
    add     x4, x27, x9
    ldur    x5, [sp, #160]
    mul     x5, x5, x21
    bl      tp_swiglu_bwd
    /* dW_gate += DGATE^T @ ln2_out (M=FF,N=D,K=BT) */
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x9, [x19, #TRN_OFF_LN2_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WGATE]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x21
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    /* dW_up */
    ldr     x0, [x19, #TRN_BUF_DUP]
    ldr     x9, [x19, #TRN_OFF_LN2_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WUP]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x21
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    /* DTMP = DGATE@Wgate (B0) + DUP@Wup (B1), M=BT,N=D,K=FF */
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x9, [x19, #TRN_LOFF_WGATE]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x21
    mov     x6, #SGEMM_BETA_ZERO
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DUP]
    ldr     x9, [x19, #TRN_LOFF_WUP]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x21
    mov     x6, #SGEMM_BETA_ONE
    bl      tp_sgemm
    /* rmsnorm2 bwd: dx->DQ, dw at LOFF_LN2 */
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x9, [x19, #TRN_LOFF_LN2]
    lsl     x9, x9, #2
    add     x1, x28, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x9, [x19, #TRN_OFF_X_MID]
    add     x3, x27, x9
    ldr     x9, [x19, #TRN_OFF_LN2_INV]
    add     x4, x27, x9
    ldr     x9, [x19, #TRN_LOFF_LN2]
    lsl     x9, x9, #2
    add     x5, x26, x9
    ldur    x6, [sp, #160]
    mov     x7, x20
    bl      tp_rmsnorm_bwd
    /* DX += DQ */
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldur    x2, [sp, #160]
    mul     x2, x2, x20
    bl      vec_add_f32_avx2
    /* 3b attention bwd */
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x9, [x19, #TRN_OFF_ATT_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WO]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x20
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x9, [x19, #TRN_LOFF_WO]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    bl      tp_sgemm
    /* mha_bwd(do, q, k, v, p, dq, dk, dv, B, T, H, hd, scale) */
    ldr     x0, [x19, #TRN_BUF_DTMP]
    ldr     x9, [x19, #TRN_OFF_Q]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_OFF_K]
    add     x2, x27, x9
    ldr     x9, [x19, #TRN_OFF_V]
    add     x3, x27, x9
    ldr     x9, [x19, #TRN_OFF_PROBS]
    add     x4, x27, x9
    ldr     x5, [x19, #TRN_BUF_DQ]
    ldr     x6, [x19, #TRN_BUF_DK]
    ldr     x7, [x19, #TRN_BUF_DV]
    ldr     x8, [x19, #TRN_BATCH]
    ldur    x9, [sp, #160]              /* placeholder: T below */
    ldr     x9, [x19, #TRN_SEQ]
    mov     x10, x9                     /* T */
    ldr     x11, [x19, #TRN_HEADS]      /* H (x10=T, x9 free) */
    ldr     x9, [x19, #TRN_HEAD_DIM]    /* hd */
    ldr     s0, [x19, #TRN_ATT_SCALE]
    bl      tp_mha_bwd
    /* rope bwd dQ, dK */
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x6, [x19, #TRN_HEAD_DIM]
    mov     x7, #1
    bl      tp_rope_batch
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x6, [x19, #TRN_HEAD_DIM]
    mov     x7, #1
    bl      tp_rope_batch
    /* dW_q/k/v += D{Q,K,V}^T @ ln1_out */
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WQ]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x20
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WK]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x20
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DV]
    ldr     x9, [x19, #TRN_OFF_LN1_OUT]
    add     x1, x27, x9
    ldr     x9, [x19, #TRN_LOFF_WV]
    lsl     x9, x9, #2
    add     x2, x28, x9
    mov     x3, x20
    mov     x4, x20
    ldur    x5, [sp, #160]
    mov     x6, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    bl      tp_sgemm
    /* DTMP = DQ@Wq (B0) + DK@Wk (B1) + DV@Wv (B1) */
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x9, [x19, #TRN_LOFF_WQ]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ZERO
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x9, [x19, #TRN_LOFF_WK]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ONE
    bl      tp_sgemm
    ldr     x0, [x19, #TRN_BUF_DV]
    ldr     x9, [x19, #TRN_LOFF_WV]
    lsl     x9, x9, #2
    add     x1, x26, x9
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #160]
    mov     x4, x20
    mov     x5, x20
    mov     x6, #SGEMM_BETA_ONE
    bl      tp_sgemm
    /* rmsnorm1 bwd */
    ldr     x0, [x19, #TRN_BUF_DQ]
    mov     x1, x28                     /* dW_ln1 at LOFF 0 */
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldur    x3, [sp, #208]
    ldr     x9, [x19, #TRN_OFF_LN1_INV]
    add     x4, x27, x9
    mov     x5, x26                     /* W_ln1 */
    ldur    x6, [sp, #160]
    mov     x7, x20
    bl      tp_rmsnorm_bwd
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldur    x2, [sp, #160]
    mul     x2, x2, x20
    bl      vec_add_f32_avx2
    ldur    x9, [sp, #176]
    sub     x9, x9, #1
    stur    x9, [sp, #176]
    b       .gb_lp
.gb_after_layers:
    /* 4. embedding scatter-add */
    ldur    x8, [sp, #152]
    ldr     x9, [x19, #TRN_GRADS]
    ldr     x10, [x19, #TRN_BUF_DX]
    ldur    x11, [sp, #160]
    mov     x14, x20, lsl #2
    mov     x15, xzr
.gb_sc:
    cmp     x15, x11
    b.ge    .gb_done
    ldr     w0, [x8, x15, lsl #2]
    mul     x0, x0, x14
    add     x20, x9, x0                 /* dst (x20 scratch here; x20=D dies below) */
    mov     x2, xzr
4:  cmp     x2, x14
    b.ge    5f
    ldr     q0, [x20, x2]
    ldr     q1, [x10, x2]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x20, x2]
    add     x2, x2, #16
    b       4b
5:  add     x10, x10, x14
    add     x15, x15, #1
    b       .gb_sc
.gb_done:
    ldp     x14, x15, [sp, #112]
    ldp     x20, x21, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #352
    ret
/* ------------------------------------------------------------------
 * void gpt_adamw_step(float lr in s0)
 * frame 208: pairs 0..95, locals at 128:
 *   128 = lr f32, 132 = inv_bc1, 136 = inv_bc2, 144 = l, 152 = cursor
 * ------------------------------------------------------------------ */
    .globl gpt_adamw_step
gpt_adamw_step:
    stp     x29, x30, [sp, #-208]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     s0, [sp, #128]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    str     s0, [x19, #TRN_LAST_LR]
    adrp    x8, mc_block
    add     x8, x8, :lo12:mc_block
    /* grad clip */
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      tp_grad_norm
    str     s0, [x19, #TRN_LAST_GNORM]
    adrp    x8, mc_block                 /* x8 is caller-saved: reload —
                                           tp_grad_norm clobbered it */
    add     x8, x8, :lo12:mc_block
    ldr     s1, [x19, #TRN_GRAD_CLIP]
    fmov    s7, wzr
    fcmp    s1, s7
    ble     .gaw_no_clip
    ldr     s2, [x8, #MF_CLIP_EPS]
    fadd    s0, s0, s2
    fdiv    s1, s1, s0
    ldr     s2, [x8, #MF_ONE]
    fcmp    s1, s2
    b.ge    .gaw_no_clip
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      tp_vec_scale
.gaw_no_clip:
    adrp    x8, mc_block                 /* reload: tp_vec_scale clobbered
                                           x8 (ble path never set it dead) */
    add     x8, x8, :lo12:mc_block
    ldr     d0, [x19, #TRN_B1_POW]
    ldr     d1, [x8, #MD_BETA1]
    fmul    d0, d0, d1
    str     d0, [x19, #TRN_B1_POW]
    ldr     d2, [x8, #MD_ONE]
    fsub    d1, d2, d0
    fdiv    d1, d2, d1
    fcvt    s1, d1
    str     s1, [sp, #132]
    ldr     d0, [x19, #TRN_B2_POW]
    ldr     d1, [x8, #MD_BETA2]
    fmul    d0, d0, d1
    str     d0, [x19, #TRN_B2_POW]
    fsub    d1, d2, d0
    fdiv    d1, d2, d1
    fcvt    s1, d1
    str     s1, [sp, #136]
    ldr     x12, [x19, #TRN_DIM]
    ldr     x13, [x19, #TRN_HIDDEN]
    mul     x14, x12, x12
    add     x14, x14, x14
    add     x14, x14, x14               /* 4*D*D floats */
    mul     x15, x12, x13
    add     x9, x15, x15
    add     x15, x9, x15                /* 3*D*FF floats */
    str     xzr, [sp, #152]
    /* span(count-reg, wd-source): cursor in [sp,#152] */
    .macro  ADAMW_SPAN cnt, wdreg
        fmov    s1, \wdreg
        ldr     x9, [sp, #152]
        lsl     x3, x9, #2
        ldr     x4, [x19, #TRN_PARAMS]
        add     x0, x4, x3
        ldr     x4, [x19, #TRN_GRADS]
        add     x1, x4, x3
        ldr     x4, [x19, #TRN_OPT_M]
        add     x2, x4, x3
        ldr     x4, [x19, #TRN_OPT_V]
        add     x3, x4, x3
        mov     x4, \cnt
        ldr     s0, [sp, #128]
        ldr     s2, [sp, #132]
        ldr     s3, [sp, #136]
        bl      tp_adamw_range
        ldr     x9, [sp, #152]
        add     x9, x9, \cnt
        str     x9, [sp, #152]
    .endm
    ldr     x20, [x19, #TRN_VOCAB]
    mul     x20, x20, x12               /* V*D */
    ldr     w9, [x19, #TRN_WD]
    fmov    s9, w9
    ADAMW_SPAN x20, s9
    str     xzr, [sp, #144]
.gaw_lp:
    ldr     x0, [sp, #144]
    ldr     x1, [x19, #TRN_LAYERS]
    cmp     x0, x1
    b.ge    .gaw_tail
        ADAMW_SPAN x12, wzr
    ldr     w9, [x19, #TRN_WD]
    fmov    s9, w9
    ADAMW_SPAN x14, s9
    ADAMW_SPAN x12, wzr
    ldr     w9, [x19, #TRN_WD]
    fmov    s9, w9
    ADAMW_SPAN x15, s9
    ldr     x9, [sp, #144]
    add     x9, x9, #1
    str     x9, [sp, #144]
    b       .gaw_lp
.gaw_tail:
        ADAMW_SPAN x12, wzr
    ldr     w9, [x19, #TRN_WD]
    fmov    s9, w9
    ADAMW_SPAN x20, s9
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #208
    ret


/* ------------------------------------------------------------------
 * void gpt_sample(prompt x0, max_gen x1, temp s0, topp s1, rng x2)
 * frame 272; locals at 128:
 *  128 max_gen | 136 rng ptr | 144 temp | 148 topp | 152 1B echo scratch
 *  160 prompt | 168 tok_len | 176 gen_i | 184 cur_T | 192 next_tok
 * x19=g_trn x21=buf x23=tok_len x26=gen_i (callee set, all saved)
 * Byte->token + echo + id->byte go through the g_trn tables at fixed
 * TRN_BYTE_TO_ID / TRN_ID_TO_BYTE (928/672) — single adrp per use since
 * no page assumption is made anywhere in this file.
 * g_sample_capture / tui_sample_push_byte belong to tui.asm (unported):
 * weak-default to zero/none = always plain stdout.
 * ------------------------------------------------------------------ */
    .globl gpt_sample
    .weak   g_sample_capture
    .weak   tui_sample_push_byte
gpt_sample:
    stp     x29, x30, [sp, #-272]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stur    x1, [sp, #128]
    stur    x2, [sp, #136]
    stur    s0, [sp, #144]
    stur    s1, [sp, #148]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    adrp    x21, sample_tok_buf
    add     x21, x21, :lo12:sample_tok_buf
    mov     x22, x0                     /* prompt cursor */
    mov     x23, xzr                    /* tok_len */
    cbz     x22, .gs_empty
.gs_lp:
    ldrb    w24, [x22]
    cbz     w24, .gs_empty
    cmp     w24, #'\\'
    b.ne    .gs_emit
    ldrb    w0, [x22, #1]
    cmp     w0, #'n'
    b.ne    .gs_emit
    mov     w24, #10
    add     x22, x22, #1
.gs_emit:
    add     x22, x22, #1
    /* echo byte w24: push into the TUI sample buffer when capturing, else to
       stdout (mirrors x86 model.asm .p_emit capture hook) */
    adrp    x8, g_sample_capture
    add     x8, x8, :lo12:g_sample_capture
    ldr     x8, [x8]
    cbnz    x8, .gs_cap1
    sturb   w24, [sp, #152]
    mov     x0, #1
    add     x1, sp, #152
    mov     x2, #1
    bl      sys_write_all
    b       .gs_map1
.gs_cap1:
    mov     w0, w24
    bl      tui_sample_push_byte
.gs_map1:
    /* map byte -> token: tid = byte_to_id[b]; if tid >= V, tid = 0 */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldrb    w25, [x8, #TRN_BYTE_TO_ID]
    add     w25, w25, w24               /* byte_to_id[tok] = base + b — table
                                           starts at 928: index with b */
    /* correct addressing: table base + b */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    add     x8, x8, #TRN_BYTE_TO_ID
    ldrb    w25, [x8, x24]
    ldr     x8, [x19, #TRN_VOCAB]
    cmp     x25, x8
    mov     w0, wzr
    csel    w25, w25, w0, lo
    cmp     x23, #8192
    b.lt    .gs_store
    add     x0, x21, #4096*4            /* dst = front */
    mov     x1, x21
    add     x1, x1, #4096*4             /* src = back half */
    mov     x2, #4096
    bl      .gs_move
    mov     x23, #4096
.gs_store:
    str     w25, [x21, x23, lsl #2]
    add     x23, x23, #1
    b       .gs_lp
.gs_empty:
    cmp     x23, #4096
    b.le    .gs_fits
    sub     x1, x23, #4096
    add     x1, x21, x1, lsl #2
    mov     x0, x21
    mov     x2, #4096
    bl      .gs_move
    mov     x23, #4096
.gs_fits:
    cbnz    x23, .gs_start
    str     wzr, [x21]
    mov     x23, #1
.gs_start:
    mov     x26, xzr                    /* gen_i */
.gs_glp:
    ldur    x0, [sp, #128]
    cmp     x26, x0
    b.ge    .gs_done
    /* cur_T = min(tok_len, SEQ); start = tok_len - cur_T */
    ldr     x1, [x19, #TRN_SEQ]
    mov     x0, x23
    cmp     x0, x1
    csel    x24, x0, x1, lo             /* cur_T */
    sub     x2, x23, x24                /* start */
    add     x0, x21, x2, lsl #2         /* x_toks */
    mov     x1, xzr                     /* y_toks */
    mov     x2, #1                      /* B */
    mov     x3, x24                     /* T */
    mov     x4, xzr                     /* compute_loss */
    mov     x5, xzr                     /* write_dlogits */
    str     x24, [sp, #184]
    bl      gpt_forward
    /* last logits row */
    stur    s0, [sp, #160]              /* (unused slot; loss skipped) */
    ldr     x1, [x19, #TRN_VOCAB]
    sub     x0, x24, #1
    mul     x0, x0, x1
    lsl     x0, x0, #2
    ldr     x8, [x19, #TRN_BUF_LOGITS]
    add     x24, x8, x0                 /* logits ptr — x24 dies in calls?
                                           reload below via slot */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x1, [x8, #TRN_VOCAB]
    sub     x0, x24, #0
    /* temperature branch */
    ldur    s0, [sp, #144]
    fmov    s7, wzr
    fcmp    s0, s7
    ble     .gs_greedy
    /* sample_top_p(logits, probs, V, topp, rng) */
    ldur    x0, [sp, #184]
    sub     x0, x23, x0                 /* start (recompute) */
    /* logits = BUF_LOGITS + (cur_T-1)*V*4 — recompute from saved cur_T */
    ldur    x9, [sp, #184]              /* cur_T */
    ldr     x1, [x19, #TRN_VOCAB]
    sub     x9, x9, #1
    mul     x9, x9, x1
    lsl     x9, x9, #2
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_BUF_SAMPLE_P]
    mov     x2, x1
    ldr     x2, [x19, #TRN_VOCAB]
    ldur    s1, [sp, #148]
    ldur    x3, [sp, #136]
    bl      sample_top_p
    b       .gs_got
.gs_greedy:
    ldur    x9, [sp, #184]
    ldr     x1, [x19, #TRN_VOCAB]
    sub     x9, x9, #1
    mul     x9, x9, x1
    lsl     x9, x9, #2
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_VOCAB]
    bl      argmax_f32
.gs_got:
    stur    x0, [sp, #192]              /* next_tok (callee-saved across echo) */
    /* append with slide-by-one at 4096 */
    cmp     x23, #4096
    b.lt    .gs_app
    mov     x25, xzr
.gs_shift:
    cmp     x25, #4095
    b.ge    .gs_shdone
    ldr     w0, [x21, x25, lsl #2]      /* next element trick: copy i+1->i */
    add     x9, x25, #1
    ldr     w0, [x21, x9, lsl #2]
    str     w0, [x21, x25, lsl #2]
    add     x25, x25, #1
    b       .gs_shift
.gs_shdone:
    mov     x23, #4095
.gs_app:
    ldur    w0, [sp, #192]
    str     w0, [x21, x23, lsl #2]
    add     x23, x23, #1
    /* decode: byte = id_to_byte[tok] */
    ldur    x9, [sp, #192]
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    add     x8, x8, #TRN_ID_TO_BYTE
    ldrb    w24, [x8, x9]
    /* echo byte w24: push into the TUI sample buffer when capturing, else to
       stdout (mirrors x86 model.asm generation-loop capture hook) */
    adrp    x8, g_sample_capture
    add     x8, x8, :lo12:g_sample_capture
    ldr     x8, [x8]
    cbnz    x8, .gs_cap2
    sturb   w24, [sp, #152]
    mov     x0, #1
    add     x1, sp, #152
    mov     x2, #1
    bl      sys_write_all
    b       .gs_next2
.gs_cap2:
    mov     w0, w24
    bl      tui_sample_push_byte
.gs_next2:
    add     x26, x26, #1
    b       .gs_glp
.gs_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #272
    ret
.gs_move:                               /* x0=dst x1=src x2=count(u32) */
1:  ldr     w3, [x1], #4
    str     w3, [x0], #4
    subs    x2, x2, #1
    b.ne    1b
    ret
