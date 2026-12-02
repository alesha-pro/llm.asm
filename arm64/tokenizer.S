/*
 * tokenizer.S — arm64 port of shared/tokenizer.asm
 */
    .include "constants.inc"

    .extern g_ctx, sys_write_all, str_len

    .text

/* uint64 tok_encode_bpe(text x0, len x1, out x2, max x3) */
    .globl tok_encode_bpe
tok_encode_bpe:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    cmp     x1, x3
    csel    x1, x3, x1, hi                  /* n = min(len, max) */
    cbz     x1, .tb_zero
    mov     x24, x0                         /* text */
    mov     x22, x1                         /* n */
    mov     x19, x2                         /* out */
    adrp    x9, g_ctx
    add     x9, x9, :lo12:g_ctx
    ldr     x20, [x9, #CTX_B2T_PTR]
    ldr     x21, [x9, #CTX_HT_PTR]
    ldr     x23, [x9, #CTX_HT_MASK]
    ldr     x25, =FIB_MULT_64
    mov     x2, xzr
.tb_map:
    cmp     x2, x22
    b.hs    .tb_bpe
    ldrb    w4, [x24, x2]
    ldr     w4, [x20, x4, lsl #2]
    str     w4, [x19, x2, lsl #2]
    add     x2, x2, #1
    b       .tb_map

.tb_bpe:
    cmp     x22, #2
    b.lt    .tb_done
    ldr     w26, =HT_EMPTY_RANK             /* best_rank */
    mov     x27, #-1                        /* best_idx */
    mov     w0, wzr                         /* x0 scratch for merged id — use x4 */
    mov     x4, xzr                         /* (keep merged in x4, no clash) */
    sub     x5, x22, #1                     /* limit */
    mov     x6, xzr                         /* i */
.tb_scan:
    cmp     x6, x5
    b.hs    .tb_scan_done
    add     x7, x19, x6, lsl #2
    ldr     w8, [x7]
    ldr     w9, [x7, #4]
    lsl     x8, x8, #32
    orr     x8, x8, x9                      /* key = (toks[i]<<32)|toks[i+1] */
    mul     x10, x8, x25
    lsr     x10, x10, #HT_SHIFT             /* slot */
.tb_probe:
    add     x11, x21, x10, lsl #4           /* entry ptr */
    ldr     w12, [x11, #HT_RANK]
    ldr     w13, =HT_EMPTY_RANK
    cmp     w12, w13
    b.eq    .tb_next                        /* empty -> miss */
    ldr     x13, [x11, #HT_KEY]
    cmp     x13, x8
    b.eq    .tb_found
    add     x10, x10, #1
    and     x10, x10, x23
    b       .tb_probe
.tb_found:
    cmp     w12, w26
    b.hs    .tb_next
    mov     w26, w12                        /* best_rank = rank */
    mov     x27, x6                         /* best_idx = i */
    ldr     w4, [x11, #HT_MERGED]
.tb_next:
    add     x6, x6, #1
    b       .tb_scan
.tb_scan_done:
    cmp     x27, #0
    b.lt    .tb_done
    /* apply merge at x27 */
    add     x7, x19, x27, lsl #2
    str     w4, [x7]
    add     x6, x27, #1                     /* j */
    sub     x5, x22, #1                     /* j < n-1 */
.tb_shift:
    cmp     x6, x5
    b.hs    .tb_shift_done
    add     x7, x19, x6, lsl #2
    ldr     w8, [x7, #4]
    str     w8, [x7]
    add     x6, x6, #1
    b       .tb_shift
.tb_shift_done:
    sub     x22, x22, #1
    b       .tb_bpe
.tb_done:
    mov     x0, x22
    b       .tb_exit
.tb_zero:
    mov     x0, xzr
.tb_exit:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* uint64 tok_build_chat_prompt(prompt x0, out x1, max x2, raw x3, think x4) */
    .globl tok_build_chat_prompt
tok_build_chat_prompt:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    mov     x19, x0                         /* prompt */
    mov     x20, x1                         /* out */
    mov     x21, x2                         /* max */
    mov     x22, x3                         /* raw */
    mov     x23, x4                         /* think */
    bl      str_len                         /* x0=prompt in; returns len */
    mov     x24, x0
    cbnz    x22, .tcp_raw
    /* prefix */
    ldr     w9, =TOK_IM_START
    str     w9, [x20]
    ldr     w9, =TOK_USER
    str     w9, [x20, #4]
    ldr     w9, =TOK_NL
    str     w9, [x20, #8]
    mov     x0, x19
    mov     x1, x24
    add     x2, x20, #12
    sub     x3, x21, #16
    bl      tok_encode_bpe
    add     x5, x0, #3                      /* count */
    ldr     w9, =TOK_IM_END
    str     w9, [x20, x5, lsl #2]
    add     x6, x5, #1
    ldr     w9, =TOK_NL
    str     w9, [x20, x6, lsl #2]
    add     x6, x5, #2
    ldr     w9, =TOK_IM_START
    str     w9, [x20, x6, lsl #2]
    add     x6, x5, #3
    ldr     w9, =TOK_ASSISTANT
    str     w9, [x20, x6, lsl #2]
    add     x7, x5, #4
    ldr     w9, =TOK_NL
    str     w9, [x20, x7, lsl #2]
    add     x5, x5, #5
    cbnz    x23, .tcp_ret
    ldr     w9, =TOK_THINK_START
    str     w9, [x20, x5, lsl #2]
    add     x6, x5, #1
    ldr     w9, =TOK_NL2
    str     w9, [x20, x6, lsl #2]
    add     x7, x5, #2
    ldr     w9, =TOK_THINK_END
    str     w9, [x20, x7, lsl #2]
    add     x8, x5, #3
    ldr     w9, =TOK_NL2
    str     w9, [x20, x8, lsl #2]
    add     x5, x5, #4
.tcp_ret:
    mov     x0, x5
    b       .tcp_exit
.tcp_raw:
    mov     x0, x19
    mov     x1, x24
    mov     x2, x20
    mov     x3, x21
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    b       tok_encode_bpe                  /* tail */
.tcp_exit:
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* void tok_write_stdout(uint32 tid x0) */
    .globl tok_write_stdout
tok_write_stdout:
    stp     x29, x30, [sp, #-32]!
    adrp    x9, g_ctx
    add     x9, x9, :lo12:g_ctx
    ldr     x10, [x9, #CTX_VOCAB_SIZE]
    cmp     x0, x10
    b.hs    .tws_ret
    ldr     x11, [x9, #CTX_TOK_OFFS_PTR]
    ldr     w12, [x11, x0, lsl #2]          /* start */
    add     x8, x0, #1
    ldr     w13, [x11, x8, lsl #2]          /* end */
    sub     x13, x13, x12                   /* len */
    cbz     x13, .tws_ret
    ldr     x14, [x9, #CTX_TOK_BYTES_PTR]
    add     x14, x14, x12
    mov     x0, #1
    mov     x1, x14
    mov     x2, x13
    bl      sys_write_all
.tws_ret:
    ldp     x29, x30, [sp], #32
    ret
