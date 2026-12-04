/* test_model.S — smoke/probe harness for the arm64 model.S port (wave 3).
 * One-shot: read a config blob, run layout->weights->fwd->bwd->adamw->fwd,
 * dump every stage's observable regions to stdout for the Python reference.
 *
 * stdin:  <II           magic=0x4D4F4432, hdrbytes=8+128+512+ (2*BT*4)
 *         128B g_trn[0..128) (u64 dims + f32 eps/theta/scale/clip/lr/wd +
 *                             u64 steps/warmup/cur_step/sample_only)
 *         512B vocab tables (id_to_byte 256, byte_to_id 256)
 *         BT u32 x_toks, BT u32 y_toks
 * stdout: rc(4) | g_trn(1216) | params(np*4) | loss(4) | losses(BT*4) |
 *         dlogits(BT*V*4) | grads(np*4) | g_trn2(1216) | loss2(4)
 */
    .arch armv8-a
    .include "trainer_constants.S"

    .set P_TOKX,  0
    .set P_TOKY,  65536
    .set P_CFG,   131072

    .bss
    .align 4
s_mystk:
    .zero 262272
    .balign 64
pool:
    .zero 1048576

    .text
    .globl _start
_start:
    /* switch to our own 256 KiB stack: forward+backward nesting overruns
     * the kernel-provided initial window (store -> SIGBUS at -1976B). */
    adrp    x8, s_mystk
    add     x8, x8, :lo12:s_mystk
    add     sp, x8, #262144
    sub     sp, sp, #16
    adrp    x19, pool
    add     x19, x19, :lo12:pool
    /* header: magic + total bytes of config payload */
    mov     x1, x19
    mov     x2, #8
    bl      rdall
    ldr     w8, [x19]                   /* magic — trusted */
    ldr     x9, [x19, #4]               /* cfg bytes = 128+512+2*BT*4 */
    /* read cfg into pool scratch */
    add     x1, x19, #P_CFG
    mov     x2, x9
    bl      rdall
    /* cfg base in a callee reg: pool+P_CFG exceeds the 12-bit window */
    adrp    x25, pool
    add     x25, x25, :lo12:pool
    add     x25, x25, #P_CFG
    /* splat: first 128B -> g_trn, next 512 -> tables, rest -> toks */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    mov     x9, x25
    mov     x10, #192/8
1:  ldr     x11, [x9], #8
    str     x11, [x8], #8
    subs    x10, x10, #1
    b.ne    1b
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    add     x8, x8, #TRN_ID_TO_BYTE
    add     x9, x25, #192
    mov     x10, #64
2:  ldr     x11, [x9], #8
    str     x11, [x8], #8
    subs    x10, x10, #1
    b.ne    2b
    /* toks */
    add     x1, x19, #P_TOKX
    add     x9, x25, #192 + 512
    ldr     x22, [x25, #TRN_BATCH]
    ldr     x23, [x25, #TRN_SEQ]
    mul     x24, x22, x23               /* BT */
    mov     x2, x24, lsl #2
    /* x_toks: already contiguous in cfg — copy */
    mov     x3, x9
    mov     x4, xzr
3:  cmp     x4, x2
    b.ge    4f
    ldr     w10, [x3], #4
    str     w10, [x1], #4
    add     x4, x4, #4
    b       3b
4:  /* y_toks */
    add     x1, x19, #P_TOKY
    add     x3, x9, x2                  /* src = after x_toks (x2 = BT*4) */
    mov     x4, xzr
5:  cmp     x4, x2
    b.ge    6f
    ldr     w10, [x3], #4
    str     w10, [x1], #4
    add     x4, x4, #4
    b       5b
6:
    bl      gpt_init_layout
    /* dump rc */
    fmov    w8, s0
    stp     w0, w8, [sp, #-16]!
    adrp    x8, s_rc
    add     x8, x8, :lo12:s_rc
    ldr     w0, [sp], #16
    str     w0, [x8]
    adrp    x1, s_rc
    add     x1, x1, :lo12:s_rc
    mov     x2, #4
    bl      wrall
    adrp    x1, g_trn
    add     x1, x1, :lo12:g_trn
    mov     x2, #TRN_SIZE
    bl      wrall
    /* params */
    bl      gpt_init_weights
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x22, [x8, #TRN_N_PARAMS]
    ldr     x1, [x8, #TRN_PARAMS]
    mov     x2, x22, lsl #2
    bl      wrall
    /* forward with loss + dlogits */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    mov     x0, x19
    add     x0, x0, #P_TOKX
    mov     x1, x19
    add     x1, x1, #P_TOKY
    mov     x2, x22                     /* B */
    /* reload B/T — x22 taken as np; redo */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x2, [x8, #TRN_BATCH]
    ldr     x3, [x8, #TRN_SEQ]
    mov     x4, #1
    mov     x5, #1
    bl      gpt_forward
    adrp    x8, s_loss
    add     x8, x8, :lo12:s_loss
    str     s0, [x8]
    adrp    x1, s_loss
    add     x1, x1, :lo12:s_loss
    mov     x2, #4
    bl      wrall
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x1, [x8, #TRN_BUF_LOSSES]
    ldr     x2, [x8, #TRN_BT]
    lsl     x2, x2, #2
    bl      wrall
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x1, [x8, #TRN_BUF_LOGITS]
    ldr     x2, [x8, #TRN_BT]
    ldr     x3, [x8, #TRN_VOCAB]
    mul     x2, x2, x3
    lsl     x2, x2, #2
    bl      wrall
    /* backward */
    mov     x0, x19
    add     x0, x0, #P_TOKY
    bl      gpt_backward
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     x1, [x8, #TRN_GRADS]
    ldr     x2, [x8, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      wrall
    /* adamw step + second forward */
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    ldr     s0, [x8, #TRN_LR_MAX]
    bl      gpt_adamw_step
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    adrp    x1, g_trn
    add     x1, x1, :lo12:g_trn
    mov     x2, #TRN_SIZE
    bl      wrall
    adrp    x8, g_trn
    add     x8, x8, :lo12:g_trn
    mov     x0, x19
    add     x0, x0, #P_TOKX
    mov     x1, x19
    add     x1, x1, #P_TOKY
    ldr     x2, [x8, #TRN_BATCH]
    ldr     x3, [x8, #TRN_SEQ]
    mov     x4, #1
    mov     x5, #0
    bl      gpt_forward
    adrp    x8, s_loss
    add     x8, x8, :lo12:s_loss
    str     s0, [x8]
    adrp    x1, s_loss
    add     x1, x1, :lo12:s_loss
    mov     x2, #4
    bl      wrall
    /* exit_group(0): pool workers inherit the stdout fd — a plain
       exit(93) would leave them holding the pipe open forever */
    mov     x8, #94
    mov     x0, #0
    svc     #0

/* minimal read-all/write-all (same contract as test_kernels.S) */
rdall:
    stp     x19, x30, [sp, #-32]!
    stp     x20, x21, [sp, #16]
    mov     x20, x1
    mov     x21, x2
1:  mov     x0, #0
    mov     x1, x20
    mov     x2, x21
    mov     x8, #63
    svc     #0
    cbz     x0, .rd_eof
    adds    x0, x0, #0
    blt     .rd_eof
    add     x20, x20, x0
    sub     x21, x21, x0
    cbnz    x21, 1b
.rd_eof:
    ldp     x20, x21, [sp, #16]
    ldp     x19, x30, [sp], #32
    ret
wrall:
    stp     x19, x30, [sp, #-32]!
    stp     x20, x21, [sp, #16]
    mov     x20, x1
    mov     x21, x2
1:  mov     x0, #1
    mov     x1, x20
    mov     x2, x21
    mov     x8, #64
    svc     #0
    add     x20, x20, x0
    sub     x21, x21, x0
    cbnz    x21, 1b
    ldp     x20, x21, [sp, #16]
    ldp     x19, x30, [sp], #32
    ret

    .bss
    .balign 8
s_rc:   .zero 8
s_loss: .zero 8
