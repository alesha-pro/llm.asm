/*
 * GB_RESIDENT batch-node helpers.
 * A batch node is a 144-byte record: 128 bytes of kernel c0 args followed
 * by four dispatch words [kernel ID, grid X, threads, grid Y].
 * GB_NODE clobbers w9, w10 and x12; id and grid may be GAS
 * immediates (#imm) or 32-bit registers.
 */
    .macro GB_NODE index, id, grid
    mov     w9, \id
    mov     w10, \grid
    add     x12, sp, #(\index * 144)
    stp     w9, w10, [x12, #128]
    mov     w9, #128
    mov     w10, #1
    stp     w9, w10, [x12, #136]
    .endm

/* Zero count whole 144-byte nodes (2 or 3) in 16-byte stores. */
    .macro GB_ZERO_NODES count
    movi    v0.16b, #0
    mov     x9, sp
    mov     w10, #(\count * 9)
.Lgb_zero\@:
    str     q0, [x9], #16
    subs    w10, w10, #1
    b.ne    .Lgb_zero\@
    .endm
