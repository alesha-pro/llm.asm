/* test_sgemm.S — one job per process: stdin = header | A | B | C_seed, run
 * tp_sgemm (or transpose mode), write the full C buffer to stdout.
 * header: magic u32 (0=sgemm 1=transpose), flags u32, M u64, N u64, K u64.
 * transpose mode: M=rows N=cols, no C.
 */
    .text
    .globl _start
_start:
    adrp    x19, hdr
    add     x19, x19, :lo12:hdr
    /* read 24-byte header */
    mov     x1, x19
    mov     x2, #32
    bl      .Lrdall
    ldr     w20, [x19]                  /* magic */
    ldr     w21, [x19, #4]              /* flags */
    ldr     x22, [x19, #8]              /* M */
    ldr     x23, [x19, #24]             /* K */
    ldr     x25, [x19, #16]             /* N (A-size depends on it in mode 1) */
    /* read A: M*K floats for sgemm, M*N for transpose */
    adrp    x24, buf
    add     x24, x24, :lo12:buf         /* A */
    mov     x1, x24
    mul     x2, x22, x23
    cmp     w20, #1
    b.ne    3f
    mul     x2, x22, x25                /* transpose job: rows x cols */
3:  lsl     x2, x2, #2
    bl      .Lrdall
    /* read B: K*N floats */
    adrp    x26, buf
    add     x26, x26, :lo12:buf
    ldr     x9, =65536
    add     x26, x26, x9                /* B = buf + 64Ki floats? sizing: see .bss */
    mov     x1, x26
    mul     x2, x23, x25
    lsl     x2, x2, #2
    bl      .Lrdall
    cmp     w20, #1
    b.eq    .Lt_mode
    /* read C seed */
    ldr     x9, =131072
    adrp    x27, buf
    add     x27, x27, :lo12:buf
    add     x27, x27, x9
    mov     x1, x27
    mul     x2, x22, x25
    lsl     x2, x2, #2
    bl      .Lrdall
    mov     x0, x24
    mov     x1, x26
    mov     x2, x27
    mov     x3, x22
    mov     x4, x25
    mov     x5, x23
    mov     x6, x21
    bl      tp_sgemm
    mov     x0, #1
    mov     x1, x27
    mul     x2, x22, x25
    lsl     x2, x2, #2
    mov     x8, #64                     /* sys_write */
    svc     #0
    b       .Lexit
.Lt_mode:
    mov     x0, x24
    mov     x1, x26                     /* reuse B region as dst */
    mov     x2, x22
    mov     x3, x25
    bl      tp_transpose_f32
    mov     x0, #1
    mov     x1, x26
    mul     x2, x22, x25
    lsl     x2, x2, #2
    mov     x8, #64
    svc     #0
    b       .Lexit                      /* fall-through into .Lrdall = EOF spin */
.Lrdall:                       /* x1=buf, x2=len; loops over short reads */
    cbz     x2, 2f                      /* zero-length region: never issue a read
                                           (EOF + b.le-retry would spin forever) */
1:  mov     x0, xzr
    mov     x8, #63
    svc     #0
    cmp     x0, #0
    b.le    1b                          /* retry on 0/EOF-race and on errors alike:
                                           our sizes are known, a real failure hangs and
                                           the harness timeout reports it */
    add     x1, x1, x0
    subs    x2, x2, x0
    b.ne    1b
2:  ret
.Lexit:
    mov     x0, xzr
    mov     x8, #94                     /* exit_group */
    svc     #0

    .bss
    .align 6
hdr:    .space 32
buf:    .space 262144                   /* A(<=64Ki floats=256KB? M*K*4) — jobs limited */
    .align 6
