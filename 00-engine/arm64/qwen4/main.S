/* Qwen4 static AArch64 Linux reference CLI.
 *
 * Interface: qwen4 MAIN PLE COUNT ID [ID ...]
 * Each COUNT and ID is strict unsigned decimal. COUNT >= 1, IDs are in
 * 0..248319, and the number of IDs plus COUNT is at most 64
 * (2048 under GB_RESIDENT).
 * Greedy tokens print one per line on stdout and stop after an EOG token.
 */

    .equ    SYS_EXIT, 93

    .text
    .globl  _start
    .type   _start, %function

.macro address reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

/* parse_dec(str x0, max x1) -> value x0, w1 = 0 ok or 1 rejected.
 * Callers pass max <= 248319, so x4 * 10 + digit cannot wrap. */
parse_dec:
    mov     x2, x0
    ldrb    w3, [x2]
    cbz     w3, .Lpd_bad
    mov     x4, xzr
    mov     x5, #10
.Lpd_loop:
    ldrb    w3, [x2]
    cbz     w3, .Lpd_ok
    sub     w6, w3, #'0'
    cmp     w6, #9
    b.hi    .Lpd_bad
    madd    x4, x4, x5, x6
    cmp     x4, x1
    b.hi    .Lpd_bad
    add     x2, x2, #1
    b       .Lpd_loop
.Lpd_ok:
    mov     x0, x4
    mov     w1, wzr
    ret
.Lpd_bad:
    mov     x0, xzr
    mov     w1, #1
    ret

/* argmax_finite(x0=logits[248320]) -> x0=index, w1=0 ok or 1 non-finite logit.
 * Rejects the whole step if any logit is NaN or +/-Inf by testing the
 * exponent bits. Ties keep the first. */
argmax_finite:
    movz    x9, #0x0003, lsl #16
    movk    x9, #0xCA00
    mov     x2, xzr
    mov     x3, xzr
    mov     w4, wzr
.Laf_loop:
    cmp     x2, x9
    b.hs    .Laf_done
    ldr     w5, [x0, x2, lsl #2]
    lsr     w6, w5, #23
    and     w6, w6, #0xff
    cmp     w6, #0xff
    b.eq    .Laf_bad
    fmov    s0, w5
    cbnz    w4, .Laf_cmp
    fmov    s1, s0
    mov     x3, x2
    mov     w4, #1
    b       .Laf_next
.Laf_cmp:
    fcmp    s0, s1
    b.gt    .Laf_set
    b       .Laf_next
.Laf_set:
    fmov    s1, s0
    mov     x3, x2
.Laf_next:
    add     x2, x2, #1
    b       .Laf_loop
.Laf_done:
    cbz     w4, .Laf_bad
    mov     x0, x3
    mov     w1, wzr
    ret
.Laf_bad:
    mov     x0, xzr
    mov     w1, #1
    ret

_start:
    mov     x29, xzr
    mov     x30, xzr
    mov     x19, sp
    ldr     x20, [x19]                  /* argc */
.ifdef GB_RESIDENT
    mov     x28, xzr                    /* 0 = no --preload flag */
    cmp     x20, #2
    b.lo    .Lflag_done                 /* no argv[1] */
    ldr     x9, [x19, #16]              /* argv[1] */
    cbz     x9, .Lflag_done
    mov     x10, xzr
    address x11, flag_preload
.Lflag_cmp:
    ldrb    w12, [x9, x10]
    ldrb    w13, [x11, x10]
    cmp     w12, w13
    b.ne    .Lflag_malformed
    cbz     w12, .Lflag_yes
    add     x10, x10, #1
    cmp     x10, #10
    b.lo    .Lflag_cmp
.Lflag_malformed:
    ldrb    w12, [x9]
    cmp     w12, #'-'
    b.ne    .Lflag_done
    ldrb    w12, [x9, #1]
    cmp     w12, #'-'
    b.ne    .Lflag_done
    b       .Lusage_error               /* unknown -- flag */
.Lflag_yes:
    mov     x28, #1
    add     x19, x19, #8
    sub     x20, x20, #1
.Lflag_done:
.endif
    cmp     x20, #5                     /* MAIN PLE COUNT ID */
    b.lo    .Lusage_error
.ifdef GB_RESIDENT
    cmp     x20, #2051                  /* 2047 IDs plus one minimum COUNT */
.else
    cmp     x20, #67                    /* 63 IDs plus one minimum COUNT */
.endif
    b.hi    .Lbounds_error
    ldr     x22, [x19, #16]             /* argv[1] main path */
    ldr     x23, [x19, #24]             /* argv[2] ple path */
    cbz     x22, .Lusage_error
    cbz     x23, .Lusage_error
    sub     x24, x20, #4                /* prompt ID count */
    ldr     x0, [x19, #32]              /* argv[3] COUNT */
    cbz     x0, .Lbounds_error
.ifdef GB_RESIDENT
    mov     x1, #2048
.else
    mov     x1, #64
.endif
    bl      parse_dec
    cbnz    w1, .Lbounds_error
    cbz     x0, .Lbounds_error          /* COUNT >= 1 */
    mov     x25, x0
    add     x9, x24, x25
.ifdef GB_RESIDENT
    cmp     x9, #2048                   /* IDs + COUNT <= 2048 */
.else
    cmp     x9, #64                     /* IDs + COUNT <= 64 */
.endif
    b.hi    .Lbounds_error

    address x26, token_hist
    mov     x27, xzr
.Lids_loop:
    cmp     x27, x24
    b.hs    .Lids_done
    add     x8, x19, #40                /* argv[4] */
    ldr     x0, [x8, x27, lsl #3]
    cbz     x0, .Lbounds_error
    movz    x1, #0x0003, lsl #16        /* 248319 */
    movk    x1, #0xC9FF
    bl      parse_dec
    cbnz    w1, .Lbounds_error
    str     w0, [x26, x27, lsl #2]
    add     x27, x27, #1
    b       .Lids_loop
.Lids_done:
    mov     x0, x22
    mov     x1, x23
    bl      q4_load
    cbnz    w0, .Lload_error
    .ifdef GB_RESIDENT
    cbz     x28, .Lskip_preload
    bl      gb_resident
    cbnz    w0, q4_gpu_error
.Lskip_preload:
    .endif

    mov     x27, xzr                    /* position */
.ifdef GB10
    sub     x28, x24, #1                /* prompt positions to prefill */
.Lprefill_loop:
    cmp     x28, #2
    b.lo    .Lprefill_tail
    mov     x9, #8
    cmp     x28, x9
    csel    x21, x28, x9, lo            /* batch = min(remaining, 8) */
    mov     x0, x26
    mov     w1, w27
    mov     w2, w21
    bl      q4_prefill
    add     x27, x27, x21
    sub     x28, x28, x21
    b       .Lprefill_loop
.Lprefill_tail:
    cbz     x28, .Lprompt_last
    mov     x0, x26
    mov     w1, w27
    mov     w2, wzr                     /* skip output HC and head */
    bl      q4_step
    add     x27, x27, #1
.else
.Lprompt_pre:
    sub     x9, x24, #1
    cmp     x27, x9
    b.hs    .Lprompt_last
    mov     x0, x26
    mov     w1, w27
    mov     w2, wzr                     /* skip output HC and head */
    bl      q4_step
    add     x27, x27, #1
    b       .Lprompt_pre
.endif
.Lprompt_last:
    mov     x0, x26
    mov     w1, w27
    mov     w2, #1
    bl      q4_step
    cbz     x0, .Lstep_error
    mov     x28, x0                     /* logits */
    .ifdef DUMP_LOGITS
    mov     x0, #2
    mov     x1, x28
    movz    x2, #0x000F, lsl #16        /* 248320 * 4 = 993280 */
    movk    x2, #0x2800
    bl      sys_write_all
    cbnz    x0, .Lwrite_error
    .endif

    mov     x20, xzr                    /* generated index */
.Lgen_loop:
    mov     x0, x28
    bl      argmax_finite
    cbnz    w1, .Lfinite_error
    mov     x21, x0                     /* greedy token */
    mov     x0, #1
    mov     x1, x21
    bl      write_u64
    cbnz    x0, .Lwrite_error
    mov     x0, #1
    address x1, newline
    bl      write_cstr
    cbnz    x0, .Lwrite_error
    movz    w9, #0x0003, lsl #16        /* 248046 */
    movk    w9, #0xC8EE
    cmp     w21, w9
    b.eq    .Ldone_ok
    movz    w9, #0x0003, lsl #16        /* 248044 */
    movk    w9, #0xC8EC
    cmp     w21, w9
    b.eq    .Ldone_ok
    add     x9, x20, #1
    cmp     x9, x25
    b.hs    .Ldone_ok
    add     x27, x24, x20               /* next position */
    str     w21, [x26, x27, lsl #2]
    mov     x0, x26
    mov     w1, w27
    mov     w2, #1
    bl      q4_step
    cbz     x0, .Lstep_error
    mov     x28, x0
    add     x20, x20, #1
    b       .Lgen_loop

.Lusage_error:
    address x1, msg_usage
    b       .Lfail
.Lbounds_error:
    address x1, msg_bounds
    b       .Lfail
.Lload_error:
    address x1, msg_load
    b       .Lfail
.ifdef GB10
    .globl  q4_gpu_error
    .type   q4_gpu_error, %function
q4_gpu_error:
.endif
.Lstep_error:
    address x1, msg_step
    b       .Lfail
.Lfinite_error:
    address x1, msg_finite
    b       .Lfail
.Lwrite_error:
    address x1, msg_write
.Lfail:
    mov     x0, #2
    bl      write_cstr
    mov     x0, #1
    b       .Lexit
.Ldone_ok:
    mov     x0, xzr
.Lexit:
    mov     x8, #SYS_EXIT
    svc     #0
    b       .Lexit

    .section .rodata
msg_usage:
    .ifdef GB_RESIDENT
    .asciz  "usage: qwen4 [--preload] MAIN PLE COUNT ID [ID ...]\n"
    .else
    .asciz  "usage: qwen4 MAIN PLE COUNT ID [ID ...]\n"
    .endif
msg_bounds:
    .asciz  "error: invalid count or token id\n"
msg_load:
    .asciz  "error: failed to load model files\n"
msg_step:
    .asciz  "error: inference step failed\n"
msg_finite:
    .asciz  "error: logits contain NaN or Inf\n"
msg_write:
    .asciz  "error: output write failed\n"
newline:
    .asciz  "\n"
    .ifdef GB_RESIDENT
flag_preload:
    .asciz  "--preload"
    .endif

    .bss
    .balign 4
token_hist:
.ifdef GB_RESIDENT
    .space  2048 * 4
.else
    .space  64 * 4
.endif
