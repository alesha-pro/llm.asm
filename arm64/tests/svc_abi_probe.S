/*
 * svc_abi_probe - do callee-saved guest registers survive inline svc under
 * qemu-user? AArch64 Linux guarantees x19-x30 across syscalls; qemu-user has
 * historically broken that for x28, x29, x30 depending on version and syscall
 * path. One line per syscall tested: MASK-<tag>=0xNNNN, bit i = reg x19+i
 * clobbered (bit9=x28, bit10=x29, bit11=x30). This port assumes the worst
 * case (0xe00) and spills x29/x30 around every inline svc. Measured on
 * qemu 10.2.1 main thread: 0x0000 for all three; the clobbering that bit
 * this port showed in worker threads and write-marker paths.
 * Built and run by tests/selftest.sh [3/4].
 */
    .globl _start
    .text
_start:
    mov     x19, #0xAA01
    mov     x20, #0xAA02
    mov     x21, #0xAA03
    mov     x22, #0xAA04
    mov     x23, #0xAA05
    mov     x24, #0xAA06
    mov     x25, #0xAA07
    mov     x26, #0xAA08
    mov     x27, #0xAA09
    mov     x28, #0xAA0A
    mov     x29, #0xAA0B
    mov     x30, #0xAA0C
    mov     x8, #124                  /* sched_yield */
    svc     #0
    mov     x9, xzr
    mov     x16, #0xAA01
    cmp     x19, x16
    b.eq    .LcY0
    orr     x9, x9, #1
.LcY0:
    mov     x16, #0xAA02
    cmp     x20, x16
    b.eq    .LcY1
    orr     x9, x9, #2
.LcY1:
    mov     x16, #0xAA03
    cmp     x21, x16
    b.eq    .LcY2
    orr     x9, x9, #4
.LcY2:
    mov     x16, #0xAA04
    cmp     x22, x16
    b.eq    .LcY3
    orr     x9, x9, #8
.LcY3:
    mov     x16, #0xAA05
    cmp     x23, x16
    b.eq    .LcY4
    orr     x9, x9, #16
.LcY4:
    mov     x16, #0xAA06
    cmp     x24, x16
    b.eq    .LcY5
    orr     x9, x9, #32
.LcY5:
    mov     x16, #0xAA07
    cmp     x25, x16
    b.eq    .LcY6
    orr     x9, x9, #64
.LcY6:
    mov     x16, #0xAA08
    cmp     x26, x16
    b.eq    .LcY7
    orr     x9, x9, #128
.LcY7:
    mov     x16, #0xAA09
    cmp     x27, x16
    b.eq    .LcY8
    orr     x9, x9, #256
.LcY8:
    mov     x16, #0xAA0A
    cmp     x28, x16
    b.eq    .LcY9
    orr     x9, x9, #512
.LcY9:
    mov     x16, #0xAA0B
    cmp     x29, x16
    b.eq    .LcY10
    orr     x9, x9, #1024
.LcY10:
    mov     x16, #0xAA0C
    cmp     x30, x16
    b.eq    .LcY11
    orr     x9, x9, #2048
.LcY11:
    adrp    x1, msgY
    add     x1, x1, :lo12:msgY
    add     x3, x1, #14
    mov     x2, x9
    mov     x4, #4
.LndY:
    and     x5, x2, #0xF
    lsr     x2, x2, #4
    add     x6, x5, #48
    add     x7, x5, #87
    cmp     x5, #9
    csel    x6, x7, x6, hi
    strb    w6, [x3]
    subs    x3, x3, #1
    subs    x4, x4, #1
    b.ne    .LndY
    mov     x0, #2
    mov     x2, #16
    mov     x8, #64
    svc     #0
    mov     x19, #0xAA01
    mov     x20, #0xAA02
    mov     x21, #0xAA03
    mov     x22, #0xAA04
    mov     x23, #0xAA05
    mov     x24, #0xAA06
    mov     x25, #0xAA07
    mov     x26, #0xAA08
    mov     x27, #0xAA09
    mov     x28, #0xAA0A
    mov     x29, #0xAA0B
    mov     x30, #0xAA0C
    mov     x0, #-1                   /* write to a bad fd (EBADF, full svc path) */
    adrp    x1, msgW
    add     x1, x1, :lo12:msgW
    mov     x2, #16
    mov     x8, #64
    svc     #0
    mov     x9, xzr
    mov     x16, #0xAA01
    cmp     x19, x16
    b.eq    .LcW0
    orr     x9, x9, #1
.LcW0:
    mov     x16, #0xAA02
    cmp     x20, x16
    b.eq    .LcW1
    orr     x9, x9, #2
.LcW1:
    mov     x16, #0xAA03
    cmp     x21, x16
    b.eq    .LcW2
    orr     x9, x9, #4
.LcW2:
    mov     x16, #0xAA04
    cmp     x22, x16
    b.eq    .LcW3
    orr     x9, x9, #8
.LcW3:
    mov     x16, #0xAA05
    cmp     x23, x16
    b.eq    .LcW4
    orr     x9, x9, #16
.LcW4:
    mov     x16, #0xAA06
    cmp     x24, x16
    b.eq    .LcW5
    orr     x9, x9, #32
.LcW5:
    mov     x16, #0xAA07
    cmp     x25, x16
    b.eq    .LcW6
    orr     x9, x9, #64
.LcW6:
    mov     x16, #0xAA08
    cmp     x26, x16
    b.eq    .LcW7
    orr     x9, x9, #128
.LcW7:
    mov     x16, #0xAA09
    cmp     x27, x16
    b.eq    .LcW8
    orr     x9, x9, #256
.LcW8:
    mov     x16, #0xAA0A
    cmp     x28, x16
    b.eq    .LcW9
    orr     x9, x9, #512
.LcW9:
    mov     x16, #0xAA0B
    cmp     x29, x16
    b.eq    .LcW10
    orr     x9, x9, #1024
.LcW10:
    mov     x16, #0xAA0C
    cmp     x30, x16
    b.eq    .LcW11
    orr     x9, x9, #2048
.LcW11:
    adrp    x1, msgW
    add     x1, x1, :lo12:msgW
    add     x3, x1, #14
    mov     x2, x9
    mov     x4, #4
.LndW:
    and     x5, x2, #0xF
    lsr     x2, x2, #4
    add     x6, x5, #48
    add     x7, x5, #87
    cmp     x5, #9
    csel    x6, x7, x6, hi
    strb    w6, [x3]
    subs    x3, x3, #1
    subs    x4, x4, #1
    b.ne    .LndW
    mov     x0, #2
    mov     x2, #16
    mov     x8, #64
    svc     #0
    mov     x19, #0xAA01
    mov     x20, #0xAA02
    mov     x21, #0xAA03
    mov     x22, #0xAA04
    mov     x23, #0xAA05
    mov     x24, #0xAA06
    mov     x25, #0xAA07
    mov     x26, #0xAA08
    mov     x27, #0xAA09
    mov     x28, #0xAA0A
    mov     x29, #0xAA0B
    mov     x30, #0xAA0C
    adrp    x0, fword
    add     x0, x0, :lo12:fword
    mov     x1, #0x80                 /* FUTEX_WAIT_PRIVATE */
    mov     w2, #1                    /* expect mismatch -> instant EAGAIN */
    adrp    x3, ts0
    add     x3, x3, :lo12:ts0
    mov     x4, xzr
    mov     x8, #98
    svc     #0
    mov     x9, xzr
    mov     x16, #0xAA01
    cmp     x19, x16
    b.eq    .LcF0
    orr     x9, x9, #1
.LcF0:
    mov     x16, #0xAA02
    cmp     x20, x16
    b.eq    .LcF1
    orr     x9, x9, #2
.LcF1:
    mov     x16, #0xAA03
    cmp     x21, x16
    b.eq    .LcF2
    orr     x9, x9, #4
.LcF2:
    mov     x16, #0xAA04
    cmp     x22, x16
    b.eq    .LcF3
    orr     x9, x9, #8
.LcF3:
    mov     x16, #0xAA05
    cmp     x23, x16
    b.eq    .LcF4
    orr     x9, x9, #16
.LcF4:
    mov     x16, #0xAA06
    cmp     x24, x16
    b.eq    .LcF5
    orr     x9, x9, #32
.LcF5:
    mov     x16, #0xAA07
    cmp     x25, x16
    b.eq    .LcF6
    orr     x9, x9, #64
.LcF6:
    mov     x16, #0xAA08
    cmp     x26, x16
    b.eq    .LcF7
    orr     x9, x9, #128
.LcF7:
    mov     x16, #0xAA09
    cmp     x27, x16
    b.eq    .LcF8
    orr     x9, x9, #256
.LcF8:
    mov     x16, #0xAA0A
    cmp     x28, x16
    b.eq    .LcF9
    orr     x9, x9, #512
.LcF9:
    mov     x16, #0xAA0B
    cmp     x29, x16
    b.eq    .LcF10
    orr     x9, x9, #1024
.LcF10:
    mov     x16, #0xAA0C
    cmp     x30, x16
    b.eq    .LcF11
    orr     x9, x9, #2048
.LcF11:
    adrp    x1, msgF
    add     x1, x1, :lo12:msgF
    add     x3, x1, #14
    mov     x2, x9
    mov     x4, #4
.LndF:
    and     x5, x2, #0xF
    lsr     x2, x2, #4
    add     x6, x5, #48
    add     x7, x5, #87
    cmp     x5, #9
    csel    x6, x7, x6, hi
    strb    w6, [x3]
    subs    x3, x3, #1
    subs    x4, x4, #1
    b.ne    .LndF
    mov     x0, #2
    mov     x2, #16
    mov     x8, #64
    svc     #0
    mov     x0, #0
    mov     x8, #94
    svc     #0
    .data
    .align 4
msgY:
    .ascii "MASK-YLD=0x0000"
    .byte 10
msgW:
    .ascii "MASK-WRT=0x0000"
    .byte 10
msgF:
    .ascii "MASK-FXT=0x0000"
    .byte 10
fword: .quad 0
ts0:   .quad 0, 1
