/* t4repro: thread-pool microtest - tp_init(4), one dispatched job (M=4,K=32),
 * expects I,Q,M,"OK n=4", clean shutdown. Built by tests/selftest.sh. */
    .globl _start
    .extern tp_init, tp_matmul_q8_0, tp_shutdown, sys_write_all
    .text
_start:
    mov     x0, #4
    bl      tp_init
    mov     x19, x0
    mov     x0, #2
    adrp    x1, msgI
    add     x1, x1, :lo12:msgI
    mov     x2, #1
    bl      sys_write_all
    adrp    x0, wbuf
    add     x0, x0, :lo12:wbuf
    adrp    x1, xbuf
    add     x1, x1, :lo12:xbuf
    adrp    x2, obuf
    add     x2, x2, :lo12:obuf
    mov     x3, #4                      /* M=4 */
    mov     x4, #32                     /* K=32 */
    bl      tp_matmul_q8_0
    mov     x0, #2
    adrp    x1, msgQ
    add     x1, x1, :lo12:msgQ
    mov     x2, #1
    bl      sys_write_all
    mov     x0, #2
    adrp    x1, msgM
    add     x1, x1, :lo12:msgM
    mov     x2, #1
    bl      sys_write_all
    mov     x0, #1
    adrp    x1, okm
    add     x1, x1, :lo12:okm
    mov     x2, #5
    bl      sys_write_all
    adrp    x9, nmsg
    add     x9, x9, :lo12:nmsg
    add     w10, w19, #48
    strb    w10, [x9]
    mov     x0, #1
    adrp    x1, nmsg
    add     x1, x1, :lo12:nmsg
    mov     x2, #2
    bl      sys_write_all
    bl      tp_shutdown
    mov     x0, #0
    mov     x8, #94
    svc     #0
    .section .rodata
msgI: .ascii "I"
msgM: .ascii "M"
msgQ: .ascii "Q"
okm: .ascii "OK n="
    .data
    .align 2
nmsg: .ascii "X\n"
    .bss
    .align 4
wbuf: .space 4096
xbuf: .space 256
obuf: .space 256
