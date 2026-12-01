.text
.globl vi_dot
.type vi_dot,@function
# System V AMD64: int32_t vi_dot(const int8_t *x,const int8_t *t,size_t n)
# Preconditions: t in {-1,0,1}, n <= 16777215; caller validates.
vi_dot:
    xorl %eax,%eax
    testq %rdx,%rdx
    jz 2f
1:  movsbl (%rdi),%ecx
    movsbl (%rsi),%r8d
    imull %r8d,%ecx
    addl %ecx,%eax
    incq %rdi
    incq %rsi
    decq %rdx
    jnz 1b
2:  ret
.size vi_dot,.-vi_dot
.section .note.GNU-stack,"",@progbits
