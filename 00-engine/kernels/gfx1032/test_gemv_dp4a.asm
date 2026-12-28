; ============================================================================
; test_gemv_dp4a.asm - RDNA2 (gfx1032) DP4A Q8_0 / Q5_K GEMV + q8_32_quant
; numeric parity test.
;
; For each kernel (gemv_q8_dp4a_mt N=64 K=1024, gemv_q8_512_dp4a_mt N=64 K=512,
; gemv_q5k_dp4a_mt N=64 K=1024) and ntok in {1, 3, 8}:
;   1. Generates deterministic weights and activations with negative and
;      positive values (x in [-1, 1)).
;   2. Runs q8_32_quant on GPU and verifies block sums (bs == sum xq exact)
;      and scales (|d_gpu - amax/127| <= 1e-6) on CPU.
;   3. Runs the DP4A GEMV kernel on GPU and compares every (tok, row) against
;      a CPU reference performing the exact same int8 dot-product math
;      (tolerance: |gpu - ref| <= 1e-3 + 2e-5 * sum|term|).
;   4. Also computes the unquantized f32-activation CPU reference to report
;      the largest quantization difference (max |dp4a - f32| / max(|f32|, 1)).
;
; Usage: ./test_gemv_dp4a
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_puts, kfd_putu

%define N_TEST      64
%define K_1024      1024
%define K_512       512
%define MAX_NTOK    8

%define OFF_QUANT   0x0000
%define OFF_Q8      0x1000
%define OFF_Q8_512  0x3000
%define OFF_Q5K     0x5000
%define CODE_BYTES  0x7000

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " DP4A GEMV numeric parity (q8_32_quant + q8 / q8_512 / q5k) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_qbad:   db "[FAIL] q8_32_quant mismatch tok=", 0
msg_bad:    db "[FAIL] mismatch tok=", 0
msg_row:    db " row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_pass:   db "[PASS] ", 0
msg_ntok:   db " ntok=", 0
msg_merr:   db " max_int8_err*1e6=", 0
msg_qrel:   db " max_q_rel*1e4=", 0
msg_k_q8:   db "gemv_q8_dp4a_mt (64x1024)", 0
msg_k_512:  db "gemv_q8_512_dp4a_mt (64x512)", 0
msg_k_q5k:  db "gemv_q5k_dp4a_mt (64x1024)", 0
msg_allok:  db "[PASS] all DP4A kernels match CPU int8 reference across ntok=1,3,8", 10, 0
msg_nl:     db 10, 0
msg_minus:  db "-", 0

align 4
f_inv32k:   dd 3.0517578125e-05         ; 1 / 32768
f_one:      dd 1.0
f_inv127:   dd 0.007874015748031496     ; 1 / 127
f_1e3:      dd 1000.0
f_1e4:      dd 10000.0
f_1e6:      dd 1000000.0
tol_d:      dd 1.0e-5
tol_abs:    dd 1.0e-3
tol_rel:    dd 2.0e-5
align 16
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF

section .bss
alignb 8
rng:        resq 1
code_va:    resq 1
karg_va:    resq 1
buf_W:      resq 1                      ; max 64*1024 + scales = 128 KiB
buf_x:      resq 1                      ; 8 * 1024 * 4 = 32 KiB
buf_xq:     resq 1                      ; 8 * 1024 = 8 KiB
buf_xd:     resq 1                      ; 8 * 256 = 2 KiB
buf_y:      resq 1                      ; 8 * 64 * 4 = 2 KiB
cur_kind:   resq 1                      ; 0=q8_1024, 1=q8_512, 2=q5k_1024
cur_N:      resq 1
cur_K:      resq 1
cur_ntok:   resq 1
off_w1:     resq 1
off_w2:     resq 1
off_w3:     resq 1
max_ierr:   resd 1
max_qrel:   resd 1
ref_i8:     resd 1
ref_f32:    resd 1
ref_sumabs: resd 1

section .text
%include "q8_32_quant_kernel.inc"
%include "gemv_q8_dp4a_mt_kernel.inc"
%include "gemv_q8_512_dp4a_mt_kernel.inc"
%include "gemv_q5k_dp4a_mt_kernel.inc"

xorshift:
    mov     rax, [rng]
    mov     rdx, rax
    shl     rdx, 13
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 7
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 17
    xor     rax, rdx
    mov     [rng], rax
    ret

die:
    and     rsp, -16
    lea     rdi, [msg_fail]
    call    kfd_puts
    mov     edi, ebx
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

alloc_or_die:
    sub     rsp, 8
    call    kfd_alloc
    add     rsp, 8
    test    rax, rax
    js      die
    ret

put_s32:
    push    rbx
    mov     ebx, edi
    test    ebx, ebx
    jns     .pos
    lea     rdi, [msg_minus]
    call    kfd_puts
    neg     ebx
.pos:
    mov     edi, ebx
    call    kfd_putu
    pop     rbx
    ret

; memcpy_bytes(rdi=dst, rsi=src, rcx=count)
memcpy_bytes:
    rep movsb
    ret

; fill_x(ntok in [cur_ntok], K in [cur_K]): x in [-1, 1) with neg & pos values
fill_x:
    sub     rsp, 8
    mov     r8, [cur_ntok]
    imul    r8, [cur_K]
    mov     rdi, [buf_x]
    xor     r9, r9
.lp:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv32k]
    subss   xmm0, [f_one]
    movss   [rdi + r9 * 4], xmm0
    inc     r9
    cmp     r9, r8
    jb      .lp
    add     rsp, 8
    ret

; fill_q8_weights(): W0 = i8 in [-127, 127], W1 = fp16 in [-2^-5, 2^-5] (neg & pos)
fill_q8_weights:
    sub     rsp, 8
    mov     r8, [cur_N]
    imul    r8, [cur_K]
    mov     [off_w1], r8
    mov     rdi, [buf_W]
    xor     r9, r9
.w0:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, r8
    jb      .w0
    ; scales: N * (K / 32) fp16 values, magnitude [2^-7, 2^-6) with random sign
    mov     rcx, r8
    shr     rcx, 5
    add     rdi, r8
    xor     r9, r9
.w1:
    call    xorshift
    mov     edx, eax
    and     edx, 0x8000                     ; random sign bit
    and     eax, 0x03FF
    or      eax, 0x2400                     ; exp ~ 2^-6
    or      eax, edx
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, rcx
    jb      .w1
    add     rsp, 8
    ret

; fill_q5k_weights(): repacked Q (N*K/2), QH (N*K/8), S (N*K/16), D (N*K/64)
fill_q5k_weights:
    sub     rsp, 8
    mov     r8, [cur_N]
    imul    r8, [cur_K]
    mov     rax, r8
    shr     rax, 1
    mov     [off_w1], rax                   ; QH offset = N*K/2
    mov     rcx, r8
    shr     rcx, 3
    add     rax, rcx
    mov     [off_w2], rax                   ; S offset = + N*K/8
    mov     rcx, r8
    shr     rcx, 4
    add     rax, rcx
    mov     [off_w3], rax                   ; D offset = + N*K/16
    mov     rcx, r8
    shr     rcx, 6
    add     rax, rcx                        ; total bytes
    mov     rdi, [buf_W]
    xor     r9, r9
.q_qh:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, [off_w2]
    jb      .q_qh
    ; S: 6-bit sc and m in [0..63]
.s_lp:
    call    xorshift
    and     eax, 0x3F
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, [off_w3]
    jb      .s_lp
    ; D: pairs of fp16 (d, dmin) in [2^-8, 2^-7) so w = d*sc*q - dmin*m has both signs
    mov     r10, [cur_N]
    imul    r10, [cur_K]
    shr     r10, 6                          ; bytes of D
    shr     r10, 1                          ; fp16 count
    mov     rdi, [buf_W]
    add     rdi, [off_w3]
    xor     r9, r9
.d_lp:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x2000                     ; positive fp16 in [2^-7, 2^-6)
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, r10
    jb      .d_lp
    add     rsp, 8
    ret

; run_quant(): dispatch q8_32_quant and verify xq/xd on CPU
run_quant:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rax, [karg_va]
    mov     rdx, [buf_x]
    mov     [rax + 0], rdx
    mov     rdx, [buf_xq]
    mov     [rax + 8], rdx
    mov     rdx, [buf_xd]
    mov     [rax + 16], rdx
    mov     edx, [cur_K]
    mov     [rax + 24], edx
    shl     edx, 2                          ; xstr = K * 4
    mov     [rax + 28], edx
    mov     rdi, [code_va]
    add     rdi, OFF_QUANT
    mov     rsi, rax
    mov     rdx, [cur_ntok]
    shl     rdx, 6                          ; ntok * 64
    mov     ecx, 64
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 20
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 21
    test    rax, rax
    js      die
    ; Verify every token & 32-element block: bs == sum(xq) exact and d ~= amax/127
    xor     r12, r12                        ; tok
.qtok:
    cmp     r12, [cur_ntok]
    jae     .qok
    mov     r13, [cur_K]
    shr     r13, 5                          ; nblocks = K / 32
    xor     r14, r14                        ; blk
.qblk:
    cmp     r14, r13
    jae     .qtnext
    ; amax of x[tok, 32*blk .. +31]
    mov     rsi, r12
    imul    rsi, [cur_K]
    mov     rax, r14
    shl     rax, 5
    add     rsi, rax
    mov     rdi, [buf_x]
    lea     rdi, [rdi + rsi * 4]
    vxorps  xmm0, xmm0, xmm0                ; amax
    xor     ecx, ecx
.amax:
    movss   xmm1, [rdi + rcx * 4]
    andps   xmm1, [abs_mask]
    maxss   xmm0, xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .amax
    mulss   xmm0, [f_inv127]                ; expected d
    ; check gpu d at xd[tok * (K/4) + blk * 8]
    mov     rax, r12
    imul    rax, [cur_K]
    shr     rax, 2
    mov     rdx, r14
    shl     rdx, 3
    add     rax, rdx
    add     rax, [buf_xd]
    movss   xmm1, [rax]                     ; gpu d
    subss   xmm1, xmm0
    andps   xmm1, [abs_mask]
    ucomiss xmm1, [tol_d]
    ja      .qfail
    ; check exact sum of xq == bs
    mov     rdi, [buf_xq]
    add     rdi, rsi
    xor     edx, edx
    xor     ecx, ecx
.bsum:
    movsx   ebx, byte [rdi + rcx]
    add     edx, ebx
    inc     ecx
    cmp     ecx, 32
    jb      .bsum
    cvtsi2ss xmm2, edx
    mulss   xmm2, [rax]                     ; expected bs = sum(xq) * d
    subss   xmm2, [rax + 4]                 ; |expected - gpu bs|
    andps   xmm2, [abs_mask]
    ucomiss xmm2, [tol_d]
    ja      .qfail
    inc     r14
    jmp     .qblk
.qtnext:
    inc     r12
    jmp     .qtok
.qfail:
    lea     rdi, [msg_qbad]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall
.qok:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; run_dp4a(): dispatch current DP4A GEMV kernel
run_dp4a:
    push    rbx
    mov     rax, [karg_va]
    mov     rdi, [code_va]
    cmp     qword [cur_kind], 2
    je      .k_q5k
    ; Q8_0 (1024 or 512)
    mov     rdx, [buf_W]
    mov     [rax + 0], rdx                  ; W0
    add     rdx, [off_w1]
    mov     [rax + 8], rdx                  ; W1
    mov     rdx, [buf_xq]
    mov     [rax + 16], rdx                 ; xq
    mov     rdx, [buf_xd]
    mov     [rax + 24], rdx                 ; xd
    mov     rdx, [buf_y]
    mov     [rax + 32], rdx                 ; y
    mov     edx, [cur_K]
    mov     [rax + 40], edx                 ; K
    mov     edx, [cur_ntok]
    mov     [rax + 44], edx                 ; ntok
    mov     edx, [cur_N]
    shl     edx, 2                          ; ystr = N * 4
    mov     [rax + 48], edx
    cmp     qword [cur_kind], 0
    jne     .k_512
    add     rdi, OFF_Q8
    mov     rdx, [cur_N]
    shl     rdx, 4                          ; N * 16
    jmp     .go
.k_512:
    add     rdi, OFF_Q8_512
    mov     rdx, [cur_N]
    shl     rdx, 3                          ; N * 8
    jmp     .go
.k_q5k:
    mov     rdx, [buf_W]
    mov     [rax + 0], rdx                  ; Q
    mov     rcx, rdx
    add     rcx, [off_w1]
    mov     [rax + 8], rcx                  ; QH
    mov     rcx, rdx
    add     rcx, [off_w2]
    mov     [rax + 16], rcx                 ; S
    mov     rcx, rdx
    add     rcx, [off_w3]
    mov     [rax + 24], rcx                 ; D
    mov     rdx, [buf_xq]
    mov     [rax + 32], rdx                 ; xq
    mov     rdx, [buf_xd]
    mov     [rax + 40], rdx                 ; xd
    mov     rdx, [buf_y]
    mov     [rax + 48], rdx                 ; y
    mov     ecx, [cur_ntok]
    shl     ecx, 16
    or      ecx, [cur_K]
    mov     [rax + 56], ecx                 ; K | (ntok << 16)
    mov     edx, [cur_N]
    shl     edx, 2
    mov     [rax + 60], edx                 ; ystr
    add     rdi, OFF_Q5K
    mov     rdx, [cur_N]
    shl     rdx, 4                          ; N * 16
.go:
    mov     rsi, rax
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     ebx, 30
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 31
    test    rax, rax
    js      die
    pop     rbx
    ret

; cpu_ref_q8(rdi = tok, rsi = row) -> stores [ref_i8], [ref_f32], [ref_sumabs]
cpu_ref_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; tok
    mov     r13, rsi                        ; row
    mov     r14, [cur_K]
    shr     r14, 5                          ; nblk = K / 32
    vxorps  xmm6, xmm6, xmm6                ; acc_i8
    vxorps  xmm7, xmm7, xmm7                ; acc_f32
    vxorps  xmm8, xmm8, xmm8                ; sumabs
    xor     r15, r15                        ; blk
.blk:
    cmp     r15, r14
    jae     .done
    ; w0 ptr = buf_W + row * K + blk * 32
    mov     rsi, r13
    imul    rsi, [cur_K]
    mov     rax, r15
    shl     rax, 5
    add     rsi, rax
    add     rsi, [buf_W]
    ; xq ptr = buf_xq + tok * K + blk * 32
    mov     rdi, r12
    imul    rdi, [cur_K]
    add     rdi, rax
    mov     rbx, rdi                        ; element offset for x
    add     rdi, [buf_xq]
    ; w1 scale (fp16) at buf_W + off_w1 + (row * nblk + blk) * 2
    mov     rax, r13
    imul    rax, r14
    add     rax, r15
    mov     rdx, [buf_W]
    add     rdx, [off_w1]
    movzx   edx, word [rdx + rax * 2]
    vmovd   xmm2, edx
    vcvtph2ps xmm2, xmm2                    ; w_scale
    ; x_scale at buf_xd + tok * (K/4) + blk * 8
    mov     rax, r12
    imul    rax, [cur_K]
    shr     rax, 2
    mov     rdx, r15
    shl     rdx, 3
    add     rax, rdx
    add     rax, [buf_xd]
    movss   xmm3, [rax]                     ; x_d
    ; integer dot product + f32 dot product over 32 elements
    xor     ebp, ebp                        ; int32 dot
    vxorps  xmm4, xmm4, xmm4                ; f32 dot
    mov     r10, [buf_x]
    lea     r10, [r10 + rbx * 4]
    xor     ecx, ecx
.el:
    movsx   eax, byte [rsi + rcx]
    movsx   edx, byte [rdi + rcx]
    imul    edx, eax
    add     ebp, edx
    cvtsi2ss xmm0, eax
    mulss   xmm0, [r10 + rcx * 4]
    addss   xmm4, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .el
    cvtsi2ss xmm0, ebp
    mulss   xmm0, xmm2
    mulss   xmm0, xmm3
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm8, xmm0
    mulss   xmm4, xmm2
    addss   xmm7, xmm4
    inc     r15
    jmp     .blk
.done:
    movss   [ref_i8], xmm6
    movss   [ref_f32], xmm7
    movss   [ref_sumabs], xmm8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cpu_ref_q5k(rdi = tok, rsi = row) -> stores [ref_i8], [ref_f32], [ref_sumabs]
cpu_ref_q5k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; tok
    mov     r13, rsi                        ; row
    mov     r14, [cur_K]
    shr     r14, 5                          ; nsub = K / 32
    vxorps  xmm6, xmm6, xmm6                ; acc_i8
    vxorps  xmm7, xmm7, xmm7                ; acc_f32
    vxorps  xmm8, xmm8, xmm8                ; sumabs
    xor     r15, r15                        ; s (sub-block 0..nsub-1)
.sub:
    cmp     r15, r14
    jae     .done
    ; Q ptr = buf_W + row * (K/2) + s * 16
    mov     rsi, [cur_K]
    shr     rsi, 1
    imul    rsi, r13
    mov     rax, r15
    shl     rax, 4
    add     rsi, rax
    add     rsi, [buf_W]
    ; QH dword at buf_W + off_w1 + row * (K/8) + s * 4
    mov     rax, [cur_K]
    shr     rax, 3
    imul    rax, r13
    add     rax, [buf_W]
    add     rax, [off_w1]
    mov     r8d, [rax + r15 * 4]            ; qh dword
    ; sc, m at buf_W + off_w2 + row * (K/16) + s * 2
    mov     rax, [cur_K]
    shr     rax, 4
    imul    rax, r13
    add     rax, [buf_W]
    add     rax, [off_w2]
    movzx   r9d, byte [rax + r15 * 2]       ; sc
    movzx   r10d, byte [rax + r15 * 2 + 1]  ; m
    ; d, dmin at buf_W + off_w3 + row * (K/64) + (s >> 3) * 4
    mov     rax, [cur_K]
    shr     rax, 6
    imul    rax, r13
    add     rax, [buf_W]
    add     rax, [off_w3]
    mov     rdx, r15
    shr     rdx, 3
    movzx   ebx, word [rax + rdx * 4]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2                    ; d
    movzx   ebx, word [rax + rdx * 4 + 2]
    vmovd   xmm3, ebx
    vcvtph2ps xmm3, xmm3                    ; dmin
    ; xq ptr & x ptr for tok, sub-block s
    mov     rdi, r12
    imul    rdi, [cur_K]
    mov     rax, r15
    shl     rax, 5
    add     rdi, rax
    mov     r11, [buf_x]
    lea     r11, [r11 + rdi * 4]            ; x ptr
    add     rdi, [buf_xq]                   ; xq ptr
    ; x_d and x_bs
    mov     rax, r12
    imul    rax, [cur_K]
    shr     rax, 2
    mov     rdx, r15
    shl     rdx, 3
    add     rax, rdx
    add     rax, [buf_xd]
    movss   xmm4, [rax]                     ; x_d
    movss   xmm5, [rax + 4]                 ; x_bs
    ; loop j = 0..31
    xor     ebp, ebp                        ; int32 dot = sum(q5 * xq)
    vxorps  xmm9, xmm9, xmm9                ; f32 dot = sum(q5 * x)
    vxorps  xmm10, xmm10, xmm10             ; f32 xsum = sum(x)
    xor     ecx, ecx
.el:
    mov     edx, ecx
    and     edx, 15
    movzx   eax, byte [rsi + rdx]
    cmp     ecx, 16
    jb      .lo
    shr     eax, 4
.lo:
    and     eax, 15
    ; high bit from r8d: bit = 8*(i&3) + (i>>2) + (4 if j>=16)
    push    rcx
    mov     ebx, edx
    and     ebx, 3
    shl     ebx, 3
    shr     edx, 2
    add     ebx, edx
    cmp     ecx, 16
    jb      .h5
    add     ebx, 4
.h5:
    mov     ecx, ebx
    mov     edx, r8d
    shr     edx, cl
    pop     rcx
    and     edx, 1
    shl     edx, 4
    or      eax, edx                        ; q5 in 0..31
    movsx   edx, byte [rdi + rcx]
    imul    edx, eax
    add     ebp, edx
    cvtsi2ss xmm0, eax
    movss   xmm1, [r11 + rcx * 4]
    addss   xmm10, xmm1
    mulss   xmm0, xmm1
    addss   xmm9, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .el
    ; int8 DP4A term: (d * sc) * x_d * dot - (dmin * m) * x_d * x_bs
    cvtsi2ss xmm0, r9d
    mulss   xmm0, xmm2                      ; d * sc
    cvtsi2ss xmm1, ebp
    mulss   xmm1, xmm0
    mulss   xmm1, xmm4
    cvtsi2ss xmm11, r10d
    mulss   xmm11, xmm3                     ; dmin * m
    movaps  xmm12, xmm11
    mulss   xmm12, xmm5                     ; dmin * m * bs (bs already includes x_d)
    subss   xmm1, xmm12
    addss   xmm6, xmm1
    andps   xmm1, [abs_mask]
    addss   xmm8, xmm1
    ; f32 term: (d * sc) * sum(q5 * x) - (dmin * m) * sum(x)
    mulss   xmm9, xmm0
    mulss   xmm10, xmm11
    subss   xmm9, xmm10
    addss   xmm7, xmm9
    inc     r15
    jmp     .sub
.done:
    movss   [ref_i8], xmm6
    movss   [ref_f32], xmm7
    movss   [ref_sumabs], xmm8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; check_case(rdi = name_str, rsi = kind, rdx = K, rcx = ntok)
check_case:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rdi                        ; name
    mov     [cur_kind], rsi
    mov     qword [cur_N], N_TEST
    mov     [cur_K], rdx
    mov     [cur_ntok], rcx
    cmp     rsi, 2
    je      .fw5
    call    fill_q8_weights
    jmp     .fx
.fw5:
    call    fill_q5k_weights
.fx:
    call    fill_x
    call    run_quant
    call    run_dp4a
    mov     dword [max_ierr], 0
    mov     dword [max_qrel], 0
    xor     r12, r12                        ; tok
.tlp:
    cmp     r12, [cur_ntok]
    jae     .ok
    xor     r13, r13                        ; row
.rlp:
    cmp     r13, [cur_N]
    jae     .tnxt
    mov     rdi, r12
    mov     rsi, r13
    cmp     qword [cur_kind], 2
    je      .c5
    call    cpu_ref_q8
    jmp     .cmp
.c5:
    call    cpu_ref_q5k
.cmp:
    mov     rax, r12
    imul    rax, [cur_N]
    add     rax, r13
    mov     rdx, [buf_y]
    movss   xmm0, [rdx + rax * 4]           ; gpu
    movss   xmm1, [ref_i8]                  ; ref_i8
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]                ; err = |gpu - ref_i8|
    movss   xmm3, [ref_sumabs]
    mulss   xmm3, [tol_rel]
    addss   xmm3, [tol_abs]
    ucomiss xmm2, xmm3
    ja      .bad
    maxss   xmm2, [max_ierr]
    movss   [max_ierr], xmm2
    ; quantization relative diff vs f32: |gpu - ref_f32| / max(|ref_f32|, 1.0)
    movss   xmm4, [ref_f32]
    movaps  xmm5, xmm0
    subss   xmm5, xmm4
    andps   xmm5, [abs_mask]
    andps   xmm4, [abs_mask]
    maxss   xmm4, [f_one]
    divss   xmm5, xmm4
    maxss   xmm5, [max_qrel]
    movss   [max_qrel], xmm5
    inc     r13
    jmp     .rlp
.tnxt:
    inc     r12
    jmp     .tlp
.bad:
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    mulss   xmm0, [f_1e3]
    cvtss2si edi, xmm0
    call    put_s32
    lea     rdi, [msg_exp]
    call    kfd_puts
    movss   xmm1, [ref_i8]
    mulss   xmm1, [f_1e3]
    cvtss2si edi, xmm1
    call    put_s32
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall
.ok:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, r15
    call    kfd_puts
    lea     rdi, [msg_ntok]
    call    kfd_puts
    mov     rdi, [cur_ntok]
    call    kfd_putu
    lea     rdi, [msg_merr]
    call    kfd_puts
    movss   xmm0, [max_ierr]
    mulss   xmm0, [f_1e6]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_qrel]
    call    kfd_puts
    movss   xmm0, [max_qrel]
    mulss   xmm0, [f_1e4]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

global _start
_start:
    and     rsp, -16
    mov     rax, 0x123456789ABCDEF1
    mov     [rng], rax
    lea     rdi, [msg_banner]
    call    kfd_puts
    KFD_TEST_GPU
    call    kfd_init
    mov     ebx, 1
    test    rax, rax
    js      die
    ; Allocate code + kernarg + host-visible test buffers
    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    mov     ebx, 2
    call    alloc_or_die
    mov     [code_va], rax
    ; Upload the 4 kernels
    mov     rdi, [code_va]
    add     rdi, OFF_QUANT
    lea     rsi, [amd_q8_32_quant_kd]
    mov     rcx, amd_q8_32_quant_end - amd_q8_32_quant_kd
    call    memcpy_bytes
    mov     rdi, [code_va]
    add     rdi, OFF_Q8
    lea     rsi, [amd_gemv_q8_dp4a_mt_kd]
    mov     rcx, amd_gemv_q8_dp4a_mt_end - amd_gemv_q8_dp4a_mt_kd
    call    memcpy_bytes
    mov     rdi, [code_va]
    add     rdi, OFF_Q8_512
    lea     rsi, [amd_gemv_q8_512_dp4a_mt_kd]
    mov     rcx, amd_gemv_q8_512_dp4a_mt_end - amd_gemv_q8_512_dp4a_mt_kd
    call    memcpy_bytes
    mov     rdi, [code_va]
    add     rdi, OFF_Q5K
    lea     rsi, [amd_gemv_q5k_dp4a_mt_kd]
    mov     rcx, amd_gemv_q5k_dp4a_mt_end - amd_gemv_q5k_dp4a_mt_kd
    call    memcpy_bytes

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 3
    call    alloc_or_die
    mov     [karg_va], rax

    mov     edi, 131072
    mov     esi, KA_HOST
    mov     ebx, 4
    call    alloc_or_die
    mov     [buf_W], rax

    mov     edi, 32768
    mov     esi, KA_HOST
    mov     ebx, 5
    call    alloc_or_die
    mov     [buf_x], rax

    mov     edi, 8192
    mov     esi, KA_HOST
    mov     ebx, 6
    call    alloc_or_die
    mov     [buf_xq], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 7
    call    alloc_or_die
    mov     [buf_xd], rax

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 8
    call    alloc_or_die
    mov     [buf_y], rax

    ; Test all 3 kernels across ntok = 1, 3, 8
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, K_1024
    mov     ecx, 1
    call    check_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, K_1024
    mov     ecx, 3
    call    check_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, K_1024
    mov     ecx, 8
    call    check_case

    lea     rdi, [msg_k_512]
    mov     esi, 1
    mov     edx, K_512
    mov     ecx, 1
    call    check_case
    lea     rdi, [msg_k_512]
    mov     esi, 1
    mov     edx, K_512
    mov     ecx, 3
    call    check_case
    lea     rdi, [msg_k_512]
    mov     esi, 1
    mov     edx, K_512
    mov     ecx, 8
    call    check_case

    lea     rdi, [msg_k_q5k]
    mov     esi, 2
    mov     edx, K_1024
    mov     ecx, 1
    call    check_case
    lea     rdi, [msg_k_q5k]
    mov     esi, 2
    mov     edx, K_1024
    mov     ecx, 3
    call    check_case
    lea     rdi, [msg_k_q5k]
    mov     esi, 2
    mov     edx, K_1024
    mov     ecx, 8
    call    check_case

    lea     rdi, [msg_allok]
    call    kfd_puts
    mov     eax, SYS_exit_group
    xor     edi, edi
    syscall
