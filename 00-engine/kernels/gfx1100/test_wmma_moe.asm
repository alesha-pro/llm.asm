; ============================================================================
; test_wmma_moe.asm - RDNA3 (gfx1100) 16-token grouped WMMA MoE numeric parity:
;   gemm_iq4xs_moe_wmma  (K=2048, N=1024 -> 512 fused SwiGLU, 128 B descriptor)
;   gemm_q4k_moe512_wmma (K=512,  N=2048 -> y[2048],          16 B descriptor)
;
; Covers:
;   1. Combined multi-expert, multi-group dispatch across 3 distinct experts
;      plus a null-weight (W_va=0) group (6 groups, 43 pairs):
;        - Group 0: Expert 0, count=16, g0=0  (full 16-token group, scattered tok[])
;        - Group 1: Expert 0, count=4,  g0=16 (2nd group on Expert 0, partial tok[] clamp)
;        - Group 2: Expert 1, count=1,  g0=20 (1-token group)
;        - Group 3: Expert 2, count=4,  g0=21 (4-token group)
;        - Group 4: Expert 2, count=16, g0=25 (2nd group on Expert 2, full 16-token)
;        - Group 5: W_va=0,   count=2,  g0=41 (zero-out fast path)
;      Plus OOB sentinel guard rows past g=42 in both h and y.
;   2. Explicit > 65504 FP16 saturation clamp on BOTH kernels:
;        - gemm_iq4xs_moe_wmma: x[0,0]=+100000, x[1,0]=-100000, row 0 W=0
;          (proves no Inf*0=NaN), row 1 W!=0 (proves +-65504 clamp).
;        - gemm_q4k_moe512_wmma: h[0,0]=+100000, h[1,0]=-100000, row 0 W=0
;          (proves no Inf*0=NaN), row 1 W!=0 (proves WMMA + h_sum +-65504 clamp).
;   Reports largest abs and rel difference from pure CPU FP32 reference.
;
; Usage: ./test_wmma_moe
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_puts, kfd_putu
extern exp_f64

%define OFF_GU          0x0000
%define OFF_DN          0x4000
%define CODE_BYTES      0x8000

%define N_EXP           3
%define GU_BYTES        0x114000            ; Q (0x100000) + SC (0x10000) + D (0x4000)
%define DN_BYTES        0x94000             ; Q (0x80000)  + S  (0x10000) + D (0x4000)
%define N_TOKS          44
%define MAX_PAIRS       48
%define GUARD_PAIRS     8
%define SENTINEL        0xDEADBEEF

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " WMMA MoE numeric parity (iq4xs_moe_wmma + q4k_moe512_wmma) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_bad_gu: db "[FAIL] gemm_iq4xs_moe_wmma mismatch g=", 0
msg_bad_dn: db "[FAIL] gemm_q4k_moe512_wmma mismatch g=", 0
msg_row:    db " row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_nan:    db " (NaN)", 0
msg_guard:  db "[FAIL] sentinel clobbered g=", 0
msg_zfail:  db "[FAIL] null-weight group non-zero g=", 0
msg_pass:   db "[PASS] ", 0
msg_mabs:   db " max_abs*1e6=", 0
msg_mrel:   db " max_rel*1e4=", 0
msg_p_gu:   db "gemm_iq4xs_moe_wmma multi-exp (3 exp, 6 grps: 16,4,1,4,16,null)", 0
msg_p_dn:   db "gemm_q4k_moe512_wmma multi-exp (3 exp, 6 grps: 16,4,1,4,16,null)", 0
msg_c_gu:   db "gemm_iq4xs_moe_wmma clamp>65504 (count=4)", 0
msg_c_dn:   db "gemm_q4k_moe512_wmma clamp>65504 (count=4)", 0
msg_allok:  db "[PASS] both WMMA MoE kernels match CPU FP32 reference (groups 1/4/16, multi-expert, multi-group, >65504 clamp)", 10, 0
msg_nl:     db 10, 0
msg_minus:  db "-", 0
kvalues:    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113

; Scattered token lists for the 6 groups (43 total pairs: 16+4+1+4+16+2)
align 4
grp0_tok:   dd 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41, 43
grp1_tok:   dd 1, 4, 7, 10
grp2_tok:   dd 2
grp3_tok:   dd 5, 8, 11, 14
grp4_tok:   dd 13, 16, 17, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37
grp5_tok:   dd 38, 40

; Table of (expert_id [0..2 or -1 for null], count, g0) for groups 0..5
grp_spec:
    dd 0, 16, 0
    dd 0, 4,  16
    dd 1, 1,  20
    dd 2, 4,  21
    dd 2, 16, 25
    dd -1, 2, 41

align 4
f_inv32k:   dd 3.0517578125e-05
f_one:      dd 1.0
f_65504:    dd 65504.0
f_n65504:   dd -65504.0
f_100k:     dd 100000.0
f_n100k:    dd -100000.0
f_1e3:      dd 1000.0
f_1e4:      dd 10000.0
f_1e6:      dd 1000000.0
tol_gu_a:   dd 5.0e-3
tol_gu_r:   dd 5.0e-3
tol_dn_a:   dd 5.0e-3
tol_dn_r:   dd 3.0e-3
align 16
d_one:      dq 1.0, 0.0
d_neg:      dq 0x8000000000000000, 0
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF

section .bss
alignb 16
rng:        resq 1
code_va:    resq 1
karg_va:    resq 1
buf_wgu:    resq 1
buf_wdn:    resq 1
buf_x:      resq 1
buf_h:      resq 1
buf_y:      resq 1
buf_dgu:    resq 1
buf_ddn:    resq 1
cur_exp:    resq 1
max_aerr:   resd 1
max_rerr:   resd 1
ref_val:    resd 1
ref_sumabs: resd 1
pair_exp:   resd MAX_PAIRS
pair_tok:   resd MAX_PAIRS
x_host:     resd (N_TOKS * 2048)        ; cached host copy of KA_PUBLIC buf_x for fast CPU ref

section .text
%include "wmma/gemm_iq4xs_moe_wmma_kernel.inc"
%include "wmma/gemm_q4k_moe512_wmma_kernel.inc"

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

; wgu_ptr(rdi = exp 0..2) -> rax
wgu_ptr:
    imul    rax, rdi, GU_BYTES
    add     rax, [buf_wgu]
    ret

; wdn_ptr(rdi = exp 0..2) -> rax
wdn_ptr:
    imul    rax, rdi, DN_BYTES
    add     rax, [buf_wdn]
    ret

; fill_all_weights(): fill 3 distinct experts (IQ4_XS GU + Q4_K DN)
fill_all_weights:
    push    r12
    push    r13
    sub     rsp, 8
    xor     r12, r12                        ; exp 0..2
.exp:
    cmp     r12, N_EXP
    jae     .done
    mov     rdi, r12
    call    wgu_ptr
    mov     r13, rax
    xor     r9, r9
.gu_q:
    call    xorshift
    mov     [r13 + r9], al
    inc     r9
    cmp     r9, 0x100000
    jb      .gu_q
.gu_sc:
    call    xorshift
    and     eax, 0x3F
    sub     eax, 32                         ; signed [-32, 31]
    mov     [r13 + r9], al
    inc     r9
    cmp     r9, 0x110000
    jb      .gu_sc
    xor     r9, r9
.gu_d:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x0C00                     ; fp16 in [2^-13, 2^-12) -> moderate gate/up
    mov     [r13 + 0x110000 + r9 * 2], ax
    inc     r9
    cmp     r9, 8192
    jb      .gu_d

    mov     rdi, r12
    call    wdn_ptr
    mov     r13, rax
    xor     r9, r9
.dn_q:
    call    xorshift
    mov     [r13 + r9], al
    inc     r9
    cmp     r9, 0x80000
    jb      .dn_q
.dn_s:
    call    xorshift
    and     eax, 0x3F
    mov     [r13 + r9], al
    inc     r9
    cmp     r9, 0x90000
    jb      .dn_s
    xor     r9, r9
.dn_d:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x2000                     ; fp16 in [2^-7, 2^-6)
    mov     [r13 + 0x90000 + r9 * 2], ax
    inc     r9
    cmp     r9, 8192
    jb      .dn_d
    inc     r12
    jmp     .exp
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; fill_buf_f32(rdi = ptr, rsi = count floats): x in [-1, 1)
fill_buf_f32:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    xor     r9, r9
.lp:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv32k]
    subss   xmm0, [f_one]
    movss   [r12 + r9 * 4], xmm0
    inc     r9
    cmp     r9, r13
    jb      .lp
    sfence
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; cpu_iq4_f32_dot(rdi = exp, rsi = tok, rdx = row 0..1023) -> xmm0 = dot, xmm1 = sumabs
cpu_iq4_f32_dot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi                        ; tok
    mov     r13, rdx                        ; row
    call    wgu_ptr
    mov     r15, rax                        ; W_gu base
    vxorps  xmm6, xmm6, xmm6                ; acc
    vxorps  xmm7, xmm7, xmm7                ; sumabs
    xor     r14, r14                        ; sub-block s = 0..63
.sb:
    cmp     r14, 64
    jae     .done
    ; Q ptr = W_gu + row * 1024 + s * 16
    mov     rsi, r13
    shl     rsi, 10
    mov     rax, r14
    shl     rax, 4
    add     rsi, rax
    add     rsi, r15
    ; x ptr = x_host + (tok * 2048 + s * 32) * 4 (cached RAM mirror of KA_PUBLIC buf_x)
    mov     rdi, r12
    shl     rdi, 11
    mov     rax, r14
    shl     rax, 5
    add     rdi, rax
    shl     rdi, 2
    lea     rax, [x_host]
    add     rdi, rax
    ; sc = i8 at W_gu + 0x100000 + row * 64 + s
    mov     rax, r13
    shl     rax, 6
    add     rax, r14
    movsx   r8d, byte [r15 + 0x100000 + rax]
    ; d = fp16 at W_gu + 0x110000 + row * 16 + (s >> 3) * 2
    mov     rax, r13
    shl     rax, 4
    add     rax, r15
    mov     rcx, r14
    shr     rcx, 3
    movzx   r9d, word [rax + rcx * 2 + 0x110000]
    vmovd   xmm2, r9d
    vcvtph2ps xmm2, xmm2
    cvtsi2ss xmm0, r8d
    mulss   xmm2, xmm0                      ; d * sc
    lea     r10, [kvalues]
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
    movsx   eax, byte [r10 + rax]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2                      ; w = d * sc * kvalues[q]
    movss   xmm0, [rdi + rcx * 4]
    minss   xmm0, [f_65504]
    maxss   xmm0, [f_n65504]
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .el
    inc     r14
    jmp     .sb
.done:
    movaps  xmm0, xmm6
    movaps  xmm1, xmm7
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cpu_q4k_f32_dot(rdi = exp, rsi = g, rdx = row 0..2047) -> [ref_val], [ref_sumabs]
cpu_q4k_f32_dot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi                        ; pair g
    mov     r13, rdx                        ; row
    call    wdn_ptr
    mov     r15, rax                        ; W_dn base
    vxorps  xmm6, xmm6, xmm6                ; acc
    vxorps  xmm7, xmm7, xmm7                ; sumabs
    xor     r14, r14                        ; sub-block s = 0..15
.sb:
    cmp     r14, 16
    jae     .done
    ; Q ptr = W_dn + row * 256 + s * 16
    mov     rsi, r13
    shl     rsi, 8
    mov     rax, r14
    shl     rax, 4
    add     rsi, rax
    add     rsi, r15
    ; h ptr = buf_h + (g * 512 + s * 32) * 4
    mov     rdi, r12
    shl     rdi, 9
    mov     rax, r14
    shl     rax, 5
    add     rdi, rax
    shl     rdi, 2
    add     rdi, [buf_h]
    ; sc, m at W_dn + 0x80000 + row * 32 + s * 2
    mov     rax, r13
    shl     rax, 5
    add     rax, r15
    movzx   r8d, byte [rax + r14 * 2 + 0x80000]
    movzx   r9d, byte [rax + r14 * 2 + 0x80001]
    ; d, dmin at W_dn + 0x90000 + row * 8 + (s >> 3) * 4
    mov     rax, r13
    shl     rax, 3
    add     rax, r15
    mov     rcx, r14
    shr     rcx, 3
    movzx   ebx, word [rax + rcx * 4 + 0x90000]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2
    cvtsi2ss xmm0, r8d
    mulss   xmm2, xmm0                      ; d * sc
    movzx   ebx, word [rax + rcx * 4 + 0x90002]
    vmovd   xmm3, ebx
    vcvtph2ps xmm3, xmm3
    cvtsi2ss xmm0, r9d
    mulss   xmm3, xmm0                      ; dmin * m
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
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2
    subss   xmm1, xmm3                      ; w = d*sc*q4 - dmin*m
    movss   xmm0, [rdi + rcx * 4]
    minss   xmm0, [f_65504]
    maxss   xmm0, [f_n65504]
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .el
    inc     r14
    jmp     .sb
.done:
    movss   [ref_val], xmm6
    movss   [ref_sumabs], xmm7
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; write_group_desc(rdi = grp_idx, esi = exp_id (-1=null), edx = count, ecx = g0, r8 = tok_list_ptr)
write_group_desc:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; grp_idx
    mov     r13d, esi                       ; exp_id
    mov     r14d, edx                       ; count
    mov     r15d, ecx                       ; g0
    mov     rbx, r8                         ; tok_list

    ; Compute W_gu and W_dn VAs (0 if exp_id < 0)
    xor     r9, r9
    xor     r10, r10
    test    r13d, r13d
    js      .wzero
    movsxd  rdi, r13d
    call    wgu_ptr
    mov     r9, rax
    movsxd  rdi, r13d
    call    wdn_ptr
    mov     r10, rax
.wzero:
    ; GU 128-byte descriptor at buf_dgu + grp_idx * 128
    mov     rdi, r12
    shl     rdi, 7
    add     rdi, [buf_dgu]
    mov     [rdi + 0], r9                   ; W_gu
    mov     [rdi + 8], r14d                 ; count
    mov     [rdi + 12], r15d                ; g0
    xor     edx, edx
    lea     r11d, [r14d - 1]
.ftok:
    mov     ecx, edx
    cmp     ecx, r11d
    jbe     .tok_ok
    mov     ecx, r11d                       ; clamp unused lanes to last valid token
.tok_ok:
    mov     eax, [rbx + rcx * 4]
    mov     [rdi + 16 + rdx * 4], eax
    inc     edx
    cmp     edx, 16
    jb      .ftok

    ; DN 16-byte descriptor at buf_ddn + grp_idx * 16
    mov     rdi, r12
    shl     rdi, 4
    add     rdi, [buf_ddn]
    mov     [rdi + 0], r10                  ; W_dn
    mov     [rdi + 8], r14d                 ; count
    mov     [rdi + 12], r15d                ; g0

    ; Record pair_exp[g] and pair_tok[g] for CPU verification
    xor     edx, edx
.rec:
    cmp     edx, r14d
    jae     .done
    lea     eax, [r15d + edx]
    lea     rcx, [pair_exp]
    mov     [rcx + rax * 4], r13d
    mov     ecx, [rbx + rdx * 4]
    lea     rsi, [pair_tok]
    mov     [rsi + rax * 4], ecx
    inc     edx
    jmp     .rec
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dispatch_gu(rdi = n_groups)
dispatch_gu:
    push    rbx
    mov     rax, [karg_va]
    mov     rdx, [buf_dgu]
    mov     [rax + 0], rdx
    mov     rdx, [buf_x]
    mov     [rax + 8], rdx
    mov     rdx, [buf_h]
    mov     [rax + 16], rdx
    mov     dword [rax + 24], 2048
    mov     dword [rax + 28], 1024
    mov     rdx, rdi
    shl     rdx, 11                         ; ngrp * 32 * 64
    mov     rdi, [code_va]
    add     rdi, OFF_GU
    mov     rsi, rax
    mov     ecx, 64
    mov     r8d, 1280
    call    kfd_dispatch
    mov     ebx, 20
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 21
    test    rax, rax
    js      die
    pop     rbx
    ret

; dispatch_dn(rdi = n_groups)
dispatch_dn:
    push    rbx
    mov     rax, [karg_va]
    mov     rdx, [buf_ddn]
    mov     [rax + 0], rdx
    mov     rdx, [buf_h]
    mov     [rax + 8], rdx
    mov     rdx, [buf_y]
    mov     [rax + 16], rdx
    mov     dword [rax + 24], 512
    mov     dword [rax + 28], 2048
    mov     rdx, rdi
    shl     rdx, 12                         ; ngrp * 64 * 64
    mov     rdi, [code_va]
    add     rdi, OFF_DN
    mov     rsi, rax
    mov     ecx, 64
    mov     r8d, 1344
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

; verify_gu(rdi = name, rsi = n_pairs)
verify_gu:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     r14, rdi                        ; name
    mov     r15, rsi                        ; n_pairs
    mov     dword [max_aerr], 0
    mov     dword [max_rerr], 0
    xor     r12, r12                        ; pair g
.glp:
    cmp     r12, r15
    jae     .guard
    lea     rax, [pair_exp]
    mov     ebp, [rax + r12 * 4]
    test    ebp, ebp
    js      .chk_z
    lea     rax, [pair_tok]
    mov     ebx, [rax + r12 * 4]
    xor     r13, r13                        ; row 0..511
.rlp:
    cmp     r13, 512
    jae     .gnxt
    movsxd  rdi, ebp
    mov     esi, ebx
    mov     rdx, r13
    call    cpu_iq4_f32_dot
    movss   [rsp + 0], xmm0                 ; gate
    movss   [rsp + 4], xmm1                 ; gate sumabs
    movsxd  rdi, ebp
    mov     esi, ebx
    lea     rdx, [r13 + 512]
    call    cpu_iq4_f32_dot
    movss   [rsp + 8], xmm0                 ; up
    movss   [rsp + 12], xmm1                ; up sumabs
    ; ref = silu(gate) * up
    cvtss2sd xmm0, [rsp + 0]
    xorpd   xmm0, [d_neg]
    call    exp_f64
    addsd   xmm0, [d_one]
    cvtss2sd xmm1, [rsp + 0]
    divsd   xmm1, xmm0
    cvtss2sd xmm2, [rsp + 8]
    mulsd   xmm1, xmm2
    cvtsd2ss xmm1, xmm1                     ; ref h
    ; scale bound = max(|ref|, |up|*gate_sabs*0.001 + |gate|*up_sabs*0.001 + 1) -> simpler: use sumabs_eff = |up|*gate_sabs + |gate|*up_sabs
    movss   xmm4, [rsp + 8]
    andps   xmm4, [abs_mask]
    mulss   xmm4, [rsp + 4]
    movss   xmm5, [rsp + 0]
    andps   xmm5, [abs_mask]
    mulss   xmm5, [rsp + 12]
    addss   xmm4, xmm5
    movaps  xmm5, xmm1
    andps   xmm5, [abs_mask]
    maxss   xmm4, xmm5
    movss   [rsp + 16], xmm4                ; scale_ref
    mov     rax, r12
    shl     rax, 9
    add     rax, r13
    mov     rdx, [buf_h]
    movss   xmm0, [rdx + rax * 4]           ; gpu h
    ucomiss xmm0, xmm0
    jp      .bad_nan
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]
    movss   xmm3, [rsp + 16]
    mulss   xmm3, [tol_gu_r]
    addss   xmm3, [tol_gu_a]
    ucomiss xmm2, xmm3
    ja      .bad_val
    movss   xmm4, [rsp + 16]
    maxss   xmm4, [f_one]
    movaps  xmm5, xmm2
    divss   xmm5, xmm4
    maxss   xmm5, [max_rerr]
    movss   [max_rerr], xmm5
    maxss   xmm2, [max_aerr]
    movss   [max_aerr], xmm2
    inc     r13
    jmp     .rlp

.chk_z:
    mov     rax, r12
    shl     rax, 9
    mov     rdx, [buf_h]
    xor     r13, r13
.zlp:
    cmp     r13, 512
    jae     .gnxt
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], 0
    jne     .bad_z
    inc     r13
    jmp     .zlp
.gnxt:
    inc     r12
    jmp     .glp

.guard:
    mov     r12, r15
    lea     rbp, [r15 + GUARD_PAIRS]
.gg:
    cmp     r12, rbp
    jae     .pass
    mov     rax, r12
    shl     rax, 9
    mov     rdx, [buf_h]
    xor     r13, r13
.gr:
    cmp     r13, 512
    jae     .ggn
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], SENTINEL
    jne     .bad_guard
    inc     r13
    jmp     .gr
.ggn:
    inc     r12
    jmp     .gg

.bad_nan:
    lea     rdi, [msg_bad_gu]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_nan]
    call    kfd_puts
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_val:
    movss   [rsp + 24], xmm0
    movss   [rsp + 28], xmm1
    lea     rdi, [msg_bad_gu]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    movss   xmm0, [rsp + 24]
    mulss   xmm0, [f_1e3]
    cvtss2si edi, xmm0
    call    put_s32
    lea     rdi, [msg_exp]
    call    kfd_puts
    movss   xmm1, [rsp + 28]
    mulss   xmm1, [f_1e3]
    cvtss2si edi, xmm1
    call    put_s32
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_z:
    lea     rdi, [msg_zfail]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_guard:
    lea     rdi, [msg_guard]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.pass:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, r14
    call    kfd_puts
    lea     rdi, [msg_mabs]
    call    kfd_puts
    movss   xmm0, [max_aerr]
    mulss   xmm0, [f_1e6]
    cvtss2si rdi, xmm0
    call    kfd_putu
    lea     rdi, [msg_mrel]
    call    kfd_puts
    movss   xmm0, [max_rerr]
    mulss   xmm0, [f_1e4]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; verify_dn(rdi = name, rsi = n_pairs)
verify_dn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r14, rdi
    mov     r15, rsi
    mov     dword [max_aerr], 0
    mov     dword [max_rerr], 0
    xor     r12, r12                        ; pair g
.glp:
    cmp     r12, r15
    jae     .guard
    lea     rax, [pair_exp]
    mov     ebp, [rax + r12 * 4]
    test    ebp, ebp
    js      .chk_z
    xor     r13, r13                        ; row 0..2047
.rlp:
    cmp     r13, 2048
    jae     .gnxt
    movsxd  rdi, ebp
    mov     rsi, r12
    mov     rdx, r13
    call    cpu_q4k_f32_dot
    mov     rax, r12
    shl     rax, 11
    add     rax, r13
    mov     rdx, [buf_y]
    movss   xmm0, [rdx + rax * 4]
    ucomiss xmm0, xmm0
    jp      .bad_nan
    movss   xmm1, [ref_val]
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]
    movss   xmm3, [ref_sumabs]
    mulss   xmm3, [tol_dn_r]
    addss   xmm3, [tol_dn_a]
    ucomiss xmm2, xmm3
    ja      .bad_val
    movss   xmm4, [ref_sumabs]
    maxss   xmm4, [f_one]
    movaps  xmm5, xmm2
    divss   xmm5, xmm4
    maxss   xmm5, [max_rerr]
    movss   [max_rerr], xmm5
    maxss   xmm2, [max_aerr]
    movss   [max_aerr], xmm2
    inc     r13
    jmp     .rlp

.chk_z:
    mov     rax, r12
    shl     rax, 11
    mov     rdx, [buf_y]
    xor     r13, r13
.zlp:
    cmp     r13, 2048
    jae     .gnxt
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], 0
    jne     .bad_z
    inc     r13
    jmp     .zlp
.gnxt:
    inc     r12
    jmp     .glp

.guard:
    mov     r12, r15
    lea     rbp, [r15 + GUARD_PAIRS]
.gg:
    cmp     r12, rbp
    jae     .pass
    mov     rax, r12
    shl     rax, 11
    mov     rdx, [buf_y]
    xor     r13, r13
.gr:
    cmp     r13, 2048
    jae     .ggn
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], SENTINEL
    jne     .bad_guard
    inc     r13
    jmp     .gr
.ggn:
    inc     r12
    jmp     .gg

.bad_nan:
    lea     rdi, [msg_bad_dn]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_nan]
    call    kfd_puts
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_val:
    movss   [rsp], xmm0
    movss   [rsp + 4], xmm1
    lea     rdi, [msg_bad_dn]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_got]
    call    kfd_puts
    movss   xmm0, [rsp]
    mulss   xmm0, [f_1e3]
    cvtss2si edi, xmm0
    call    put_s32
    lea     rdi, [msg_exp]
    call    kfd_puts
    movss   xmm1, [rsp + 4]
    mulss   xmm1, [f_1e3]
    cvtss2si edi, xmm1
    call    put_s32
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_z:
    lea     rdi, [msg_zfail]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.bad_guard:
    lea     rdi, [msg_guard]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.pass:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, r14
    call    kfd_puts
    lea     rdi, [msg_mabs]
    call    kfd_puts
    movss   xmm0, [max_aerr]
    mulss   xmm0, [f_1e6]
    cvtss2si rdi, xmm0
    call    kfd_putu
    lea     rdi, [msg_mrel]
    call    kfd_puts
    movss   xmm0, [max_rerr]
    mulss   xmm0, [f_1e4]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

global _start
_start:
    and     rsp, -16
    mov     rax, 0x9E3779B97F4A7C15
    mov     [rng], rax
    lea     rdi, [msg_banner]
    call    kfd_puts
    KFD_TEST_GPU
    call    kfd_init
    mov     ebx, 1
    test    rax, rax
    js      die

    ; Upload both WMMA MoE kernels
    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    mov     ebx, 2
    call    alloc_or_die
    mov     [code_va], rax
    mov     rdi, rax
    lea     rsi, [amd_gemm_iq4xs_moe_wmma_kd]
    mov     rcx, amd_gemm_iq4xs_moe_wmma_end - amd_gemm_iq4xs_moe_wmma_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_DN
    lea     rsi, [amd_gemm_q4k_moe512_wmma_kd]
    mov     rcx, amd_gemm_q4k_moe512_wmma_end - amd_gemm_q4k_moe512_wmma_kd
    rep     movsb

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 3
    call    alloc_or_die
    mov     [karg_va], rax

    mov     edi, N_EXP * GU_BYTES
    mov     esi, KA_HOST
    mov     ebx, 4
    call    alloc_or_die
    mov     [buf_wgu], rax

    mov     edi, N_EXP * DN_BYTES
    mov     esi, KA_HOST
    mov     ebx, 5
    call    alloc_or_die
    mov     [buf_wdn], rax

    mov     edi, N_TOKS * 2048 * 4
    mov     esi, KA_PUBLIC
    mov     ebx, 6
    call    alloc_or_die
    mov     [buf_x], rax

    mov     edi, (MAX_PAIRS + GUARD_PAIRS) * 512 * 4
    mov     esi, KA_HOST
    mov     ebx, 7
    call    alloc_or_die
    mov     [buf_h], rax

    mov     edi, (MAX_PAIRS + GUARD_PAIRS) * 2048 * 4
    mov     esi, KA_HOST
    mov     ebx, 8
    call    alloc_or_die
    mov     [buf_y], rax

    mov     edi, 4096
    mov     esi, KA_PUBLIC
    mov     ebx, 9
    call    alloc_or_die
    mov     [buf_dgu], rax

    mov     edi, 4096
    mov     esi, KA_PUBLIC
    mov     ebx, 10
    call    alloc_or_die
    mov     [buf_ddn], rax

    ; ========================================================================
    ; Case 1: 3 distinct experts, 6 groups (16, 4, 1, 4, 16, null=2) = 43 pairs
    ; ========================================================================
    call    fill_all_weights
    lea     rdi, [x_host]
    mov     esi, N_TOKS * 2048
    call    fill_buf_f32
    mov     rdi, [buf_x]
    lea     rsi, [x_host]
    mov     ecx, N_TOKS * 2048
    rep     movsd
    sfence

    ; Write 6 descriptors
    xor     edi, edi
    mov     esi, 0
    mov     edx, 16
    mov     ecx, 0
    lea     r8, [grp0_tok]
    call    write_group_desc

    mov     edi, 1
    mov     esi, 0                          ; 2nd group for Expert 0
    mov     edx, 4
    mov     ecx, 16
    lea     r8, [grp1_tok]
    call    write_group_desc

    mov     edi, 2
    mov     esi, 1                          ; Expert 1, count=1
    mov     edx, 1
    mov     ecx, 20
    lea     r8, [grp2_tok]
    call    write_group_desc

    mov     edi, 3
    mov     esi, 2                          ; Expert 2, count=4
    mov     edx, 4
    mov     ecx, 21
    lea     r8, [grp3_tok]
    call    write_group_desc

    mov     edi, 4
    mov     esi, 2                          ; 2nd group for Expert 2, count=16
    mov     edx, 16
    mov     ecx, 25
    lea     r8, [grp4_tok]
    call    write_group_desc

    mov     edi, 5
    mov     esi, -1                         ; null W_va=0, count=2
    mov     edx, 2
    mov     ecx, 41
    lea     r8, [grp5_tok]
    call    write_group_desc
    sfence

    ; Fill h and y with SENTINEL across (43 + GUARD_PAIRS)
    mov     rdi, [buf_h]
    mov     eax, SENTINEL
    mov     ecx, (43 + GUARD_PAIRS) * 512
    rep     stosd
    mov     rdi, [buf_y]
    mov     eax, SENTINEL
    mov     ecx, (43 + GUARD_PAIRS) * 2048
    rep     stosd

    mov     edi, 6
    call    dispatch_gu
    lea     rdi, [msg_p_gu]
    mov     esi, 43
    call    verify_gu

    mov     edi, 6
    call    dispatch_dn
    lea     rdi, [msg_p_dn]
    mov     esi, 43
    call    verify_dn

    ; ========================================================================
    ; Case 2a: gemm_iq4xs_moe_wmma > 65504 clamp (count=4, W=0 & W!=0)
    ; ========================================================================
    lea     rdi, [x_host]
    mov     esi, 4 * 2048
    call    fill_buf_f32
    lea     rax, [x_host]
    movss   xmm0, [f_100k]
    movss   [rax], xmm0                     ; x[0, 0] = +100000.0
    movss   xmm0, [f_n100k]
    movss   [rax + 2048 * 4], xmm0          ; x[1, 0] = -100000.0
    mov     rdi, [buf_x]
    lea     rsi, [x_host]
    mov     ecx, 4 * 2048
    rep     movsd
    sfence

    ; On Expert 0 W_gu:
    ;   row 0 (gate) & row 512 (up): sc[sb=0] = 0 -> W[0..31] == 0 (tests Inf*0=NaN!)
    ;   row 1 (gate) & row 513 (up): q[0] low=9 (kval=+13), sc[0]=1, d[0]=2^-14 (0x0400)
    xor     edi, edi
    call    wgu_ptr
    mov     byte [rax + 0x100000 + 0 * 64], 0
    mov     byte [rax + 0x100000 + 512 * 64], 0
    and     byte [rax + 1 * 1024], 0xF0
    or      byte [rax + 1 * 1024], 9
    mov     byte [rax + 0x100000 + 1 * 64], 1
    mov     word [rax + 0x110000 + 1 * 16], 0x0400
    and     byte [rax + 513 * 1024], 0xF0
    or      byte [rax + 513 * 1024], 9
    mov     byte [rax + 0x100000 + 513 * 64], 1
    mov     word [rax + 0x110000 + 513 * 16], 0x0400

    ; Group 0: Expert 0, count=4, g0=0, tok=[0,1,2,3] -> reuse grp0_tok? No, build inline in dgu!
    ; Write via write_group_desc using small stack array [0,1,2,3]
    sub     rsp, 16
    mov     dword [rsp + 0], 0
    mov     dword [rsp + 4], 1
    mov     dword [rsp + 8], 2
    mov     dword [rsp + 12], 3
    xor     edi, edi
    xor     esi, esi                        ; Expert 0
    mov     edx, 4
    xor     ecx, ecx                        ; g0 = 0
    mov     r8, rsp
    call    write_group_desc
    sfence

    mov     rdi, [buf_h]
    mov     eax, SENTINEL
    mov     ecx, (4 + GUARD_PAIRS) * 512
    rep     stosd

    mov     edi, 1
    call    dispatch_gu
    lea     rdi, [msg_c_gu]
    mov     esi, 4
    call    verify_gu

    ; ========================================================================
    ; Case 2b: gemm_q4k_moe512_wmma > 65504 clamp (count=4, W=0 & W!=0)
    ; ========================================================================
    mov     rdi, [buf_h]
    mov     esi, 4 * 512
    call    fill_buf_f32
    mov     rax, [buf_h]
    movss   xmm0, [f_100k]
    movss   [rax], xmm0                     ; h[0, 0] = +100000.0
    movss   xmm0, [f_n100k]
    movss   [rax + 512 * 4], xmm0           ; h[1, 0] = -100000.0

    ; On Expert 0 W_dn:
    ;   row 0 sb=0: sc=0, m=0 -> W[0, 0..31] == 0 (tests Inf*0=NaN!)
    ;   row 1 sb=0: q4[0]=9, sc=1, m=1, d=2^-7 (0x2000), dmin=2^-7 (0x2000) -> w0=0.0625
    xor     edi, edi
    call    wdn_ptr
    mov     word [rax + 0x80000 + 0 * 32], 0
    and     byte [rax + 1 * 256], 0xF0
    or      byte [rax + 1 * 256], 9
    mov     byte [rax + 0x80000 + 1 * 32], 1
    mov     byte [rax + 0x80000 + 1 * 32 + 1], 1
    mov     word [rax + 0x90000 + 1 * 8], 0x2000
    mov     word [rax + 0x90000 + 1 * 8 + 2], 0x2000

    mov     rdi, [buf_y]
    mov     eax, SENTINEL
    mov     ecx, (4 + GUARD_PAIRS) * 2048
    rep     stosd

    mov     edi, 1
    call    dispatch_dn
    lea     rdi, [msg_c_dn]
    mov     esi, 4
    call    verify_dn
    add     rsp, 16

    lea     rdi, [msg_allok]
    call    kfd_puts
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
