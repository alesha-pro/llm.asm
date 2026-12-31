; ============================================================================
; test_wmma_dense.asm - RDNA3 (gfx1100) dense WMMA prefill numeric parity test:
;   gemm_q8_wmma   (64x64 Q8_0-SoA WMMA + Split-K)
;   gemm_q5k_wmma  (64x64 repacked Q5_K WMMA)
;   gemm_f16_wmma  (64x64 F16 WMMA + Split-K)
;   gemm_bf16_wmma (64x64 BF16 WMMA + Split-K)
;   hcup_wmma      (64x32 4-stream Q6_K hyper-connection up WMMA)
;
; Covers:
;   - ntok in {5, 65, 130, 200}: m_shift = 0, 1, 2, partial last M-tile, and
;     unused M-tile early-out (ntok=130 has 4 M-tiles with tile 3 >= ntok).
;   - Non-multiple-of-64 N=96 with padded y_stride=512 (guard sentinel check
;     past N and past ntok verifies masked stores never clobber out-of-bounds).
;   - Split-K off (sk=1) and on (sk=2, sk=4) on q8 / f16 / bf16, verifying GL2
;     tile completion counters reset to 0 after each Split-K dispatch.
;   - Activation > 65504 in magnitude (+100000.0 / -100000.0) on all FP16-clamped
;     kernels (q8, q5k, f16, hcup) with both W=0 (proving no Inf*0=NaN) and W!=0
;     (proving exact v_med3_f32 +-65504 clamp on hardware), plus large activation
;     on bf16 (full FP32 exponent range).
;   - Reports largest abs and rel difference from pure CPU FP32 reference.
;
; Usage: ./test_wmma_dense
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_dispatch, kfd_wait, kfd_puts, kfd_putu
extern kq_dequant_row, exp_f64

%define GGML_Q6_K       14
%define N_GEMM          96                  ; non-multiple of 64 (partial 2nd N-tile)
%define Y_STRIDE_EL     128                 ; padded y_stride = 512 B (32 guard floats/row)
%define K_GEMM          512                 ; divisible by 256, 128, 32 (supports sk=1,2,4)
%define HCUP_N          2048
%define HCUP_K          256
%define MAX_NTOK        200
%define GUARD_ROWS      16
%define SENTINEL        0xDEADBEEF

%define OFF_Q8          0x0000
%define OFF_Q5K         0x4000
%define OFF_HCUP        0xA000
%define OFF_F16         0xE000
%define OFF_BF16        0x10000
%define CODE_BYTES      0x14000

%define SK_BYTES        (4096 + 128 * 16384) ; 4 KiB counters + 2 MiB Split-K partials
%define W_BYTES         (2 * 1024 * 1024)    ; fits hcup U (4*2048*224 = 1835008 B)
%define X_BYTES         ((MAX_NTOK + GUARD_ROWS) * K_GEMM * 4)
%define XN_BYTES        ((MAX_NTOK + GUARD_ROWS) * 4 * HCUP_N * 4)
%define Y_BYTES         ((MAX_NTOK + GUARD_ROWS) * HCUP_N * 4)

section .rodata
msg_banner: db "=== llm.asm ", RDNA_NAME, " dense WMMA numeric parity (q8 / q5k / f16 / bf16 / hcup) ===", 10, 0
msg_fail:   db "[FAIL] step ", 0
msg_bad:    db "[FAIL] mismatch ", 0
msg_tok:    db " tok=", 0
msg_row:    db " row=", 0
msg_got:    db " gpu*1e3=", 0
msg_exp:    db " ref*1e3=", 0
msg_nan:    db " (NaN)", 0
msg_guard:  db "[FAIL] sentinel clobbered ", 0
msg_skcnt:  db "[FAIL] Split-K counter non-zero idx=", 0
msg_clfail: db "[FAIL] clamp check: output matched unclamped value!", 10, 0
msg_pass:   db "[PASS] ", 0
msg_ntok:   db " ntok=", 0
msg_sk:     db " sk=", 0
msg_mabs:   db " max_abs*1e6=", 0
msg_mrel:   db " max_rel*1e4=", 0
msg_k_q8:   db "gemm_q8_wmma (96x512)", 0
msg_k_q5k:  db "gemm_q5k_wmma (96x512)", 0
msg_k_f16:  db "gemm_f16_wmma (96x512)", 0
msg_k_bf16: db "gemm_bf16_wmma (96x512)", 0
msg_k_hcup: db "hcup_wmma (2048x256x4)", 0
msg_cl_q8:  db "gemm_q8_wmma clamp>65504", 0
msg_cl_q5k: db "gemm_q5k_wmma clamp>65504", 0
msg_cl_f16: db "gemm_f16_wmma clamp>65504", 0
msg_cl_bf:  db "gemm_bf16_wmma large>65504", 0
msg_cl_hc:  db "hcup_wmma clamp>65504", 0
msg_allok:  db "[PASS] all 5 dense WMMA kernels match CPU FP32 reference (ntok=5,65,130,200; Split-K; >65504 clamp)", 10, 0
msg_nl:     db 10, 0
msg_minus:  db "-", 0

align 4
f_inv32k:   dd 3.0517578125e-05         ; 1 / 32768
f_one:      dd 1.0
f_two:      dd 2.0
f_quarter:  dd 0.25
f_65504:    dd 65504.0
f_n65504:   dd -65504.0
f_100k:     dd 100000.0
f_n100k:    dd -100000.0
f_400k:     dd 400000.0
f_260k:     dd 260000.0
f_1e3:      dd 1000.0
f_1e4:      dd 10000.0
f_1e6:      dd 1000000.0
tol_f16_a:  dd 5.0e-3
tol_f16_r:  dd 2.5e-3
tol_bf16_a: dd 1.0e-2
tol_bf16_r: dd 1.0e-2
tol_hc_a:   dd 5.0e-3
tol_hc_r:   dd 5.0e-3
align 16
d_one:      dq 1.0, 0.0
d_neg:      dq 0x8000000000000000, 0
abs_mask:   dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF

section .bss
alignb 16
rng:        resq 1
code_va:    resq 1
karg_va:    resq 1
buf_sk:     resq 1
buf_W:      resq 1
buf_x:      resq 1
buf_xn:     resq 1
buf_y:      resq 1
cur_kind:   resq 1                      ; 0=q8, 1=q5k, 2=f16, 3=bf16
cur_ntok:   resq 1
cur_sksh:   resq 1
cur_msh:    resq 1
cur_clamp:  resq 1
cur_name:   resq 1
off_w1:     resq 1
off_w2:     resq 1
off_w3:     resq 1
max_aerr:   resd 1
max_rerr:   resd 1
ref_val:    resd 1
ref_sumabs: resd 1
u_row_f32:  resd HCUP_K
h_ref_buf:  resd (MAX_NTOK * HCUP_K)
hc_acc:     resd MAX_NTOK
hc_sabs:    resd MAX_NTOK

section .text
%include "wmma/gemm_q8_wmma_kernel.inc"
%include "wmma/gemm_q5k_wmma_kernel.inc"
%include "wmma/hcup_wmma_kernel.inc"
%include "wmma/gemm_f16_wmma_kernel.inc"
%include "wmma/gemm_bf16_wmma_kernel.inc"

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

; calc_m_shift(rdi = ntok) -> rax = ceil_log2(ceil(ntok / 64))
calc_m_shift:
    lea     rcx, [rdi + 63]
    shr     rcx, 6                          ; m_tiles >= 1
    xor     eax, eax
    mov     edx, 1
.lp:
    cmp     rdx, rcx
    jae     .done
    shl     rdx, 1
    inc     eax
    jmp     .lp
.done:
    ret

; zero_sk_counters(): zero first 4096 B of buf_sk (KA_PUBLIC)
zero_sk_counters:
    mov     rdi, [buf_sk]
    xor     eax, eax
    mov     ecx, 4096 / 8
    rep     stosq
    sfence
    ret

; check_sk_counters_zero(): verify all 1024 u32 counters returned to 0
check_sk_counters_zero:
    mov     rsi, [buf_sk]
    xor     ecx, ecx
.lp:
    cmp     dword [rsi + rcx * 4], 0
    jne     .bad
    inc     ecx
    cmp     ecx, 1024
    jb      .lp
    ret
.bad:
    push    rcx
    lea     rdi, [msg_skcnt]
    call    kfd_puts
    pop     rdi
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

; fill_y_sentinel(rdi = total dwords)
fill_y_sentinel:
    mov     rcx, rdi
    mov     rdi, [buf_y]
    mov     eax, SENTINEL
    rep     stosd
    ret

; fill_x_range(rdi = count floats, xmm7 = scale): x in [-scale, +scale)
fill_x_range:
    sub     rsp, 8
    mov     r8, rdi
    mov     rdi, [buf_x]
    xor     r9, r9
.lp:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv32k]
    subss   xmm0, [f_one]
    mulss   xmm0, xmm7
    movss   [rdi + r9 * 4], xmm0
    inc     r9
    cmp     r9, r8
    jb      .lp
    add     rsp, 8
    ret

; fill_q8_weights(): Q[N*K] (i8) + D[N*(K/32)] (f16)
fill_q8_weights:
    sub     rsp, 8
    mov     r8, N_GEMM * K_GEMM
    mov     [off_w1], r8
    mov     rdi, [buf_W]
    xor     r9, r9
.w0:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, r8
    jb      .w0
    mov     rcx, r8
    shr     rcx, 5
    add     rdi, r8
    xor     r9, r9
.w1:
    call    xorshift
    mov     edx, eax
    and     edx, 0x8000
    and     eax, 0x03FF
    or      eax, 0x2400                     ; +- [2^-6, 2^-5)
    or      eax, edx
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, rcx
    jb      .w1
    add     rsp, 8
    ret

; fill_q5k_weights(): [Q (NK/2) | QH (NK/8) | S (NK/16) | D (NK/64)]
fill_q5k_weights:
    sub     rsp, 8
    mov     r8, N_GEMM * K_GEMM
    mov     rax, r8
    shr     rax, 1
    mov     [off_w1], rax                   ; QH
    mov     rcx, r8
    shr     rcx, 3
    add     rax, rcx
    mov     [off_w2], rax                   ; S
    mov     rcx, r8
    shr     rcx, 4
    add     rax, rcx
    mov     [off_w3], rax                   ; D
    mov     rdi, [buf_W]
    xor     r9, r9
.qqh:
    call    xorshift
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, [off_w2]
    jb      .qqh
.s_lp:
    call    xorshift
    and     eax, 0x3F
    mov     [rdi + r9], al
    inc     r9
    cmp     r9, [off_w3]
    jb      .s_lp
    mov     r10, N_GEMM * K_GEMM / 128      ; fp16 count
    mov     rdi, [buf_W]
    add     rdi, [off_w3]
    xor     r9, r9
.d_lp:
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x2000                     ; [2^-7, 2^-6)
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, r10
    jb      .d_lp
    add     rsp, 8
    ret

; fill_f16_weights(): N*K fp16 in +- [2^-4, 2^-3)
fill_f16_weights:
    sub     rsp, 8
    mov     r8, N_GEMM * K_GEMM
    mov     rdi, [buf_W]
    xor     r9, r9
.lp:
    call    xorshift
    mov     edx, eax
    and     edx, 0x8000
    and     eax, 0x03FF
    or      eax, 0x2C00                     ; exp -4 -> [0.0625, 0.125)
    or      eax, edx
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, r8
    jb      .lp
    add     rsp, 8
    ret

; fill_bf16_weights(): N*K bf16 in +- [2^-4, 2^-3)
fill_bf16_weights:
    sub     rsp, 8
    mov     r8, N_GEMM * K_GEMM
    mov     rdi, [buf_W]
    xor     r9, r9
.lp:
    call    xorshift
    mov     edx, eax
    and     edx, 0x8000
    and     eax, 0x007F
    or      eax, 0x3D80                     ; bf16 [0.0625, 0.125)
    or      eax, edx
    mov     [rdi + r9 * 2], ax
    inc     r9
    cmp     r9, r8
    jb      .lp
    add     rsp, 8
    ret

; clamp_f16_xmm0(): clamp xmm0 to [-65504, +65504] if cur_kind != 3 (bf16)
clamp_f16_xmm0:
    cmp     qword [cur_kind], 3
    je      .done
    minss   xmm0, [f_65504]
    maxss   xmm0, [f_n65504]
.done:
    ret

; cpu_ref_gemm(rdi = tok, rsi = row) -> [ref_val], [ref_sumabs]
cpu_ref_gemm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; tok
    mov     r13, rsi                        ; row
    mov     rax, [cur_kind]
    cmp     rax, 0
    je      .ref_q8
    cmp     rax, 1
    je      .ref_q5k
    cmp     rax, 2
    je      .ref_f16
    jmp     .ref_bf16

.ref_q8:
    vxorps  xmm6, xmm6, xmm6                ; acc
    vxorps  xmm7, xmm7, xmm7                ; sumabs
    xor     r14, r14                        ; blk = 0 .. (K/32 - 1)
.q8_blk:
    cmp     r14, K_GEMM / 32
    jae     .store
    ; w0 = buf_W + row * K + blk * 32
    mov     rsi, r13
    imul    rsi, rsi, K_GEMM
    mov     rax, r14
    shl     rax, 5
    add     rsi, rax
    add     rsi, [buf_W]
    ; x = buf_x + (tok * K + blk * 32) * 4
    mov     rdi, r12
    imul    rdi, rdi, K_GEMM
    add     rdi, rax
    shl     rdi, 2
    add     rdi, [buf_x]
    ; scale f16 at buf_W + off_w1 + (row * (K/32) + blk) * 2
    mov     rax, r13
    imul    rax, rax, K_GEMM / 32
    add     rax, r14
    mov     rdx, [buf_W]
    add     rdx, [off_w1]
    movzx   edx, word [rdx + rax * 2]
    vmovd   xmm2, edx
    vcvtph2ps xmm2, xmm2
    xor     ecx, ecx
.q8_el:
    movsx   eax, byte [rsi + rcx]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2                      ; w = q * d
    movss   xmm0, [rdi + rcx * 4]
    call    clamp_f16_xmm0
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .q8_el
    inc     r14
    jmp     .q8_blk

.ref_q5k:
    vxorps  xmm6, xmm6, xmm6
    vxorps  xmm7, xmm7, xmm7
    xor     r14, r14                        ; sub-block s = 0 .. (K/32 - 1)
.q5_sb:
    cmp     r14, K_GEMM / 32
    jae     .store
    ; Q ptr = buf_W + row * (K/2) + s * 16
    mov     rsi, r13
    imul    rsi, rsi, K_GEMM / 2
    mov     rax, r14
    shl     rax, 4
    add     rsi, rax
    add     rsi, [buf_W]
    ; QH dword = buf_W + off_w1 + row * (K/8) + s * 4
    mov     rax, r13
    imul    rax, rax, K_GEMM / 8
    add     rax, [buf_W]
    add     rax, [off_w1]
    mov     r8d, [rax + r14 * 4]
    ; sc, m at buf_W + off_w2 + row * (K/16) + s * 2
    mov     rax, r13
    imul    rax, rax, K_GEMM / 16
    add     rax, [buf_W]
    add     rax, [off_w2]
    movzx   r9d, byte [rax + r14 * 2]       ; sc
    movzx   r10d, byte [rax + r14 * 2 + 1]  ; m
    ; d, dmin at buf_W + off_w3 + row * (K/64) + (s >> 3) * 4
    mov     rax, r13
    imul    rax, rax, K_GEMM / 64
    add     rax, [buf_W]
    add     rax, [off_w3]
    mov     rdx, r14
    shr     rdx, 3
    movzx   ebx, word [rax + rdx * 4]
    vmovd   xmm2, ebx
    vcvtph2ps xmm2, xmm2                    ; d
    cvtsi2ss xmm0, r9d
    mulss   xmm2, xmm0                      ; d * sc
    movzx   ebx, word [rax + rdx * 4 + 2]
    vmovd   xmm3, ebx
    vcvtph2ps xmm3, xmm3                    ; dmin
    cvtsi2ss xmm0, r10d
    mulss   xmm3, xmm0                      ; dmin * m
    ; x ptr = buf_x + (tok * K + s * 32) * 4
    mov     rdi, r12
    imul    rdi, rdi, K_GEMM
    mov     rax, r14
    shl     rax, 5
    add     rdi, rax
    shl     rdi, 2
    add     rdi, [buf_x]
    xor     ecx, ecx
.q5_el:
    mov     edx, ecx
    and     edx, 15
    movzx   eax, byte [rsi + rdx]
    cmp     ecx, 16
    jb      .q5_lo
    shr     eax, 4
.q5_lo:
    and     eax, 15
    push    rcx
    mov     ebx, edx
    and     ebx, 3
    shl     ebx, 3
    shr     edx, 2
    add     ebx, edx
    cmp     ecx, 16
    jb      .q5_h
    add     ebx, 4
.q5_h:
    mov     ecx, ebx
    mov     edx, r8d
    shr     edx, cl
    pop     rcx
    and     edx, 1
    shl     edx, 4
    or      eax, edx                        ; q5 in 0..31
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm2                      ; d * sc * q5
    subss   xmm1, xmm3                      ; w = d*sc*q5 - dmin*m
    movss   xmm0, [rdi + rcx * 4]
    call    clamp_f16_xmm0
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .q5_el
    inc     r14
    jmp     .q5_sb

.ref_f16:
    vxorps  xmm6, xmm6, xmm6
    vxorps  xmm7, xmm7, xmm7
    mov     rsi, r13
    imul    rsi, rsi, K_GEMM * 2
    add     rsi, [buf_W]
    mov     rdi, r12
    imul    rdi, rdi, K_GEMM * 4
    add     rdi, [buf_x]
    xor     ecx, ecx
.f16_lp:
    movzx   eax, word [rsi + rcx * 2]
    vmovd   xmm1, eax
    vcvtph2ps xmm1, xmm1
    movss   xmm0, [rdi + rcx * 4]
    call    clamp_f16_xmm0
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, K_GEMM
    jb      .f16_lp
    jmp     .store

.ref_bf16:
    vxorps  xmm6, xmm6, xmm6
    vxorps  xmm7, xmm7, xmm7
    mov     rsi, r13
    imul    rsi, rsi, K_GEMM * 2
    add     rsi, [buf_W]
    mov     rdi, r12
    imul    rdi, rdi, K_GEMM * 4
    add     rdi, [buf_x]
    xor     ecx, ecx
.bf16_lp:
    movzx   eax, word [rsi + rcx * 2]
    shl     eax, 16
    vmovd   xmm1, eax
    movss   xmm0, [rdi + rcx * 4]
    mulss   xmm0, xmm1
    addss   xmm6, xmm0
    andps   xmm0, [abs_mask]
    addss   xmm7, xmm0
    inc     ecx
    cmp     ecx, K_GEMM
    jb      .bf16_lp

.store:
    movss   [ref_val], xmm6
    movss   [ref_sumabs], xmm7
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; run_gemm_case(rdi=name, rsi=kind, rdx=ntok, rcx=sk_shift, r8=clamp_mode)
run_gemm_case:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [cur_name], rdi
    mov     [cur_kind], rsi
    mov     [cur_ntok], rdx
    mov     [cur_sksh], rcx
    mov     [cur_clamp], r8

    mov     rdi, rdx
    call    calc_m_shift
    mov     [cur_msh], rax

    ; Generate weights & activations
    mov     rax, [cur_kind]
    cmp     rax, 0
    je      .fw_q8
    cmp     rax, 1
    je      .fw_q5k
    cmp     rax, 2
    je      .fw_f16
    call    fill_bf16_weights
    jmp     .fx
.fw_q8:
    call    fill_q8_weights
    jmp     .fx
.fw_q5k:
    call    fill_q5k_weights
    jmp     .fx
.fw_f16:
    call    fill_f16_weights
.fx:
    mov     rdi, [cur_ntok]
    imul    rdi, rdi, K_GEMM
    movss   xmm7, [f_one]
    call    fill_x_range

    ; Optional clamp>65504 injection: x[0,0]=+100000, x[1,0]=-100000
    ; row 0 has W[0,0] = 0 (proves no Inf*0=NaN), row 1 has known W[1,0] != 0
    cmp     qword [cur_clamp], 0
    je      .no_inj
    mov     rax, [buf_x]
    movss   xmm0, [f_100k]
    movss   [rax], xmm0                     ; x[0, 0] = +100000.0
    movss   xmm0, [f_n100k]
    movss   [rax + K_GEMM * 4], xmm0        ; x[1, 0] = -100000.0
    mov     rdx, [buf_W]
    mov     rax, [cur_kind]
    cmp     rax, 0
    je      .inj_q8
    cmp     rax, 1
    je      .inj_q5k
    cmp     rax, 2
    je      .inj_f16
    ; bf16: row 0 k=0 -> 0.0, row 1 k=0 -> 0.0625 (0x3D80)
    mov     word [rdx], 0x0000
    mov     word [rdx + K_GEMM * 2], 0x3D80
    jmp     .no_inj
.inj_q8:
    ; row 0 k=0 -> q=0 (W=0); row 1 k=0 -> q=+1, scale=+2^-6 (0x2400) -> w=1/64
    mov     byte [rdx], 0
    mov     byte [rdx + K_GEMM], 1
    mov     rax, [off_w1]
    mov     word [rdx + rax + (K_GEMM / 32) * 2], 0x2400
    jmp     .no_inj
.inj_q5k:
    ; row 0 sb=0: sc=0, m=0 -> W[0, 0..31] == 0 (tests Inf*0 = NaN!)
    mov     rax, [off_w2]
    mov     word [rdx + rax], 0x0000
    ; row 1 sb=0 k=0: q5=17 (lo=1, hi=1), sc=1, m=1, d=2^-7 (0x2000), dmin=2^-7 (0x2000)
    ; -> w0 = 16/128 = 0.125 (65504*0.125 = 8188 vs unclamped 12500!)
    and     byte [rdx + K_GEMM / 2], 0xF0
    or      byte [rdx + K_GEMM / 2], 1
    mov     rax, [off_w1]
    or      dword [rdx + rax + K_GEMM / 8], 1
    mov     rax, [off_w2]
    mov     byte [rdx + rax + K_GEMM / 16], 1
    mov     byte [rdx + rax + K_GEMM / 16 + 1], 1
    mov     rax, [off_w3]
    mov     word [rdx + rax + K_GEMM / 64], 0x2000
    mov     word [rdx + rax + K_GEMM / 64 + 2], 0x2000
    jmp     .no_inj
.inj_f16:
    ; row 0 k=0 -> 0.0, row 1 k=0 -> 0.0625 (0x2C00) -> 65504*0.0625 = 4094 vs 6250
    mov     word [rdx], 0x0000
    mov     word [rdx + K_GEMM * 2], 0x2C00

.no_inj:
    ; Fill sentinel in buf_y across (ntok + GUARD_ROWS) * Y_STRIDE_EL dwords
    mov     rdi, [cur_ntok]
    add     rdi, GUARD_ROWS
    imul    rdi, rdi, Y_STRIDE_EL
    call    fill_y_sentinel

    cmp     qword [cur_sksh], 0
    je      .pack_karg
    call    zero_sk_counters

.pack_karg:
    mov     rax, [karg_va]
    mov     rdi, [code_va]
    cmp     qword [cur_kind], 1
    je      .k_q5k

    ; Split-K 56-byte kernarg (q8, f16, bf16)
    mov     rdx, [buf_W]
    mov     [rax + 0], rdx
    mov     rdx, [buf_x]
    mov     [rax + 8], rdx
    mov     rdx, [buf_y]
    mov     [rax + 16], rdx
    mov     rdx, [buf_sk]
    mov     [rax + 24], rdx
    mov     dword [rax + 32], K_GEMM
    mov     dword [rax + 36], N_GEMM
    mov     edx, [cur_ntok]
    mov     [rax + 40], edx
    mov     dword [rax + 44], K_GEMM * 4    ; x_stride
    mov     dword [rax + 48], Y_STRIDE_EL * 4 ; y_stride
    mov     edx, [cur_sksh]
    shl     edx, 8
    or      edx, [cur_msh]
    mov     [rax + 52], edx                 ; m_shift | (sk_shift << 8)

    ; grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256
    mov     edx, (N_GEMM + 63) >> 6
    mov     ecx, [cur_msh]
    add     ecx, [cur_sksh]
    shl     edx, cl
    shl     edx, 8
    cmp     qword [cur_kind], 0
    je      .d_q8
    cmp     qword [cur_kind], 2
    je      .d_f16
    add     rdi, OFF_BF16
    mov     r8d, 10240
    jmp     .disp
.d_q8:
    add     rdi, OFF_Q8
    mov     r8d, 23552
    jmp     .disp
.d_f16:
    add     rdi, OFF_F16
    mov     r8d, 10240
    jmp     .disp

.k_q5k:
    mov     rdx, [buf_W]
    mov     [rax + 0], rdx
    mov     rdx, [buf_x]
    mov     [rax + 8], rdx
    mov     rdx, [buf_y]
    mov     [rax + 16], rdx
    mov     dword [rax + 24], K_GEMM
    mov     dword [rax + 28], N_GEMM
    mov     edx, [cur_ntok]
    mov     [rax + 32], edx
    mov     edx, [cur_msh]
    mov     [rax + 36], edx
    mov     dword [rax + 40], K_GEMM * 4
    mov     dword [rax + 44], Y_STRIDE_EL * 4
    add     rdi, OFF_Q5K
    mov     edx, (N_GEMM + 63) >> 6
    mov     ecx, [cur_msh]
    shl     edx, cl
    shl     edx, 8
    mov     r8d, 24832

.disp:
    mov     rsi, rax
    mov     ecx, 256
    call    kfd_dispatch
    mov     ebx, 20
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 21
    test    rax, rax
    js      die

    ; Verify Split-K completion counters reset to 0
    cmp     qword [cur_sksh], 0
    je      .chk_vals
    call    check_sk_counters_zero

.chk_vals:
    mov     dword [max_aerr], 0
    mov     dword [max_rerr], 0
    xor     r12, r12                        ; tok
.tlp:
    cmp     r12, [cur_ntok]
    jae     .chk_guard_rows
    xor     r13, r13                        ; row
.rlp:
    cmp     r13, N_GEMM
    jae     .chk_guard_cols
    mov     rdi, r12
    mov     rsi, r13
    call    cpu_ref_gemm
    mov     rax, r12
    imul    rax, rax, Y_STRIDE_EL
    add     rax, r13
    mov     rdx, [buf_y]
    movss   xmm0, [rdx + rax * 4]           ; gpu
    ucomiss xmm0, xmm0                      ; NaN check!
    jp      .bad_nan
    movss   xmm1, [ref_val]
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]                ; err = |gpu - ref|
    movss   xmm3, [ref_sumabs]
    cmp     qword [cur_kind], 3
    je      .t_bf
    mulss   xmm3, [tol_f16_r]
    addss   xmm3, [tol_f16_a]
    jmp     .t_cmp
.t_bf:
    mulss   xmm3, [tol_bf16_r]
    addss   xmm3, [tol_bf16_a]
.t_cmp:
    ucomiss xmm2, xmm3
    ja      .bad_val
    ; rel = |gpu - ref| / max(sum_abs, 1.0)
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

.chk_guard_cols:
    ; cols N_GEMM .. Y_STRIDE_EL-1 must still be SENTINEL
    mov     rax, r12
    imul    rax, rax, Y_STRIDE_EL
    mov     rdx, [buf_y]
.gcol:
    cmp     r13, Y_STRIDE_EL
    jae     .tnxt
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], SENTINEL
    jne     .bad_guard
    inc     r13
    jmp     .gcol
.tnxt:
    inc     r12
    jmp     .tlp

.chk_guard_rows:
    ; rows ntok .. ntok + GUARD_ROWS - 1 must still be SENTINEL
    mov     r14, [cur_ntok]
    add     r14, GUARD_ROWS
.grow:
    cmp     r12, r14
    jae     .pass
    mov     rax, r12
    imul    rax, rax, Y_STRIDE_EL
    mov     rdx, [buf_y]
    xor     r13, r13
.grow_c:
    cmp     r13, Y_STRIDE_EL
    jae     .grown
    lea     rcx, [rax + r13]
    cmp     dword [rdx + rcx * 4], SENTINEL
    jne     .bad_guard
    inc     r13
    jmp     .grow_c
.grown:
    inc     r12
    jmp     .grow

.bad_nan:
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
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
    sub     rsp, 16
    movss   [rsp], xmm0
    movss   [rsp + 4], xmm1
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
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

.bad_guard:
    lea     rdi, [msg_guard]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r13
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.pass:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_ntok]
    call    kfd_puts
    mov     rdi, [cur_ntok]
    call    kfd_putu
    lea     rdi, [msg_sk]
    call    kfd_puts
    mov     eax, 1
    mov     ecx, [cur_sksh]
    shl     eax, cl
    mov     edi, eax
    call    kfd_putu
    lea     rdi, [msg_mabs]
    call    kfd_puts
    movss   xmm0, [max_aerr]
    mulss   xmm0, [f_1e6]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_mrel]
    call    kfd_puts
    movss   xmm0, [max_rerr]
    mulss   xmm0, [f_1e4]
    cvtss2si edi, xmm0
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; fill_hcup_weights(): 4 * 2048 rows x 224 B raw GGUF Q6_K
fill_hcup_weights:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, [buf_W]
    xor     r13, r13                        ; row 0 .. 8191
.row:
    cmp     r13, 4 * HCUP_N
    jae     .done
    ; ql[0..127] + qh[128..191] = 192 random bytes
    xor     rcx, rcx
.qq:
    call    xorshift
    mov     [r12 + rcx], al
    inc     rcx
    cmp     rcx, 192
    jb      .qq
    ; scales[192..207]: signed i8 in [-32, 31]
.sc:
    call    xorshift
    and     eax, 0x3F
    sub     eax, 32
    mov     [r12 + rcx], al
    inc     rcx
    cmp     rcx, 208
    jb      .sc
    ; d at +208: fp16 in [2^-12, 2^-11) (0x1000 | 10b)
    call    xorshift
    and     eax, 0x03FF
    or      eax, 0x1000
    mov     word [r12 + 208], ax
    ; zero pad +210..223
    mov     qword [r12 + 210], 0
    mov     dword [r12 + 218], 0
    mov     word [r12 + 222], 0
    add     r12, 224
    inc     r13
    jmp     .row
.done:
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; run_hcup_case(rdi = name, rsi = ntok, rdx = clamp_mode)
run_hcup_case:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     [cur_name], rdi
    mov     [cur_ntok], rsi
    mov     [cur_clamp], rdx

    mov     rdi, rsi
    call    calc_m_shift
    mov     [cur_msh], rax

    call    fill_hcup_weights

    ; Fill li[ntok][256] in [-2, +2)
    mov     rdi, [cur_ntok]
    imul    rdi, rdi, HCUP_K
    movss   xmm7, [f_two]
    call    fill_x_range

    ; Fill xn[ntok][4*2048] in [-1, +1)
    mov     r8, [cur_ntok]
    imul    r8, r8, 4 * HCUP_N
    mov     rdi, [buf_xn]
    xor     r9, r9
.fxn:
    call    xorshift
    and     eax, 0xFFFF
    cvtsi2ss xmm0, eax
    mulss   xmm0, [f_inv32k]
    subss   xmm0, [f_one]
    movss   [rdi + r9 * 4], xmm0
    inc     r9
    cmp     r9, r8
    jb      .fxn

    ; Optional clamp>65504 injection:
    ; li[0, 0] = +400000.0 -> s_in*li = +100000.0 -> silu = +100000.0 -> clamped to +65504.0!
    ; li[0, 1] = +260000.0 -> s_in*li = +65000.0  -> silu = +65000.0  (unclamped)
    ; U[s=0, i=0, k=0]: q6=32 (w=0 -> proves no Inf*0=NaN!)
    ; U[s=0, i=1]: q6[0]=33 (+1), q6[1]=31 (-1), sc[0]=1, d=2^-14 (0x0400), rest=0, xn[0,0,1]=1.0
    ;              -> clamped g = (65504-65000)*2^-14 = 0.0308 (sigmoid 0.508 vs unclamped 0.894!)
    cmp     qword [cur_clamp], 0
    je      .hc_no_inj
    mov     rax, [buf_x]
    movss   xmm0, [f_400k]
    movss   [rax], xmm0                     ; li[0, 0] = +400000.0
    movss   xmm0, [f_260k]
    movss   [rax + 4], xmm0                 ; li[0, 1] = +260000.0
    mov     rax, [buf_xn]
    movss   xmm0, [f_one]
    movss   [rax + 4], xmm0                 ; xn[tok=0, s=0, i=1] = +1.0
    mov     rdx, [buf_W]
    ; row i=0 (stream 0): k=0 -> q6 = (ql[0]&0xF) | ((qh[0]&3)<<4) = 32 -> w=0
    and     byte [rdx + 0], 0xF0
    and     byte [rdx + 128], 0xFC
    or      byte [rdx + 128], 2
    ; row i=1 (stream 0, offset +224): zero scales[1..15], sc[0]=1, d=2^-14 (0x0400),
    ; k=0 -> q6=33 (+1), k=1 -> q6=31 (-1: ql[1]=0xF, qh[1]=1), k=2..15 -> q6=32 (0)
    lea     rdx, [rdx + 224]
    xor     ecx, ecx
.hc_z:
    mov     byte [rdx + rcx], 0x00          ; low nibbles = 0
    inc     ecx
    cmp     ecx, 128
    jb      .hc_z
.hc_zh:
    mov     byte [rdx + rcx], 0xAA          ; all 2-bit pairs = 2 -> q6 = 32 (w=0)
    inc     ecx
    cmp     ecx, 192
    jb      .hc_zh
    mov     byte [rdx + 0], 0x01            ; k=0: low=1, hi=2 -> q6 = 33 (+1)
    mov     byte [rdx + 1], 0x0F            ; k=1: low=15, hi=1 -> q6 = 31 (-1)
    mov     byte [rdx + 129], 0xA9          ; qh[1] bits 1:0 = 1 (was 2)
    mov     qword [rdx + 192], 0
    mov     qword [rdx + 200], 0
    mov     byte [rdx + 192], 1             ; sc[0] = 1
    mov     word [rdx + 208], 0x0400        ; d = 2^-14

.hc_no_inj:
    ; Fill sentinel in buf_y across (ntok + GUARD_ROWS) * HCUP_N
    mov     rdi, [cur_ntok]
    add     rdi, GUARD_ROWS
    imul    rdi, rdi, HCUP_N
    call    fill_y_sentinel

    ; Dispatch hcup_wmma: grid = (64 << m_shift) * 256, wg = 256, lds = 40960
    mov     rax, [karg_va]
    mov     rdx, [buf_W]
    mov     [rax + 0], rdx                  ; U
    mov     rdx, [buf_x]
    mov     [rax + 8], rdx                  ; li
    mov     rdx, [buf_xn]
    mov     [rax + 16], rdx                 ; xn
    mov     rdx, [buf_y]
    mov     [rax + 24], rdx                 ; out
    mov     edx, [f_quarter]
    mov     [rax + 32], edx                 ; s_in
    mov     [rax + 36], edx                 ; s_out
    mov     dword [rax + 40], HCUP_K * 4    ; li_stride = 1024
    mov     dword [rax + 44], 4 * HCUP_N * 4 ; xn_stride = 32768
    mov     dword [rax + 48], HCUP_N * 4    ; out_stride = 8192
    mov     edx, [cur_ntok]
    mov     [rax + 52], edx                 ; ntok
    mov     edx, [cur_msh]
    mov     [rax + 56], edx                 ; m_shift

    mov     rdi, [code_va]
    add     rdi, OFF_HCUP
    mov     rsi, rax
    mov     edx, 64
    mov     ecx, [cur_msh]
    shl     edx, cl
    shl     edx, 8                          ; * 256
    mov     ecx, 256
    mov     r8d, 40960
    call    kfd_dispatch
    mov     ebx, 30
    test    rax, rax
    js      die
    mov     edi, 5000
    call    kfd_wait
    mov     ebx, 31
    test    rax, rax
    js      die

    ; Precompute h_ref[t][k] = clamp_f16(silu(0.25 * li[t][k])) for all t < ntok, k < 256
    mov     r12, [cur_ntok]
    imul    r12, r12, HCUP_K
    xor     r13, r13
.pre_h:
    cmp     r13, r12
    jae     .chk_hcup
    mov     rax, [buf_x]
    movss   xmm0, [rax + r13 * 4]
    mulss   xmm0, [f_quarter]               ; z = s_in * li
    movss   [rsp], xmm0
    cvtss2sd xmm0, xmm0
    xorpd   xmm0, [d_neg]
    call    exp_f64
    addsd   xmm0, [d_one]
    cvtss2sd xmm1, [rsp]
    divsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    minss   xmm1, [f_65504]
    maxss   xmm1, [f_n65504]
    lea     rax, [h_ref_buf]
    movss   [rax + r13 * 4], xmm1
    inc     r13
    jmp     .pre_h

.chk_hcup:
    mov     dword [max_aerr], 0
    mov     dword [max_rerr], 0
    xor     r12, r12                        ; row i = 0 .. 2047
.hc_row:
    cmp     r12, HCUP_N
    jae     .hc_guard
    ; Zero hc_acc[0..ntok-1] and hc_sabs[0..ntok-1]
    lea     rdi, [hc_acc]
    xor     eax, eax
    mov     rcx, [cur_ntok]
    rep     stosd
    lea     rdi, [hc_sabs]
    mov     rcx, [cur_ntok]
    rep     stosd

    xor     r13, r13                        ; stream s = 0 .. 3
.hc_stream:
    cmp     r13, 4
    jae     .hc_cmp_row
    ; Dequantize U[s*2048 + i] -> u_row_f32[256]
    mov     rax, r13
    shl     rax, 11                         ; s * 2048
    add     rax, r12
    imul    rax, rax, 224
    add     rax, [buf_W]
    mov     edi, GGML_Q6_K
    mov     rsi, rax
    lea     rdx, [u_row_f32]
    mov     ecx, HCUP_K
    call    kq_dequant_row

    ; For each token t = 0..ntok-1: g = dot(u_row_f32, h_ref[t]), acc[t] += xn[t, s, i] * sigmoid(g)
    xor     r14, r14                        ; tok t
.hc_tok:
    cmp     r14, [cur_ntok]
    jae     .hc_snxt
    mov     rax, r14
    shl     rax, 8                          ; t * 256
    lea     rsi, [h_ref_buf + rax * 4]
    lea     rdi, [u_row_f32]
    vxorps  xmm6, xmm6, xmm6
    xor     ecx, ecx
.hc_dot:
    vmovups ymm0, [rsi + rcx * 4]
    vmovups ymm1, [rdi + rcx * 4]
    vmulps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    addps   xmm0, xmm1
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    addss   xmm6, xmm0
    add     ecx, 8
    cmp     ecx, HCUP_K
    jb      .hc_dot
    vzeroupper
    ; sigmoid(g) = 1 / (1 + exp(-g))
    cvtss2sd xmm0, xmm6
    xorpd   xmm0, [d_neg]
    call    exp_f64
    addsd   xmm0, [d_one]
    movsd   xmm1, [d_one]
    divsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1                     ; sigmoid(g)
    ; xn[t][s][i] at buf_xn + ((t * 4 + s) * 2048 + i) * 4
    mov     rax, r14
    shl     rax, 2
    add     rax, r13
    shl     rax, 11
    add     rax, r12
    mov     rdx, [buf_xn]
    mulss   xmm1, [rdx + rax * 4]
    lea     rdx, [hc_acc]
    addss   xmm1, [rdx + r14 * 4]
    movss   [rdx + r14 * 4], xmm1
    lea     rdx, [hc_sabs]
    mov     rax, r14
    shl     rax, 2
    add     rax, r13
    shl     rax, 11
    add     rax, r12
    mov     rbp, [buf_xn]
    movss   xmm2, [rbp + rax * 4]
    andps   xmm2, [abs_mask]
    addss   xmm2, [rdx + r14 * 4]
    movss   [rdx + r14 * 4], xmm2
    inc     r14
    jmp     .hc_tok
.hc_snxt:
    inc     r13
    jmp     .hc_stream

.hc_cmp_row:
    xor     r14, r14                        ; tok t
.hc_ct:
    cmp     r14, [cur_ntok]
    jae     .hc_rnxt
    lea     rdx, [hc_acc]
    movss   xmm1, [rdx + r14 * 4]
    mulss   xmm1, [f_quarter]               ; ref = s_out * acc
    lea     rdx, [hc_sabs]
    movss   xmm3, [rdx + r14 * 4]
    mulss   xmm3, [f_quarter]
    mulss   xmm3, [tol_hc_r]
    addss   xmm3, [tol_hc_a]
    mov     rax, r14
    shl     rax, 11
    add     rax, r12
    mov     rdx, [buf_y]
    movss   xmm0, [rdx + rax * 4]           ; gpu
    ucomiss xmm0, xmm0
    jp      .hc_bad_nan
    movaps  xmm2, xmm0
    subss   xmm2, xmm1
    andps   xmm2, [abs_mask]
    ucomiss xmm2, xmm3
    ja      .hc_bad_val
    movaps  xmm4, xmm1
    andps   xmm4, [abs_mask]
    maxss   xmm4, [f_one]
    movaps  xmm5, xmm2
    divss   xmm5, xmm4
    maxss   xmm5, [max_rerr]
    movss   [max_rerr], xmm5
    maxss   xmm2, [max_aerr]
    movss   [max_aerr], xmm2
    inc     r14
    jmp     .hc_ct
.hc_rnxt:
    inc     r12
    jmp     .hc_row

.hc_guard:
    mov     r14, [cur_ntok]
    mov     r15, r14
    add     r15, GUARD_ROWS
.hg_t:
    cmp     r14, r15
    jae     .hc_pass
    mov     rax, r14
    shl     rax, 11
    mov     rdx, [buf_y]
    xor     r12, r12
.hg_i:
    cmp     r12, HCUP_N
    jae     .hg_tn
    lea     rcx, [rax + r12]
    cmp     dword [rdx + rcx * 4], SENTINEL
    jne     .hc_bad_guard
    inc     r12
    jmp     .hg_i
.hg_tn:
    inc     r14
    jmp     .hg_t

.hc_bad_nan:
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
    call    kfd_puts
    mov     rdi, r14
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nan]
    call    kfd_puts
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.hc_bad_val:
    movss   [rsp], xmm0
    movss   [rsp + 4], xmm1
    lea     rdi, [msg_bad]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
    call    kfd_puts
    mov     rdi, r14
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r12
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

.hc_bad_guard:
    lea     rdi, [msg_guard]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_tok]
    call    kfd_puts
    mov     rdi, r14
    call    kfd_putu
    lea     rdi, [msg_row]
    call    kfd_puts
    mov     rdi, r12
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 1
    syscall

.hc_pass:
    lea     rdi, [msg_pass]
    call    kfd_puts
    mov     rdi, [cur_name]
    call    kfd_puts
    lea     rdi, [msg_ntok]
    call    kfd_puts
    mov     rdi, [cur_ntok]
    call    kfd_putu
    lea     rdi, [msg_mabs]
    call    kfd_puts
    movss   xmm0, [max_aerr]
    mulss   xmm0, [f_1e6]
    cvtss2si edi, xmm0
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

    ; Upload all 5 dense WMMA kernels
    mov     edi, CODE_BYTES
    mov     esi, KA_HOST | KA_EXEC
    mov     ebx, 2
    call    alloc_or_die
    mov     [code_va], rax

    mov     rdi, rax
    lea     rsi, [amd_gemm_q8_wmma_kd]
    mov     rcx, amd_gemm_q8_wmma_end - amd_gemm_q8_wmma_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_Q5K
    lea     rsi, [amd_gemm_q5k_wmma_kd]
    mov     rcx, amd_gemm_q5k_wmma_end - amd_gemm_q5k_wmma_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_HCUP
    lea     rsi, [amd_hcup_wmma_kd]
    mov     rcx, amd_hcup_wmma_end - amd_hcup_wmma_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_F16
    lea     rsi, [amd_gemm_f16_wmma_kd]
    mov     rcx, amd_gemm_f16_wmma_end - amd_gemm_f16_wmma_kd
    rep     movsb
    mov     rdi, [code_va]
    add     rdi, OFF_BF16
    lea     rsi, [amd_gemm_bf16_wmma_kd]
    mov     rcx, amd_gemm_bf16_wmma_end - amd_gemm_bf16_wmma_kd
    rep     movsb

    mov     edi, 4096
    mov     esi, KA_HOST
    mov     ebx, 3
    call    alloc_or_die
    mov     [karg_va], rax

    mov     edi, SK_BYTES
    mov     esi, KA_PUBLIC
    mov     ebx, 4
    call    alloc_or_die
    mov     [buf_sk], rax

    mov     edi, W_BYTES
    mov     esi, KA_HOST
    mov     ebx, 5
    call    alloc_or_die
    mov     [buf_W], rax

    mov     edi, X_BYTES
    mov     esi, KA_HOST
    mov     ebx, 6
    call    alloc_or_die
    mov     [buf_x], rax

    mov     edi, XN_BYTES
    mov     esi, KA_HOST
    mov     ebx, 7
    call    alloc_or_die
    mov     [buf_xn], rax

    mov     edi, Y_BYTES
    mov     esi, KA_HOST
    mov     ebx, 8
    call    alloc_or_die
    mov     [buf_y], rax

    ; --- 1. gemm_q8_wmma: ntok={5, 65, 130, 200}, Split-K off & on, clamp>65504 ---
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 5
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 5
    mov     ecx, 1                          ; sk=2
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 65
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 65
    mov     ecx, 2                          ; sk=4
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 130
    mov     ecx, 1                          ; sk=2 + unused M-tile early-out
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 200
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q8]
    xor     esi, esi
    mov     edx, 200
    mov     ecx, 1                          ; sk=2
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_cl_q8]
    xor     esi, esi
    mov     edx, 5
    xor     ecx, ecx
    mov     r8d, 1
    call    run_gemm_case
    lea     rdi, [msg_cl_q8]
    xor     esi, esi
    mov     edx, 5
    mov     ecx, 1                          ; sk=2 clamp>65504
    mov     r8d, 1
    call    run_gemm_case

    ; --- 2. gemm_q5k_wmma: ntok={5, 65, 130, 200}, clamp>65504 ---
    lea     rdi, [msg_k_q5k]
    mov     esi, 1
    mov     edx, 5
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q5k]
    mov     esi, 1
    mov     edx, 65
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q5k]
    mov     esi, 1
    mov     edx, 130
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_q5k]
    mov     esi, 1
    mov     edx, 200
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_cl_q5k]
    mov     esi, 1
    mov     edx, 5
    xor     ecx, ecx
    mov     r8d, 1
    call    run_gemm_case

    ; --- 3. gemm_f16_wmma: ntok={5, 65, 130, 200}, Split-K off & on, clamp>65504 ---
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 5
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 5
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 65
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 65
    mov     ecx, 2
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 130
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 200
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_f16]
    mov     esi, 2
    mov     edx, 200
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_cl_f16]
    mov     esi, 2
    mov     edx, 5
    xor     ecx, ecx
    mov     r8d, 1
    call    run_gemm_case
    lea     rdi, [msg_cl_f16]
    mov     esi, 2
    mov     edx, 5
    mov     ecx, 1
    mov     r8d, 1
    call    run_gemm_case

    ; --- 4. gemm_bf16_wmma: ntok={5, 65, 130, 200}, Split-K off & on, large>65504 ---
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 5
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 5
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 65
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 65
    mov     ecx, 2
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 130
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 200
    xor     ecx, ecx
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_k_bf16]
    mov     esi, 3
    mov     edx, 200
    mov     ecx, 1
    xor     r8d, r8d
    call    run_gemm_case
    lea     rdi, [msg_cl_bf]
    mov     esi, 3
    mov     edx, 5
    xor     ecx, ecx
    mov     r8d, 1
    call    run_gemm_case

    ; --- 5. hcup_wmma: ntok={5, 65, 130, 200}, clamp>65504 ---
    lea     rdi, [msg_k_hcup]
    mov     esi, 5
    xor     edx, edx
    call    run_hcup_case
    lea     rdi, [msg_k_hcup]
    mov     esi, 65
    xor     edx, edx
    call    run_hcup_case
    lea     rdi, [msg_k_hcup]
    mov     esi, 130
    xor     edx, edx
    call    run_hcup_case
    lea     rdi, [msg_k_hcup]
    mov     esi, 200
    xor     edx, edx
    call    run_hcup_case
    lea     rdi, [msg_cl_hc]
    mov     esi, 5
    mov     edx, 1
    call    run_hcup_case

    lea     rdi, [msg_allok]
    call    kfd_puts
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
