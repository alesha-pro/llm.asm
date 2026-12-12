; ============================================================================
; cpu_moe.asm - routed MoE experts on the CPU (llama.cpp --n-cpu-moe style)
;
; Qwen4-35B-A3B expert shapes: gate/up IQ4_XS [512][2048] per expert, down Q4_K
; [2048][512] per expert, read in place from the mmapped GGUF. One thread per
; picked expert (8 threads: the caller + 7 workers): gate|up rows -> SiLU(g)*u
; -> down rows. Math in f32 with AVX2/FMA (weights dequantized in registers,
; activations not quantized), so results match the GPU kernels to rounding.
;
;   cm_init()                       spawn the workers (call once)
;   cm_layer(rdi = in, rsi = out, rdx = desc)
;       in   (host, may be uncached): x f32[2048] | ids u32[8] at +8192 | wts f32[8] at +8448
;       out  f32[2048] = sum_k wts[k] * expert_{ids[k]}(x)
;       desc qwords: gate base, up base, down base (GGUF tensor data)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_mmap_anon
extern silu_mul_avx2

global cm_init, cm_layer, cm_prof

%ifndef CM_T
%define CM_T        8                   ; threads (caller + workers)
%endif
%define CM_STACK    (256 << 10)
%define CM_SPIN     400000              ; pause iterations before a worker sleeps
%define GU_ROW      1088                ; IQ4_XS row of 2048
%define DN_ROW      288                 ; Q4_K row of 512
%ifndef PF_DIST
%define PF_DIST     4096                ; software prefetch distance (bytes ahead)
%endif
%define PRIV        20480               ; per-thread buffer
%define HSUM        16384               ; hsum offset in it
%define FUTEX_WAIT_PRIVATE 128
%define FUTEX_WAKE_PRIVATE 129

section .rodata
align 16
iq4_lut:    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
nib_mask:   times 16 db 0x0f

section .bss
alignb 64
cm_gen:     resd 16                     ; job generation (own cache line)
cm_waiters: resd 16
cm_done:    resb 64 * CM_T
cm_desc:    resq 8
cm_prof:    resq 4                      ; rdtsc: copy, own expert, join, sum
cm_t:       resq 1
alignb 32
cm_x:       resd 2048
cm_ids:     resd 8
cm_wts:     resd 8
alignb 64
cm_next1:   resd 16                     ; next phase-1 unit (64 gate|up rows)
cm_next2:   resd 16                     ; next phase-2 unit (128 down rows)
cm_bar1:    resd 16                     ; threads done with phase 1
alignb 32
cm_G:       resd 8 * 1024               ; gate | up outputs per slot
cm_Y:       resd 8 * 2048               ; down outputs per slot
alignb 64
cm_tbuf:    resb 8 * PRIV            ; per thread: h[8][512] | hsum[8][16]

section .text

; ------------------------------------------------------------ thread pool ---
cm_init:
    push    rbx
    mov     ebx, 1
.spawn:
    cmp     ebx, CM_T
    jae     .done
    mov     rdi, CM_STACK
    call    sys_mmap_anon
    test    rax, rax
    js      .fail
    lea     rsi, [rax + CM_STACK - 16]
    mov     [rsi], rbx
    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall
    test    rax, rax
    jz      cm_worker
    js      .fail
    inc     ebx
    jmp     .spawn
.done:
    xor     eax, eax
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     rbx
    ret

cm_worker:
    pop     r12                             ; tid
    and     rsp, -16
    xor     r13d, r13d                      ; last generation seen
.wait:
    mov     ecx, CM_SPIN
.spin:
    mov     eax, [cm_gen]
    cmp     eax, r13d
    jne     .go
    pause
    dec     ecx
    jnz     .spin
    lock inc dword [cm_waiters]
    mov     eax, [cm_gen]
    cmp     eax, r13d
    jne     .unwait
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    mov     eax, SYS_futex
    syscall
.unwait:
    lock dec dword [cm_waiters]
    jmp     .wait
.go:
    mov     r13d, eax
    mov     edi, r12d
    call    cm_work
    mov     rax, r12
    shl     rax, 6
    lea     rcx, [cm_done]
    mov     [rcx + rax], r13d
    jmp     .wait

; cm_layer(rdi = in, rsi = out, rdx = desc)
cm_layer:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    push    rdx
    push    rdi
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [cm_t], rax
    pop     rdi
    pop     rdx
    mov     rax, [rdx]
    mov     [cm_desc], rax
    mov     rax, [rdx + 8]
    mov     [cm_desc + 8], rax
    mov     rax, [rdx + 16]
    mov     [cm_desc + 16], rax
    ; x, ids, wts out of (uncached) host memory with streaming loads
    lea     rsi, [cm_x]
    xor     ecx, ecx
.cp:
    vmovntdqa ymm0, [rdi + rcx]
    vmovntdqa ymm1, [rdi + rcx + 32]
    vmovdqa [rsi + rcx], ymm0
    vmovdqa [rsi + rcx + 32], ymm1
    add     ecx, 64
    cmp     ecx, 8192
    jb      .cp
    vmovntdqa ymm0, [rdi + 8192]
    vmovdqa [cm_ids], ymm0
    vmovntdqa ymm0, [rdi + 8448]
    vmovdqa [cm_wts], ymm0
    ; start the workers
    mov     dword [cm_next1], 0
    mov     dword [cm_next2], 0
    mov     dword [cm_bar1], 0
    mov     ebx, [cm_gen]
    inc     ebx
    mov     [cm_gen], ebx
    mfence
    cmp     dword [cm_waiters], 0
    je      .run
    lea     rdi, [cm_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall
.run:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 0], rax
    mov     [cm_t], rcx
    xor     edi, edi
    call    cm_work
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 8], rax
    mov     [cm_t], rcx

    mov     r13d, 1
.join:
    cmp     r13d, CM_T
    jae     .sum
    mov     rax, r13
    shl     rax, 6
    lea     rcx, [cm_done]
.jw:
    cmp     [rcx + rax], ebx
    je      .jn
    pause
    jmp     .jw
.jn:
    inc     r13d
    jmp     .join
.sum:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 16], rax
    mov     [cm_t], rcx
    ; out = sum_k wts[k] * Y[k]
    xor     ecx, ecx
.sl:
    vxorps  ymm0, ymm0, ymm0
%assign k 0
%rep 8
    vbroadcastss ymm1, [cm_wts + 4 * k]
    vfmadd231ps ymm0, ymm1, [cm_Y + k * 8192 + rcx]
%assign k k + 1
%endrep
    vmovups [r12 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 8192
    jb      .sl
    sfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax
    sub     rax, [cm_t]
    add     [cm_prof + 24], rax
    mov     [cm_t], rcx
    vzeroupper
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------- the work ---
; cm_work(edi = tid). Phase 1: units of 64 gate|up rows over the 8 slots,
; taken with an atomic counter; barrier; each thread computes h = silu(g) * u
; and its per-32 sums for all 8 slots; phase 2: units of 128 down rows.
cm_work:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    imul    r15d, edi, PRIV
    lea     rax, [cm_tbuf]
    add     r15, rax
.p1:
    mov     eax, 1
    lock xadd [cm_next1], eax
    cmp     eax, 128
    jae     .p1_done
    mov     ebx, eax
    shr     ebx, 4                          ; slot
    and     eax, 15                         ; part: 0..7 gate, 8..15 up
    mov     ecx, [cm_ids + rbx * 4]
    imul    r14, rcx, 512 * GU_ROW
    mov     rdx, [cm_desc]
    cmp     eax, 8
    jb      .gate
    mov     rdx, [cm_desc + 8]
.gate:
    add     r14, rdx
    mov     ecx, eax
    and     ecx, 7
    imul    ecx, ecx, 64 * GU_ROW
    add     r14, rcx                        ; first row
    mov     r12d, ebx
    shl     r12, 12
    lea     rcx, [cm_G]
    add     r12, rcx
    shl     eax, 8                          ; part * 64 floats
    add     r12, rax                        ; first output
    mov     ebp, 64
.r1:
    mov     rsi, r14
    call    iq4_row
    vmovss  [r12], xmm0
    add     r12, 4
    add     r14, GU_ROW
    dec     ebp
    jnz     .r1
    jmp     .p1
.p1_done:
    lock inc dword [cm_bar1]
.b1:
    cmp     dword [cm_bar1], CM_T
    je      .h
    pause
    jmp     .b1
.h:
    xor     ebx, ebx
.hk:
    mov     r12d, ebx
    shl     r12, 12
    lea     rax, [cm_G]
    add     r12, rax                        ; G[k]
    mov     r13d, ebx
    shl     r13, 11
    add     r13, r15                        ; h[k]
    xor     ecx, ecx
.hc:
    vmovaps ymm0, [r12 + rcx]
    vmovaps [r13 + rcx], ymm0
    add     ecx, 32
    cmp     ecx, 2048
    jb      .hc
    mov     rdi, r13
    lea     rsi, [r12 + 2048]
    mov     edx, 512
    call    silu_mul_avx2
    lea     r14, [r15 + HSUM]
    mov     eax, ebx
    shl     eax, 6
    add     r14, rax                        ; hsum[k]
    xor     ecx, ecx
.hs:
    mov     rax, rcx
    shl     rax, 7
    vmovaps ymm0, [r13 + rax]
    vaddps  ymm0, ymm0, [r13 + rax + 32]
    vaddps  ymm0, ymm0, [r13 + rax + 64]
    vaddps  ymm0, ymm0, [r13 + rax + 96]
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmovss  [r14 + rcx * 4], xmm0
    inc     ecx
    cmp     ecx, 16
    jb      .hs
    inc     ebx
    cmp     ebx, 8
    jb      .hk
.p2:
    mov     eax, 1
    lock xadd [cm_next2], eax
    cmp     eax, 128
    jae     .p2_done
    mov     ebx, eax
    shr     ebx, 4                          ; slot
    and     eax, 15                         ; part
    mov     ecx, [cm_ids + rbx * 4]
    imul    r14, rcx, 2048 * DN_ROW
    add     r14, [cm_desc + 16]
    imul    ecx, eax, 128 * DN_ROW
    add     r14, rcx
    mov     r12d, ebx
    shl     r12, 13
    lea     rcx, [cm_Y]
    add     r12, rcx
    shl     eax, 9                          ; part * 128 floats
    add     r12, rax
    mov     r13d, ebx
    shl     r13, 11
    add     r13, r15                        ; h[k]
    shl     ebx, 6
    lea     rbx, [r15 + rbx + HSUM]         ; hsum[k]
    mov     ebp, 128
.r2:
    mov     rsi, r14
    mov     rdi, r13
    mov     r11, rbx
    call    q4k_row
    vmovss  [r12], xmm0
    add     r12, 4
    add     r14, DN_ROW
    dec     ebp
    jnz     .r2
    jmp     .p2
.p2_done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; --------------------------------------------------------------- row dots ---
; iq4_row(rsi = IQ4_XS row of 2048) -> xmm0 = row . cm_x
; block (136 B): f16 d, u16 scales_h, u8 scales_l[4], qs[128]; sub-block ib of 32:
; scale d * (ls - 32), ls = (scales_l nibble ib) | ((scales_h >> 2 ib) & 3) << 4,
; qs[16 ib + j]: low nibble -> element j, high nibble -> element j + 16
iq4_row:
    vxorps  ymm15, ymm15, ymm15
    vmovdqa xmm13, [iq4_lut]
    vmovdqa xmm12, [nib_mask]
    lea     rdi, [cm_x]
    mov     r8d, 8
.blk:
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm11, xmm0                   ; d
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
    movzx   r9d, word [rsi + 2]             ; scales_h
    mov     r10d, [rsi + 4]                 ; scales_l
%assign ib 0
%rep 8
    mov     eax, r10d
    shr     eax, 4 * ib
    and     eax, 15
    mov     edx, r9d
    shr     edx, 2 * ib
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm14, xmm14, eax
    vmulss  xmm14, xmm14, xmm11
    vbroadcastss ymm14, xmm14
    vmovdqu xmm0, [rsi + 8 + 16 * ib]
    vpsrlw  xmm1, xmm0, 4
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpshufb xmm0, xmm13, xmm0               ; elements 0..15
    vpshufb xmm1, xmm13, xmm1               ; elements 16..31
    vpmovsxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovsxbd ymm3, xmm0
    vpmovsxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovsxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm6, ymm2, [rdi + 128 * ib]
    vfmadd231ps ymm6, ymm3, [rdi + 128 * ib + 32]
    vfmadd231ps ymm6, ymm4, [rdi + 128 * ib + 64]
    vfmadd231ps ymm6, ymm5, [rdi + 128 * ib + 96]
    vfmadd231ps ymm15, ymm6, ymm14
%assign ib ib + 1
%endrep
    add     rsi, 136
    add     rdi, 1024
    dec     r8d
    jnz     .blk
    vextractf128 xmm0, ymm15, 1
    vaddps  xmm0, xmm0, xmm15
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; q4k_row(rsi = Q4_K row of 512, rdi = h[512], r11 = per-32 sums of h)
; -> xmm0 = row . h. Block (144 B): f16 d, f16 dmin, scales[12], qs[128];
; sub-block j: d * sc_j * q - dmin * m_j, qs[32 (j/2) + l]: low nibble for even
; j, high nibble for odd j.
q4k_row:
    vxorps  ymm15, ymm15, ymm15
    vxorps  xmm10, xmm10, xmm10             ; sum of dmin * m_j * hsum_j
    vmovdqa xmm12, [nib_mask]
    mov     r8d, 2
.blk:
    movzx   eax, word [rsi]
    vmovd   xmm0, eax
    vcvtph2ps xmm11, xmm0                   ; d
    movzx   eax, word [rsi + 2]
    vmovd   xmm0, eax
    vcvtph2ps xmm9, xmm0                    ; dmin
    prefetcht0 [rsi + PF_DIST]
    prefetcht0 [rsi + PF_DIST + 64]
    prefetcht0 [rsi + PF_DIST + 128]
%assign j 0
%rep 8
  %if j < 4
    movzx   eax, byte [rsi + 4 + j]
    and     eax, 63                         ; sc
    movzx   edx, byte [rsi + 4 + j + 4]
    and     edx, 63                         ; m
  %else
    movzx   eax, byte [rsi + 4 + j + 4]
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    movzx   ecx, byte [rsi + 4 + j - 4]
    shr     ecx, 6
    shl     ecx, 4
    or      eax, ecx                        ; sc
    movzx   ecx, byte [rsi + 4 + j]
    shr     ecx, 6
    shl     ecx, 4
    or      edx, ecx                        ; m
  %endif
    vcvtsi2ss xmm14, xmm14, eax
    vmulss  xmm14, xmm14, xmm11
    vbroadcastss ymm14, xmm14               ; d * sc
    vcvtsi2ss xmm13, xmm13, edx
    vmulss  xmm13, xmm13, xmm9
    vfmadd231ss xmm10, xmm13, [r11 + 4 * j] ; dmin * m * hsum
  %assign qo 16 + 32 * (j / 2)
    vmovdqu xmm0, [rsi + qo]
    vmovdqu xmm1, [rsi + qo + 16]
  %if j % 2
    vpsrlw  xmm0, xmm0, 4
    vpsrlw  xmm1, xmm1, 4
  %endif
    vpand   xmm0, xmm0, xmm12
    vpand   xmm1, xmm1, xmm12
    vpmovzxbd ymm2, xmm0
    vpsrldq xmm0, xmm0, 8
    vpmovzxbd ymm3, xmm0
    vpmovzxbd ymm4, xmm1
    vpsrldq xmm1, xmm1, 8
    vpmovzxbd ymm5, xmm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vmulps  ymm6, ymm2, [rdi + 128 * j]
    vfmadd231ps ymm6, ymm3, [rdi + 128 * j + 32]
    vfmadd231ps ymm6, ymm4, [rdi + 128 * j + 64]
    vfmadd231ps ymm6, ymm5, [rdi + 128 * j + 96]
    vfmadd231ps ymm15, ymm6, ymm14
%assign j j + 1
%endrep
    add     rsi, 144
    add     rdi, 1024
    add     r11, 32
    dec     r8d
    jnz     .blk
    vextractf128 xmm0, ymm15, 1
    vaddps  xmm0, xmm0, xmm15
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, xmm10
    ret
