; ============================================================================
; gpu_model.asm - dense Qwen3 decode on AMD RDNA2 (gfx1032) over /dev/kfd
;
; Drop-in backend for kernels/sm86/dense/main.asm: same entry points
; (gpu_model_init, gpu_forward, gpu_prefill_batch) and the same GGUF loader
; and tokenizer. Weights are repacked at upload into Q8_0-SoA (see
; gemv_q8_kernel.inc) and live in VRAM with the activations and the FP32 KV
; cache. One decode step is a pre-baked chain of ~9 * n_layers + 5
; barrier-ordered AQL packets submitted with one doorbell write; the host
; only writes {token, pos, cos, sin} to a GTT parameter page per step.
;
; VRAM budget: min(KFD AVAILABLE_MEMORY, card size - device-wide used), of
; which VRAM_RESERVE is never touched (the desktop compositor may share the
; card). A model that does not fit is refused.
;
; Supported: Qwen3 dense GGUF, all matrices Q8_0, F32 norms, head_dim 128,
; dim / q_dim / ffn multiples of 1024, vocab multiple of 32, greedy decode.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
%include "kfd_consts.inc"
%include "rdna2.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_enqueue, kfd_submit, kfd_wait
extern kfd_dispatch, kfd_puts, kfd_putu, kfd_avail_vram
extern parse_u64
extern gg_parse, gg_emb, gg_fn, gg_out, gg_tied_embeddings, gg_layer_tensors
extern gg_has_norm, gg_has_bias
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_mmap_anon
extern init_rope_freqs, compute_rope_cs
extern sample_temp

global g_ctx, g_gmod, g_gpu, kv_fp16, pp_serial
global gpu_model_init, gpu_forward, gpu_prefill_batch, gpu_dma_copy

%define DEFAULT_SEQ     4096
%define MAX_SEQ_LDS     8192            ; attention keeps all scores in LDS
%define STAGE_BYTES     (32 << 20)
%define STAGE_HALF      (STAGE_BYTES / 2)
%define MAX_PKTS        (9 * GG_MAX_LAYERS + 8)
%define PK_SIZE         32              ; kd, karg, grid | wg << 32, lds
%define KA_SLOT         64
%define ARGMAX_GROUPS   64

; step-parameter page (GTT, host-written each step)
%define P_TOK           0
%define P_POS           4
%define P_N             8
%define P_COS           64
%define P_SIN           320
%define P_RES_V         1024
%define P_RES_I         1088
%define P_KARG_UPLOAD   2048            ; kernarg of upload copies

%define GMOD_NUM_PKTS   236             ; main.asm prints this as the graph size
%define VRAM_RESERVE    (1024 << 20)    ; always left free: the desktop compositor may share this GPU

section .rodata progbits alloc noexec nowrite align=256
align 256
rk_start:
%include "gemv_q8_kernel.inc"
%include "embed_kernel.inc"
%include "rmsnorm_kernel.inc"
%include "qkrope_kernel.inc"
%include "attn_kernel.inc"
%include "swiglu_kernel.inc"
%include "argmax_kernel.inc"
%include "copy_kernel.inc"
rk_end:

msg_rdna2:   db "[rdna2] ", 0
msg_seq:     db "max_seq ", 0
msg_wmb:     db " | weights in VRAM MiB ", 0
msg_kvmb:    db " | KV cache MiB ", 0
msg_layers:  db " | layers GPU ", 0
msg_nofit:   db "[rdna2] model does not fit in free VRAM (1 GiB kept free)", 10, 0
msg_clamp:   db "[rdna2] --gpu-layers capped to what fits in free VRAM (1 GiB kept free)", 10, 0
msg_free:    db "[rdna2] free VRAM MiB ", 0
path_used_a: db "/sys/class/drm/renderD", 0
path_used_b: db "/device/mem_info_vram_used", 0
msg_cpu:     db " CPU ", 0
msg_nl:      db 10, 0
msg_timeout: db "[rdna2] GPU step timed out", 10, 0
align 4
f_scale128:  dd 0x3DB504F3              ; 1/sqrt(128)

section .data
align 8

section .bss
alignb 64
g_ctx:      resb CTX_SIZE
alignb 64
g_gmod:     resb 4096
g_gpu:      resb 128
kv_fp16:    resd 1
pp_serial:  resd 1
alignb 8
m_code:     resq 1
m_stage:    resq 1
m_P:        resq 1
m_karg:     resq 1
m_emb:      resq 1                      ; Q8_0-SoA vocab x dim (also the tied LM head)
m_head:     resq 1                      ; LM head (m_emb when tied)
m_norms:    resq 1
m_act:      resq 1
m_kv:       resq 1
m_kv_head:  resq 1                      ; bytes of one layer's K (or V) block
m_wbytes:   resq 1
a_x:        resq 1
a_xn:       resq 1
a_qkv:      resq 1
a_att:      resq 1
a_gu:       resq 1
a_h:        resq 1
a_logits:   resq 1
a_pv:       resq 1
a_pi:       resq 1
m_qkv:      resq GG_MAX_LAYERS
m_o:        resq GG_MAX_LAYERS
m_gu:       resq GG_MAX_LAYERS
m_down:     resq GG_MAX_LAYERS
m_npk:      resq 1                      ; packets with the LM head + argmax
m_npk_body: resq 1                      ; packets without them
m_invf:     resq 64
m_gshift:   resq 1                      ; log2(n_heads / n_kv_heads)
m_ncpu:     resq 1                      ; layers [0, m_ncpu) run on the CPU
m_xfer:     resq 1                      ; GTT page: CPU x -> GPU
alignb 32
c_cs:       resd 128                    ; cos[64] | sin[64] for this step
m_pkts:     resb MAX_PKTS * PK_SIZE

section .text

; ---------------------------------------------------------------- helpers ---
%macro KD 2                             ; reg, kernel name -> descriptor VA
    mov     %1, [m_code]
    add     %1, amd_%2_kd - rk_start
%endmacro

; gpu_dma_copy is referenced by gg_upload (NVIDIA path only).
gpu_dma_copy:
    mov     rax, -1
    ret

; valloc(rdi bytes, esi KA flags) -> rax VA, or jumps to the caller's error path via CF
valloc:
    call    kfd_alloc
    test    rax, rax
    ret

; stage_copy(rdi = dst VA, rsi = staging offset, rdx = bytes; multiple of 1024)
stage_copy:
    mov     rax, [m_P]
    add     rsi, [m_stage]
    mov     [rax + P_KARG_UPLOAD], rsi
    mov     [rax + P_KARG_UPLOAD + 8], rdi
    KD      rdi, copy
    lea     rsi, [rax + P_KARG_UPLOAD]
    shr     rdx, 2
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    mov     edi, 10000
    jmp     kfd_wait

; upload_q8(rdi = dst SoA base, rsi = N rows in dst, rdx = first dst row, rcx = gt view)
; Splits GGUF {f16 d, i8 q[32]} rows into the q region (dst + r*K) and the
; scale region (dst + N*K + r*K/16), a staging-buffer chunk at a time.
upload_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], rdi                  ; dst
    mov     [rsp + 8], rsi                  ; N
    mov     r12, rdx                        ; dst row
    mov     rbx, rcx                        ; gt
    mov     r13, [rbx + gt.rows]            ; rows left
    mov     r14, [rbx + gt.src]             ; src row pointer
    mov     rax, STAGE_HALF
    xor     edx, edx
    div     qword [rbx + gt.cols]
    and     rax, -16                        ; rows per chunk (16 | rows keeps copies 1 KiB-granular)
    mov     [rsp + 16], rax
.chunk:
    test    r13, r13
    jz      .done
    mov     r15, [rsp + 16]
    cmp     r15, r13
    cmova   r15, r13                        ; rows this chunk
    mov     [rsp + 24], r15
    mov     rdi, [m_stage]                  ; q out
    lea     rbp, [rdi + STAGE_HALF]         ; d out
.row:
    mov     rcx, [rbx + gt.cols]
    shr     rcx, 5
    mov     rsi, r14
.blk:
    movzx   eax, word [rsi]
    mov     [rbp], ax
    add     rbp, 2
    vmovdqu ymm0, [rsi + 2]
    vmovdqu [rdi], ymm0
    add     rdi, 32
    add     rsi, 34
    dec     rcx
    jnz     .blk
    add     r14, [rbx + gt.src_stride]
    dec     r15
    jnz     .row
    sfence
    ; q chunk -> dst + row * K
    mov     rax, [rbx + gt.cols]
    mov     rdi, r12
    imul    rdi, rax
    add     rdi, [rsp + 0]
    xor     esi, esi
    mov     rdx, [rsp + 24]
    imul    rdx, rax
    call    stage_copy
    test    rax, rax
    js      .fail
    ; d chunk -> dst + N*K + row * K/16
    mov     rax, [rbx + gt.cols]
    mov     rdi, [rsp + 8]
    imul    rdi, rax
    add     rdi, [rsp + 0]
    shr     rax, 4
    mov     rcx, r12
    imul    rcx, rax
    add     rdi, rcx
    mov     esi, STAGE_HALF
    mov     rdx, [rsp + 24]
    imul    rdx, rax
    call    stage_copy
    test    rax, rax
    js      .fail
    mov     rax, [rsp + 24]
    add     r12, rax
    sub     r13, rax
    jmp     .chunk
.done:
    xor     eax, eax
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.fail:
    mov     rax, -1
    jmp     .out

; q8_ok(rdi = gt) -> ZF set when the view is a rank-2 Q8_0 matrix
q8_ok:
    cmp     dword [rdi + gt.type], GGML_Q8_0
    jne     .r
    cmp     dword [rdi + gt.rank], 2
.r: ret

; soa_bytes(rdi = rows, rsi = cols) -> rax = rows * cols * 17 / 16
soa_bytes:
    mov     rax, rdi
    imul    rax, rsi
    mov     rdx, rax
    shr     rdx, 4
    add     rax, rdx
    ret

; pk_add(rdi = kd VA, esi = grid, edx = wg, ecx = lds) -> rax = kernarg slot (zeroed)
pk_add:
    mov     r8, [m_npk]
    mov     r9, r8
    shl     r9, 5
    lea     r10, [m_pkts]
    add     r9, r10
    mov     rax, r8
    shl     rax, 6
    add     rax, [m_karg]
    mov     [r9 + 0], rdi
    mov     [r9 + 8], rax
    mov     [r9 + 16], esi
    mov     [r9 + 20], edx
    mov     [r9 + 24], rcx
    inc     r8
    mov     [m_npk], r8
    vpxor   xmm0, xmm0, xmm0
    vmovdqu [rax], xmm0
    vmovdqu [rax + 16], xmm0
    vmovdqu [rax + 32], xmm0
    vmovdqu [rax + 48], xmm0
    ret

; pk_gemv(rdi = SoA W, rsi = x, rdx = y, ecx = N, r8d = K, r9d = acc)
pk_gemv:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     r15d, r8d
    mov     ebp, r9d
    KD      rdi, gemv_q8
    lea     esi, [r14 * 8]
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     [rax + 0], rbx                  ; Wq
    mov     rcx, r14
    imul    rcx, r15
    add     rcx, rbx
    mov     [rax + 8], rcx                  ; Wd = Wq + N*K
    mov     [rax + 16], r12
    mov     [rax + 24], r13
    mov     ecx, r15d
    shr     ecx, 10
    mov     [rax + 32], ecx
    mov     [rax + 36], r15d
    mov     [rax + 40], ebp
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_rmsnorm(rdi = x, rsi = w, rdx = out)
pk_rmsnorm:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    KD      rdi, rmsnorm
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 32
    call    pk_add
    mov     [rax + 0], rbx
    mov     [rax + 8], r12
    mov     [rax + 16], r13
    mov     rcx, [g_ctx + CTX_DIM]
    mov     [rax + 24], ecx
    mov     ecx, [g_ctx + CTX_RMS_EPS]
    mov     [rax + 28], ecx
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------- model init ---
; gpu_model_init(rdi = path, rsi = max_seq override (0 = default), edx = gpu index)
; -> rax = 0, or -step
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                        ; struct stat + locals
    mov     [rsp + 144], rsi
    mov     [rsp + 152], rdx
    lea     rbx, [g_ctx]
    mov     eax, -20
    cmp     dword [sample_temp], 0          ; GPU top-k sampling is not ported yet
    jne     .fail

    call    sys_openat_ro
    mov     r12, rax
    mov     eax, -21
    test    r12, r12
    js      .fail
    mov     rdi, r12
    mov     rsi, rsp
    call    sys_fstat
    mov     r13, [rsp + STAT_ST_SIZE]
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    mov     r14, rax
    mov     rdi, r12
    call    sys_close
    mov     eax, -22
    test    r14, r14
    js      .fail
    mov     [rbx + CTX_MMAP_BASE], r14
    mov     [rbx + CTX_MMAP_SIZE], r13
    mov     eax, -23
    cmp     dword [r14], GGUF_MAGIC
    jne     .fail
    mov     rdi, r14
    mov     rsi, r13
    call    gg_parse
    test    eax, eax
    mov     eax, -24
    jnz     .fail

    ; ---- shape checks for the kernels in this pack
    mov     eax, -25
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .fail
    test    qword [rbx + CTX_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_Q_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_HIDDEN_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_VOCAB_SIZE], 31
    jnz     .fail
    cmp     byte [gg_has_norm], 0
    je      .fail
    cmp     byte [gg_has_bias], 0
    jne     .fail
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     ecx, eax                        ; group size, must be a power of two
    lea     edx, [rcx - 1]
    test    ecx, edx
    mov     eax, -25
    jnz     .fail
    tzcnt   ecx, ecx
    mov     [rsp + 160], rcx                ; log2(group)
    mov     [m_gshift], rcx
    mov     eax, -26
    lea     rdi, [gg_emb]
    call    q8_ok
    jne     .fail
    cmp     dword [gg_tied_embeddings], 0
    jne     .tied_ok
    lea     rdi, [gg_out]
    call    q8_ok
    jne     .fail
.tied_ok:
    cmp     dword [gg_fn + gt.type], GGML_F32
    jne     .fail
    xor     r12d, r12d
.chk_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .chk_done
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    mov     r14d, GG_Q
.chk_mat:
    imul    rdi, r14, gt_size
    add     rdi, r13
    call    q8_ok
    mov     eax, -26
    jne     .fail
    inc     r14d
    cmp     r14d, GG_DOWN
    jbe     .chk_mat
    mov     r14d, GG_IN
.chk_vec:
    imul    rdi, r14, gt_size
    add     rdi, r13
    cmp     dword [rdi + gt.type], GGML_F32
    jne     .fail
    inc     r14d
    cmp     r14d, GG_POST
    jbe     .chk_vec
    inc     r12
    jmp     .chk_layer
.chk_done:

    ; ---- context length: override, else DEFAULT_SEQ; capped by the file and LDS
    mov     rax, [rsp + 144]
    test    rax, rax
    jnz     .seq_set
    mov     eax, DEFAULT_SEQ
.seq_set:
    cmp     rax, [rbx + CTX_MAX_SEQ]
    cmova   rax, [rbx + CTX_MAX_SEQ]
    mov     ecx, MAX_SEQ_LDS
    cmp     rax, rcx
    cmova   rax, rcx
    and     rax, -8
    mov     ecx, 8
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rbx + CTX_MAX_SEQ], rax

    ; ---- prompt / generation arrays (as the NVIDIA backend lays them out)
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi * 8 + 4096]
    mov     [rbx + CTX_ARENA_SIZE], rdi
    call    sys_mmap_anon
    test    rax, rax
    mov     ecx, -27
    js      .fail_ecx
    mov     [rbx + CTX_ARENA_BASE], rax
    mov     [rbx + CTX_BUF_PROMPT], rax
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rax, [rax + rcx * 4]
    mov     [rbx + CTX_BUF_GEN], rax
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4

    ; ---- GPU
    mov     rdi, [rsp + 152]
    call    kfd_init
    test    rax, rax
    js      .fail_kfd
    mov     edi, rk_end - rk_start
    mov     esi, KA_HOST | KA_EXEC
    call    valloc
    mov     ecx, -30
    js      .fail_ecx
    mov     [m_code], rax
    mov     rdi, rax
    lea     rsi, [rk_start]
    mov     ecx, rk_end - rk_start
    rep     movsb
    mov     edi, STAGE_BYTES
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -31
    js      .fail_ecx
    mov     [m_stage], rax
    mov     edi, 4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -32
    js      .fail_ecx
    mov     [m_P], rax
    mov     edi, MAX_PKTS * KA_SLOT
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -33
    js      .fail_ecx
    mov     [m_karg], rax

    ; ---- placement: how many trailing layers live on the GPU
    mov     rdi, [rbx + CTX_Q_DIM]
    mov     rax, [rbx + CTX_KV_DIM]
    lea     rdi, [rdi + rax * 2]
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    mov     r12, rax                        ; qkv
    mov     rdi, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_Q_DIM]
    call    soa_bytes
    add     r12, rax                        ; o
    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    add     rdi, rdi
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    add     r12, rax                        ; gate|up
    mov     rdi, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    call    soa_bytes
    add     r12, rax                        ; down
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 10                         ; K + V of one layer
    add     r12, rax                        ; bytes per GPU layer
    mov     rdi, [rbx + CTX_VOCAB_SIZE]
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    mov     r13, rax                        ; LM head (= embedding table size)
    mov     [rsp + 168], rax
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    lea     r13, [r13 + rax * 4 + (8 << 20)] ; + logits + activations, norms, code
    call    free_vram                       ; min(KFD available, device total - device used)
    mov     [rsp + 176], rax
    sub     rax, VRAM_RESERVE
    jbe     .fit_zero
    sub     rax, r13
    jbe     .fit_zero
    mov     r13, rax                        ; budget for layers
    xor     edx, edx
    div     r12
    cmp     dword [gg_tied_embeddings], 0
    jne     .fit_have
    ; untied: with every layer on the GPU the embedding table must be there
    ; too (the GPU embeds the token); otherwise the CPU reads it from RAM
    cmp     rax, [rbx + CTX_N_LAYERS]
    jb      .fit_have
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, r12
    add     rcx, [rsp + 168]
    cmp     rcx, r13
    jbe     .fit_have
    mov     rax, [rbx + CTX_N_LAYERS]
    dec     rax
    jmp     .fit_have
.fit_zero:
    xor     eax, eax
.fit_have:
    push    rax
    lea     rdi, [msg_free]
    call    kfd_puts
    mov     rdi, [rsp + 176 + 8]
    shr     rdi, 20
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    pop     rax
    mov     rcx, [rbx + CTX_N_LAYERS]
    cmp     rax, rcx
    cmova   rax, rcx
    sub     rcx, rax
    mov     [m_ncpu], rcx
    test    rcx, rcx
    jz      .cpu_setup_done
.no_fit:
    lea     rdi, [msg_nofit]
    call    kfd_puts
    mov     ecx, -41
    jmp     .fail_ecx
.cpu_setup_done:

    ; ---- embeddings (GPU embeds only when no layer is on the CPU) and LM head
    cmp     dword [gg_tied_embeddings], 0
    jne     .up_emb
    cmp     qword [m_ncpu], 0
    jne     .up_head
.up_emb:
    mov     rdi, [rbx + CTX_VOCAB_SIZE]
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -34
    js      .fail_ecx
    mov     [m_emb], rax
    mov     [m_head], rax
    mov     rdi, rax
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    xor     edx, edx
    lea     rcx, [gg_emb]
    call    upload_q8
    mov     ecx, -35
    test    rax, rax
    js      .fail_ecx
    cmp     dword [gg_tied_embeddings], 0
    jne     .layers
.up_head:
    mov     rdi, [rbx + CTX_VOCAB_SIZE]
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -34
    js      .fail_ecx
    mov     [m_head], rax
    mov     rdi, rax
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    xor     edx, edx
    lea     rcx, [gg_out]
    call    upload_q8
    mov     ecx, -35
    test    rax, rax
    js      .fail_ecx

    ; ---- per-layer matrices: qkv (q|k|v rows), o, gate|up, down
.layers:
    mov     r12, [m_ncpu]
.layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    ; qkv
    mov     r14, [rbx + CTX_Q_DIM]
    mov     rax, [rbx + CTX_KV_DIM]
    lea     r14, [r14 + rax * 2]            ; N
    mov     rdi, r14
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -36
    js      .fail_ecx
    lea     rcx, [m_qkv]
    mov     [rcx + r12 * 8], rax
    mov     r15, rax
    mov     rdi, r15
    mov     rsi, r14
    xor     edx, edx
    lea     rcx, [r13 + GG_Q * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    mov     rdi, r15
    mov     rsi, r14
    mov     rdx, [rbx + CTX_Q_DIM]
    lea     rcx, [r13 + GG_K * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    mov     rdi, r15
    mov     rsi, r14
    mov     rdx, [rbx + CTX_Q_DIM]
    add     rdx, [rbx + CTX_KV_DIM]
    lea     rcx, [r13 + GG_V * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    ; o: dim rows x q_dim
    mov     rdi, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_Q_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -36
    js      .fail_ecx
    lea     rcx, [m_o]
    mov     [rcx + r12 * 8], rax
    mov     rdi, rax
    mov     rsi, [rbx + CTX_DIM]
    xor     edx, edx
    lea     rcx, [r13 + GG_O * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    ; gate|up: 2*ffn rows x dim
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    add     r14, r14
    mov     rdi, r14
    mov     rsi, [rbx + CTX_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -36
    js      .fail_ecx
    lea     rcx, [m_gu]
    mov     [rcx + r12 * 8], rax
    mov     r15, rax
    mov     rdi, r15
    mov     rsi, r14
    xor     edx, edx
    lea     rcx, [r13 + GG_GATE * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    mov     rdi, r15
    mov     rsi, r14
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    lea     rcx, [r13 + GG_UP * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    ; down: dim rows x ffn
    mov     rdi, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    call    soa_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -36
    js      .fail_ecx
    lea     rcx, [m_down]
    mov     [rcx + r12 * 8], rax
    mov     rdi, rax
    mov     rsi, [rbx + CTX_DIM]
    xor     edx, edx
    lea     rcx, [r13 + GG_DOWN * gt_size]
    call    upload_q8
    test    rax, rax
    js      .fail_up
    inc     r12
    jmp     .layer
.layers_done:

    ; ---- norms: per layer [in dim | post dim | qn 128 | kn 128], then final dim
    mov     r14, [rbx + CTX_DIM]
    lea     r14, [r14 * 8 + 1024]           ; layer stride bytes
    mov     [rsp + 168], r14
    mov     rax, r14
    imul    rax, [rbx + CTX_N_LAYERS]
    mov     rcx, [rbx + CTX_DIM]
    lea     rax, [rax + rcx * 4 + 1023]
    and     rax, -1024
    mov     [rsp + 176], rax                ; total, 1 KiB-granular
    mov     ecx, -37
    cmp     rax, STAGE_HALF
    ja      .fail_ecx
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -37
    js      .fail_ecx
    mov     [m_norms], rax
    xor     r12d, r12d
    mov     r15, [m_stage]
.norm_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .norm_final
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    mov     rdi, r15
    mov     rsi, [r13 + GG_IN * gt_size + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    mov     rsi, [r13 + GG_POST * gt_size + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    mov     rsi, [r13 + GG_QN * gt_size + gt.src]
    mov     ecx, 128
    rep     movsd
    mov     rsi, [r13 + GG_KN * gt_size + gt.src]
    mov     ecx, 128
    rep     movsd
    add     r15, [rsp + 168]
    inc     r12
    jmp     .norm_layer
.norm_final:
    mov     rdi, r15
    mov     rsi, [gg_fn + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    sfence
    mov     rdi, [m_norms]
    xor     esi, esi
    mov     rdx, [rsp + 176]
    call    stage_copy
    mov     ecx, -37
    test    rax, rax
    js      .fail_ecx

    ; ---- activations
    xor     r14d, r14d
%macro ACT 2                            ; slot, bytes expression in rax
    mov     [%1], r14
    add     r14, rax
    add     r14, 255
    and     r14, -256
%endmacro
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    ACT     a_x, 0
    ACT     a_xn, 0
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_KV_DIM]
    lea     rax, [rax + rcx * 2]
    shl     rax, 2
    ACT     a_qkv, 0
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    ACT     a_att, 0
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    ACT     a_gu, 0
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    ACT     a_h, 0
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2
    ACT     a_logits, 0
    mov     eax, ARGMAX_GROUPS * 4
    ACT     a_pv, 0
    ACT     a_pi, 0
    mov     rdi, r14
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -38
    js      .fail_ecx
    mov     [m_act], rax
    lea     rcx, [a_x]
    lea     rdx, [a_pi + 8]
.act_rebase:
    add     [rcx], rax
    add     rcx, 8
    cmp     rcx, rdx
    jb      .act_rebase

    ; ---- KV cache: per layer K block then V block, [kvh][max_seq][128] f32
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 9
    mov     [m_kv_head], rax
    add     rax, rax
    mov     rcx, [rbx + CTX_N_LAYERS]
    sub     rcx, [m_ncpu]
    imul    rax, rcx
    mov     ecx, 4096
    cmp     rax, rcx
    cmovb   rax, rcx                        ; no GPU layers: keep a stub block
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -39
    js      .fail_ecx
    mov     [m_kv], rax

    ; ---- RoPE inverse frequencies
    lea     rdi, [m_invf]
    mov     esi, 128
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    ; ---- bake the decode chain
    mov     qword [m_npk], 0
    KD      rdi, embed
    mov     rsi, [rbx + CTX_DIM]
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [m_emb]
    mov     [rax + 0], rcx
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    imul    rdx, [rbx + CTX_DIM]
    add     rdx, rcx
    mov     [rax + 8], rdx
    mov     rcx, [m_P]
    mov     [rax + 16], rcx
    mov     rcx, [a_x]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + CTX_DIM]
    mov     [rax + 32], ecx
    xor     r12d, r12d
.bake_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_tail
    mov     r13, [rsp + 168]
    imul    r13, r12
    add     r13, [m_norms]                  ; this layer's norms
    mov     r14, [m_kv_head]
    lea     r14, [r14 * 2]
    mov     rax, r12
    sub     rax, [m_ncpu]
    imul    r14, rax
    add     r14, [m_kv]                     ; this layer's K block (V follows)
    ; attn rmsnorm
    mov     rdi, [a_x]
    mov     rsi, r13
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; qkv projection
    lea     rax, [m_qkv]
    mov     rdi, [rax + r12 * 8]
    mov     rsi, [a_xn]
    mov     rdx, [a_qkv]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     rax, [rbx + CTX_KV_DIM]
    lea     rcx, [rcx + rax * 2]
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    pk_gemv
    ; qk norm + rope + kv append
    KD      rdi, qkrope
    mov     rsi, [rbx + CTX_N_HEADS]
    mov     rax, [rbx + CTX_N_KV_HEADS]
    lea     rsi, [rsi + rax * 2]
    shl     esi, 7
    mov     edx, 128
    mov     ecx, 528
    call    pk_add
    mov     rcx, [a_qkv]
    mov     [rax + 0], rcx
    mov     rcx, [rbx + CTX_DIM]
    lea     rcx, [r13 + rcx * 8]
    mov     [rax + 8], rcx                  ; q norm
    add     rcx, 512
    mov     [rax + 16], rcx                 ; k norm
    mov     rcx, [m_P]
    mov     [rax + 24], rcx
    mov     [rax + 32], r14
    mov     rcx, r14
    add     rcx, [m_kv_head]
    mov     [rax + 40], rcx
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     [rax + 48], ecx
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     [rax + 52], ecx
    mov     ecx, [rbx + CTX_RMS_EPS]
    mov     [rax + 56], ecx
    mov     rcx, [rbx + CTX_MAX_SEQ]
    mov     [rax + 60], ecx
    ; attention
    KD      rdi, attn
    mov     rsi, [rbx + CTX_N_HEADS]
    shl     esi, 8
    mov     edx, 256
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rcx, [rcx * 4 + 576]
    call    pk_add
    mov     rcx, [a_qkv]
    mov     [rax + 0], rcx
    mov     [rax + 8], r14
    mov     rcx, r14
    add     rcx, [m_kv_head]
    mov     [rax + 16], rcx
    mov     rcx, [a_att]
    mov     [rax + 24], rcx
    mov     rcx, [m_P]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + CTX_MAX_SEQ]
    mov     [rax + 40], ecx
    mov     rcx, [rsp + 160]
    mov     [rax + 44], ecx
    mov     ecx, [f_scale128]
    mov     [rax + 48], ecx
    ; o projection, residual add into x
    lea     rax, [m_o]
    mov     rdi, [rax + r12 * 8]
    mov     rsi, [a_att]
    mov     rdx, [a_x]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_Q_DIM]
    mov     r9d, 1
    call    pk_gemv
    ; ffn rmsnorm
    mov     rdi, [a_x]
    mov     rsi, [rbx + CTX_DIM]
    lea     rsi, [r13 + rsi * 4]
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; gate|up
    lea     rax, [m_gu]
    mov     rdi, [rax + r12 * 8]
    mov     rsi, [a_xn]
    mov     rdx, [a_gu]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    pk_gemv
    ; swiglu
    KD      rdi, swiglu
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [a_gu]
    mov     [rax + 0], rcx
    mov     rcx, [a_h]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     [rax + 16], ecx
    ; down, residual add into x
    lea     rax, [m_down]
    mov     rdi, [rax + r12 * 8]
    mov     rsi, [a_h]
    mov     rdx, [a_x]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, 1
    call    pk_gemv
    inc     r12
    jmp     .bake_layer

.bake_tail:
    mov     rax, [m_npk]
    mov     [m_npk_body], rax
    ; final norm (stored after the last layer's block)
    mov     rsi, [rsp + 168]
    imul    rsi, [rbx + CTX_N_LAYERS]
    add     rsi, [m_norms]
    mov     rdi, [a_x]
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; LM head
    mov     rdi, [m_head]
    mov     rsi, [a_xn]
    mov     rdx, [a_logits]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    pk_gemv
    ; argmax: logits -> ARGMAX_GROUPS partials -> P
    KD      rdi, argmax
    mov     esi, ARGMAX_GROUPS * 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    mov     rcx, [a_logits]
    mov     [rax + 0], rcx
    mov     rcx, [a_pv]
    mov     [rax + 16], rcx
    mov     rcx, [a_pi]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     [rax + 32], ecx
    mov     dword [rax + 36], ARGMAX_GROUPS * 256
    KD      rdi, argmax
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    mov     rcx, [a_pv]
    mov     [rax + 0], rcx
    mov     rcx, [a_pi]
    mov     [rax + 8], rcx
    mov     rcx, [m_P]
    lea     rdx, [rcx + P_RES_V]
    mov     [rax + 16], rdx
    lea     rdx, [rcx + P_RES_I]
    mov     [rax + 24], rdx
    mov     dword [rax + 32], ARGMAX_GROUPS
    mov     dword [rax + 36], 256
    mov     rax, [m_npk]
    mov     [g_gmod + GMOD_NUM_PKTS], eax

    ; ---- report
    lea     rdi, [msg_rdna2]
    call    kfd_puts
    lea     rdi, [msg_seq]
    call    kfd_puts
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kfd_putu
    lea     rdi, [msg_wmb]
    call    kfd_puts
    mov     rdi, [m_wbytes]
    shr     rdi, 20
    call    kfd_putu
    lea     rdi, [msg_kvmb]
    call    kfd_puts
    mov     rdi, [m_kv_head]
    mov     rax, [rbx + CTX_N_LAYERS]
    sub     rax, [m_ncpu]
    imul    rdi, rax
    shr     rdi, 19
    call    kfd_putu
    lea     rdi, [msg_layers]
    call    kfd_puts
    mov     rdi, [rbx + CTX_N_LAYERS]
    sub     rdi, [m_ncpu]
    call    kfd_putu
    lea     rdi, [msg_cpu]
    call    kfd_puts
    mov     rdi, [m_ncpu]
    call    kfd_putu
    lea     rdi, [msg_nl]
    call    kfd_puts
    xor     eax, eax
    jmp     .ret

.fail_up:
    mov     ecx, -35
.fail_ecx:
    mov     eax, ecx
    jmp     .fail
.fail_kfd:
    mov     [g_gpu + 84], eax               ; main prints this as the driver code
    neg     dword [g_gpu + 84]
    mov     eax, -28
.fail:
    movsxd  rax, eax
.ret:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ------------------------------------------------------------ decode step ---
; gpu_forward(edi = token, rsi = pos, edx = compute_logits) -> eax = argmax token
gpu_forward:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edx
    mov     rbx, [m_P]
    mov     [rbx + P_TOK], edi
    mov     [rbx + P_POS], esi
    lea     eax, [rsi + 1]
    mov     [rbx + P_N], eax
    lea     rdi, [c_cs]
    lea     rsi, [c_cs + 256]
    lea     rdx, [m_invf]
    mov     ecx, 64
    mov     r8d, [rbx + P_POS]
    call    compute_rope_cs
    lea     rsi, [c_cs]
    lea     rdi, [rbx + P_COS]
    mov     ecx, 128
    rep     movsd                           ; cos | sin are adjacent in P too
    mov     r13, [m_npk_body]
    test    r12d, r12d
    jz      .count
    mov     r13, [m_npk]
.count:
    lea     r14, [m_pkts]
    xor     r15d, r15d
.pk:
    mov     r9d, 0
    test    r15, r15
    jnz     .notfirst
    mov     r9d, KQ_SYSTEM
.notfirst:
    lea     rax, [r15 + 1]
    cmp     rax, r13
    jne     .send
    or      r9d, KQ_SIGNAL | KQ_SYSTEM
.send:
    mov     rdi, [r14 + 0]
    mov     rsi, [r14 + 8]
    mov     edx, [r14 + 16]
    mov     ecx, [r14 + 20]
    mov     r8, [r14 + 24]
    call    kfd_enqueue
    test    rax, rax
    js      .timeout
    add     r14, PK_SIZE
    inc     r15
    cmp     r15, r13
    jb      .pk
    call    kfd_submit
    mov     edi, 10000
    call    kfd_wait
    test    rax, rax
    js      .timeout
    xor     eax, eax
    test    r12d, r12d
    jz      .out
    mov     eax, [rbx + P_RES_I]
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.timeout:
    lea     rdi, [msg_timeout]
    call    kfd_puts
    mov     eax, SYS_exit_group
    mov     edi, 3
    syscall

; gpu_prefill_batch(rdi = token ids, rsi = n, rdx = first pos, ecx = compute_logits)
; Serial: one decode step per prompt token; logits only for the last one.
gpu_prefill_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    xor     r15d, r15d
    xor     eax, eax
.tok:
    cmp     r15, r12
    jae     .done
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [r13 + r15]
    xor     edx, edx
    lea     rax, [r15 + 1]
    cmp     rax, r12
    cmove   edx, r14d
    call    gpu_forward
    inc     r15
    jmp     .tok
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================ CPU layers ===
; free_vram() -> rax = min(KFD AVAILABLE_MEMORY, VRAM size - device-wide used).
; The device-wide figure (sysfs mem_info_vram_used) includes other clients
; such as the desktop compositor, which KFD's own accounting does not.
free_vram:
    push    rbx
    push    r12
    sub     rsp, 136
    call    kfd_avail_vram
    mov     r12, rax
    test    r12, r12
    jns     .have_kfd
    mov     r12, [g_kfd + KFD_VRAM_SIZE]
.have_kfd:
    ; path = /sys/class/drm/renderD<minor>/device/mem_info_vram_used
    lea     rdi, [rsp]
    lea     rsi, [path_used_a]
.cpa:
    lodsb
    test    al, al
    jz      .num
    stosb
    jmp     .cpa
.num:
    mov     eax, [g_kfd + KFD_RENDER_MINOR]
    lea     rsi, [rsp + 120]
    mov     byte [rsi], 0
    mov     ecx, 10
.dig:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    eax, eax
    jnz     .dig
.cpn:
    lodsb
    test    al, al
    jz      .tail
    stosb
    jmp     .cpn
.tail:
    lea     rsi, [path_used_b]
.cpb:
    lodsb
    stosb
    test    al, al
    jnz     .cpb
    lea     rdi, [rsp]
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     rbx, rax
    mov     edi, ebx
    lea     rsi, [rsp + 64]
    mov     edx, 40
    xor     eax, eax                        ; SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .done
    lea     rdi, [rsp + 64]
    call    parse_u64
    mov     rcx, [g_kfd + KFD_VRAM_SIZE]
    sub     rcx, rax
    jb      .zero
    cmp     rcx, r12
    cmovb   r12, rcx
    jmp     .done
.zero:
    xor     r12d, r12d
.done:
    mov     rax, r12
    add     rsp, 136
    pop     r12
    pop     rbx
    ret

