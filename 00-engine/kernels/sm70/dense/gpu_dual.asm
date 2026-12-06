; ============================================================================
; gpu_dual.asm - Pure x86-64 NASM Dual-V100 NVLink 2.0 Inference Engine
;   Supports BOTH:
;     --pp 2 (g_dual_mode = 1): 2-stage NVLink Pipeline Parallelism (32 GiB VRAM)
;     --tp 2 (g_dual_mode = 2): 2-way NVLink Tensor Parallelism (2,177 GB/s HBM2!)
;
; Zero libcuda.so | Zero libc | Zero NCCL | 100% Pure NASM + Volta SM70 SASS
; Zero-CPU-sync hardware QMDv02_02 chaining across all layers via NVLink 2.0!
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
%include "nvrm_consts.inc"

; --- GPU Alloc Flags ---
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32
%define GPU_ALLOC_PEER      64

%define QCLASS_Q8           0
%define QCLASS_Q4K          1
%define QCLASS_Q6K          2

%define QMD_SLOT_BYTES      1024
%define STAGE_CHUNK_BYTES   (16 << 20)
%define MAX_PREFILL_CHUNK   512
%define BATCH_PREFETCH_BYTES 16384
%define MAX_BP_PATCHES      4096

%define BP_PATCH_GY_B       1
%define BP_PATCH_GX_B       3
%define BP_PATCH_GEMM_KQUANT 4
%define BP_PATCH_GQA_F16    7

struc dbp_patch
    .qmd_idx: resd 1
    .kind:    resw 1
    .flags:   resw 1
    .m_dim:   resd 1
    .k_dim:   resd 1
endstruc

; --- Per-GPU Context Struct (DG_SIZE = 512 bytes) ---
%define DG_VRAM_WEIGHTS     0
%define DG_VRAM_CODE        8
%define DG_VRAM_ROPE_COS    16
%define DG_VRAM_ROPE_SIN    24
%define DG_VRAM_KCACHE      32
%define DG_VRAM_VCACHE      40
%define DG_VRAM_ACTS        48
%define DG_VRAM_PREFILL     56
%define DG_PACKED_F16       64
%define DG_QMDS_VA          72
%define DG_STAGE_VA         80
%define DG_STATE_VA         88
%define DG_TAIL_FLAG_VA     96
%define DG_SYNC_VA          104     ; peer-mapped HBM2 u32 NVLink barrier counter!
%define DG_STEP_VA          112     ; local HBM2 u32 monotonic step counter
%define DG_VA_X             120     ; peer-mapped decode residual stream [dim] f32
%define DG_VA_XB            128
%define DG_VA_Q             136
%define DG_VA_K             144
%define DG_VA_V             152
%define DG_VA_ATT_OUT       160
%define DG_VA_GATE          168
%define DG_VA_UP            176
%define DG_VA_LOGITS        184
%define DG_VA_ARGMAX_SCR    192
%define DG_VA_PART_A        200     ; peer-mapped TP=2 attn partial [dim] f32
%define DG_VA_PART_B        208     ; peer-mapped TP=2 ffn partial  [dim] f32
%define DG_VA_PX            216     ; peer-mapped prefill residual [512, dim] f32
%define DG_VA_PQKV          224
%define DG_VA_PGU           232
%define DG_VA_PX_Q8         240     ; also Q8_1 decode quant input
%define DG_VA_PX_SC         248     ; also Q8_1 decode quant scales
%define DG_VA_PPART_A       256     ; peer-mapped TP=2 prefill attn partial [512, dim] f32
%define DG_VA_PPART_B       264     ; peer-mapped TP=2 prefill ffn partial  [512, dim] f32
%define DG_PROMPT_IDS_VA    272
%define DG_CHAIN_PREF_VA    280
%define DG_CHAIN_DEC_VA     288
%define DG_CHAIN_BP_VA      296
%define DG_CHAIN_BPL_VA     304
%define DG_PB_PREF_VA       312
%define DG_PB_DEC_VA        320
%define DG_PB_BP_VA         328
%define DG_PB_BPL_VA        336
%define DG_PB_PREF_DW       344     ; u32
%define DG_PB_DEC_DW        348     ; u32
%define DG_PB_BP_DW         352     ; u32
%define DG_PB_BPL_DW        356     ; u32
%define DG_NUM_QMDS_PREF    360     ; u32
%define DG_NUM_QMDS_DEC     364     ; u32
%define DG_NUM_QMDS_BP      368     ; u32
%define DG_NUM_QMDS_BPL     372     ; u32
%define DG_BP_SLOT_BASE     376     ; u64
%define DG_LAYER_KV_BYTES   384     ; u64
%define DG_VRAM_EMB         392     ; u64
%define DG_VRAM_FNORM       400     ; u64
%define DG_VRAM_CLS         408     ; u64
%define DG_VOCAB_START      416     ; u32
%define DG_VOCAB_COUNT      420     ; u32
%define DG_LAYER_START      424     ; u32
%define DG_LAYER_END        428     ; u32
%define DG_BP_PATCH_CNT     432     ; u32
%define DG_HAS_LM_HEAD      436     ; u32
%define DG_RANK             440     ; u32 (0 or 1)
%define DG_PEER_PTR         448     ; u64 (&g_dg[1-r])
%define DG_PATCH_ARR        456     ; u64 (&dg_bp_patches[r])
%define DG_VA_VRAM_STATE    464     ; u64 HBM2 VRAM mirror of {tok, pos}
%define DG_SIZE             512

; --- External symbols ---
extern g_ctx
extern g_gmod
extern kv_fp16
extern sample_temp, sample_penalty, sample_k, sample_scores, sample_masks
extern gg_parse, gg_upload_slice, gg_layer_tensors, gg_has_norm, gg_has_bias, gg_arch
extern gg_emb, gg_fn, gg_out, gg_tied_embeddings
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_mmap_anon, sys_munmap
extern init_rope_freqs, compute_rope_cs
extern gpu_init, gpu_init_peer, gpu_set_active, gpu_alloc, gpu_dma_copy
extern gpu_submit_compute, gpu_wait_u64, gpu_fill_qmd_base, g_gpu_poisoned
extern sass_kernels_start, sass_kernels_end

; SM70 SASS Kernels
extern k_embed_dequant, k_embed_q4_k, k_embed_q6_k
extern k_rmsnorm, k_rmsnorm_q8_1, k_quant_q8_1_vec
extern k_matvec_q8_0, k_matvec_q8_0_4w, k_matvec_128, k_rmsnorm_matvec_q8_0
extern k_matvec_swiglu_q8_0, k_swiglu_128, k_rmsnorm_matvec_swiglu_q8_0, k_swiglu_vec
extern k_matvec_q4_k_q8_1, k_matvec_q4_k_q8_1_4w, k_matvec_swiglu_q4_k_q8_1
extern k_matvec_q6_k_q8_1, k_matvec_q6_k_q8_1_4w
extern k_fused_qk_rope_gqa, k_fused_qk_rope_gqa_f16
extern k_fused_qk_rope_gqa_bias, k_fused_qk_rope_gqa_bias_f16
extern k_argmax_p1, k_argmax_p2, k_sample_candidates
extern k_embed_batch, k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm_batch_outf16, k_swiglu_batch_outf16
extern k_gemm_q8_0_hmma_sm70, k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_qk_norm_rope_kv_batch, k_qk_norm_rope_kv_batch_f16
extern k_qk_norm_rope_kv_batch_bias, k_qk_norm_rope_kv_batch_bias_f16
extern k_causal_gqa_batch_outf16, k_causal_gqa_batch_f16_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_copy_last_x
extern k_nvlink_copy_f32, k_nvlink_copy_batch_f32
extern k_nvlink_barrier_only, k_nvlink_allreduce_sync_add, k_nvlink_allreduce_batch_add, k_nvlink_allreduce_rmsnorm_q8_1

section .rodata
align 16
dg_f_one:   dd 0x3f800000

section .bss
alignb 64
global g_dual_mode
g_dual_mode:        resd 1          ; 0=single, 1=PP=2, 2=TP=2
alignb 64
g_dg:               resb DG_SIZE * 2
dg_n_heads_r:       resq 1
dg_n_kv_heads_r:    resq 1
dg_q_dim_r:         resq 1
dg_kv_dim_r:        resq 1
dg_qkv_dim_r:       resq 1
dg_hidden_r:        resq 1
dg_inv_dim:         resd 1
dg_inv_hdim:        resd 1
dg_att_scale:       resd 1
dg_gqa_group:       resd 1
dg_gqa_pair:        resd 1
dg_gqa_recip:       resd 1
dg_kv_head_stride:  resd 1
dg_emb_qc:          resd 1
dg_emb_stride:      resd 1
dg_out_qc:          resd 1
dg_out_stride:      resd 1

; Current layer scratch (loaded by dg_load_layer_info)
dli_in_norm:        resq 1
dli_q_norm:         resq 1
dli_k_norm:         resq 1
dli_post_norm:      resq 1
dli_w_q:            resq 1
dli_w_k:            resq 1
dli_w_v:            resq 1
dli_w_o:            resq 1
dli_w_gate:         resq 1
dli_w_up:           resq 1
dli_w_down:         resq 1
dli_q_bias:         resq 1
dli_k_bias:         resq 1
dli_v_bias:         resq 1
dli_str_q:          resd 1
dli_str_k:          resd 1
dli_str_v:          resd 1
dli_str_o:          resd 1
dli_str_gate:       resd 1
dli_str_up:         resd 1
dli_str_down:       resd 1
dli_qc_q:           resd 1
dli_qc_k:           resd 1
dli_qc_v:           resd 1
dli_qc_o:           resd 1
dli_qc_gate:        resd 1
dli_qc_up:          resd 1
dli_qc_down:        resd 1
darg_stride:        resd 1
darg_add:           resd 1
darg_ldy:           resd 1
darg_qc:            resd 1
alignb 16
dg_layer_va:        resq 2 * GG_MAX_LAYERS * GG_LAYER_SLOTS
alignb 16
dg_bp_patches:      resb 2 * MAX_BP_PATCHES * dbp_patch_size

section .text
global gpu_dual_init
global gpu_dual_forward
global gpu_dual_prefill_batch

%macro DALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro
%macro DALIGN256 1
    add     %1, 255
    and     %1, -256
%endmacro

; ----------------------------------------------------------------------------
; dg_quant_class(edi = ggml_type) -> eax (0=Q8, 1=Q4K, 2=Q6K)
; ----------------------------------------------------------------------------
dg_quant_class:
    xor     eax, eax
    cmp     edi, GGML_Q4_K
    je      .q4
    cmp     edi, GGML_Q6_K
    je      .q6
    ret
.q4:
    mov     eax, QCLASS_Q4K
    ret
.q6:
    mov     eax, QCLASS_Q6K
    ret

; ----------------------------------------------------------------------------
; dg_dma_upload(rdi=dst_vram, rsi=src_cpu, rdx=bytes, rcx=stage_va)
; Streams arbitrary bytes to active GPU via 16 MiB staging buffer.
; ----------------------------------------------------------------------------
dg_dma_upload:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
.lp:
    test    r14, r14
    jz      .done
    mov     rbx, r14
    cmp     rbx, STAGE_CHUNK_BYTES
    jbe     .ok
    mov     rbx, STAGE_CHUNK_BYTES
.ok:
    mov     rdi, r15
    mov     rsi, r13
    mov     rcx, rbx
    rep     movsb
    sfence
    mov     rdi, r12
    mov     rsi, r15
    mov     rdx, rbx
    call    gpu_dma_copy
    test    rax, rax
    js      .err
    add     r12, rbx
    add     r13, rbx
    sub     r14, rbx
    jmp     .lp
.done:
    xor     eax, eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_zero_vram(rdi=dst_vram, rsi=bytes, rdx=stage_va)
; ----------------------------------------------------------------------------
dg_zero_vram:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    ; Zero min(bytes, 1 MiB) in stage_va once
    mov     rcx, r13
    cmp     rcx, (1 << 20)
    jbe     .zsz
    mov     rcx, (1 << 20)
.zsz:
    mov     rbx, rcx
    mov     rdi, r14
    xor     eax, eax
    rep     stosb
    sfence
.lp:
    test    r13, r13
    jz      .done
    mov     rdx, r13
    cmp     rdx, rbx
    jbe     .dok
    mov     rdx, rbx
.dok:
    push    rdx
    mov     rdi, r12
    mov     rsi, r14
    call    gpu_dma_copy
    pop     rdx
    test    rax, rax
    js      .err
    add     r12, rdx
    sub     r13, rdx
    jmp     .lp
.done:
    xor     eax, eax
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    mov     rax, -1
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_alloc_qmd(rbp=dg_ptr, rdi=slot_idx, rsi=kernel_sym, rdx=grid_x,
;              rcx=block_x, r8d=regs, r9d=shmem) -> rax=qmd, rdx=cbuf0
; ----------------------------------------------------------------------------
dg_alloc_qmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rdi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14d, r8d
    mov     r15d, r9d

    shl     rdi, 10
    add     rdi, [rbp + DG_QMDS_VA]
    mov     rbx, rdi

    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rbp + DG_VRAM_CODE]

    mov     rdx, 8192
    mov     rax, [rsp]
    cmp     rax, [rbp + DG_BP_SLOT_BASE]
    jb      .psz_ok
    mov     rdx, BATCH_PREFETCH_BYTES
.psz_ok:
    mov     rdi, rbx
    lea     rcx, [rbx + 256]
    mov     r8d, r14d
    mov     r9d, r15d
    call    gpu_fill_qmd_base

    mov     [rbx + 12*4], r12d
    mov     eax, r13d
    shl     eax, 16
    or      eax, QMD_VERSION_V02_02
    mov     [rbx + 18*4], eax

    pop     rdi
    cmp     rdi, [rbp + DG_BP_SLOT_BASE]
    jb      .cfg_done
    ; 64 KB SMEM carveout (smem_cfg=17) for batched prefill HMMA/GQA!
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (17 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (17 << 17)
    mov     [rbx + 20*4], eax
.cfg_done:
    mov     rax, rbx
    lea     rdx, [rbx + 256]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_patch_qmd_kernel(rdi=qmd, rsi=prog_va, edx=gx, ecx=gy, r8d=dw17, r9d=dw18, r10d=dw20)
; ----------------------------------------------------------------------------
dg_patch_qmd_kernel:
    mov     [rdi + 48*4], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax
    mov     dword [rdi + 31*4], (QMD_SASS_SM70 << 24)
    mov     eax, r10d
    shr     eax, 8
    and     eax, 0x1ff
    cmp     eax, 255
    jbe     .r8ok
    mov     eax, 255
.r8ok:
    shl     eax, 24
    mov     [rdi + 30*4], eax
    mov     [rdi + 12*4], edx
    mov     [rdi + 13*4], ecx
    mov     [rdi + 17*4], r8d
    mov     [rdi + 18*4], r9d
    mov     [rdi + 20*4], r10d
    ret

; ----------------------------------------------------------------------------
; dg_bake_chain(rdi=dst_chain, rsi=src_qmds, edx=count, r8=tail_flag_va)
; ----------------------------------------------------------------------------
dg_bake_chain:
.lp:
    mov     ecx, 32
    rep     movsq
    add     rsi, QMD_SLOT_BYTES - QMD_SIZE
    dec     edx
    jz      .tail
    mov     rax, rdi
    shr     rax, 8
    mov     [rdi - QMD_SIZE + QMD_DEP0_PTR_OFF], eax
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DW4_DEP_LINK
    or      dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
    jmp     .lp
.tail:
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DW4_DEP_LINK
    or      dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], QMD_DW4_REL0_EN
    mov     dword [rdi - QMD_SIZE + 11*4], QMD_DW11_SYSMEMBAR
    mov     [rdi - QMD_SIZE + QMD_REL0_ADDR_LO_OFF], r8d
    mov     rax, r8
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [rdi - QMD_SIZE + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [rdi - QMD_SIZE + QMD_REL0_PAYLOAD_OFF], 1
    ret

; ----------------------------------------------------------------------------
; dg_bake_select_tail(rbp=dg_ptr, rdi=slot)
; Emits k_argmax_p2 (greedy) or k_sample_candidates (sampling) matching gpu_model.asm
; ----------------------------------------------------------------------------
dg_bake_select_tail:
    cmp     dword [rel sample_temp], 0
    jne     .sample
    lea     rsi, [rel k_argmax_p2]
    mov     rdx, 1
    mov     rcx, 32
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rcx, [rbp + DG_VA_ARGMAX_SCR]
    mov     [rdx + 0x160], rcx
    mov     rcx, [rbp + DG_STATE_VA]
    mov     [rdx + 0x168], rcx
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    ret
.sample:
    lea     rsi, [rel k_sample_candidates]
    mov     edx, [rbp + DG_VOCAB_COUNT]
    add     edx, 1023
    shr     edx, 10
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rcx, [rbp + DG_VA_ARGMAX_SCR]
    mov     [rdx + 0x160], rcx
    mov     rcx, [rbp + DG_VA_LOGITS]
    mov     [rdx + 0x168], rcx
    mov     rcx, [rel sample_scores]
    mov     [rdx + 0x170], rcx
    mov     rcx, [rel sample_masks]
    mov     [rdx + 0x178], rcx
    mov     ecx, [rbp + DG_VOCAB_COUNT]
    mov     [rdx + 0x180], ecx
    mov     r9d, __float32__(1.0)
    mov     [rdx + 0x188], r9d
    mov     r8d, [rel sample_penalty]
    mov     [rdx + 0x18c], r8d
    mov     ecx, 0xff800000
    cmp     r8d, r9d
    jb      .cap
    je      .chk_k
    vmovd   xmm0, r9d
    vdivss  xmm0, xmm0, [rel sample_penalty]
    vmovd   r9d, xmm0
    dec     r9d
    mov     [rdx + 0x188], r9d
.chk_k:
    cmp     qword [rel sample_k], 64
    ja      .cap
    cmp     qword [rel sample_k], 0
    je      .cap
    test    dword [rbp + DG_VOCAB_COUNT], 3
    jnz     .cap
    mov     ecx, 0x7f800000
.cap:
    mov     [rdx + 0x184], ecx
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    ret

; ----------------------------------------------------------------------------
; dg_build_pb(rdi=pb_ptr, rsi=chain_root_va, edx=with_sked) -> eax = dwords
; ----------------------------------------------------------------------------

; ----------------------------------------------------------------------------
; Relocate a QMD chain + cbuf0 descriptors from sysmem into GPU r low-VA HBM2 VRAM
; Relocates CBUF0 VA (dw32/dw33[16:0]) and DEPENDENT_QMD0 ptr (dw15) by +delta
; so all decode QMDs and CBUF0s execute directly out of HBM2 VRAM (0 PCIe fetch!).
; ----------------------------------------------------------------------------
dg_relocate_chain_to_vram:
    test    edx, edx
    jz      .rel_done
.rel_lp:
    mov     eax, [rdi + 32*4]
    mov     r8d, [rdi + 33*4]
    mov     r9d, r8d
    and     r9d, 0x1ffff
    shl     r9, 32
    or      rax, r9
    add     rax, rcx
    mov     [rdi + 32*4], eax
    shr     rax, 32
    and     eax, 0x1ffff
    and     r8d, ~0x1ffff
    or      r8d, eax
    mov     [rdi + 33*4], r8d
    dec     edx
    jz      .rel_done
    lea     rax, [rdi + QMD_SIZE]
    add     rax, rcx
    shr     rax, 8
    mov     [rdi + QMD_DEP0_PTR_OFF], eax
    add     rdi, QMD_SIZE
    jmp     .rel_lp
.rel_done:
    ret

dg_build_pb:
    mov     r8, rdi
    mov     rax, rsi
    shr     rax, 8
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_GLOBAL_DATA_VAL
    inc     ecx
    test    edx, edx
    jz      .nosked
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
.nosked:
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    inc     ecx
    mov     eax, ecx
    ret

; ----------------------------------------------------------------------------
; dg_record_patch(rbp=dg_ptr, edi=qmd_idx, esi=kind, edx=flags, ecx=m, r8d=k)
; ----------------------------------------------------------------------------
dg_record_patch:
    mov     eax, [rbp + DG_BP_PATCH_CNT]
    cmp     eax, MAX_BP_PATCHES
    jae     .ret
    imul    r9, rax, dbp_patch_size
    add     r9, [rbp + DG_PATCH_ARR]
    mov     [r9 + dbp_patch.qmd_idx], edi
    mov     [r9 + dbp_patch.kind], si
    mov     [r9 + dbp_patch.flags], dx
    mov     [r9 + dbp_patch.m_dim], ecx
    mov     [r9 + dbp_patch.k_dim], r8d
    inc     eax
    mov     [rbp + DG_BP_PATCH_CNT], eax
.ret:
    ret

; ----------------------------------------------------------------------------
; dg_load_layer_info(rbp=dg_ptr, rdi=layer_idx)
; Populates dli_* VAs, strides (halved for O/Down in TP=2), and quant classes.
; ----------------------------------------------------------------------------
dg_load_layer_info:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; layer l
    imul    rsi, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [rel gg_layer_tensors]
    add     rsi, rax                    ; rsi = &gg_layer_tensors[l][0]

    mov     eax, [rbp + DG_RANK]
    imul    rax, GG_MAX_LAYERS * GG_LAYER_SLOTS
    imul    rcx, r12, GG_LAYER_SLOTS
    add     rax, rcx
    lea     r13, [rel dg_layer_va]
    lea     r13, [r13 + rax*8]          ; r13 = &dg_layer_va[r][l][0]

%macro DLI_VEC 2
    mov     rax, [r13 + (%1)*8]
    mov     [rel %2], rax
%endmacro
%macro DLI_MAT 5
    mov     rax, [r13 + (%1)*8]
    mov     [rel %2], rax
    mov     eax, [rsi + (%1)*gt_size + gt.dst_stride]
    %if %5
        cmp     dword [rel g_dual_mode], 2
        jne     %%no_half
        shr     eax, 1
    %%no_half:
    %endif
    mov     [rel %3], eax
    mov     edi, [rsi + (%1)*gt_size + gt.type]
    call    dg_quant_class
    mov     [rel %4], eax
%endmacro
    DLI_VEC GG_IN,    dli_in_norm
    DLI_VEC GG_QN,    dli_q_norm
    DLI_VEC GG_KN,    dli_k_norm
    DLI_VEC GG_POST,  dli_post_norm
    DLI_VEC GG_QBIAS, dli_q_bias
    DLI_VEC GG_KBIAS, dli_k_bias
    DLI_VEC GG_VBIAS, dli_v_bias
    DLI_MAT GG_Q,     dli_w_q,    dli_str_q,    dli_qc_q,    0
    DLI_MAT GG_K,     dli_w_k,    dli_str_k,    dli_qc_k,    0
    DLI_MAT GG_V,     dli_w_v,    dli_str_v,    dli_qc_v,    0
    DLI_MAT GG_O,     dli_w_o,    dli_str_o,    dli_qc_o,    1
    DLI_MAT GG_GATE,  dli_w_gate, dli_str_gate, dli_qc_gate, 0
    DLI_MAT GG_UP,    dli_w_up,   dli_str_up,   dli_qc_up,   0
    DLI_MAT GG_DOWN,  dli_w_down, dli_str_down, dli_qc_down, 1

    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_decode_matvec(rbp=dg_ptr, rdi=slot, rsi=y_va, rdx=w_va, rcx=x_va, r8d=M, r9d=K)
; Uses darg_stride, darg_add, darg_qc.
; ----------------------------------------------------------------------------
dg_bake_decode_matvec:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                     ; 5 pushes + 16 + ret = 64 (16B aligned)
    mov     rbx, rdi
    mov     r12, rsi                    ; y_va
    mov     r13, rdx                    ; w_va
    mov     r14, rcx                    ; x_va
    mov     r15d, r8d                   ; M
    mov     [rsp + 8], r9d              ; K

    mov     eax, [rel darg_qc]
    cmp     eax, QCLASS_Q4K
    je      .sel_q4k
    cmp     eax, QCLASS_Q6K
    je      .sel_q6k

    ; Q8_0: use 4w when M <= 1024 && K % 1024 == 0 (matches single-GPU O/Down!)
    cmp     r15d, 1024
    ja      .q8_1w
    test    r9d, 1023
    jnz     .q8_1w
    lea     rsi, [rel k_matvec_q8_0_4w]
    mov     edx, r15d
    jmp     .q8_go
.q8_1w:
    lea     rsi, [rel k_matvec_q8_0]
    lea     rax, [rel k_matvec_128]
    test    r9d, 128
    cmovnz  rsi, rax
    lea     edx, [r15d + 3]
    shr     edx, 2
.q8_go:
    mov     r8d, 48
    mov     rdi, rbx
    mov     rcx, 128
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     [rdx + 0x160], r12
    mov     [rdx + 0x168], r13
    mov     [rdx + 0x170], r14
    mov     [rdx + 0x178], r15d
    mov     eax, [rsp + 8]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel darg_stride]
    mov     [rdx + 0x180], eax
    mov     eax, [rel darg_add]
    mov     [rdx + 0x184], eax
    jmp     .done

.sel_q4k:
    cmp     r15d, 2048
    ja      .q4_1w
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, r15d
    jmp     .kq_do
.q4_1w:
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    lea     edx, [r15d + 3]
    shr     edx, 2
    jmp     .kq_do

.sel_q6k:
    cmp     r15d, 2048
    ja      .q6_1w
    lea     rsi, [rel k_matvec_q6_k_q8_1_4w]
    mov     edx, r15d
    jmp     .kq_do
.q6_1w:
    lea     rsi, [rel k_matvec_q6_k_q8_1]
    lea     edx, [r15d + 3]
    shr     edx, 2

.kq_do:
    mov     rdi, rbx
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     [rdx + 0x160], r12
    mov     [rdx + 0x168], r13
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r15d
    mov     eax, [rsp + 8]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel darg_stride]
    mov     [rdx + 0x180], eax
    mov     eax, [rel darg_add]
    mov     [rdx + 0x184], eax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x188], rax

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_bp_gemm(rbp=dg_ptr, rdi=slot, rsi=y_va, rdx=w_va, r8d=M, r9d=K)
; Unified Volta SM70 HMMA.884 GEMM for Q8_0 / Q4_K / Q6_K!
; ----------------------------------------------------------------------------
dg_bake_bp_gemm:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     rbx, rdi
    mov     r12, rsi                    ; Y_va
    mov     r13, rdx                    ; W_va
    mov     r15d, r8d                   ; M
    mov     [rsp + 0], r9d              ; K
    mov     rax, rbx
    sub     rax, [rbp + DG_BP_SLOT_BASE]
    mov     [rsp + 8], rax              ; bp_qmd_idx

    mov     eax, [rel darg_qc]
    lea     rsi, [rel k_gemm_q8_0_hmma_sm70]
    lea     rcx, [rel k_gemm_q4_k_hmma_sm86]
    cmp     eax, QCLASS_Q4K
    cmove   rsi, rcx
    lea     rcx, [rel k_gemm_q6_k_hmma_sm86]
    cmp     eax, QCLASS_Q6K
    cmove   rsi, rcx
    mov     rdi, rbx
    mov     edx, 1
    mov     rcx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    dg_alloc_qmd
    mov     ecx, r15d
    shr     ecx, 6
    mov     [rax + 13*4], ecx
    mov     [rdx + 0x160], r12
    mov     [rdx + 0x168], r13
    mov     rax, [rbp + DG_PACKED_F16]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x178], rax
    mov     [rdx + 0x180], r15d
    mov     eax, [rsp + 0]
    mov     [rdx + 0x184], eax
    mov     eax, [rel darg_stride]
    mov     [rdx + 0x188], eax
    mov     eax, [rel darg_add]
    mov     [rdx + 0x18c], eax
    mov     eax, [rel darg_ldy]
    mov     [rdx + 0x190], eax
    mov     dword [rdx + 0x194], 1

    mov     edi, [rsp + 8]
    mov     esi, BP_PATCH_GEMM_KQUANT
    mov     edx, [rel darg_qc]
    mov     ecx, r15d
    mov     r8d, [rsp + 0]
    call    dg_record_patch

    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_bp_rmsnorm_f16(rbp=dg_ptr, rdi=slot, rsi=norm_w_va)
; ----------------------------------------------------------------------------
dg_bake_bp_rmsnorm_f16:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rsi
    lea     rsi, [rel k_rmsnorm_batch_outf16]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_PACKED_F16]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_PX]
    mov     [rdx + 0x168], rax
    mov     [rdx + 0x170], r13
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x178], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x180], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x184], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x188], eax
    mov     rdi, r12
    sub     rdi, [rbp + DG_BP_SLOT_BASE]
    mov     esi, BP_PATCH_GX_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    dg_record_patch
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_barrier(rbp=dg_ptr, rdi=slot) -> 1-warp pure-GPU NVLink barrier!
; ----------------------------------------------------------------------------
dg_bake_barrier:
    push    rbx
    lea     rsi, [rel k_nvlink_barrier_only]
    mov     rdx, 1
    mov     rcx, 32
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rbx, [rbp + DG_PEER_PTR]
    mov     rax, [rbp + DG_SYNC_VA]
    mov     [rdx + 0x160], rax
    mov     rax, [rbx + DG_SYNC_VA]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_STEP_VA]
    mov     [rdx + 0x170], rax
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_allreduce_dec(rbp=dg_ptr, rdi=slot, rsi=part_off_in_dg)
; 1-CTA pure-GPU NVLink barrier + residual AllReduce (TP=2 decode)!
; ----------------------------------------------------------------------------
dg_bake_allreduce_dec:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rsi                    ; DG_VA_PART_A or DG_VA_PART_B
    lea     rsi, [rel k_nvlink_allreduce_sync_add]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rbx, [rbp + DG_PEER_PTR]
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + r12]
    mov     [rdx + 0x168], rax
    mov     rax, [rbx + r12]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + DG_SYNC_VA]
    mov     [rdx + 0x178], rax
    mov     rax, [rbx + DG_SYNC_VA]
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + DG_STEP_VA]
    mov     [rdx + 0x188], rax
    mov     eax, [rel g_ctx + CTX_DIM]
    mov     [rdx + 0x190], eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_allreduce_rmsnorm_q8_1(rbp=dg_ptr, rdi=slot, rsi=part_off, rdx=norm_w_va)
; 1-CTA 1024-thread Fused NVLink AllReduce + RMSNorm + Q8_1 (eliminates standalone k_rmsnorm_q8_1)
; ----------------------------------------------------------------------------
dg_bake_allreduce_rmsnorm_q8_1:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi                    ; DG_VA_PART_A or DG_VA_PART_B
    mov     r13, rdx                    ; norm_w_va
    lea     rsi, [rel k_nvlink_allreduce_rmsnorm_q8_1]
    mov     rdx, 1
    mov     rcx, 1024
    mov     r8d, 40
    mov     r9d, 0x4400
    call    dg_alloc_qmd
    mov     rbx, [rbp + DG_PEER_PTR]
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + r12]
    mov     [rdx + 0x168], rax
    mov     rax, [rbx + r12]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + DG_SYNC_VA]
    mov     [rdx + 0x178], rax
    mov     rax, [rbx + DG_SYNC_VA]
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + DG_STEP_VA]
    mov     [rdx + 0x188], rax
    mov     [rdx + 0x190], r13          ; norm_w_va
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x198], rax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x1a0], rax
    mov     eax, [rel g_ctx + CTX_DIM]
    mov     [rdx + 0x1a8], eax
    mov     eax, [rel g_ctx + CTX_RMS_EPS]
    mov     [rdx + 0x1ac], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x1b0], eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dg_bake_allreduce_batch(rbp=dg_ptr, rdi=slot_ptr_addr, rsi=ppart_off_in_dg)
; Emits 2 chained QMDs: k_nvlink_barrier_only + k_nvlink_allreduce_batch_add
; Advances qword [rdi] by 2!
; ----------------------------------------------------------------------------
dg_bake_allreduce_batch:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; &slot
    mov     r13, rsi                    ; DG_VA_PPART_A or DG_VA_PPART_B
    mov     rdi, [r12]
    call    dg_bake_barrier
    inc     qword [r12]

    mov     rdi, [r12]
    lea     rsi, [rel k_nvlink_allreduce_batch_add]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rbx, [rbp + DG_PEER_PTR]
    mov     rax, [rbp + DG_VA_PX]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + r13]
    mov     [rdx + 0x168], rax
    mov     rax, [rbx + r13]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x178], rax
    mov     eax, [rel g_ctx + CTX_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [r12]
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 gpu_dual_init(rdi = path, rsi = max_seq_override, edx = gpu0_idx, ecx = gpu1_idx)
; Initializes Dual Tesla V100-SXM2 over NVLink 2.0 in PP=2 or TP=2 mode!
; ============================================================================
gpu_dual_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 312                    ; 6*8 + 312 + 8 = 368 (16B aligned)
    ; [rsp+0..143] = struct stat
    ; [rsp+144] = max_seq_override
    ; [rsp+152] = rank r (0 or 1)
    ; [rsp+160] = layer l
    ; [rsp+168] = qmd slot counter
    ; [rsp+176] = k_cache_l
    ; [rsp+184] = v_cache_l
    ; [rsp+192] = shared 16 MiB stage_va
    ; [rsp+200] = pgu_1_va
    ; [rsp+208] = swiglu_ld
    ; [rsp+216] = rope_table_bytes
    ; [rsp+224] = rope_cpu_buf
    ; [rsp+240] = gpu0_idx
    ; [rsp+248] = gpu1_idx
    mov     [rsp + 144], rsi
    cmp     rdx, 64
    jae     .err_dev
    cmp     rcx, 64
    jae     .err_dev
    cmp     rdx, rcx
    je      .err_dev
    mov     [rsp + 240], edx
    mov     [rsp + 248], ecx
    lea     rbx, [rel g_ctx]

    ; 1. Open, mmap, and parse GGUF file (GGUF required for dual-V100 sharding)
    call    sys_openat_ro
    test    rax, rax
    js      .err1
    mov     r13, rax
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err2
    mov     r14, [rsp + STAT_ST_SIZE]
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax
    mov     rdi, r13
    call    sys_close
    test    r15, r15
    js      .err3

    cmp     r14, 24
    jb      .err4
    cmp     dword [r15], GGUF_MAGIC
    jne     .err4
    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14
    mov     rdi, r15
    mov     rsi, r14
    call    gg_parse
    test    eax, eax
    jnz     .err4

    mov     rax, [rbx + CTX_MAX_SEQ]
    mov     rcx, [rsp + 144]
    test    rcx, rcx
    jz      .seq_ok
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rbx + CTX_MAX_SEQ], rax
.seq_ok:
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4

    ; Validate TP=2 divisibility constraints when g_dual_mode == 2
    cmp     dword [rel g_dual_mode], 2
    jne     .dims_pp
    test    qword [rbx + CTX_N_HEADS], 1
    jnz     .err5
    test    qword [rbx + CTX_N_KV_HEADS], 1
    jnz     .err5
    mov     rax, [rbx + CTX_Q_DIM]
    shr     rax, 1
    test    eax, 255
    jnz     .err5
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shr     rax, 1
    test    eax, 255
    jnz     .err5

    mov     rax, [rbx + CTX_N_HEADS]
    shr     rax, 1
    mov     [rel dg_n_heads_r], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    shr     rax, 1
    mov     [rel dg_n_kv_heads_r], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shr     rax, 1
    mov     [rel dg_q_dim_r], rax
    mov     rax, [rbx + CTX_KV_DIM]
    shr     rax, 1
    mov     [rel dg_kv_dim_r], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shr     rax, 1
    mov     [rel dg_hidden_r], rax
    jmp     .dims_done

.dims_pp:
    mov     rax, [rbx + CTX_N_HEADS]
    mov     [rel dg_n_heads_r], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    mov     [rel dg_n_kv_heads_r], rax
    mov     rax, [rbx + CTX_Q_DIM]
    mov     [rel dg_q_dim_r], rax
    mov     rax, [rbx + CTX_KV_DIM]
    mov     [rel dg_kv_dim_r], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     [rel dg_hidden_r], rax

.dims_done:
    mov     rax, [rel dg_q_dim_r]
    add     rax, [rel dg_kv_dim_r]
    add     rax, [rel dg_kv_dim_r]
    mov     [rel dg_qkv_dim_r], rax

    ; Allocate CPU prompt/gen/RoPE arena
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi*8 + 4096]
    mov     [rbx + CTX_ARENA_SIZE], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .err6
    mov     [rbx + CTX_ARENA_BASE], rax
    mov     [rbx + CTX_BUF_PROMPT], rax
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rax, [rax + rcx*4]
    mov     [rbx + CTX_BUF_GEN], rax
    lea     rax, [rax + rcx*4 + 63]
    and     rax, -64
    mov     [rbx + CTX_BUF_INV_FREQ], rax
    lea     rcx, [rax + 1024]
    mov     [rbx + CTX_BUF_COS], rcx
    lea     rcx, [rax + 2048]
    mov     [rbx + CTX_BUF_SIN], rcx

    ; Scalar constants
    vmovss  xmm1, [rel dg_f_one]
    mov     rax, [rbx + CTX_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rel dg_inv_dim], xmm2

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rel dg_inv_hdim], xmm2
    vsqrtss xmm0, xmm0, xmm0
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rel dg_att_scale], xmm2

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rel dg_gqa_group], eax
    mov     ecx, 2
    test    eax, 1
    jz      .pair_ok
    dec     ecx
.pair_ok:
    mov     [rel dg_gqa_pair], ecx
    mov     ecx, eax
    lea     eax, [rcx + 65535]
    xor     edx, edx
    div     ecx
    mov     [rel dg_gqa_recip], eax

    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    cmp     dword [rel kv_fp16], 0
    je      .kvs_ok
    shr     rax, 1
.kvs_ok:
    mov     [rel dg_kv_head_stride], eax

    ; Embedding & Output quant classes/strides
    mov     edi, [rel gg_emb + gt.type]
    call    dg_quant_class
    mov     [rel dg_emb_qc], eax
    mov     eax, [rel gg_emb + gt.dst_stride]
    mov     [rel dg_emb_stride], eax

    lea     rcx, [rel gg_out]
    cmp     dword [rel gg_tied_embeddings], 0
    je      .out_untied
    lea     rcx, [rel gg_emb]
.out_untied:
    mov     edi, [rcx + gt.type]
    call    dg_quant_class
    mov     [rel dg_out_qc], eax
    mov     eax, [rcx + gt.dst_stride]
    mov     [rel dg_out_stride], eax

    ; 2. Initialize selected GPU pair with explicit peer-mapping validation!
    mov     edi, [rsp + 240]
    call    gpu_init
    test    rax, rax
    js      .err_gpu0
    mov     edi, [rsp + 248]
    call    gpu_init_peer
    test    rax, rax
    js      .err_gpu1

    ; Zero both DG structs and wire cross-pointers + layer/vocab partitions
    lea     rdi, [rel g_dg]
    mov     rcx, DG_SIZE * 2
    xor     eax, eax
    rep     stosb

    lea     r8, [rel g_dg]
    lea     r9, [rel g_dg + DG_SIZE]
    mov     dword [r8 + DG_RANK], 0
    mov     dword [r9 + DG_RANK], 1
    mov     [r8 + DG_PEER_PTR], r9
    mov     [r9 + DG_PEER_PTR], r8
    lea     rax, [rel dg_bp_patches]
    mov     [r8 + DG_PATCH_ARR], rax
    add     rax, MAX_BP_PATCHES * dbp_patch_size
    mov     [r9 + DG_PATCH_ARR], rax

    ; Compute layer/vocab partition per GPU
    cmp     dword [rel g_dual_mode], 2
    je      .part_tp2
    ; PP=2: GPU 0 gets [0 .. N/2), GPU 1 gets [N/2 .. N) + full LM head
    mov     eax, [rbx + CTX_N_LAYERS]
    mov     ecx, eax
    shr     ecx, 1
    mov     dword [r8 + DG_LAYER_START], 0
    mov     [r8 + DG_LAYER_END], ecx
    mov     [r9 + DG_LAYER_START], ecx
    mov     [r9 + DG_LAYER_END], eax
    mov     dword [r8 + DG_HAS_LM_HEAD], 0
    mov     dword [r9 + DG_HAS_LM_HEAD], 1
    mov     dword [r9 + DG_VOCAB_START], 0
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [r9 + DG_VOCAB_COUNT], eax
    jmp     .part_done

.part_tp2:
    ; TP=2: BOTH GPUs get [0 .. N); LM head sharded 50/50 (or full on GPU 0 if sampling)
    mov     eax, [rbx + CTX_N_LAYERS]
    mov     dword [r8 + DG_LAYER_START], 0
    mov     [r8 + DG_LAYER_END], eax
    mov     dword [r9 + DG_LAYER_START], 0
    mov     [r9 + DG_LAYER_END], eax
    cmp     dword [rel sample_temp], 0
    jne     .tp2_lm_g0
    mov     dword [r8 + DG_HAS_LM_HEAD], 1
    mov     dword [r9 + DG_HAS_LM_HEAD], 1
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     ecx, eax
    shr     ecx, 1
    and     ecx, -256                   ; V0 multiple of 256
    sub     eax, ecx                    ; V1 = V - V0
    mov     dword [r8 + DG_VOCAB_START], 0
    mov     [r8 + DG_VOCAB_COUNT], ecx
    mov     [r9 + DG_VOCAB_START], ecx
    mov     [r9 + DG_VOCAB_COUNT], eax
    jmp     .part_done
.tp2_lm_g0:
    mov     dword [r8 + DG_HAS_LM_HEAD], 1
    mov     dword [r9 + DG_HAS_LM_HEAD], 0
    mov     dword [r8 + DG_VOCAB_START], 0
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [r8 + DG_VOCAB_COUNT], eax

.part_done:
    ; Allocate ONE shared 16 MiB WC sysmem staging buffer (mapped to BOTH GPUs!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, STAGE_CHUNK_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rsp + 192], rax

    ; Allocate shared sampling buffers if sample_temp != 0 (mapped to BOTH GPUs!)
    cmp     dword [rel sample_temp], 0
    je      .dg_sample_buf_ok
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    lea     r12, [rcx + 1023]
    and     r12, -1024
    mov     rdi, r12
    shr     rdi, 3
    lea     rdi, [rdi + r12*4]
    mov     esi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rel sample_scores], rax
    lea     rax, [rax + r12*4]
    mov     [rel sample_masks], rax
.dg_sample_buf_ok:

    ; Precompute CPU RoPE cos/sin table once (uploaded to both GPUs)
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs
    mov     r12, [rbx + CTX_HEAD_DIM]
    shr     r12, 1
    mov     r13, [rbx + CTX_MAX_SEQ]
    imul    r13, r12
    shl     r13, 2                      ; table_bytes
    mov     [rsp + 216], r13
    lea     rdi, [r13 * 2]
    call    sys_mmap_anon
    test    rax, rax
    js      .err6
    mov     [rsp + 224], rax
    mov     r14, rax                    ; cos_base
    lea     r15, [r14 + r13]            ; sin_base
    xor     r12d, r12d
.rope_lp:
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jae     .rope_cpu_done
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     rax, r12
    imul    rax, rcx
    shl     rax, 2
    lea     rdi, [r14 + rax]
    lea     rsi, [r15 + rax]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     r8, r12
    call    compute_rope_cs
    inc     r12
    jmp     .rope_lp
.rope_cpu_done:

    ; ========================================================================
    ; PHASE A: Allocate ALL VRAM/Peer/Sysmem buffers & upload sharded weights
    ;          for GPU 0 (r=0) and GPU 1 (r=1)!
    ; ========================================================================
    mov     qword [rsp + 152], 0
.phase_a_gpu:
    mov     r12, [rsp + 152]            ; rank r = 0 or 1
    cmp     r12, 2
    jae     .phase_a_done

    mov     edi, r12d
    call    gpu_set_active
    imul    rbp, r12, DG_SIZE
    lea     rax, [rel g_dg]
    add     rbp, rax                    ; rbp = &g_dg[r]
    mov     rax, [rsp + 192]
    mov     [rbp + DG_STAGE_VA], rax

    ; A1. Upload SM70 SASS kernels to GPU r
    lea     rdi, [rel sass_kernels_end]
    lea     rax, [rel sass_kernels_start]
    sub     rdi, rax
    add     rdi, BATCH_PREFETCH_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_CODE], rax
    mov     rdi, rax
    lea     rsi, [rel sass_kernels_start]
    lea     rdx, [rel sass_kernels_end]
    sub     rdx, rsi
    mov     rcx, [rbp + DG_STAGE_VA]
    call    dg_dma_upload
    test    rax, rax
    js      .err_wait_rope

    ; A2. Upload RoPE cos/sin table to GPU r
    mov     rdi, [rsp + 216]
    shl     rdi, 1
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_ROPE_COS], rax
    mov     rcx, [rsp + 216]
    lea     rdx, [rax + rcx]
    mov     [rbp + DG_VRAM_ROPE_SIN], rdx
    mov     rdi, rax
    mov     rsi, [rsp + 224]
    shl     rcx, 1
    mov     rdx, rcx
    mov     rcx, [rbp + DG_STAGE_VA]
    call    dg_dma_upload
    test    rax, rax
    js      .err_wait_rope

    ; A3. Compute exact VRAM weight bytes needed on GPU r
    xor     r13, r13                    ; total_w_bytes
    ; Embed needed on GPU 0 (PP=2) or BOTH (TP=2)
    cmp     dword [rel g_dual_mode], 2
    je      .sz_add_emb
    test    r12, r12
    jnz     .sz_skip_emb
.sz_add_emb:
    add     r13, [rel gg_emb + gt.bytes]
    DALIGN64 r13
.sz_skip_emb:
    ; Layers [DG_LAYER_START .. DG_LAYER_END)
    mov     r14d, [rbp + DG_LAYER_START]
.sz_layer_lp:
    cmp     r14d, [rbp + DG_LAYER_END]
    jae     .sz_layers_done
    imul    r15, r14, GG_LAYER_SLOTS * gt_size
    lea     rax, [rel gg_layer_tensors]
    add     r15, rax
    xor     ecx, ecx
.sz_slot_lp:
    cmp     ecx, GG_LAYER_SLOTS
    jae     .sz_layer_next
    imul    rax, rcx, gt_size
    cmp     dword [r15 + rax + gt.rank], 0
    je      .sz_slot_next
    mov     rdx, [r15 + rax + gt.bytes]
    cmp     dword [rel g_dual_mode], 2
    jne     .sz_slot_add
    ; In TP=2, Q/K/V/O/GATE/UP/DOWN & biases are halved!
    cmp     ecx, GG_Q
    jb      .sz_slot_add
    shr     rdx, 1
.sz_slot_add:
    add     r13, rdx
    DALIGN64 r13
.sz_slot_next:
    inc     ecx
    jmp     .sz_slot_lp
.sz_layer_next:
    inc     r14d
    jmp     .sz_layer_lp
.sz_layers_done:
    ; Final norm + LM head if DG_HAS_LM_HEAD != 0
    cmp     dword [rbp + DG_HAS_LM_HEAD], 0
    je      .sz_alloc_w
    add     r13, [rel gg_fn + gt.bytes]
    DALIGN64 r13
    ; LM head bytes = DG_VOCAB_COUNT * dg_out_stride (unless tied & already uploaded full emb!)
    cmp     dword [rel gg_tied_embeddings], 0
    je      .sz_untied_cls
    ; If PP=2, GPU 1 didn't upload emb -> needs cls! If TP=2, GPU 0/1 already have full emb -> reuse offset!
    cmp     dword [rel g_dual_mode], 2
    je      .sz_alloc_w
.sz_untied_cls:
    mov     eax, [rbp + DG_VOCAB_COUNT]
    mov     ecx, [rel dg_out_stride]
    imul    rax, rcx
    add     r13, rax
    DALIGN64 r13

.sz_alloc_w:
    add     r13, 65536
    mov     rdi, r13
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_WEIGHTS], rax
    mov     r13, rax                    ; cur_w_va

    ; A4. Upload embed (if GPU 0 or TP=2)
    cmp     dword [rel g_dual_mode], 2
    je      .up_emb
    test    r12, r12
    jnz     .up_layers
.up_emb:
    mov     [rbp + DG_VRAM_EMB], r13
    lea     rdi, [rel gg_emb]
    mov     rsi, r13
    mov     rdx, [rbp + DG_STAGE_VA]
    xor     ecx, ecx
    mov     r8, [rel gg_emb + gt.rows]
    xor     r9d, r9d
    call    gg_upload_slice
    test    rax, rax
    js      .err_wait_rope
    add     r13, rax
    DALIGN64 r13

    ; A5. Upload layers [DG_LAYER_START .. DG_LAYER_END) with contiguous Q|K|V & Gate|Up!
.up_layers:
    mov     r14d, [rbp + DG_LAYER_START]
.up_layer_lp:
    cmp     r14d, [rbp + DG_LAYER_END]
    jae     .up_layers_done

    ; r15 = &gg_layer_tensors[l][0], [rsp+232] = &dg_layer_va[r][l][0]
    imul    r15, r14, GG_LAYER_SLOTS * gt_size
    lea     rax, [rel gg_layer_tensors]
    add     r15, rax
    mov     rax, r12
    imul    rax, GG_MAX_LAYERS * GG_LAYER_SLOTS
    imul    rcx, r14, GG_LAYER_SLOTS
    add     rax, rcx
    lea     rdx, [rel dg_layer_va]
    lea     rdx, [rdx + rax*8]
    mov     [rsp + 232], rdx

%macro UP_TENSOR_1D 2
    ; %1 = slot, %2 = shard_if_tp2 (0=full norm, 1=shard bias)
    lea     rdi, [r15 + (%1)*gt_size]
    cmp     dword [rdi + gt.rank], 0
    je      %%skip
    DALIGN64 r13
    mov     rax, [rsp + 232]
    mov     [rax + (%1)*8], r13
    mov     rsi, r13
    mov     rdx, [rbp + DG_STAGE_VA]
    xor     ecx, ecx
    mov     r8, [rdi + gt.cols]
    %if %2
        cmp     dword [rel g_dual_mode], 2
        jne     %%full
        shr     r8, 1
        test    r12, r12
        jz      %%full
        mov     rcx, r8
    %%full:
    %endif
    xor     r9d, r9d
    call    gg_upload_slice
    test    rax, rax
    js      .err_wait_rope
    add     r13, rax
%%skip:
%endmacro

%macro UP_TENSOR_MAT 3
    ; %1 = slot, %2 = shard_kind (0=col_par, 1=row_par), %3 = align_before (1 or 0)
    lea     rdi, [r15 + (%1)*gt_size]
    %if %3
        DALIGN64 r13
    %endif
    mov     rax, [rsp + 232]
    mov     [rax + (%1)*8], r13
    mov     rsi, r13
    mov     rdx, [rbp + DG_STAGE_VA]
    xor     ecx, ecx                    ; row_start
    mov     r8, [rdi + gt.rows]         ; row_count
    xor     r9d, r9d                    ; flags
    cmp     dword [rel g_dual_mode], 2
    jne     %%chk_reord
    %if %2 == 0
        shr     r8, 1                   ; col-parallel: M/2 rows!
        test    r12, r12
        jz      %%chk_reord
        mov     rcx, r8
    %else
        lea     r9d, [r12d + 1]         ; row-parallel: k_mode = 1 (GPU 0) or 2 (GPU 1)
    %endif
%%chk_reord:
    %if (%1 == GG_Q) || (%1 == GG_K)
        cmp     qword [rel gg_arch], 1
        jne     %%do_up
        or      r9d, 4                  ; Llama Q/K row reorder!
    %endif
%%do_up:
    call    gg_upload_slice
    test    rax, rax
    js      .err_wait_rope
    add     r13, rax
%endmacro

    UP_TENSOR_1D GG_IN,    0
    UP_TENSOR_1D GG_QN,    0
    UP_TENSOR_1D GG_KN,    0
    UP_TENSOR_1D GG_POST,  0
    ; Upload W_q, W_k, W_v CONTIGUOUSLY (align before W_q only!) so fused QKV works!
    UP_TENSOR_MAT GG_Q,    0, 1
    UP_TENSOR_MAT GG_K,    0, 0
    UP_TENSOR_MAT GG_V,    0, 0
    UP_TENSOR_MAT GG_O,    1, 1
    ; Upload W_gate, W_up CONTIGUOUSLY (align before W_gate only!) so fused Gate+Up works!
    UP_TENSOR_MAT GG_GATE, 0, 1
    UP_TENSOR_MAT GG_UP,   0, 0
    UP_TENSOR_MAT GG_DOWN, 1, 1
    UP_TENSOR_1D GG_QBIAS, 1
    UP_TENSOR_1D GG_KBIAS, 1
    UP_TENSOR_1D GG_VBIAS, 1

    inc     r14d
    jmp     .up_layer_lp
.up_layers_done:

    ; A6. Upload Final Norm & LM Head if DG_HAS_LM_HEAD != 0
    cmp     dword [rbp + DG_HAS_LM_HEAD], 0
    je      .up_weights_done
    DALIGN64 r13
    mov     [rbp + DG_VRAM_FNORM], r13
    lea     rdi, [rel gg_fn]
    mov     rsi, r13
    mov     rdx, [rbp + DG_STAGE_VA]
    xor     ecx, ecx
    mov     r8, [rel gg_fn + gt.cols]
    xor     r9d, r9d
    call    gg_upload_slice
    test    rax, rax
    js      .err_wait_rope
    add     r13, rax
    DALIGN64 r13

    ; Tied LM head optimization in TP=2: reuse already-uploaded embed + V_start * emb_stride!
    cmp     dword [rel gg_tied_embeddings], 0
    je      .up_cls_real
    cmp     dword [rel g_dual_mode], 2
    jne     .up_cls_real
    mov     eax, [rbp + DG_VOCAB_START]
    mov     ecx, [rel dg_emb_stride]
    imul    rax, rcx
    add     rax, [rbp + DG_VRAM_EMB]
    mov     [rbp + DG_VRAM_CLS], rax
    jmp     .up_weights_done

.up_cls_real:
    mov     [rbp + DG_VRAM_CLS], r13
    lea     rdi, [rel gg_out]
    cmp     dword [rel gg_tied_embeddings], 0
    je      .cls_src_ok
    lea     rdi, [rel gg_emb]
.cls_src_ok:
    mov     rsi, r13
    mov     rdx, [rbp + DG_STAGE_VA]
    mov     ecx, [rbp + DG_VOCAB_START]
    mov     r8d, [rbp + DG_VOCAB_COUNT]
    xor     r9d, r9d
    call    gg_upload_slice
    test    rax, rax
    js      .err_wait_rope
    add     r13, rax

.up_weights_done:
    ; A7. Allocate KV cache on GPU r (only for local layers & local n_kv_heads_r!)
    mov     eax, [rel dg_kv_head_stride]
    imul    rax, [rel dg_n_kv_heads_r]
    mov     [rbp + DG_LAYER_KV_BYTES], rax
    mov     ecx, [rbp + DG_LAYER_END]
    sub     ecx, [rbp + DG_LAYER_START]
    imul    r13, rax, 1
    imul    r13, rcx                    ; total K-cache bytes on GPU r
    DALIGN256 r13
    lea     rdi, [r13 * 2]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_KCACHE], rax
    lea     rcx, [rax + r13]
    mov     [rbp + DG_VRAM_VCACHE], rcx
    mov     rdi, rax
    lea     rsi, [r13 * 2]
    mov     rdx, [rbp + DG_STAGE_VA]
    call    dg_zero_vram
    test    rax, rax
    js      .err_wait_rope

    ; A8. Allocate Peer-Mapped NVLink Sync/X/Part/PX/PPart buffers on GPU r!
    ;     All placed in GPU r's local HBM2 with GPU_ALLOC_PEER (6-link NV6 access!)
    ; Sync (4KB) + Step (4KB) + X + PART_A + PART_B + PX + PPART_A + PPART_B
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    DALIGN256 rax
    mov     r14, rax                    ; vec_bytes
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; 512 * dim * 4
    DALIGN256 rax
    mov     r15, rax                    ; px_bytes

    mov     rdi, 8192
    lea     rax, [r14 * 3]
    add     rdi, rax
    lea     rax, [r15 * 3]
    add     rdi, rax
    add     rdi, 4096
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     r13, rax
    ; Zero entire peer block (critical for sync=0, step=0!)
    push    r13
    mov     rdi, r13
    mov     rsi, 8192
    mov     rdx, [rbp + DG_STAGE_VA]
    call    dg_zero_vram
    pop     r13
    test    rax, rax
    js      .err_wait_rope

    mov     [rbp + DG_SYNC_VA], r13
    add     r13, 4096
    mov     [rbp + DG_STEP_VA], r13
    add     r13, 4096
    mov     [rbp + DG_VA_X], r13
    add     r13, r14
    mov     [rbp + DG_VA_PART_A], r13
    add     r13, r14
    mov     [rbp + DG_VA_PART_B], r13
    add     r13, r14
    mov     [rbp + DG_VA_PX], r13
    add     r13, r15
    mov     [rbp + DG_VA_PPART_A], r13
    add     r13, r15
    mov     [rbp + DG_VA_PPART_B], r13

    ; A9. Allocate local decode activation buffers (XB, Q, K, V, ATT_OUT, GATE, UP, LOGITS, ARGMAX_SCR)
    mov     rdi, [rbx + CTX_DIM]
    add     rdi, [rel dg_qkv_dim_r]
    add     rdi, [rel dg_q_dim_r]
    add     rdi, [rel dg_hidden_r]
    add     rdi, [rel dg_hidden_r]
    mov     eax, [rbp + DG_VOCAB_COUNT]
    add     rdi, rax
    lea     rdi, [rdi*4 + 12288]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_ACTS], rax
    mov     r13, rax
    mov     [rbp + DG_VA_XB], r13
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    ; Q, K, V MUST be strictly contiguous (no padding between Q, K, V!) for fused QKV!
    mov     [rbp + DG_VA_Q], r13
    mov     rax, [rel dg_q_dim_r]
    shl     rax, 2
    add     r13, rax
    mov     [rbp + DG_VA_K], r13
    mov     rax, [rel dg_kv_dim_r]
    shl     rax, 2
    add     r13, rax
    mov     [rbp + DG_VA_V], r13
    mov     rax, [rel dg_kv_dim_r]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_ATT_OUT], r13
    mov     rax, [rel dg_q_dim_r]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_GATE], r13
    mov     rax, [rel dg_hidden_r]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_UP], r13
    mov     rax, [rel dg_hidden_r]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_LOGITS], r13
    mov     eax, [rbp + DG_VOCAB_COUNT]
    shl     rax, 2
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_ARGMAX_SCR], r13
    add     r13, 4096
    mov     [rbp + DG_VA_VRAM_STATE], r13

    ; A10. Allocate local prefill scratch (PQKV, PGU, PX_Q8, PX_SC, PACKED_F16)
    ; r14 = max(dim, q_dim_r, hidden_r)
    mov     r14, [rbx + CTX_DIM]
    cmp     r14, [rel dg_q_dim_r]
    cmovb   r14, [rel dg_q_dim_r]
    cmp     r14, [rel dg_hidden_r]
    cmovb   r14, [rel dg_hidden_r]

    mov     r13, [rel dg_qkv_dim_r]
    add     r13, [rel dg_hidden_r]
    add     r13, [rel dg_hidden_r]
    shl     r13, 2
    imul    r13, MAX_PREFILL_CHUNK
    ; + PX_Q8 (r14 * 512) + PX_SC (r14/32 * 4 * 512) + PACKED_F16 (r14 * 2 * 512)
    mov     rax, r14
    imul    rax, 4 * MAX_PREFILL_CHUNK
    add     r13, rax
    add     r13, 8192
    mov     rdi, r13
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_VRAM_PREFILL], rax
    mov     r13, rax
    mov     [rbp + DG_VA_PQKV], r13
    mov     rax, [rel dg_qkv_dim_r]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_PGU], r13
    mov     rax, [rel dg_hidden_r]
    shl     rax, 3
    imul    rax, MAX_PREFILL_CHUNK
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_PX_Q8], r13
    mov     rax, r14
    imul    rax, MAX_PREFILL_CHUNK
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_VA_PX_SC], r13
    mov     rax, r14
    shr     rax, 3
    imul    rax, MAX_PREFILL_CHUNK
    add     r13, rax
    DALIGN256 r13
    mov     [rbp + DG_PACKED_F16], r13

    ; A11. Allocate low-VA CPU-visible sysmem for QMDs, chains, state, pushbufs, prompt_ids!
    imul    r13, [rbx + CTX_N_LAYERS], 16
    add     r13, 16
    mov     [rbp + DG_BP_SLOT_BASE], r13
    imul    r14, [rbx + CTX_N_LAYERS], 20
    add     r14, 16
    lea     rdi, [r13 + r14]            ; total slots
    imul    rdi, 1536                   ; 1024B slot + 2*256B packed chain copies
    add     rdi, 16384                  ; + 16KB state/pb/prompt_ids
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err8
    mov     [rbp + DG_STATE_VA], rax
    ; Zero first 16KB control block
    push    rax
    mov     rdi, rax
    mov     rcx, 16384
    xor     eax, eax
    rep     stosb
    pop     rax
    lea     rcx, [rax + 0x0180]
    mov     [rbp + DG_TAIL_FLAG_VA], rcx
    lea     rcx, [rax + 0x0200]
    mov     [rbp + DG_PB_PREF_VA], rcx
    lea     rcx, [rax + 0x0300]
    mov     [rbp + DG_PB_DEC_VA], rcx
    lea     rcx, [rax + 0x0400]
    mov     [rbp + DG_PB_BP_VA], rcx
    lea     rcx, [rax + 0x0500]
    mov     [rbp + DG_PB_BPL_VA], rcx
    lea     rcx, [rax + 0x1000]
    mov     [rbp + DG_PROMPT_IDS_VA], rcx
    lea     rcx, [rax + 0x4000]
    mov     [rbp + DG_QMDS_VA], rcx
    ; Packed chains right after QMD slots
    lea     rdx, [r13 + r14]
    shl     rdx, 10
    add     rcx, rdx
    mov     [rbp + DG_CHAIN_PREF_VA], rcx
    mov     rdx, r13
    shl     rdx, 8
    add     rcx, rdx
    mov     [rbp + DG_CHAIN_DEC_VA], rcx
    add     rcx, rdx
    mov     [rbp + DG_CHAIN_BP_VA], rcx
    mov     rdx, r14
    shl     rdx, 8
    add     rcx, rdx
    mov     [rbp + DG_CHAIN_BPL_VA], rcx

    inc     qword [rsp + 152]
    jmp     .phase_a_gpu

.phase_a_done:
    ; Free temporary CPU RoPE buffer
    mov     rdi, [rsp + 224]
    mov     rsi, [rsp + 216]
    shl     rsi, 1
    call    sys_munmap

    ; ========================================================================
    ; PHASE B: Bake Decode & Batched-Prefill Chained QMDv02_02 Graphs for
    ;          GPU 0 (r=0) and GPU 1 (r=1)!
    ; ========================================================================
    mov     qword [rsp + 152], 0
.phase_b_gpu:
    mov     r12, [rsp + 152]
    cmp     r12, 2
    jae     .phase_b_done

    imul    rbp, r12, DG_SIZE
    lea     rax, [rel g_dg]
    add     rbp, rax

    ; ========================================================================
    ; B1. DECODE QMD GRAPH FOR GPU r
    ; ========================================================================
    mov     qword [rsp + 168], 0        ; slot = 0

    ; Entry node:
    ; - PP=2 GPU 1: k_nvlink_barrier_only + k_nvlink_copy_f32 (VA_X[0] -> VA_X[1])
    ; - Otherwise (PP=2 GPU 0 or TP=2 both): k_embed_* -> VA_X[r]
    cmp     dword [rel g_dual_mode], 1
    jne     .dec_bake_emb
    test    r12, r12
    jz      .dec_bake_emb

    ; PP=2 GPU 1 entry: wait GPU 0 barrier -> copy VA_X[0] -> VA_X[1]
    mov     rdi, [rsp + 168]
    call    dg_bake_barrier
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_nvlink_copy_f32]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 1023
    shr     rdx, 10
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x160], rax
    mov     rcx, [rbp + DG_PEER_PTR]
    mov     rax, [rcx + DG_VA_X]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x170], eax
    mov     rax, [rbp + DG_STATE_VA]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x180], rax
    inc     qword [rsp + 168]
    jmp     .dec_layers_start

.dec_bake_emb:
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_embed_dequant]
    mov     r8d, 24
    mov     eax, [rel dg_emb_qc]
    cmp     eax, QCLASS_Q4K
    jne     .de_chk6
    lea     rsi, [rel k_embed_q4_k]
    mov     r8d, 32
    jmp     .de_go
.de_chk6:
    cmp     eax, QCLASS_Q6K
    jne     .de_go
    lea     rsi, [rel k_embed_q6_k]
    mov     r8d, 40
.de_go:
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rel dg_emb_stride]
    mov     [rdx + 0x17c], eax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x180], rax
    inc     qword [rsp + 168]

.dec_layers_start:
    mov     eax, [rbp + DG_LAYER_START]
    mov     [rsp + 160], rax
    mov     qword [rsp + 240], 0        ; prev_fused_norm (0=none, 1=in_norm done, 2=fnorm done)

%macro DG_BAKE_NORM 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]
%endmacro

%macro DG_BAKE_NORM_Q8_1 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_q8_1]
    mov     edx, [rbx + CTX_DIM]
    add     edx, 1023
    shr     edx, 10
    mov     rcx, 1024
    mov     r8d, 40
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x180], eax
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x190], rax
    inc     qword [rsp + 168]
%endmacro

%macro DG_BAKE_QUANT_Q8_1 2
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_quant_q8_1_vec]
    mov     rdx, %2
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     rax, %2
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]
%endmacro

.dec_layer_lp:
    mov     r14, [rsp + 160]
    mov     eax, [rbp + DG_LAYER_END]
    cmp     r14d, eax
    jae     .dec_layers_done

    mov     rdi, r14
    call    dg_load_layer_info

    ; Local KV cache pointers (indexed by local layer = l - DG_LAYER_START)
    mov     eax, r14d
    sub     eax, [rbp + DG_LAYER_START]
    imul    rax, [rbp + DG_LAYER_KV_BYTES]
    mov     rcx, [rbp + DG_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 176], rcx
    mov     rcx, [rbp + DG_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 184], rcx

    ; --- Attention Input Norm + QKV ---
    cmp     qword [rbx + CTX_DIM], 1024
    jne     .dec_qkv_gen
    mov     eax, [rel dli_qc_q]
    or      eax, [rel dli_qc_k]
    or      eax, [rel dli_qc_v]
    jnz     .dec_qkv_gen
    ; Fused dim=1024 pure Q8_0 in_norm + QKV!
    mov     r15, [rel dg_qkv_dim_r]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_matvec_q8_0]
    lea     rdx, [r15 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x1200
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_Q]
    mov     [rdx + 0x160], rax
    mov     rax, [rel dli_w_q]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r15d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dli_str_q]
    mov     [rdx + 0x180], eax
    mov     rax, [rel dli_in_norm]
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done

.dec_qkv_gen:
    mov     eax, [rel dli_qc_q]
    or      eax, [rel dli_qc_k]
    or      eax, [rel dli_qc_v]
    jnz     .dq_norm_q81
    DG_BAKE_NORM [rel dli_in_norm]
    jmp     .dq_proj
.dq_norm_q81:
    cmp     qword [rsp + 240], 1
    je      .dq_proj
    DG_BAKE_NORM_Q8_1 [rel dli_in_norm]
.dq_proj:
    mov     eax, [rel dli_qc_q]
    cmp     eax, [rel dli_qc_k]
    jne     .dq_split3
    cmp     eax, [rel dli_qc_v]
    jne     .dq_split2
    ; Fused Q+K+V
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_Q]
    mov     rdx, [rel dli_w_q]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_qkv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done
.dq_split2:
    mov     r8d, [rel dg_q_dim_r]
    add     r8d, [rel dg_kv_dim_r]
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_Q]
    mov     rdx, [rel dli_w_q]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    mov     eax, [rel dli_str_v]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_v]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_V]
    mov     rdx, [rel dli_w_v]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done
.dq_split3:
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_Q]
    mov     rdx, [rel dli_w_q]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_q_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    mov     eax, [rel dli_str_k]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_k]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_K]
    mov     rdx, [rel dli_w_k]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    mov     eax, [rel dli_str_v]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_v]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_V]
    mov     rdx, [rel dli_w_v]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]

.dec_qkv_done:
    ; --- Mega-Fused QK-Norm + RoPE + KV Store + GQA ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_fused_qk_rope_gqa]
    lea     rax, [rel k_fused_qk_rope_gqa_f16]
    cmp     dword [rel kv_fp16], 0
    cmovne  rsi, rax
    cmp     dword [rel gg_has_bias], 0
    je      .dgqa_sel
    lea     rsi, [rel k_fused_qk_rope_gqa_bias]
    lea     rax, [rel k_fused_qk_rope_gqa_bias_f16]
    cmp     dword [rel kv_fp16], 0
    cmovne  rsi, rax
.dgqa_sel:
    mov     rdx, [rel dg_n_heads_r]
    mov     rcx, 512
    mov     r8d, 48
    mov     r9d, 0x2800
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_ATT_OUT]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_Q]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_K]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + DG_VA_V]
    mov     [rdx + 0x178], rax
    mov     rax, [rel dli_q_norm]
    mov     [rdx + 0x180], rax
    mov     rax, [rel dli_k_norm]
    mov     [rdx + 0x188], rax
    mov     rax, [rsp + 176]
    mov     [rdx + 0x190], rax
    mov     rax, [rsp + 184]
    mov     [rdx + 0x198], rax
    mov     rax, [rbp + DG_VRAM_ROPE_COS]
    mov     [rdx + 0x1a0], rax
    mov     rax, [rbp + DG_VRAM_ROPE_SIN]
    mov     [rdx + 0x1a8], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x1b0], rax
    mov     eax, [rel dg_kv_head_stride]
    mov     [rdx + 0x1b8], eax
    mov     eax, [rel dg_gqa_recip]
    mov     [rdx + 0x1bc], eax
    mov     eax, [rel dg_att_scale]
    mov     [rdx + 0x1c0], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1c4], eax
    mov     eax, [rel dg_inv_hdim]
    mov     [rdx + 0x1c8], eax
    mov     eax, [rel dg_gqa_group]
    mov     [rdx + 0x1cc], eax
    mov     eax, [rel gg_has_norm]
    mov     [rdx + 0x1d0], eax
    mov     rax, [rel dli_q_bias]
    mov     [rdx + 0x1d8], rax
    mov     rax, [rel dli_k_bias]
    mov     [rdx + 0x1e0], rax
    mov     rax, [rel dli_v_bias]
    mov     [rdx + 0x1e8], rax
    ; Fused 8-lane sub-warp Q8_1 quantization inside k_fused_qk_rope_gqa (eliminates 36 QMDs/GPU)
    mov     qword [rdx + 0x1f0], 0
    mov     qword [rdx + 0x1f8], 0
    cmp     dword [rel dli_qc_o], 0
    je      .dgqa_fp32
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x1f0], rax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x1f8], rax
.dgqa_fp32:
    inc     qword [rsp + 168]

    ; --- O-proj (+ TP=2 NVLink AllReduce!) ---
.do_mv:
    mov     eax, [rel dli_str_o]
    mov     [rel darg_stride], eax
    mov     eax, [rel dli_qc_o]
    mov     [rel darg_qc], eax
    mov     rsi, [rbp + DG_VA_X]
    mov     dword [rel darg_add], 1
    cmp     dword [rel g_dual_mode], 2
    jne     .do_call
    mov     rsi, [rbp + DG_VA_PART_A]
    mov     dword [rel darg_add], 0
.do_call:
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_o]
    mov     rcx, [rbp + DG_VA_ATT_OUT]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rel dg_q_dim_r]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]

    cmp     dword [rel g_dual_mode], 2
    jne     .dec_ffn
    cmp     qword [rbx + CTX_DIM], 4096
    ja      .ar_a_plain
    mov     eax, [rel dli_qc_gate]
    or      eax, [rel dli_qc_up]
    jz      .ar_a_plain
    mov     rdi, [rsp + 168]
    mov     rsi, DG_VA_PART_A
    mov     rdx, [rel dli_post_norm]
    call    dg_bake_allreduce_rmsnorm_q8_1
    inc     qword [rsp + 168]
    jmp     .df_disp                    ; post_norm + Q8_1 already done!
.ar_a_plain:
    mov     rdi, [rsp + 168]
    mov     rsi, DG_VA_PART_A
    call    dg_bake_allreduce_dec
    inc     qword [rsp + 168]

    ; --- FFN Post-Norm + Gate/Up/SwiGLU ---
.dec_ffn:
    cmp     qword [rbx + CTX_DIM], 1024
    jne     .df_gen
    mov     eax, [rel dli_qc_gate]
    or      eax, [rel dli_qc_up]
    jnz     .df_gen
    ; Triple-fused dim=1024 Q8_0 post_norm + Gate+Up + SwiGLU!
    mov     r15, [rel dg_hidden_r]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_matvec_swiglu_q8_0]
    lea     rdx, [r15 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x1200
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel dli_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r15d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dli_str_gate]
    mov     [rdx + 0x180], eax
    mov     rax, [rel dli_w_up]
    mov     [rdx + 0x188], rax
    mov     rax, [rel dli_post_norm]
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rel dg_inv_dim]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]
    jmp     .df_down

.df_gen:
    mov     eax, [rel dli_qc_gate]
    or      eax, [rel dli_qc_up]
    jnz     .df_norm_q81
    DG_BAKE_NORM [rel dli_post_norm]
    jmp     .df_disp
.df_norm_q81:
    DG_BAKE_NORM_Q8_1 [rel dli_post_norm]
.df_disp:
    mov     eax, [rel dli_qc_gate]
    cmp     eax, [rel dli_qc_up]
    jne     .df_split
    test    eax, eax
    jz      .df_q8
    cmp     eax, QCLASS_Q4K
    jne     .df_split
    ; Fused Q4_K Gate+Up+SwiGLU!
    mov     r15, [rel dg_hidden_r]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_swiglu_q4_k_q8_1]
    lea     rdx, [r15 + 7]
    shr     rdx, 3
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel dli_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r15d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dli_str_gate]
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 0
    mov     rax, [rel dli_w_up]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + DG_VA_PX_SC]
    mov     [rdx + 0x190], rax
    inc     qword [rsp + 168]
    jmp     .df_down

.df_q8:
    mov     r15, [rel dg_hidden_r]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_swiglu_q8_0]
    lea     rax, [rel k_swiglu_128]
    test    qword [rbx + CTX_DIM], 128
    cmovnz  rsi, rax
    lea     rdx, [r15 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x1200
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel dli_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_XB]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r15d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel dli_str_gate]
    mov     [rdx + 0x180], eax
    mov     rax, [rel dli_w_up]
    mov     [rdx + 0x188], rax
    inc     qword [rsp + 168]
    jmp     .df_down

.df_split:
    mov     eax, [rel dli_str_gate]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_gate]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_GATE]
    mov     rdx, [rel dli_w_gate]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_hidden_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    mov     eax, [rel dli_str_up]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dli_qc_up]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_UP]
    mov     rdx, [rel dli_w_up]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rel dg_hidden_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_vec]
    mov     rdx, [rel dg_hidden_r]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_UP]
    mov     [rdx + 0x168], rax
    mov     eax, [rel dg_hidden_r]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    ; --- Down-proj (+ TP=2 NVLink AllReduce!) ---
.df_down:
    cmp     dword [rel dli_qc_down], 0
    je      .dd_mv
    DG_BAKE_QUANT_Q8_1 [rbp + DG_VA_GATE], [rel dg_hidden_r]
.dd_mv:
    mov     eax, [rel dli_str_down]
    mov     [rel darg_stride], eax
    mov     eax, [rel dli_qc_down]
    mov     [rel darg_qc], eax
    mov     rsi, [rbp + DG_VA_X]
    mov     dword [rel darg_add], 1
    cmp     dword [rel g_dual_mode], 2
    jne     .dd_call
    mov     rsi, [rbp + DG_VA_PART_B]
    mov     dword [rel darg_add], 0
.dd_call:
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_down]
    mov     rcx, [rbp + DG_VA_GATE]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rel dg_hidden_r]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]

    mov     qword [rsp + 240], 0
    cmp     dword [rel g_dual_mode], 2
    jne     .dec_layer_next
    cmp     qword [rbx + CTX_DIM], 4096
    ja      .ar_b_plain
    ; Check if next layer l+1 exists and uses Q8_1 in_norm
    mov     rax, r14
    inc     rax
    cmp     eax, [rbp + DG_LAYER_END]
    jae     .ar_b_chk_fnorm
    ; Check gg_layer_tensors[l+1][GG_Q/K/V].type != Q8_0
    imul    rcx, rax, GG_LAYER_SLOTS * gt_size
    lea     rdx, [rel gg_layer_tensors]
    add     rcx, rdx
    mov     edi, [rcx + GG_Q*gt_size + gt.type]
    call    dg_quant_class
    mov     r8d, eax
    mov     rax, r14
    inc     rax
    imul    rcx, rax, GG_LAYER_SLOTS * gt_size
    lea     rdx, [rel gg_layer_tensors]
    add     rcx, rdx
    mov     edi, [rcx + GG_K*gt_size + gt.type]
    call    dg_quant_class
    or      r8d, eax
    mov     rax, r14
    inc     rax
    imul    rcx, rax, GG_LAYER_SLOTS * gt_size
    lea     rdx, [rel gg_layer_tensors]
    add     rcx, rdx
    mov     edi, [rcx + GG_V*gt_size + gt.type]
    call    dg_quant_class
    or      r8d, eax
    jz      .ar_b_plain
    ; Fetch dg_layer_va[r][l+1][GG_IN]
    mov     eax, [rbp + DG_RANK]
    imul    rax, GG_MAX_LAYERS * GG_LAYER_SLOTS
    mov     rcx, r14
    inc     rcx
    imul    rcx, GG_LAYER_SLOTS
    add     rax, rcx
    lea     rdx, [rel dg_layer_va]
    mov     rdx, [rdx + rax*8 + GG_IN*8]
    mov     rdi, [rsp + 168]
    mov     rsi, DG_VA_PART_B
    call    dg_bake_allreduce_rmsnorm_q8_1
    inc     qword [rsp + 168]
    mov     qword [rsp + 240], 1        ; next layer in_norm already done!
    jmp     .dec_layer_next
.ar_b_chk_fnorm:
    cmp     dword [rbp + DG_HAS_LM_HEAD], 0
    je      .ar_b_plain
    cmp     dword [rel dg_out_qc], 0
    je      .ar_b_plain
    mov     rdi, [rsp + 168]
    mov     rsi, DG_VA_PART_B
    mov     rdx, [rbp + DG_VRAM_FNORM]
    call    dg_bake_allreduce_rmsnorm_q8_1
    inc     qword [rsp + 168]
    mov     qword [rsp + 240], 2        ; final norm already done!
    jmp     .dec_layer_next
.ar_b_plain:
    mov     rdi, [rsp + 168]
    mov     rsi, DG_VA_PART_B
    call    dg_bake_allreduce_dec
    inc     qword [rsp + 168]

.dec_layer_next:
    inc     qword [rsp + 160]
    jmp     .dec_layer_lp

.dec_layers_done:
    ; PP=2 GPU 0 exit: emit NVLink barrier so GPU 1 wakes up!
    cmp     dword [rel g_dual_mode], 1
    jne     .dec_pref_mark
    test    r12, r12
    jnz     .dec_pref_mark
    mov     rdi, [rsp + 168]
    call    dg_bake_barrier
    inc     qword [rsp + 168]

.dec_pref_mark:
    mov     eax, [rsp + 168]
    mov     [rbp + DG_NUM_QMDS_PREF], eax

    ; Optional LM head + Argmax/Sampling (when DG_HAS_LM_HEAD != 0)
    cmp     dword [rbp + DG_HAS_LM_HEAD], 0
    je      .dec_no_lm

    cmp     dword [rel dg_out_qc], 0
    jne     .dlm_fn_q81
    DG_BAKE_NORM [rbp + DG_VRAM_FNORM]
    jmp     .dlm_proj
.dlm_fn_q81:
    cmp     qword [rsp + 240], 2
    je      .dlm_proj
    DG_BAKE_NORM_Q8_1 [rbp + DG_VRAM_FNORM]
.dlm_proj:
    mov     eax, [rel dg_out_stride]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dg_out_qc]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_LOGITS]
    mov     rdx, [rbp + DG_VRAM_CLS]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rbp + DG_VOCAB_COUNT]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_ARGMAX_SCR]
    mov     [rdx + 0x168], rax
    mov     eax, [rbp + DG_VOCAB_COUNT]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    ; Selection tail: k_argmax_p2 (greedy) or k_sample_candidates (sampling)
    mov     rdi, [rsp + 168]
    call    dg_bake_select_tail
    inc     qword [rsp + 168]

.dec_no_lm:
    mov     eax, [rsp + 168]
    mov     [rbp + DG_NUM_QMDS_DEC], eax

    ; ========================================================================
    ; B2. BATCHED VOLTA HMMA.884 PREFILL QMD GRAPH FOR GPU r
    ; ========================================================================
    mov     rax, [rbp + DG_BP_SLOT_BASE]
    mov     [rsp + 168], rax
    mov     dword [rbp + DG_BP_PATCH_CNT], 0

    ; Entry node: PP=2 GPU 1 -> barrier + copy_batch; else -> k_embed_batch*
    cmp     dword [rel g_dual_mode], 1
    jne     .bp_bake_emb
    test    r12, r12
    jz      .bp_bake_emb

    mov     rdi, [rsp + 168]
    call    dg_bake_barrier
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_nvlink_copy_batch_f32]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_PX]
    mov     [rdx + 0x160], rax
    mov     rcx, [rbp + DG_PEER_PTR]
    mov     rax, [rcx + DG_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x180], rax
    inc     qword [rsp + 168]
    jmp     .bp_layers_start

.bp_bake_emb:
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_embed_batch]
    mov     r8d, 24
    mov     eax, [rel dg_emb_qc]
    cmp     eax, QCLASS_Q4K
    jne     .bpe_chk6
    lea     rsi, [rel k_embed_batch_q4_k]
    mov     r8d, 32
    jmp     .bpe_go
.bpe_chk6:
    cmp     eax, QCLASS_Q6K
    jne     .bpe_go
    lea     rsi, [rel k_embed_batch_q6_k]
    mov     r8d, 40
.bpe_go:
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_PROMPT_IDS_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rel dg_emb_stride]
    mov     [rdx + 0x17c], eax
    mov     rax, [rbp + DG_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x188], rax
    mov     rdi, [rsp + 168]
    sub     rdi, [rbp + DG_BP_SLOT_BASE]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    dg_record_patch
    inc     qword [rsp + 168]

.bp_layers_start:
    mov     eax, [rbp + DG_LAYER_START]
    mov     [rsp + 160], rax
.bp_layer_lp:
    mov     r14, [rsp + 160]
    mov     eax, [rbp + DG_LAYER_END]
    cmp     r14d, eax
    jae     .bp_layers_done

    mov     rdi, r14
    call    dg_load_layer_info

    mov     eax, r14d
    sub     eax, [rbp + DG_LAYER_START]
    imul    rax, [rbp + DG_LAYER_KV_BYTES]
    mov     rcx, [rbp + DG_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 176], rcx
    mov     rcx, [rbp + DG_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 184], rcx

    ; 1. RMSNorm -> row-major FP16
    mov     rdi, [rsp + 168]
    mov     rsi, [rel dli_in_norm]
    call    dg_bake_bp_rmsnorm_f16
    inc     qword [rsp + 168]

    ; 2. QKV HMMA GEMM(s) -> PQKV [B, qkv_dim_r]
    mov     r15d, [rel dg_qkv_dim_r]
    mov     eax, [rel dli_qc_q]
    cmp     eax, [rel dli_qc_k]
    jne     .bpq_split3
    cmp     eax, [rel dli_qc_v]
    jne     .bpq_split2
    ; Fused QKV
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_PQKV]
    mov     rdx, [rel dli_w_q]
    mov     r8d, r15d
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]
    jmp     .bpq_done

.bpq_split2:
    mov     r8d, [rel dg_q_dim_r]
    add     r8d, [rel dg_kv_dim_r]
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_PQKV]
    mov     rdx, [rel dli_w_q]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    mov     rsi, [rel dg_q_dim_r]
    add     rsi, [rel dg_kv_dim_r]
    shl     rsi, 2
    add     rsi, [rbp + DG_VA_PQKV]
    mov     eax, [rel dli_str_v]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_v]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_v]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]
    jmp     .bpq_done

.bpq_split3:
    mov     eax, [rel dli_str_q]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_q]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_PQKV]
    mov     rdx, [rel dli_w_q]
    mov     r8d, [rel dg_q_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    mov     rsi, [rel dg_q_dim_r]
    shl     rsi, 2
    add     rsi, [rbp + DG_VA_PQKV]
    mov     eax, [rel dli_str_k]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_k]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_k]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    mov     rsi, [rel dg_q_dim_r]
    add     rsi, [rel dg_kv_dim_r]
    shl     rsi, 2
    add     rsi, [rbp + DG_VA_PQKV]
    mov     eax, [rel dli_str_v]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     [rel darg_ldy], r15d
    mov     eax, [rel dli_qc_v]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_v]
    mov     r8d, [rel dg_kv_dim_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

.bpq_done:
    ; 3. k_qk_norm_rope_kv_batch
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_qk_norm_rope_kv_batch]
    lea     rax, [rel k_qk_norm_rope_kv_batch_f16]
    cmp     dword [rel kv_fp16], 0
    cmovne  rsi, rax
    cmp     dword [rel gg_has_bias], 0
    je      .bqk_sel
    lea     rsi, [rel k_qk_norm_rope_kv_batch_bias]
    lea     rax, [rel k_qk_norm_rope_kv_batch_bias_f16]
    cmp     dword [rel kv_fp16], 0
    cmovne  rsi, rax
.bqk_sel:
    mov     rdx, [rel dg_n_heads_r]
    add     rdx, [rel dg_n_kv_heads_r]
    mov     rcx, 32
    mov     r8d, 48
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_PQKV]
    mov     [rdx + 0x160], rax
    mov     rax, [rel dli_q_norm]
    mov     [rdx + 0x168], rax
    mov     rax, [rel dli_k_norm]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 176]
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 184]
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + DG_VRAM_ROPE_COS]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + DG_VRAM_ROPE_SIN]
    mov     [rdx + 0x190], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x198], rax
    mov     [rdx + 0x1a0], r15d
    mov     eax, [rel dg_n_heads_r]
    mov     [rdx + 0x1a4], eax
    mov     eax, [rel dg_n_kv_heads_r]
    mov     [rdx + 0x1a8], eax
    mov     eax, [rel dg_kv_head_stride]
    mov     [rdx + 0x1ac], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1b0], eax
    mov     eax, [rel dg_inv_hdim]
    mov     [rdx + 0x1b4], eax
    mov     eax, [rel gg_has_norm]
    mov     [rdx + 0x1b8], eax
    mov     rax, [rel dli_q_bias]
    mov     [rdx + 0x1c0], rax
    mov     rax, [rel dli_k_bias]
    mov     [rdx + 0x1c8], rax
    mov     rax, [rel dli_v_bias]
    mov     [rdx + 0x1d0], rax
    mov     rdi, [rsp + 168]
    sub     rdi, [rbp + DG_BP_SLOT_BASE]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    dg_record_patch
    inc     qword [rsp + 168]

    ; 4. k_causal_gqa_batch_outf16 -> packed_f16 [B, q_dim_r]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_causal_gqa_batch_outf16]
    lea     rax, [rel k_causal_gqa_batch_f16_outf16]
    cmp     dword [rel kv_fp16], 0
    cmovne  rsi, rax
    mov     eax, [rel dg_n_heads_r]
    xor     edx, edx
    div     dword [rel dg_gqa_pair]
    mov     edx, eax
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x4000
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_PACKED_F16]
    mov     [rdx + 0x160], rax
    mov     qword [rdx + 0x168], 0
    mov     rax, [rbp + DG_VA_PQKV]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 176]
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 184]
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x188], rax
    mov     [rdx + 0x190], r15d
    mov     eax, [rel dg_q_dim_r]
    mov     [rdx + 0x194], eax
    mov     eax, [rel dg_kv_head_stride]
    mov     [rdx + 0x198], eax
    mov     eax, [rel dg_gqa_recip]
    mov     [rdx + 0x19c], eax
    mov     eax, [rel dg_att_scale]
    mov     [rdx + 0x1a0], eax
    mov     eax, [rel dg_gqa_pair]
    mov     [rdx + 0x1a4], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rbp + DG_BP_SLOT_BASE]
    mov     esi, BP_PATCH_GQA_F16
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    dg_record_patch
    inc     qword [rsp + 168]

    ; 5. O-proj HMMA (+ TP=2 batched NVLink AllReduce!)
    mov     eax, [rel dli_str_o]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_ldy], 0
    mov     eax, [rel dli_qc_o]
    mov     [rel darg_qc], eax
    mov     rsi, [rbp + DG_VA_PX]
    mov     dword [rel darg_add], 1
    cmp     dword [rel g_dual_mode], 2
    jne     .bpo_go
    mov     rsi, [rbp + DG_VA_PPART_A]
    mov     dword [rel darg_add], 0
.bpo_go:
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_o]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rel dg_q_dim_r]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    cmp     dword [rel g_dual_mode], 2
    jne     .bp_ffn
    lea     rdi, [rsp + 168]
    mov     rsi, DG_VA_PPART_A
    call    dg_bake_allreduce_batch

    ; 6. FFN Post-Norm + Gate/Up HMMA + SwiGLU_outf16 + Down HMMA (+ TP=2 AllReduce!)
.bp_ffn:
    mov     rdi, [rsp + 168]
    mov     rsi, [rel dli_post_norm]
    call    dg_bake_bp_rmsnorm_f16
    inc     qword [rsp + 168]

    mov     rax, [rel dg_hidden_r]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     rax, [rbp + DG_VA_PGU]
    mov     [rsp + 200], rax            ; PGU_1
    mov     eax, [rel dg_hidden_r]
    mov     [rsp + 208], eax            ; swiglu_ld

    mov     eax, [rel dli_qc_gate]
    cmp     eax, [rel dli_qc_up]
    jne     .bp_sep_gu
    ; Fused Gate+Up [2 * hidden_r] (contiguous in our uploader!)
    mov     [rel darg_qc], eax
    mov     eax, [rel dli_str_gate]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     dword [rel darg_ldy], 0
    mov     rsi, [rbp + DG_VA_PGU]
    mov     r8d, [rel dg_hidden_r]
    lea     rax, [rsi + r8*4]
    mov     [rsp + 200], rax
    add     r8d, r8d
    mov     [rsp + 208], r8d
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_gate]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]
    jmp     .bp_sw

.bp_sep_gu:
    mov     eax, [rel dli_str_gate]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     dword [rel darg_ldy], 0
    mov     eax, [rel dli_qc_gate]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_PGU]
    mov     rdx, [rel dli_w_gate]
    mov     r8d, [rel dg_hidden_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    mov     eax, [rel dli_str_up]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     dword [rel darg_ldy], 0
    mov     eax, [rel dli_qc_up]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rsp + 200]
    mov     rdx, [rel dli_w_up]
    mov     r8d, [rel dg_hidden_r]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

.bp_sw:
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_batch_outf16]
    mov     rdx, [rel dg_hidden_r]
    add     rdx, 1023
    shr     rdx, 10
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_PACKED_F16]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_PGU]
    mov     [rdx + 0x168], rax
    mov     rax, [rsp + 200]
    mov     [rdx + 0x170], rax
    mov     eax, [rel dg_hidden_r]
    mov     [rdx + 0x178], eax
    mov     eax, [rsp + 208]
    mov     [rdx + 0x17c], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rbp + DG_BP_SLOT_BASE]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    dg_record_patch
    inc     qword [rsp + 168]

    ; Down-proj HMMA (+ TP=2 batched AllReduce!)
    mov     eax, [rel dli_str_down]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_ldy], 0
    mov     eax, [rel dli_qc_down]
    mov     [rel darg_qc], eax
    mov     rsi, [rbp + DG_VA_PX]
    mov     dword [rel darg_add], 1
    cmp     dword [rel g_dual_mode], 2
    jne     .bpd_go
    mov     rsi, [rbp + DG_VA_PPART_B]
    mov     dword [rel darg_add], 0
.bpd_go:
    mov     rdi, [rsp + 168]
    mov     rdx, [rel dli_w_down]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rel dg_hidden_r]
    call    dg_bake_bp_gemm
    inc     qword [rsp + 168]

    cmp     dword [rel g_dual_mode], 2
    jne     .bp_layer_next
    lea     rdi, [rsp + 168]
    mov     rsi, DG_VA_PPART_B
    call    dg_bake_allreduce_batch

.bp_layer_next:
    inc     qword [rsp + 160]
    jmp     .bp_layer_lp

.bp_layers_done:
    ; PP=2 GPU 0 exit: NVLink barrier so GPU 1 copies PX[0] -> PX[1]!
    cmp     dword [rel g_dual_mode], 1
    jne     .bp_mark
    test    r12, r12
    jnz     .bp_mark
    mov     rdi, [rsp + 168]
    call    dg_bake_barrier
    inc     qword [rsp + 168]

.bp_mark:
    mov     rax, [rsp + 168]
    sub     rax, [rbp + DG_BP_SLOT_BASE]
    mov     [rbp + DG_NUM_QMDS_BP], eax

    ; Optional logits suffix (copy_last_x -> final_norm -> lm_head -> argmax/sample)
    cmp     dword [rbp + DG_HAS_LM_HEAD], 0
    je      .bp_no_lm

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_copy_last_x]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + DG_VA_VRAM_STATE]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]

    cmp     dword [rel dg_out_qc], 0
    jne     .bpl_fn_q81
    DG_BAKE_NORM [rbp + DG_VRAM_FNORM]
    jmp     .bpl_proj
.bpl_fn_q81:
    DG_BAKE_NORM_Q8_1 [rbp + DG_VRAM_FNORM]
.bpl_proj:
    mov     eax, [rel dg_out_stride]
    mov     [rel darg_stride], eax
    mov     dword [rel darg_add], 0
    mov     eax, [rel dg_out_qc]
    mov     [rel darg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + DG_VA_LOGITS]
    mov     rdx, [rbp + DG_VRAM_CLS]
    mov     rcx, [rbp + DG_VA_XB]
    mov     r8d, [rbp + DG_VOCAB_COUNT]
    mov     r9d, [rbx + CTX_DIM]
    call    dg_bake_decode_matvec
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    dg_alloc_qmd
    mov     rax, [rbp + DG_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + DG_VA_ARGMAX_SCR]
    mov     [rdx + 0x168], rax
    mov     eax, [rbp + DG_VOCAB_COUNT]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    call    dg_bake_select_tail
    inc     qword [rsp + 168]

.bp_no_lm:
    mov     rax, [rsp + 168]
    sub     rax, [rbp + DG_BP_SLOT_BASE]
    mov     [rbp + DG_NUM_QMDS_BPL], eax

    ; B3. Pack all 4 DEPENDENT_QMD0 chains + build pushbuffers for GPU r!
    mov     rdi, [rbp + DG_CHAIN_PREF_VA]
    mov     rsi, [rbp + DG_QMDS_VA]
    mov     edx, [rbp + DG_NUM_QMDS_PREF]
    mov     r8,  [rbp + DG_TAIL_FLAG_VA]
    call    dg_bake_chain

    mov     rdi, [rbp + DG_CHAIN_DEC_VA]
    mov     rsi, [rbp + DG_QMDS_VA]
    mov     edx, [rbp + DG_NUM_QMDS_DEC]
    mov     r8,  [rbp + DG_TAIL_FLAG_VA]
    call    dg_bake_chain

    mov     rsi, [rbp + DG_QMDS_VA]
    mov     rax, [rbp + DG_BP_SLOT_BASE]
    shl     rax, 10
    add     rsi, rax
    mov     rdi, [rbp + DG_CHAIN_BP_VA]
    mov     edx, [rbp + DG_NUM_QMDS_BP]
    mov     r8,  [rbp + DG_TAIL_FLAG_VA]
    call    dg_bake_chain

    mov     rsi, [rbp + DG_QMDS_VA]
    mov     rax, [rbp + DG_BP_SLOT_BASE]
    shl     rax, 10
    add     rsi, rax
    mov     rdi, [rbp + DG_CHAIN_BPL_VA]
    mov     edx, [rbp + DG_NUM_QMDS_BPL]
    mov     r8,  [rbp + DG_TAIL_FLAG_VA]
    call    dg_bake_chain

    ; Mirror decode QMD chains + cbuf0 slabs into GPU r low-VA HBM2 VRAM
    push    r12
    push    r13
    push    r14
    push    r15
    mov     edi, [rbp + DG_RANK]
    call    gpu_set_active
    mov     r12, [rbp + DG_QMDS_VA]
    mov     eax, [rbp + DG_NUM_QMDS_DEC]
    shl     rax, 8
    add     rax, [rbp + DG_CHAIN_DEC_VA]
    sub     rax, r12
    add     rax, 4095
    and     rax, -4096
    mov     r13, rax
    mov     rdi, r13
    mov     esi, GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      .de4c_fallback
    mov     r14, rax
    mov     r15, r14
    sub     r15, r12
    mov     rdi, [rbp + DG_CHAIN_PREF_VA]
    mov     edx, [rbp + DG_NUM_QMDS_PREF]
    mov     rcx, r15
    call    dg_relocate_chain_to_vram
    mov     rdi, [rbp + DG_CHAIN_DEC_VA]
    mov     edx, [rbp + DG_NUM_QMDS_DEC]
    mov     rcx, r15
    call    dg_relocate_chain_to_vram
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    gpu_dma_copy
    test    rax, rax
    js      .err_wait_b
    mov     rdi, [rbp + DG_PB_PREF_VA]
    mov     rsi, [rbp + DG_CHAIN_PREF_VA]
    add     rsi, r15
    xor     edx, edx
    call    dg_build_pb
    mov     [rbp + DG_PB_PREF_DW], eax
    mov     rdi, [rbp + DG_PB_DEC_VA]
    mov     rsi, [rbp + DG_CHAIN_DEC_VA]
    add     rsi, r15
    xor     edx, edx
    call    dg_build_pb
    mov     [rbp + DG_PB_DEC_DW], eax
    jmp     .de4c_done
.de4c_fallback:
    mov     rdi, [rbp + DG_PB_PREF_VA]
    mov     rsi, [rbp + DG_CHAIN_PREF_VA]
    xor     edx, edx
    call    dg_build_pb
    mov     [rbp + DG_PB_PREF_DW], eax

    mov     rdi, [rbp + DG_PB_DEC_VA]
    mov     rsi, [rbp + DG_CHAIN_DEC_VA]
    xor     edx, edx
    call    dg_build_pb
    mov     [rbp + DG_PB_DEC_DW], eax
.de4c_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12

    mov     rdi, [rbp + DG_PB_BP_VA]
    mov     rsi, [rbp + DG_CHAIN_BP_VA]
    mov     edx, 1
    call    dg_build_pb
    mov     [rbp + DG_PB_BP_DW], eax

    mov     rdi, [rbp + DG_PB_BPL_VA]
    mov     rsi, [rbp + DG_CHAIN_BPL_VA]
    mov     edx, 1
    call    dg_build_pb
    mov     [rbp + DG_PB_BPL_DW], eax

    inc     qword [rsp + 152]
    jmp     .phase_b_gpu

.phase_b_done:
    ; Mirror total dual-GPU decode QMD count into g_gmod + 236 (GMOD_NUM_QMDS_DEC) for main.asm banner
    lea     r8, [rel g_dg]
    lea     r9, [rel g_dg + DG_SIZE]
    mov     eax, [r8 + DG_NUM_QMDS_DEC]
    add     eax, [r9 + DG_NUM_QMDS_DEC]
    lea     rcx, [rel g_gmod]
    mov     [rcx + 236], eax
    xor     eax, eax
    jmp     .ret

.err1: mov rax, -1
    jmp .ret
.err2: mov rax, -2
    jmp .ret
.err3: mov rax, -3
    jmp .ret
.err4: mov rax, -4
    jmp .ret
.err5: mov rax, -5
    jmp .ret
.err6: mov rax, -6
    jmp .ret
.err_dev: mov rax, -9
    jmp .ret
.err_gpu0: sub rax, 100
    jmp .ret
.err_gpu1: sub rax, 200
    jmp .ret
.err8: mov rax, -300
    jmp .ret
.err_wait_rope:
    mov     rdi, [rsp + 224]
    mov     rsi, [rsp + 216]
    shl     rsi, 1
    call    sys_munmap
    mov     rax, -301
    jmp     .ret
.err_wait_b:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    mov     rax, -301
.ret:
    add     rsp, 312
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: dg_pick_winner() -> eax = winning token_id across GPU 0 & 1
; ----------------------------------------------------------------------------
dg_pick_winner:
    lea     r8, [rel g_dg]
    lea     r9, [rel g_dg + DG_SIZE]
    cmp     dword [r8 + DG_HAS_LM_HEAD], 0
    je      .use_g1
    cmp     dword [r9 + DG_HAS_LM_HEAD], 0
    je      .use_g0
    ; Both GPUs have sharded LM heads (TP=2 greedy!): compare max_val at state[+12]!
    mov     rcx, [r8 + DG_STATE_VA]
    mov     rdx, [r9 + DG_STATE_VA]
    vmovss  xmm0, [rcx + 12]
    vmovss  xmm1, [rdx + 12]
    vcomiss xmm1, xmm0
    ja      .win_g1
    mov     eax, [rcx + 8]
    ret
.win_g1:
    mov     eax, [rdx + 8]
    add     eax, [r9 + DG_VOCAB_START]
    ret
.use_g0:
    mov     rcx, [r8 + DG_STATE_VA]
    mov     eax, [rcx + 8]
    ret
.use_g1:
    mov     rdx, [r9 + DG_STATE_VA]
    mov     eax, [rdx + 8]
    ret

; ============================================================================
; uint32 gpu_dual_forward(edi = tok_id, rsi = pos, edx = compute_logits)
; Launches BOTH V100 GPUs simultaneously (1 BAR0 doorbell each, 0 CPU sync!)
; ============================================================================
gpu_dual_forward:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .poisoned
    cmp     rsi, [rel g_ctx + CTX_MAX_SEQ]
    jae     .invalid
    cmp     rdi, [rel g_ctx + CTX_VOCAB_SIZE]
    jae     .invalid

    push    rbx
    push    r12
    push    r13
    lea     r12, [rel g_dg]
    lea     r13, [rel g_dg + DG_SIZE]
    mov     ebx, edx                    ; compute_logits

    ; Write tok, pos & clear tail_flag on BOTH GPUs
    mov     rax, [r12 + DG_STATE_VA]
    mov     [rax + 0], edi
    mov     [rax + 4], esi
    mov     rax, [r12 + DG_TAIL_FLAG_VA]
    mov     qword [rax], 0

    mov     rax, [r13 + DG_STATE_VA]
    mov     [rax + 0], edi
    mov     [rax + 4], esi
    mov     rax, [r13 + DG_TAIL_FLAG_VA]
    mov     qword [rax], 0
    sfence

    ; Kick GPU 0!
    xor     edi, edi
    call    gpu_set_active
    test    ebx, ebx
    jnz     .g0_dec
    mov     rdi, [r12 + DG_PB_PREF_VA]
    mov     esi, [r12 + DG_PB_PREF_DW]
    jmp     .g0_go
.g0_dec:
    mov     rdi, [r12 + DG_PB_DEC_VA]
    mov     esi, [r12 + DG_PB_DEC_DW]
.g0_go:
    call    gpu_submit_compute

    ; Kick GPU 1!
    mov     edi, 1
    call    gpu_set_active
    test    ebx, ebx
    jnz     .g1_dec
    mov     rdi, [r13 + DG_PB_PREF_VA]
    mov     esi, [r13 + DG_PB_PREF_DW]
    jmp     .g1_go
.g1_dec:
    mov     rdi, [r13 + DG_PB_DEC_VA]
    mov     esi, [r13 + DG_PB_DEC_DW]
.g1_go:
    call    gpu_submit_compute

    ; Wait BOTH GPUs' tail RELEASE0 flags! Abort immediately on ANY rank timeout!
    mov     rdi, [r12 + DG_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .wait_fail
    mov     rdi, [r13 + DG_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .wait_fail

    xor     eax, eax
    test    ebx, ebx
    jz      .ret_ok
    call    dg_pick_winner
.ret_ok:
    pop     r13
    pop     r12
    pop     rbx
    ret
.wait_fail:
    ; Latch sticky poison across both ranks (peer GPU may still write over NVLink).
    lock or dword [rel g_gpu_poisoned], 1
    mov     rax, GPU_ERR_TIMEOUT
    pop     r13
    pop     r12
    pop     rbx
    ret
.poisoned:
    mov     rax, GPU_ERR_TIMEOUT
    ret
.invalid:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; Internal helper: dg_patch_gpu_bp(rbp=dg_ptr, rdi=chain_va, esi=B, edx=gy_gqa, ecx=bn_kq)
; Patches all recorded batched-prefill QMDs in chain_va for GPU r!
; ----------------------------------------------------------------------------
dg_patch_gpu_bp:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp+0]=chain_va, [rsp+8]=B, [rsp+12]=gy_gqa, [rsp+16]=bn_kq, [rsp+20]=gx_gqa, [rsp+24]=va_gqa
    mov     [rsp + 0], rdi
    mov     [rsp + 8], esi
    mov     [rsp + 12], edx
    mov     [rsp + 16], ecx

    mov     eax, [rel dg_n_heads_r]
    xor     edx, edx
    div     dword [rel dg_gqa_pair]
    mov     [rsp + 20], eax

    lea     rax, [rel k_causal_gqa_batch_outf16]
    cmp     dword [rel kv_fp16], 0
    je      .dg_gqa_va_set
    lea     rax, [rel k_causal_gqa_batch_f16_outf16]
    cmp     dword [rel dg_gqa_pair], 2
    jne     .dg_gqa_va_set
    lea     rax, [rel k_causal_gqa_hmma_batch_f16_outf16]
.dg_gqa_va_set:
    lea     rcx, [rel sass_kernels_start]
    sub     rax, rcx
    add     rax, [rbp + DG_VRAM_CODE]
    mov     [rsp + 24], rax

    mov     r11, [rbp + DG_PATCH_ARR]
    mov     r12d, [rbp + DG_BP_PATCH_CNT]
.lp:
    test    r12d, r12d
    jz      .done
    mov     eax, [r11 + dbp_patch.qmd_idx]
    shl     rax, 8
    mov     rdi, [rsp + 0]
    add     rdi, rax
    movzx   eax, word [r11 + dbp_patch.kind]

    cmp     eax, BP_PATCH_GY_B
    je      .p_gy
    cmp     eax, BP_PATCH_GX_B
    je      .p_gx
    cmp     eax, BP_PATCH_GEMM_KQUANT
    je      .p_gemm
    cmp     eax, BP_PATCH_GQA_F16
    je      .p_gqa
    jmp     .next

.p_gy:
    mov     eax, [rsp + 8]
    mov     [rdi + 13*4], eax
    jmp     .next
.p_gx:
    mov     eax, [rsp + 8]
    mov     [rdi + 12*4], eax
    jmp     .next
.p_gemm:
    lea     rsi, [rel k_gemm_q8_0_hmma_sm70]
    lea     rax, [rel k_gemm_q4_k_hmma_sm86]
    cmp     word [r11 + dbp_patch.flags], QCLASS_Q4K
    cmove   rsi, rax
    lea     rax, [rel k_gemm_q6_k_hmma_sm86]
    cmp     word [r11 + dbp_patch.flags], QCLASS_Q6K
    cmove   rsi, rax
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rbp + DG_VRAM_CODE]
    mov     edx, [rsp + 16]             ; bn_kq = (B+63)>>6
    mov     ecx, [r11 + dbp_patch.m_dim]
    shr     ecx, 6
    mov     r8d, 0x32444000
    mov     r9d, 0x00800022
    mov     r10d, 0x00228001
    call    dg_patch_qmd_kernel
    jmp     .next
.p_gqa:
    mov     rsi, [rsp + 24]
    mov     edx, [rsp + 20]
    cmp     dword [rel kv_fp16], 0
    je      .p_gqa_scalar
    cmp     dword [rel dg_gqa_pair], 2
    jne     .p_gqa_scalar
    mov     ecx, [rsp + 8]
    add     ecx, 15
    shr     ecx, 4
    mov     r8d, 0x32444000
    mov     r9d, 0x00400022
    mov     r10d, 0x00228001
    call    dg_patch_qmd_kernel
    jmp     .next
.p_gqa_scalar:
    mov     ecx, [rsp + 12]
    mov     r8d, 0x32444000
    mov     r9d, 0x01000022
    mov     r10d, 0x00224001
    call    dg_patch_qmd_kernel
.next:
    add     r11, dbp_patch_size
    dec     r12d
    jmp     .lp
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; uint32 gpu_dual_prefill_batch(rdi=prompt_ids, rsi=n_tokens, rdx=start_pos, ecx=compute_logits)
; Dual-V100 Volta HMMA.884 Batched Prefill over NVLink 2.0 (PP=2 and TP=2)!
; ============================================================================
gpu_dual_prefill_batch:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .poisoned
    mov     rax, [rel g_ctx + CTX_MAX_SEQ]
    sub     rax, rdx
    jc      .invalid
    cmp     rsi, rax
    ja      .invalid
    test    rsi, rsi
    jz      .invalid
    mov     r8, [rel g_ctx + CTX_VOCAB_SIZE]
    xor     eax, eax
.check_tok:
    cmp     [rdi + rax*4], r8d
    jae     .invalid
    inc     rax
    cmp     rax, rsi
    jb      .check_tok

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    ; [rsp+0]=cur_ids, [rsp+8]=rem_tok, [rsp+16]=cur_pos, [rsp+24]=final_logits, [rsp+32]=B
    ; [rsp+40]=pb0, [rsp+48]=dw0, [rsp+56]=pb1, [rsp+64]=dw1
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    lea     r12, [rel g_dg]
    lea     r13, [rel g_dg + DG_SIZE]

.chunk_lp:
    mov     r8, [rsp + 8]
    test    r8, r8
    jz      .done
    cmp     r8, MAX_PREFILL_CHUNK
    jbe     .bsz_ok
    mov     r8, MAX_PREFILL_CHUNK
.bsz_ok:
    mov     [rsp + 32], r8              ; B

    ; Copy B token IDs to BOTH GPUs' prompt_ids_va
    mov     rdi, [r12 + DG_PROMPT_IDS_VA]
    mov     rsi, [rsp + 0]
    mov     rcx, r8
    rep     movsd
    mov     rdi, [r13 + DG_PROMPT_IDS_VA]
    mov     rsi, [rsp + 0]
    mov     rcx, r8
    rep     movsd

    ; Write batch_B & start_pos & clear tail_flag on BOTH GPUs
    mov     r14, [rsp + 16]             ; start_pos
    mov     rax, [r12 + DG_STATE_VA]
    mov     [rax + 16], r8d
    mov     [rax + 20], r14d
    mov     rax, [r12 + DG_TAIL_FLAG_VA]
    mov     qword [rax], 0

    mov     rax, [r13 + DG_STATE_VA]
    mov     [rax + 16], r8d
    mov     [rax + 20], r14d
    mov     rax, [r13 + DG_TAIL_FLAG_VA]
    mov     qword [rax], 0

    ; Compute dynamic grid dims: gy_gqa=(B+3)>>2, bn_kq=(B+63)>>6
    lea     r14d, [r8d + 3]
    shr     r14d, 2
    lea     r15d, [r8d + 63]
    shr     r15d, 6

    ; Select BP vs BPL chains on GPU 0 and GPU 1
    cmp     r8, [rsp + 8]
    jne     .use_bp
    cmp     dword [rsp + 24], 0
    jz      .use_bp
    mov     rax, [r12 + DG_CHAIN_BPL_VA]
    mov     rcx, [r12 + DG_PB_BPL_VA]
    mov     edx, [r12 + DG_PB_BPL_DW]
    mov     [rsp + 40], rcx
    mov     [rsp + 48], rdx
    mov     rbp, r12
    mov     rdi, rax
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, r15d
    call    dg_patch_gpu_bp

    mov     rax, [r13 + DG_CHAIN_BPL_VA]
    mov     rcx, [r13 + DG_PB_BPL_VA]
    mov     edx, [r13 + DG_PB_BPL_DW]
    mov     [rsp + 56], rcx
    mov     [rsp + 64], rdx
    mov     rbp, r13
    mov     rdi, rax
    mov     esi, [rsp + 32]
    mov     edx, r14d
    mov     ecx, r15d
    call    dg_patch_gpu_bp
    jmp     .kick_both

.use_bp:
    mov     rax, [r12 + DG_CHAIN_BP_VA]
    mov     rcx, [r12 + DG_PB_BP_VA]
    mov     edx, [r12 + DG_PB_BP_DW]
    mov     [rsp + 40], rcx
    mov     [rsp + 48], rdx
    mov     rbp, r12
    mov     rdi, rax
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, r15d
    call    dg_patch_gpu_bp

    mov     rax, [r13 + DG_CHAIN_BP_VA]
    mov     rcx, [r13 + DG_PB_BP_VA]
    mov     edx, [r13 + DG_PB_BP_DW]
    mov     [rsp + 56], rcx
    mov     [rsp + 64], rdx
    mov     rbp, r13
    mov     rdi, rax
    mov     esi, [rsp + 32]
    mov     edx, r14d
    mov     ecx, r15d
    call    dg_patch_gpu_bp

.kick_both:
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rsp + 40]
    mov     esi, [rsp + 48]
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rsp + 56]
    mov     esi, [rsp + 64]
    call    gpu_submit_compute

    mov     rdi, [r12 + DG_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .wait_fail
    mov     rdi, [r13 + DG_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64
    test    rax, rax
    js      .wait_fail

    mov     r8, [rsp + 32]
    shl     r8, 2
    add     [rsp + 0], r8
    mov     r8, [rsp + 32]
    add     [rsp + 16], r8
    sub     [rsp + 8], r8
    jmp     .chunk_lp

.done:
    xor     eax, eax
    cmp     dword [rsp + 24], 0
    je      .done_ret
    call    dg_pick_winner
.done_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.wait_fail:
    ; Latch sticky poison across both ranks (peer GPU may still write over NVLink).
    lock or dword [rel g_gpu_poisoned], 1
    mov     rax, GPU_ERR_TIMEOUT
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.poisoned:
    mov     rax, GPU_ERR_TIMEOUT
    ret
.invalid:
    mov     rax, -1
    ret
