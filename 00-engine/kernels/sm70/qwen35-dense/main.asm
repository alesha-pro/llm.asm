; ============================================================================
; main.asm - CLI Driver for Pure-NASM + Volta SM70 SASS Qwen3.8-27B --tp 2
;
; Usage:
;   asm-llm-qwen38 <model.gguf> [-p "prompt"] [-n gen_toks] [--raw] [--tokens]
;                               [--bench-pp B] [--bench-iters N] [--bench-warm W]
;
; Zero libc. Zero libcuda.so. Static ELF binary built only with nasm + ld.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx, gg_encode_prompt, tok_write_stdout
extern q38_gguf_load, q38_engine_init, q38_engine_reset, q38_forward_batch
extern df2_gguf_load, q38_df2_ingest_tap_slice, q38_df2_begin_decode
extern q38_df2_step, q38_df2_commit_meta, q38_df2_flush
extern g_df2_steps, g_df2_acc_total, g_df2_draft_ns, g_df2_verify_ns
extern g_vis_mmproj_path, g_vis_dump_emb_path
extern g_vis_max_pixels, g_vis_max_patches
extern g_vis_n_images, g_vis_img_paths, g_vis_img_nm
extern g_vis_rope_delta, g_vis_last_ns, g_vis_last_hits, g_vis_last_patches, g_vis_last_merged
extern q38_vision_prepare_images, q38_vision_encode_all, q38_vision_setup_mrope
%ifdef PROFILE_QMD
extern q38_print_profile
%endif
extern sys_clock_ns, sys_exit_group
extern sys_write_str, sys_print_u64
extern str_eq, str_len, parse_u64, write_f64_2dp, sys_mmap_anon, sys_munmap
%ifdef DUMP_DF2_TAPS
extern g_tap_dump_va, sys_openat_wr, sys_write_all, sys_close
%endif
%ifdef DUMP_GDN_STATE
extern q38_dump_gdn_state
%endif

section .rodata
m_usage:    db "Usage: asm-llm-qwen38 <model.gguf> [-p prompt] [-n N] [--image path.ppm --mmproj mmproj.gguf] [--vision-max-pixels N] [--dump-vision-emb path.bin] [--raw] [--tokens] [--decode-compact] [--dflash2 df2.gguf] [--bench-pp B]", 10, 0
m_def_p:    db "The capital of France is", 0
m_fl_p:     db "-p", 0
m_fl_n:     db "-n", 0
m_fl_raw:   db "--raw", 0
m_fl_toks:  db "--tokens", 0
m_fl_bpp:   db "--bench-pp", 0
m_fl_bit:   db "--bench-iters", 0
m_fl_bwm:   db "--bench-warm", 0
m_fl_df2:   db "--dflash2", 0
m_fl_flat:  db "--df2-flush-at", 0
m_fl_rep:   db "--repeat", 0
m_fl_t2:    db "--turn2", 0
m_fl_draw:  db "--decode-raw", 0
m_fl_dcmp:  db "--decode-compact", 0
m_fl_img:   db "--image", 0
m_fl_mmp:   db "--mmproj", 0
m_fl_dve:   db "--dump-vision-emb", 0
m_fl_vmpx:  db "--vision-max-pixels", 0
m_fl_vmpt:  db "--vision-max-patches", 0
m_vis_need_mmp: db "[ERR] --image requires --mmproj <mmproj-F16.gguf>", 10, 0
m_vis_pmt_ovf:  db "[ERR] Multimodal prompt exceeds MAX_SEQ (4096) tokens", 10, 0
m_vis_x:    db "X", 0
m_vis_y:    db "Y", 0
m_vis_tag:  db "<image>", 0
m_vs_st:    db "<|vision_start|>", 0
m_vs_en:    db "<|vision_end|>", 0
m_vs_ip:    db "<|image_pad|>", 0
m_vs_vp:    db "<|video_pad|>", 0
m_vis_h1:   db "[Vision] ", 0
m_vis_h2:   db " ms (hits=", 0
m_vis_sl:   db "/", 0
m_vis_h3:   db ", patches=", 0
m_vis_h4:   db ", merged=", 0
m_vis_h5:   db ", rope_delta=", 0
m_vis_min:  db "-", 0
m_vis_end:  db ")", 10, 0
%ifdef DUMP_DF2_TAPS
m_fl_dump:  db "--dump-taps", 0
%endif
%ifdef DUMP_GDN_STATE
m_fl_dst:   db "--dump-state", 0
%endif
m_ptok:     db "Prompt tokens (", 0
m_ptok2:    db "): ", 0
m_gtok:     db "Gen tokens: ", 0
m_sp:       db " ", 0
m_nl:       db 10, 0
m_pp_hdr:   db "Prefill (", 0
m_pp_mid:   db " tok): ", 0
m_pp_ms:    db " ms (", 0
m_pp_ts:    db " tok/s)", 10, 0
m_tg_hdr:   db "Decode  (", 0
m_df2_h1:   db "DFlash2: accepted=", 0
m_df2_h2:   db " steps=", 0
m_df2_h3:   db " tau=", 0
m_df2_h4:   db " draft=", 0
m_df2_h5:   db " ms/step verify=", 0
m_df2_h6:   db " ms/step", 10, 0
m_b_sample: db "BENCH_PP ", 0
m_b_ns:     db " ns=", 0
m_b_tok:    db " next_tok=", 0

align 8
d_1e6:      dq 1000000.0
d_1e9:      dq 1000000000.0

section .bss
alignb 16
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_n_gen:      resq 1
cfg_raw:        resq 1
cfg_tokens:     resq 1
cfg_bench_pp:   resq 1
cfg_bench_it:   resq 1
cfg_bench_wm:   resq 1
cfg_df2_path:   resq 1
cfg_flush_at:   resq 1
cfg_repeat:     resq 1
cur_rep_idx:    resq 1
cfg_turn2:      resq 1
cur_turn_idx:   resq 1
global g_decode_raw
g_decode_raw:   resd 1
global g_decode_compact
g_decode_compact: resd 1
%ifdef DUMP_DF2_TAPS
cfg_dump_path:  resq 1
cfg_dump_fd:    resq 1
%endif
%ifdef DUMP_GDN_STATE
cfg_dst_path:   resq 1
%endif

alignb 16
prompt_buf:     resd 4096
gen_buf:        resd 4096
one_tok:        resd 4
df2_vids:       resd 8
df2_ttoks:      resd 8
vis_tmp_tok1:   resd 64
vis_tmp_tok2:   resd 64
vis_seg_buf:    resb 65536

section .text
global _start

_start:
    ; Defaults
    lea     rax, [rel m_def_p]
    mov     [rel cfg_prompt], rax
    mov     qword [rel cfg_n_gen], 16
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_tokens], 0
    mov     qword [rel cfg_bench_pp], 0
    mov     qword [rel cfg_bench_it], 6
    mov     qword [rel cfg_bench_wm], 2
    mov     qword [rel cfg_df2_path], 0
    mov     qword [rel cfg_flush_at], 0
    mov     qword [rel cfg_repeat], 1
    mov     qword [rel cfg_turn2], 0
    mov     dword [rel g_decode_raw], 0
    mov     dword [rel g_decode_compact], 0
    mov     qword [rel g_vis_mmproj_path], 0
    mov     qword [rel g_vis_dump_emb_path], 0
    mov     dword [rel g_vis_max_pixels], 16777216
    mov     dword [rel g_vis_max_patches], 65536
    mov     dword [rel g_vis_n_images], 0
%ifdef DUMP_GDN_STATE
    mov     qword [rel cfg_dst_path], 0
%endif
%ifdef DUMP_DF2_TAPS
    mov     qword [rel cfg_dump_path], 0
    mov     qword [rel cfg_dump_fd], -1
%endif

    ; Parse argc/argv from initial stack: [rsp]=argc, [rsp+8]=argv[0], [rsp+16]=argv[1]...
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    cmp     r12, 2
    jl      .usage
    mov     rax, [r13 + 8]
    mov     [rel cfg_model], rax
    mov     rbx, 2

.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel m_fl_p]
    call    str_eq
    test    rax, rax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    jmp     .arg_next
.chk_n:
    mov     rdi, r14
    lea     rsi, [rel m_fl_n]
    call    str_eq
    test    rax, rax
    jz      .chk_raw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_n_gen], rax
    jmp     .arg_next
.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_raw]
    call    str_eq
    test    rax, rax
    jz      .chk_toks
    mov     qword [rel cfg_raw], 1
    jmp     .arg_next
.chk_toks:
    mov     rdi, r14
    lea     rsi, [rel m_fl_toks]
    call    str_eq
    test    rax, rax
    jz      .chk_bpp
    mov     qword [rel cfg_tokens], 1
    jmp     .arg_next
.chk_bpp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bpp]
    call    str_eq
    test    rax, rax
    jz      .chk_bit
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    jmp     .arg_next
.chk_bit:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bit]
    call    str_eq
    test    rax, rax
    jz      .chk_bwm
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_it], rax
    jmp     .arg_next
.chk_bwm:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bwm]
    call    str_eq
    test    rax, rax
    jz      .chk_df2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_wm], rax
    jmp     .arg_next
.chk_df2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_df2]
    call    str_eq
    test    rax, rax
    jz      .chk_flat
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_df2_path], rax
    jmp     .arg_next
.chk_flat:
    mov     rdi, r14
    lea     rsi, [rel m_fl_flat]
    call    str_eq
    test    rax, rax
    jz      .chk_rep
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_flush_at], rax
    jmp     .arg_next
.chk_rep:
    mov     rdi, r14
    lea     rsi, [rel m_fl_rep]
    call    str_eq
    test    rax, rax
    jz      .chk_t2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_repeat], rax
    jmp     .arg_next
.chk_t2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_t2]
    call    str_eq
    test    rax, rax
    jz      .chk_draw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_turn2], rax
    jmp     .arg_next
.chk_draw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_draw]
    call    str_eq
    test    rax, rax
    jz      .chk_dcmp
    mov     dword [rel g_decode_raw], 1
    jmp     .arg_next
.chk_dcmp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_dcmp]
    call    str_eq
    test    rax, rax
    jz      .chk_img
    mov     dword [rel g_decode_compact], 1
    jmp     .arg_next
.chk_img:
    mov     rdi, r14
    lea     rsi, [rel m_fl_img]
    call    str_eq
    test    rax, rax
    jz      .chk_mmp
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     eax, [rel g_vis_n_images]
    cmp     eax, 64
    jae     .usage
    mov     rcx, [r13 + rbx*8]
    lea     rdx, [rel g_vis_img_paths]
    mov     [rdx + rax*8], rcx
    inc     eax
    mov     [rel g_vis_n_images], eax
    jmp     .arg_next
.chk_mmp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_mmp]
    call    str_eq
    test    rax, rax
    jz      .chk_dve
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_vis_mmproj_path], rax
    jmp     .arg_next
.chk_dve:
    mov     rdi, r14
    lea     rsi, [rel m_fl_dve]
    call    str_eq
    test    rax, rax
    jz      .chk_vmpx
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel g_vis_dump_emb_path], rax
    jmp     .arg_next
.chk_vmpx:
    mov     rdi, r14
    lea     rsi, [rel m_fl_vmpx]
    call    str_eq
    test    rax, rax
    jz      .chk_vmpt
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     ecx, 0xffffffff
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_vis_max_pixels], eax
    jmp     .arg_next
.chk_vmpt:
    mov     rdi, r14
    lea     rsi, [rel m_fl_vmpt]
    call    str_eq
    test    rax, rax
    jz      .chk_extra_fl
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     ecx, 0xffffffff
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_vis_max_patches], eax
    jmp     .arg_next
.chk_extra_fl:
%ifdef DUMP_DF2_TAPS
    mov     rdi, r14
    lea     rsi, [rel m_fl_dump]
    call    str_eq
    test    rax, rax
    jz      .chk_dst
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dump_path], rax
    jmp     .arg_next
.chk_dst:
%endif
%ifdef DUMP_GDN_STATE
    mov     rdi, r14
    lea     rsi, [rel m_fl_dst]
    call    str_eq
    test    rax, rax
    jz      .arg_next
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dst_path], rax
%endif
.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    ; Early validation: --image requires --mmproj <mmproj-F16.gguf>
    cmp     dword [rel g_vis_n_images], 0
    je      .vis_args_ok
    cmp     qword [rel g_vis_mmproj_path], 0
    jne     .vis_args_ok
    lea     rdi, [rel m_vis_need_mmp]
    call    sys_write_str
    jmp     .die
.vis_args_ok:
    ; 1. Load GGUF + Tokenizer
    mov     rdi, [rel cfg_model]
    call    q38_gguf_load
    test    rax, rax
    js      .die

    ; 1b. Optional DFlash2 GGUF load BEFORE engine init
    mov     rdi, [rel cfg_df2_path]
    test    rdi, rdi
    jz      .no_df2_load
    call    df2_gguf_load
    test    rax, rax
    js      .die
.no_df2_load:

    ; 2. Initialize Dual-V100 TP=2 Engine + Upload Weights + Compile 64-Layer Graph
    call    q38_engine_init
    test    rax, rax
    js      .die

    ; 2b. Load & smart-resize --image PPM files (no-op when text-only)
    cmp     dword [rel g_vis_n_images], 0
    je      .no_vis_prep
    call    q38_vision_prepare_images
    test    rax, rax
    js      .die
.no_vis_prep:

    ; Branch: --bench-pp B mode vs normal prompt generation mode!
    mov     r15, [rel cfg_bench_pp]
    test    r15, r15
    jnz     .do_bench_pp

    ; --- Normal Prompt + Generation Mode ---
    cmp     dword [rel g_vis_n_images], 0
    jne     .enc_vis_prompt
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d                            ; think = 0
    mov     r9d, 1                              ; is_first_turn = 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax                            ; n_prompt
    jmp     .enc_done
.enc_vis_prompt:
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    call    encode_multimodal_prompt
    test    rax, rax
    jle     .vis_pmt_ovf
    mov     r12, rax
.enc_done:

    cmp     qword [rel cfg_tokens], 0
    je      .no_ptok
    lea     rdi, [rel m_ptok]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_ptok2]
    call    sys_write_str
    xor     ebx, ebx
.pt_pr:
    cmp     rbx, r12
    jge     .pt_pr_done
    mov     edi, [prompt_buf + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    inc     rbx
    jmp     .pt_pr
.pt_pr_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_ptok:

%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_path]
    test    rdi, rdi
    jz      .no_dump_open
    call    sys_openat_wr
    test    rax, rax
    js      .die
    mov     [rel cfg_dump_fd], rax
.no_dump_open:
%endif
    mov     qword [rel cur_rep_idx], 0
.rep_lp:
    cmp     qword [rel cur_rep_idx], 0
    je      .rep_no_rst
    call    q38_engine_reset
    cmp     qword [rel cfg_turn2], 0
    je      .rep_no_rst
    cmp     dword [rel g_vis_n_images], 0
    jne     .rep_reenc_vis
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax
    jmp     .rep_no_rst
.rep_reenc_vis:
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    call    encode_multimodal_prompt
    test    rax, rax
    jle     .vis_pmt_ovf
    mov     r12, rax
.rep_no_rst:
    cmp     dword [rel g_vis_n_images], 0
    je      .rep_no_vis
    call    q38_vision_encode_all
    test    rax, rax
    js      .die
    lea     rdi, [rel prompt_buf]
    mov     esi, r12d
    call    q38_vision_setup_mrope
    test    rax, rax
    js      .die
    lea     rdi, [rel m_vis_h1]
    call    sys_write_str
    mov     rax, [rel g_vis_last_ns]
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_vis_h2]
    call    sys_write_str
    mov     edi, [rel g_vis_last_hits]
    call    sys_print_u64
    lea     rdi, [rel m_vis_sl]
    call    sys_write_str
    mov     edi, [rel g_vis_n_images]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h3]
    call    sys_write_str
    mov     edi, [rel g_vis_last_patches]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h4]
    call    sys_write_str
    mov     edi, [rel g_vis_last_merged]
    call    sys_print_u64
    lea     rdi, [rel m_vis_h5]
    call    sys_write_str
    mov     eax, [rel g_vis_rope_delta]
    test    eax, eax
    jns     .rep_vrd_pos
    push    rax
    lea     rdi, [rel m_vis_min]
    call    sys_write_str
    pop     rax
    neg     eax
.rep_vrd_pos:
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel m_vis_end]
    call    sys_write_str
.rep_no_vis:
    mov     qword [rel cur_turn_idx], 0
    xor     ebx, ebx                            ; global pos = 0
.turn_entry:
    call    sys_clock_ns
    mov     r13, rax                            ; t0_pp
    xor     ebp, ebp                            ; local offset in prompt_buf = 0
    xor     r14d, r14d                          ; last next_tok
.pp_chk:
    mov     rax, r12
    sub     rax, rbp
    jle     .pp_done
    cmp     rax, 512
    jbe     .pp_sz_ok
    mov     rax, 512
.pp_sz_ok:
    mov     rdx, 4096
    sub     rdx, rbx
    jle     .pp_done
    cmp     rax, rdx
    jbe     .pp_sz2
    mov     rax, rdx
.pp_sz2:
    push    rax
    lea     rdi, [prompt_buf + rbp*4]
    mov     esi, eax
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    pop     rax
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .pp_no_dump
    push    rax
    mov     rsi, [rel g_tap_dump_va]
    imul    rdx, rax, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
    pop     rax
.pp_no_dump:
%endif
    ; DFlash2 W=2048 sliding-window prefill ingest: ONLY ingest final <= 2048 prompt tokens!
    cmp     qword [rel cfg_df2_path], 0
    je      .pp_nodf2
    push    rax
    mov     rcx, r12
    sub     rcx, 2048                           ; win_lo = L - 2048
    jns     .wlo_ok
    xor     ecx, ecx
.wlo_ok:
    lea     rdx, [rbp + rax]                    ; local chunk_end = l0 + B_chunk
    cmp     rdx, rcx
    jle     .pp_df2_skip
    mov     rdi, rcx
    sub     rdi, rbp                            ; t_skip = win_lo - l0
    jns     .tskip_ok
    xor     edi, edi
.tskip_ok:
    mov     rsi, rax
    sub     rsi, rdi                            ; count = B_chunk - t_skip
    lea     rdx, [rbx + rdi]                    ; global_pos0 = global_c0 + t_skip
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .die
.pp_df2_skip:
    pop     rax
.pp_nodf2:
    add     rbp, rax
    add     rbx, rax
    jmp     .pp_chk
.pp_done:
    call    sys_clock_ns
    sub     rax, r13                            ; pp_ns
    mov     r13, rax

    ; Decode cfg_n_gen tokens (first token already in r14d!)
    xor     ebp, ebp                            ; gen_count = 0
    mov     rax, [rel cfg_n_gen]
    test    rax, rax
    jz      .gen_done
    call    sys_clock_ns
    push    rax                                 ; [rsp] = t0_tg
    mov     r15, [rel cfg_n_gen]

    cmp     qword [rel cfg_df2_path], 0
    je      .gen_lp

    ; --- DFlash2 100%-Lossless Speculative Decode Loop ---
    mov     [gen_buf + rbp*4], r14d
    mov     edi, r14d
    call    tok_write_stdout
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end

    mov     edi, ebx
    mov     esi, r14d
    call    q38_df2_begin_decode

.df2_lp:
    ; Compute target token count limit (cfg_n_gen, or cfg_flush_at if active)
    mov     rcx, r15
    mov     rax, [rel cfg_flush_at]
    test    rax, rax
    jz      .df2_lim_ok
    cmp     rax, rcx
    jae     .df2_lim_ok
    mov     rcx, rax
.df2_lim_ok:
    mov     rax, rcx
    sub     rax, rbp                            ; rem = limit - gen_cnt
    jle     .df2_lp_end
    mov     rdx, 4096
    sub     rdx, rbx                            ; max_seq_rem = 4096 - pos
    jle     .df2_lp_end
    cmp     rax, rdx
    jbe     .df2_m1
    mov     rax, rdx
.df2_m1:
    cmp     rax, 8
    jbe     .df2_m2
    mov     rax, 8
.df2_m2:
    push    rcx                                 ; [rsp + 8] = limit
    push    rax                                 ; [rsp + 0] = max_b

    mov     edi, ebx
    mov     esi, eax
    lea     rdx, [rel df2_vids]
    lea     rcx, [rel df2_ttoks]
    call    q38_df2_step
    test    rax, rax
    js      .die

    pop     r9                                  ; max_b (1..8)
    pop     r10                                 ; limit

    ; Exact lossless greedy acceptance loop (j = 0..max_b-1)
    xor     ecx, ecx                            ; j = 0
    xor     r8d, r8d                            ; a = 0
.df2_acc_lp:
    cmp     rcx, r9
    jge     .df2_acc_done
    lea     rax, [rel df2_ttoks]
    mov     r14d, [rax + rcx*4]                 ; t_new = target_tok[j]
    mov     [gen_buf + rbp*4], r14d
    push    rcx
    push    r8
    push    r9
    push    r10
    mov     edi, r14d
    call    tok_write_stdout
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    inc     rbp
    lea     r8d, [ecx + 1]                      ; a = j + 1
    cmp     rbp, r10
    jge     .df2_acc_done
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_acc_done
    lea     rax, [rcx + 1]
    cmp     rax, r9
    jge     .df2_acc_done
    lea     rdx, [rel df2_vids]
    cmp     r14d, [rdx + rax*4]                 ; target_tok[j] == verify_ids[j+1]?
    jne     .df2_acc_done
    inc     rcx
    jmp     .df2_acc_lp

.df2_acc_done:
    push    r8
    push    r10
    mov     edi, r8d                            ; a
    mov     esi, ebx                            ; old_pos
    mov     edx, r14d                           ; next_anchor
    call    q38_df2_commit_meta
    pop     r10
    pop     r8
    add     rbx, r8                             ; pos += a

    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_lp_end
    cmp     rbp, r10
    jl      .df2_lp

.df2_lp_end:
    call    q38_df2_flush
    test    rax, rax
    js      .die

    ; If --df2-flush-at stopped early, continue remaining tokens seamlessly in pure B=1!
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    cmp     rbx, 4096
    jge     .gen_lp_end
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    inc     rbx

.gen_lp:
    mov     [gen_buf + rbp*4], r14d
    mov     edi, r14d
    call    tok_write_stdout
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    ; Check EOS & MAX_SEQ=4096 guard
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    cmp     rbx, 4096
    jge     .gen_lp_end
    ; Forward next 1 token at pos = rbx
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .tg_no_dump
    mov     rsi, [rel g_tap_dump_va]
    mov     rdx, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
.tg_no_dump:
%endif
    inc     rbx
    jmp     .gen_lp
.gen_lp_end:
    call    sys_clock_ns
    pop     rcx
    sub     rax, rcx                            ; tg_ns
    push    rax

    lea     rdi, [rel m_nl]
    call    sys_write_str

    cmp     qword [rel cfg_tokens], 0
    je      .no_gtok
    lea     rdi, [rel m_gtok]
    call    sys_write_str
    xor     ecx, ecx
.gt_pr:
    cmp     rcx, rbp
    jge     .gt_done
    push    rcx
    mov     edi, [gen_buf + rcx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    pop     rcx
    inc     rcx
    jmp     .gt_pr
.gt_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_gtok:
    pop     r15                                 ; tg_ns

    ; Print prefill timing
    lea     rdi, [rel m_pp_hdr]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r13
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, r12
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print decode timing if > 1 token generated
    cmp     rbp, 2
    jl      .gen_done
    dec     rbp                                 ; decode steps = gen_count - 1
    lea     rdi, [rel m_tg_hdr]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r15
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, rbp
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r15
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print transparent DFlash2 telemetry if active and steps > 0
    cmp     qword [rel cfg_df2_path], 0
    je      .gen_done
    mov     rax, [rel g_df2_steps]
    test    rax, rax
    jz      .gen_done
    lea     rdi, [rel m_df2_h1]
    call    sys_write_str
    mov     rdi, [rel g_df2_acc_total]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h2]
    call    sys_write_str
    mov     rdi, [rel g_df2_steps]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_acc_total]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h4]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_draft_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h5]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_verify_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h6]
    call    sys_write_str

.gen_done:
    cmp     qword [rel cur_turn_idx], 0
    jne     .turn_all_done
    mov     rdi, [rel cfg_turn2]
    test    rdi, rdi
    jz      .turn_all_done
    cmp     rbx, 4094
    jge     .turn_all_done
    mov     qword [rel cur_turn_idx], 1
    mov     [rel prompt_buf], r14d
    lea     rsi, [rel prompt_buf + 4]
    mov     edx, 4095
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    lea     r12, [rax + 1]
    jmp     .turn_entry
.turn_all_done:
%ifdef DUMP_GDN_STATE
    mov     rdi, [rel cfg_dst_path]
    test    rdi, rdi
    jz      .no_dst_dump
    call    q38_dump_gdn_state
    test    rax, rax
    js      .die
.no_dst_dump:
%endif
    inc     qword [rel cur_rep_idx]
    mov     rax, [rel cur_rep_idx]
    cmp     rax, [rel cfg_repeat]
    jl      .rep_lp
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .no_dump_close
    call    sys_close
.no_dump_close:
%endif
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
    xor     edi, edi
    call    sys_exit_group

; --- Pure Prefill Benchmark Mode (--bench-pp B --bench-warm W --bench-iters N) ---
.do_bench_pp:
    ; Fill prompt_buf[0..B-1] with deterministic valid token sequence
    ; ("The capital of France is" repeated: [760, 6511, 314, 9338, 369])
    xor     ecx, ecx
.fill_bp:
    cmp     rcx, r15
    jge     .fill_done
    mov     rax, rcx
    xor     edx, edx
    mov     r8, 5
    div     r8
    mov     eax, 760
    cmp     edx, 1
    jne     .f1
    mov     eax, 6511
.f1: cmp    edx, 2
    jne     .f2
    mov     eax, 314
.f2: cmp    edx, 3
    jne     .f3
    mov     eax, 9338
.f3: cmp    edx, 4
    jne     .f4
    mov     eax, 369
.f4:
    mov     [prompt_buf + rcx*4], eax
    inc     rcx
    jmp     .fill_bp
.fill_done:

    ; Warmup runs
    mov     rbx, [rel cfg_bench_wm]
.wm_lp:
    test    rbx, rbx
    jz      .wm_done
    call    q38_engine_reset
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    dec     rbx
    jmp     .wm_lp
.wm_done:

    ; Timed runs
    xor     ebx, ebx
    mov     rbp, [rel cfg_bench_it]
.it_lp:
    cmp     rbx, rbp
    jge     .it_done
    call    q38_engine_reset
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    call    sys_clock_ns
    sub     rax, r13
    mov     r12, rax                            ; elapsed ns

    lea     rdi, [rel m_b_sample]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    lea     rdi, [rel m_b_ns]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_b_tok]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [rel m_nl]
    call    sys_write_str

    inc     rbx
    jmp     .it_lp
.it_done:
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
    xor     edi, edi
    call    sys_exit_group

.vis_pmt_ovf:
    lea     rdi, [rel m_vis_pmt_ovf]
    call    sys_write_str
    jmp     .die
.usage:
    lea     rdi, [rel m_usage]
    call    sys_write_str
.die:
    mov     edi, 1
    call    sys_exit_group

; ----------------------------------------------------------------------------
; Internal helper: find_img_tag(rdi = str) -> rax = ptr to "<image>" or 0
; ----------------------------------------------------------------------------
find_img_tag:
    mov     rax, rdi
.fit_lp:
    mov     dl, [rax]
    test    dl, dl
    jz      .fit_none
    cmp     dl, '<'
    jne     .fit_nxt
    cmp     byte [rax + 1], 'i'
    jne     .fit_nxt
    cmp     byte [rax + 2], 'm'
    jne     .fit_nxt
    cmp     byte [rax + 3], 'a'
    jne     .fit_nxt
    cmp     byte [rax + 4], 'g'
    jne     .fit_nxt
    cmp     byte [rax + 5], 'e'
    jne     .fit_nxt
    cmp     byte [rax + 6], '>'
    je      .fit_hit
.fit_nxt:
    inc     rax
    jmp     .fit_lp
.fit_none:
    xor     eax, eax
.fit_hit:
    ret

; ----------------------------------------------------------------------------
; Internal helper: emit_one_image_span(rdi = out_cur, rsi = rem_toks, edx = img_idx)
;   -> rax = new out_cur (0 on overflow), rdx = new rem_toks
;   Emits: 248053 (<|vision_start|>), N_m x 248056 (<|image_pad|>), 248054 (<|vision_end|>)
; ----------------------------------------------------------------------------
emit_one_image_span:
    lea     r8, [rel g_vis_img_nm]
    mov     ecx, [r8 + rdx*4]                   ; N_m
    lea     r9d, [ecx + 2]                      ; need N_m + 2 tokens
    cmp     rsi, r9
    jb      .eois_ovf
    mov     dword [rdi], 248053
    add     rdi, 4
    test    ecx, ecx
    jz      .eois_end
.eois_lp:
    mov     dword [rdi], 248056
    add     rdi, 4
    dec     ecx
    jnz     .eois_lp
.eois_end:
    mov     dword [rdi], 248054
    add     rdi, 4
    sub     rsi, r9
    mov     rax, rdi
    mov     rdx, rsi
    ret
.eois_ovf:
    xor     eax, eax
    xor     edx, edx
    ret

; ----------------------------------------------------------------------------
; encode_multimodal_prompt(rdi = user_prompt, rsi = out_buf, edx = max_toks, rcx = is_raw)
;   -> rax = total tokens (or -1 on error)
;   Supports BOTH auto-prepend (no "<image>") and in-place "<image>" replacement
;   in chat mode (raw=0) and raw mode (raw=1), multi-image safe!
; ----------------------------------------------------------------------------
encode_multimodal_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0]=user_str, [rsp+8]=out_base, [rsp+16]=n1, [rsp+24]=P(prefix), [rsp+32]=S(suffix), [rsp+40]=img_i
    sub     rsp, 48
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     r12, rsi                            ; out_cur
    mov     r13d, edx                           ; rem_toks
    mov     qword [rsp + 24], 0                 ; P = 0
    mov     qword [rsp + 32], 0                 ; S = 0
    mov     qword [rsp + 40], 0                 ; img_i = 0

    test    rcx, rcx
    jnz     .emp_ps_done

    ; Probe exact chat template prefix & suffix tokens via "X" vs "Y"
    lea     rdi, [rel m_vis_x]
    lea     rsi, [rel vis_tmp_tok1]
    mov     edx, 64
    xor     ecx, ecx                            ; raw = 0
    xor     r8d, r8d                            ; think = 0
    mov     r9d, 1                              ; is_first_turn = 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .emp_fail
    mov     r14, rax                            ; n1
    mov     [rsp + 16], rax

    lea     rdi, [rel m_vis_y]
    lea     rsi, [rel vis_tmp_tok2]
    mov     edx, 64
    xor     ecx, ecx
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .emp_fail
    mov     r15, rax                            ; n2

    ; Common prefix length P
    xor     ebx, ebx
    lea     r8, [rel vis_tmp_tok1]
    lea     r9, [rel vis_tmp_tok2]
.emp_pref:
    cmp     rbx, r14
    jae     .emp_pref_done
    cmp     rbx, r15
    jae     .emp_pref_done
    mov     eax, [r8 + rbx*4]
    cmp     eax, [r9 + rbx*4]
    jne     .emp_pref_done
    inc     rbx
    jmp     .emp_pref
.emp_pref_done:
    mov     [rsp + 24], rbx                     ; P

    ; Common suffix length S
    xor     ebp, ebp
.emp_suf:
    lea     rax, [rbx + rbp]
    cmp     rax, r14
    jae     .emp_suf_done
    cmp     rax, r15
    jae     .emp_suf_done
    mov     rcx, r14
    dec     rcx
    sub     rcx, rbp
    mov     rdx, r15
    dec     rdx
    sub     rdx, rbp
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rdx*4]
    jne     .emp_suf_done
    inc     ebp
    jmp     .emp_suf
.emp_suf_done:
    mov     [rsp + 32], rbp                     ; S

    ; Emit prefix tokens vis_tmp_tok1[0..P-1]
    cmp     r13, rbx
    jb      .emp_fail
    xor     ecx, ecx
.emp_ep:
    cmp     rcx, rbx
    jae     .emp_ep_done
    mov     eax, [r8 + rcx*4]
    mov     [r12], eax
    add     r12, 4
    dec     r13
    inc     rcx
    jmp     .emp_ep
.emp_ep_done:
.emp_ps_done:

    ; Check if user prompt contains "<image>"
    mov     rdi, [rsp + 0]
    call    find_img_tag
    test    rax, rax
    jnz     .emp_has_tags

    ; Case A: No "<image>" -> prepend all images before user text
    xor     ebx, ebx
    mov     ebp, [rel g_vis_n_images]
.emp_pre_img:
    cmp     ebx, ebp
    jae     .emp_pre_txt
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     ebx
    jmp     .emp_pre_img
.emp_pre_txt:
    mov     rdi, [rsp + 0]
    cmp     byte [rdi], 0
    je      .emp_emit_suf
    call    str_len
    mov     rdi, [rsp + 0]
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    jmp     .emp_emit_suf

.emp_has_tags:
    ; Case B: Replace each "<image>" in-place up to g_vis_n_images; keep any extra "<image>" literal!
    mov     r14, [rsp + 0]                      ; cur_str
.emp_tag_lp:
    mov     edx, [rsp + 40]                     ; img_i
    cmp     edx, [rel g_vis_n_images]
    jae     .emp_tag_tail                       ; all images placed -> encode remainder verbatim (literal extra <image>!)
    mov     rdi, r14
    call    find_img_tag
    test    rax, rax
    jz      .emp_tag_tail
    mov     r15, rax                            ; match_ptr
    mov     rbx, r15
    sub     rbx, r14                            ; seg_len
    test    rbx, rbx
    jz      .emp_tag_ins
    mov     rdi, r14
    mov     rsi, rbx
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
.emp_tag_ins:
    mov     edx, [rsp + 40]                     ; img_i
    mov     rdi, r12
    mov     rsi, r13
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     qword [rsp + 40]
    lea     r14, [r15 + 7]                      ; skip "<image>"
    jmp     .emp_tag_lp

.emp_tag_tail:
    cmp     byte [r14], 0
    je      .emp_tag_rem
    mov     rdi, r14
    call    str_len
    mov     rdi, r14
    mov     rsi, rax
    mov     rdx, r12
    mov     rcx, r13
    call    vis_encode_plain_seg
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
.emp_tag_rem:
    ; Append any remaining --image flags not matched by "<image>" tags
    mov     ebx, [rsp + 40]
    mov     ebp, [rel g_vis_n_images]
.emp_rem_lp:
    cmp     ebx, ebp
    jae     .emp_emit_suf
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    emit_one_image_span
    test    rax, rax
    jz      .emp_fail
    mov     r12, rax
    mov     r13, rdx
    inc     ebx
    jmp     .emp_rem_lp

.emp_emit_suf:
    mov     rbp, [rsp + 32]                     ; S
    test    rbp, rbp
    jz      .emp_ok
    cmp     r13, rbp
    jb      .emp_fail
    mov     rcx, [rsp + 16]                     ; n1
    sub     rcx, rbp                            ; n1 - S
    lea     r8, [rel vis_tmp_tok1]
    xor     edx, edx
.emp_es:
    cmp     rdx, rbp
    jae     .emp_ok
    lea     rax, [rcx + rdx]
    mov     eax, [r8 + rax*4]
    mov     [r12], eax
    add     r12, 4
    dec     r13
    inc     rdx
    jmp     .emp_es

.emp_ok:
    mov     rax, r12
    sub     rax, [rsp + 8]
    shr     rax, 2
    jmp     .emp_ret
.emp_fail:
    mov     rax, -1
.emp_ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: find_vis_special(rdi = str) -> rax = ptr to <|vision_*|>/<|image_pad|>/<|video_pad|> or 0
; ----------------------------------------------------------------------------
find_vis_special:
    push    rbx
    push    rsi
    mov     rbx, rdi
.fvs_lp:
    mov     al, [rbx]
    test    al, al
    jz      .fvs_none
    cmp     al, '<'
    jne     .fvs_nxt
    cmp     byte [rbx + 1], '|'
    jne     .fvs_nxt
    lea     rsi, [rel m_vs_ip]
    mov     ecx, 13
    mov     rdi, rbx
    cld
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_st]
    mov     ecx, 16
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_en]
    mov     ecx, 14
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
    lea     rsi, [rel m_vs_vp]
    mov     ecx, 13
    mov     rdi, rbx
    repe    cmpsb
    je      .fvs_hit
.fvs_nxt:
    inc     rbx
    jmp     .fvs_lp
.fvs_hit:
    mov     rax, rbx
    pop     rsi
    pop     rbx
    ret
.fvs_none:
    xor     eax, eax
    pop     rsi
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: vis_encode_plain_seg(rdi = src, rsi = seg_len, rdx = out_cur, rcx = rem_toks)
;   -> rax = new out_cur (0 on error), rdx = new rem_toks
;   1. Zero-alloc fast path via vis_seg_buf for seg_len <= 65535; dynamic mmap for >65535 (no truncation!).
;   2. Neutralizes literal <|image_pad|>/<|vision_start|>/<|vision_end|>/<|video_pad|> inside plain user
;      text by splitting right after '<' so exact characters are preserved as plain BPE tokens.
; ----------------------------------------------------------------------------
vis_encode_plain_seg:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; [rsp+0]=buf_base, [rsp+8]=mmap_len (0 if static vis_seg_buf)
    sub     rsp, 24
    mov     r12, rdx                            ; out_cur
    mov     r13, rcx                            ; rem_toks
    test    rsi, rsi
    jz      .veps_ok_noop
    mov     r14, rdi                            ; src
    mov     r15, rsi                            ; seg_len
    cmp     r15, 65535
    ja      .veps_mmap
    lea     rbx, [rel vis_seg_buf]
    mov     qword [rsp + 8], 0
    jmp     .veps_copy
.veps_mmap:
    lea     rdi, [r15 + 1]
    mov     [rsp + 8], rdi
    call    sys_mmap_anon
    cmp     rax, -4095
    jae     .veps_fail_nomap
    mov     rbx, rax
.veps_copy:
    mov     [rsp + 0], rbx
    cld
    mov     rdi, rbx
    mov     rsi, r14
    mov     rcx, r15
    rep     movsb
    mov     byte [rdi], 0

    ; Encode [rbx..] splitting right after '<' on any literal vision special token
    mov     rbp, rbx                            ; cur
.veps_lp:
    cmp     byte [rbp], 0
    je      .veps_done
    mov     rdi, rbp
    call    find_vis_special
    test    rax, rax
    jz      .veps_tail
    mov     r14, rax                            ; hit ('<' of <|...|>)
    mov     byte [r14 + 1], 0                   ; terminate right after '<' (prev byte was '|')
    mov     rdi, rbp
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, 1                              ; raw = 1
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    mov     byte [r14 + 1], '|'                 ; restore '|'
    test    rax, rax
    js      .veps_fail
    sub     r13, rax
    shl     rax, 2
    add     r12, rax
    lea     rbp, [r14 + 1]                      ; resume at "|image_pad|>..."
    jmp     .veps_lp
.veps_tail:
    mov     rdi, rbp
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, 1
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    js      .veps_fail
    sub     r13, rax
    shl     rax, 2
    add     r12, rax
.veps_done:
    mov     rsi, [rsp + 8]
    test    rsi, rsi
    jz      .veps_ok
    mov     rdi, [rsp + 0]
    call    sys_munmap
.veps_ok:
    mov     rax, r12
    mov     rdx, r13
    jmp     .veps_ret
.veps_ok_noop:
    mov     rax, r12
    mov     rdx, r13
    jmp     .veps_ret
.veps_fail:
    mov     rsi, [rsp + 8]
    test    rsi, rsi
    jz      .veps_fail_nomap
    mov     rdi, [rsp + 0]
    call    sys_munmap
.veps_fail_nomap:
    xor     eax, eax
    xor     edx, edx
.veps_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

