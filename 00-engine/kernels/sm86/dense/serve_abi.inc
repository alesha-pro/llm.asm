; ============================================================================
; serve_abi.inc - Engine ABI v1 resident loop for 00-engine/dense (asm-llm-gpu)
;   Reads 16-byte framed commands on stdin, runs SM86 GPU prefill/decode with
;   exact KV-cache prefix reuse, writes framed token pieces on stdout.
; ============================================================================

%include "engine_abi.inc"
%include "engine_abi_io.inc"

%ifdef QWEN4
extern gpu_reset_state, gpu_save_state, gpu_restore_state
%define ABI_CACHE_CAP   131072
%define ABI_PROMPT_CAP  1048576
%else
%define ABI_CACHE_CAP   32768
%define ABI_PROMPT_CAP  ABI_MAX_PROMPT
%endif
%ifndef NO_EMBED
%define ABI_EMBED_MAX_BATCH   256
%define ABI_EMBED_MAX_PAYLOAD (4 * 1024 * 1024)
%endif

section .bss
alignb 8
abi_rx_buf:         resb 8 + ABI_PROMPT_CAP + 8
abi_prev_ids:       resd ABI_CACHE_CAP
abi_prev_len:       resq 1
%ifdef QWEN4
abi_ckpt_ids:       resd ABI_CACHE_CAP
abi_ckpt_len:       resq 1
abi_cached_rep:     resq 1
%endif
abi_kv_pos:         resq 1
abi_remaining:      resq 1
abi_req_id:         resq 1
abi_pending_tok:    resd 1
abi_prev_tok:       resd 1
abi_active:         resd 1
abi_need_step:      resd 1
%ifndef NO_EMBED
alignb 8
abi_embed_ok_hdr:   resd 4
abi_embed_in_ptr:   resq 1
abi_embed_in_len:   resq 1
abi_embed_out_ptr:  resq 1
abi_embed_out_len:  resq 1
abi_embed_str_ptr:  resq 1
abi_embed_str_len:  resq 1
abi_embed_tok_ptr:  resq 1
abi_embed_tok_len:  resq 1
abi_embed_tok_cap:  resq 1
abi_embed_cur:      resq 1
abi_embed_total:    resq 1
abi_embed_limit:    resq 1
abi_embed_flags:    resd 1
abi_embed_count:    resd 1
abi_embed_idx:      resd 1
abi_embed_want_eos: resd 1
%endif

section .text
serve_abi_loop:
    mov     qword [rel abi_prev_len], 0
%ifdef QWEN4
    mov     qword [rel abi_ckpt_len], 0
%endif
    mov     qword [rel abi_kv_pos], 0
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
.cmd_lp:
    lea     rdi, [rel abi_hdr_rx]
    mov     esi, ABI_HEADER
    call    abi_read_exact
    test    rax, rax
    jz      .exit_clean                 ; clean EOF on stdin -> shutdown
    js      .exit_err                   ; truncated header

    mov     eax, [rel abi_hdr_rx + 0]   ; kind
    mov     r12d, [rel abi_hdr_rx + 4]  ; payload len
    mov     r13, [rel abi_hdr_rx + 8]   ; req_id
    mov     [rel abi_req_id], r13

    cmp     eax, ABI_BEGIN
    je      .do_begin
    cmp     eax, ABI_NEXT
    je      .do_next
    cmp     eax, ABI_CANCEL
    je      .do_cancel
%ifndef NO_EMBED
    cmp     eax, ABI_EMBED
    je      .do_embed
%endif

    ; Unknown command: drain payload if small, then send ERROR
    cmp     r12d, 8 + ABI_PROMPT_CAP
    ja      .exit_err
    test    r12d, r12d
    jz      .send_err
    lea     rdi, [rel abi_rx_buf]
    mov     esi, r12d
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err
    jmp     .send_err

.do_cancel:
    test    r12d, r12d
    jnz     .exit_err
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ACK
    xor     esi, esi
    xor     edx, edx
    mov     rcx, r13
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_begin:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    cmp     r12d, 8
    jb      .exit_err
    cmp     r12d, 8 + ABI_PROMPT_CAP
    ja      .exit_err
    lea     rdi, [rel abi_rx_buf]
    mov     esi, r12d
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err
    cmp     dword [rel cfg_embed], 0
    jne     .send_err

    ; NUL-terminate prompt bytes and scrub embedded NULs to spaces for C-string tokenizer
    lea     rdi, [rel abi_rx_buf + 8]
    mov     ecx, r12d
    sub     ecx, 8
    xor     edx, edx
.scrub_lp:
    cmp     edx, ecx
    jae     .scrub_done
    cmp     byte [rdi + rdx], 0
    jne     .scrub_ok
    mov     byte [rdi + rdx], ' '
.scrub_ok:
    inc     edx
    jmp     .scrub_lp
.scrub_done:
    mov     byte [rdi + rcx], 0

    ; Tokenize raw prompt into [g_ctx + CTX_BUF_PROMPT]
    lea     rbx, [rel g_ctx]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, [rbx + CTX_MAX_SEQ]
    mov     ecx, 1                      ; raw = 1 (http-server already applied template)
    xor     r8d, r8d                    ; think = 0
    cmp     qword [rel gg_arch], 0
    jne     .enc_gguf
    call    tok_build_chat_prompt
    jmp     .enc_done
.enc_gguf:
    xor     r9d, r9d                    ; add_bos = 0 (template includes literal BOS when needed)
    call    gg_encode_prompt
.enc_done:
    test    rax, rax
    jle     .send_err
    cmp     rax, [rbx + CTX_MAX_SEQ]
    ja      .send_err
    mov     r14, rax                    ; r14 = n_prompt_tokens

    ; Compute common prefix length against abi_prev_ids for KV-cache reuse
    mov     r15, [rel abi_prev_len]
    cmp     r15, r14
    cmova   r15, r14                    ; r15 = min(prev_len, n_prompt)
    mov     rax, ABI_CACHE_CAP
    cmp     r15, rax
    cmova   r15, rax
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    lea     rsi, [rel abi_prev_ids]
    xor     ecx, ecx
.pfx_lp:
    cmp     rcx, r15
    jae     .pfx_done
    mov     eax, [rbp + rcx*4]
    cmp     eax, [rsi + rcx*4]
    jne     .pfx_done
    inc     rcx
    jmp     .pfx_lp
.pfx_done:
%ifdef QWEN4
    ; Hybrid GDN recurrent layers cannot rewind mid-sequence:
    ; 1. Reuse full prefix when new prompt strictly extends abi_kv_pos.
    ; 2. Else if system-prompt checkpoint matches prompt[0..abi_ckpt_len-1],
    ;    restore GDN/PLE/QSA state (~6 ms) and resume from abi_ckpt_len!
    ; 3. Else invalidate checkpoint, reset GDN/PLE state, and prefill from pos 0.
    cmp     qword [rel abi_kv_pos], 0
    je      .q4_try_ckpt
    cmp     rcx, [rel abi_kv_pos]
    jne     .q4_try_ckpt
    cmp     rcx, r14
    jb      .pfx_ok
.q4_try_ckpt:
    mov     rax, [rel abi_ckpt_len]
    test    rax, rax
    jnz     .q4_have_ckpt
    cmp     qword [rel abi_kv_pos], 0
    je      .q4_pfx_zero                ; first request on clean state: skip redundant reset
    jmp     .q4_reset
.q4_have_ckpt:
    cmp     rax, r14
    jae     .q4_reset                   ; need at least 1 uncached token after checkpoint
    lea     rsi, [rel abi_ckpt_ids]
    xor     ecx, ecx
.ckpt_cmp:
    cmp     rcx, rax
    jae     .ckpt_hit
    mov     edx, [rbp + rcx*4]
    cmp     edx, [rsi + rcx*4]
    jne     .q4_reset
    inc     rcx
    jmp     .ckpt_cmp
.ckpt_hit:
    push    rax
    push    rbp
    call    gpu_restore_state
    pop     rbp
    pop     rcx                         ; rcx = abi_ckpt_len
    cmp     rax, -1
    jl      .exit_err                   ; post-dispatch GPU timeout/fault: queue not quiescent
    test    rax, rax
    js      .q4_reset                   ; pre-dispatch error (-1): safe to reset
    mov     [rel abi_kv_pos], rcx
    jmp     .pfx_ok
.q4_reset:
    mov     qword [rel abi_kv_pos], 0
    mov     qword [rel abi_prev_len], 0
    mov     qword [rel abi_ckpt_len], 0
    sub     rsp, 8
    push    rbp
    call    gpu_reset_state
    pop     rbp
    add     rsp, 8
    test    rax, rax
    js      .send_err
.q4_pfx_zero:
    xor     ecx, ecx
    jmp     .pfx_ok
%endif
    ; Always keep at least 1 uncached token so logits are computed on the last prompt token
    cmp     rcx, r14
    jb      .pfx_ok
    dec     rcx
.pfx_ok:
    mov     r15, rcx                    ; r15 = cached_tokens

    ; Save prompt IDs into abi_prev_ids for next request's prefix match
    mov     rcx, r14
    mov     rax, ABI_CACHE_CAP
    cmp     rcx, rax
    cmova   rcx, rax
    mov     [rel abi_prev_len], rcx
    lea     rdi, [rel abi_prev_ids]
    mov     rsi, rbp
    rep     movsd

    ; Reset sampler history if sampling is enabled
    cmp     dword [rel sample_temp], 0
    je      .do_prefill
    call    sample_clear
    mov     rcx, r14
    sub     rcx, 64
    jnc     .rem_lp
    xor     ecx, ecx
.rem_lp:
    cmp     rcx, r14
    jae     .do_prefill
    mov     edi, [rbp + rcx*4]
    push    rcx
    call    sample_remember
    pop     rcx
    inc     rcx
    jmp     .rem_lp

.do_prefill:
%ifdef QWEN4
    mov     [rel abi_cached_rep], r15
    ; When starting a fresh prefill from pos 0 on a large prompt (>=256 tokens),
    ; find the end of the first block (system + tools, ending at gg_im_end),
    ; prefill up to that boundary, and save a GDN/PLE/QSA checkpoint in host RAM.
    test    r15, r15
    jnz     .q4_no_ckpt_save
    cmp     qword [rel cfg_pp_serial], 0
    jne     .q4_no_ckpt_save
    cmp     r14, 256
    jb      .q4_no_ckpt_save
    mov     eax, [rel gg_im_end]
    test    eax, eax
    jz      .q4_no_ckpt_save
    xor     ecx, ecx
.find_sys:
    lea     rdx, [rcx + 1]
    cmp     rdx, r14
    jae     .q4_no_ckpt_save
    cmp     [rbp + rcx*4], eax
    je      .found_sys
    inc     rcx
    jmp     .find_sys
.found_sys:
    inc     rcx                         ; S = index past first <|im_end|>
    cmp     rcx, 128
    jb      .q4_no_ckpt_save
    cmp     rcx, ABI_CACHE_CAP
    ja      .q4_no_ckpt_save
    cmp     rcx, r14
    jae     .q4_no_ckpt_save
    ; Part 1: prefill prompt[0..S-1] without logits, then save state checkpoint
    sub     rsp, 8
    push    rcx
    mov     rdi, rbp
    mov     rsi, rcx
    xor     edx, edx
    xor     ecx, ecx                    ; compute_logits = 0
    call    gpu_prefill_batch
    call    gpu_save_state
    pop     rcx
    add     rsp, 8
    cmp     rax, -1
    jl      .exit_err                   ; post-dispatch GPU timeout/fault: do not reuse DEC_PKTS
    test    rax, rax
    js      .q4_ckpt_done               ; alloc failure (-1): nothing dispatched, part 1 is in KV/GDN
    mov     [rel abi_ckpt_len], rcx
    push    rcx
    lea     rdi, [rel abi_ckpt_ids]
    mov     rsi, rbp
    rep     movsd
    pop     rcx
.q4_ckpt_done:
    mov     r15, rcx                    ; Part 2 resumes from S
.q4_no_ckpt_save:
%endif
    mov     r12, r14
    sub     r12, r15                    ; r12 = delta_tokens >= 1
    cmp     qword [rel cfg_pp_serial], 0
    jne     .pp_serial
    cmp     r12, 2
    jb      .pp_serial
    lea     rdi, [rbp + r15*4]          ; prompt_ids + cached
    mov     rsi, r12                    ; n_tokens
    mov     rdx, r15                    ; start_pos = cached
    mov     ecx, 1                      ; compute_logits = 1
    call    gpu_prefill_batch
    jmp     .pp_done

.pp_serial:
    mov     rcx, r15                    ; pos = cached
.pp_ser_lp:
    cmp     rcx, r14
    jae     .pp_done
    mov     edi, [rbp + rcx*4]
    mov     rsi, rcx
    xor     edx, edx
    lea     r8, [rcx + 1]
    cmp     r8, r14
    jne     .pp_ser_go
    mov     edx, 1
.pp_ser_go:
    push    rcx
    call    gpu_forward
    pop     rcx
    inc     rcx
    jmp     .pp_ser_lp

.pp_done:
    cmp     dword [rel sample_temp], 0
    je      .pp_tok_ok
    call    sample_next
.pp_tok_ok:
    mov     [rel abi_pending_tok], eax
    mov     [rel abi_kv_pos], r14
    mov     eax, [rel abi_rx_buf + 0]   ; max_tokens
    mov     [rel abi_remaining], rax
    mov     dword [rel abi_need_step], 0
    mov     dword [rel abi_active], 1

    ; Send ABI_READY (prompt_tokens, cached_tokens)
    mov     [rel abi_ready_pay + 0], r14d
%ifdef QWEN4
    mov     eax, [rel abi_cached_rep]
    mov     [rel abi_ready_pay + 4], eax
%else
    mov     [rel abi_ready_pay + 4], r15d
%endif
    mov     edi, ABI_READY
    lea     rsi, [rel abi_ready_pay]
    mov     edx, 8
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_next:
    test    r12d, r12d
    jnz     .exit_err
    cmp     dword [rel abi_active], 0
    je      .send_err
    cmp     qword [rel abi_remaining], 0
    je      .send_end

    lea     rbx, [rel g_ctx]
    cmp     dword [rel abi_need_step], 0
    je      .have_tok

    mov     rsi, [rel abi_kv_pos]
    cmp     rsi, [rbx + CTX_MAX_SEQ]
    jae     .send_end

    ; Record abi_prev_tok into prefix cache at abi_kv_pos before forwarding
    mov     edi, [rel abi_prev_tok]
    cmp     rsi, ABI_CACHE_CAP
    jae     .no_cache_rec
    lea     rax, [rel abi_prev_ids]
    mov     [rax + rsi*4], edi
    lea     rax, [rsi + 1]
    mov     [rel abi_prev_len], rax
.no_cache_rec:
    mov     edx, 1                      ; compute_logits = 1
    call    gpu_forward
    cmp     dword [rel sample_temp], 0
    je      .step_tok_ok
    call    sample_next
.step_tok_ok:
    mov     [rel abi_pending_tok], eax
    inc     qword [rel abi_kv_pos]
    mov     dword [rel abi_need_step], 0

.have_tok:
    mov     r15d, [rel abi_pending_tok]
    ; Check EOS
    cmp     qword [rel gg_arch], 0
    je      .chk_model_eos
    cmp     r15d, [rel gg_im_end]
    je      .send_end
.chk_model_eos:
    mov     eax, r15d
    cmp     rax, [rbx + CTX_EOS_1]
    je      .send_end
    cmp     rax, [rbx + CTX_EOS_2]
    je      .send_end

    cmp     dword [rel sample_temp], 0
    je      .no_rem
    mov     edi, r15d
    call    sample_remember
.no_rem:
    ; Resolve raw token piece bytes from g_ctx
    mov     eax, r15d
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .send_err
    mov     rcx, [rbx + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rax*4]
    mov     r8d, [rcx + rax*4 + 4]
    sub     r8, rdx
    cmp     r8, ABI_MAX_PIECE
    jbe     .len_ok
    mov     r8, ABI_MAX_PIECE
.len_ok:
    mov     rsi, [rbx + CTX_TOK_BYTES_PTR]
    add     rsi, rdx
    mov     edi, ABI_TOKEN
    mov     edx, r8d
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err

    mov     [rel abi_prev_tok], r15d
    mov     dword [rel abi_need_step], 1
    dec     qword [rel abi_remaining]
    jmp     .cmd_lp

.send_end:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_END
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.send_err:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ERROR
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.exit_clean:
    xor     edi, edi
    call    sys_exit_group
.exit_err:
    mov     edi, 1
    call    sys_exit_group

%ifndef NO_EMBED
.do_embed:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     qword [rel abi_prev_len], 0
    mov     qword [rel abi_kv_pos], 0
    mov     qword [rel abi_embed_in_ptr], 0
    mov     qword [rel abi_embed_out_ptr], 0
    mov     qword [rel abi_embed_str_ptr], 0
    mov     qword [rel abi_embed_tok_ptr], 0

    ; Reject if embed mode disabled, payload too short (<8), or too large (>4 MiB)
    cmp     dword [rel cfg_embed], 0
    je      .embed_drain_err
    cmp     r12d, 8
    jb      .embed_drain_err
    cmp     r12d, ABI_EMBED_MAX_PAYLOAD
    ja      .embed_drain_err

    ; Allocate input buffer and read full payload
    mov     edi, r12d
    mov     [rel abi_embed_in_len], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .embed_drain_err
    mov     [rel abi_embed_in_ptr], rax

    mov     rdi, rax
    mov     esi, r12d
    call    abi_read_exact
    cmp     rax, 1
    jne     .embed_fatal_cleanup

    ; Validate header: <II (flags, count) + count * (<I slen + bytes) with no trailing bytes
    mov     rsi, [rel abi_embed_in_ptr]
    mov     eax, [rsi + 0]              ; flags
    test    eax, ~7                     ; bits 3..31 reserved
    jnz     .embed_err_cleanup
    mov     [rel abi_embed_flags], eax
    mov     ecx, [rsi + 4]              ; count
    cmp     ecx, ABI_EMBED_MAX_BATCH
    ja      .embed_err_cleanup
    mov     [rel abi_embed_count], ecx

    mov     r8d, r12d                   ; r8 = total payload_len (64-bit zero-ext)
    mov     r9, 8                       ; r9 = offset
    xor     r14, r14                    ; r14 = max_slen (callee-saved across mmaps)
    xor     edx, edx                    ; edx = i
.embed_val_lp:
    cmp     edx, ecx
    jae     .embed_val_done
    lea     rax, [r9 + 4]
    cmp     rax, r8
    ja      .embed_err_cleanup
    mov     r11d, [rsi + r9]            ; slen (64-bit zero-ext)
    mov     r9, rax
    mov     rax, r8
    sub     rax, r9                     ; remaining bytes
    cmp     r11, rax
    ja      .embed_err_cleanup
    add     r9, r11
    cmp     r11, r14
    cmova   r14, r11                    ; max_slen = max(max_slen, slen)
    inc     edx
    jmp     .embed_val_lp
.embed_val_done:
    cmp     r9, r8
    jne     .embed_err_cleanup          ; reject leftover trailing bytes

    ; Handle count == 0 cleanly
    test    ecx, ecx
    jnz     .embed_nonempty
    lea     rbx, [rel g_ctx]
    mov     dword [rel abi_embed_ok_hdr + 0], 0
    mov     eax, [rbx + CTX_DIM]
    mov     [rel abi_embed_ok_hdr + 4], eax
    mov     dword [rel abi_embed_ok_hdr + 8], 0
    mov     dword [rel abi_embed_ok_hdr + 12], 0
    call    .embed_cleanup
    mov     edi, ABI_EMBED_OK
    lea     rsi, [rel abi_embed_ok_hdr]
    mov     edx, 16
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.embed_nonempty:
    lea     rbx, [rel g_ctx]
    ; Allocate output buffer: 16 + count * dim * 4
    mov     eax, [rel abi_embed_count]
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     rax, 16
    mov     [rel abi_embed_out_len], rax
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .embed_err_cleanup
    mov     [rel abi_embed_out_ptr], rax

    ; Allocate NUL-terminated string scratch: max_slen + 16
    lea     rdi, [r14 + 16]
    mov     [rel abi_embed_str_len], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .embed_err_cleanup
    mov     [rel abi_embed_str_ptr], rax

    ; Allocate token scratch: cap = max(CTX_MAX_SEQ + 16, max_slen + 16)
    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, 16
    lea     rcx, [r14 + 16]
    cmp     rcx, rax
    cmova   rax, rcx
    mov     [rel abi_embed_tok_cap], rax
    shl     rax, 2
    mov     [rel abi_embed_tok_len], rax
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .embed_err_cleanup
    mov     [rel abi_embed_tok_ptr], rax

    ; Determine want_eos = ((flags & 4) != 0) && (gg_add_eos != 0 || gg_pooling_type == 3)
    xor     eax, eax
    test    dword [rel abi_embed_flags], 4
    jz      .embed_eos_set
    cmp     dword [rel gg_add_eos], 0
    jne     .embed_eos_yes
    cmp     dword [rel gg_pooling_type], 3
    jne     .embed_eos_set
.embed_eos_yes:
    mov     eax, 1
.embed_eos_set:
    mov     [rel abi_embed_want_eos], eax
    mov     rdx, [rbx + CTX_MAX_SEQ]
    sub     rdx, rax                    ; limit = CTX_MAX_SEQ - want_eos
    mov     [rel abi_embed_limit], rdx

    mov     rax, [rel abi_embed_in_ptr]
    add     rax, 8
    mov     [rel abi_embed_cur], rax
    mov     qword [rel abi_embed_total], 0
    mov     dword [rel abi_embed_idx], 0

.embed_item_lp:
    mov     eax, [rel abi_embed_idx]
    cmp     eax, [rel abi_embed_count]
    jae     .embed_send_ok

    mov     rsi, [rel abi_embed_cur]
    mov     ecx, [rsi]                  ; slen (64-bit zero-ext)
    add     rsi, 4                      ; src bytes
    lea     rax, [rsi + rcx]
    mov     [rel abi_embed_cur], rax

    ; If byte_len == 0: n = 0; else copy, scrub embedded NULs, and tokenize
    xor     r14, r14                    ; r14 = n_tokens
    test    rcx, rcx
    jz      .embed_tok_done

    mov     rdi, [rel abi_embed_str_ptr]
    xor     edx, edx
.embed_copy_lp:
    cmp     rdx, rcx
    jae     .embed_copy_done
    mov     al, [rsi + rdx]
    test    al, al
    jnz     .embed_copy_ok
    mov     al, ' '
.embed_copy_ok:
    mov     [rdi + rdx], al
    inc     rdx
    jmp     .embed_copy_lp
.embed_copy_done:
    mov     byte [rdi + rcx], 0

    mov     rsi, [rel abi_embed_tok_ptr]
    mov     rdx, [rel abi_embed_tok_cap]
    mov     ecx, 1                      ; raw = 1
    xor     r8d, r8d                    ; think = 0
    cmp     qword [rel gg_arch], 0
    jne     .embed_enc_gguf
    call    tok_build_chat_prompt
    jmp     .embed_enc_chk
.embed_enc_gguf:
    mov     r9d, 1                      ; add_bos = 1 (gg_encode_prompt checks gg_add_bos)
    call    gg_encode_prompt
.embed_enc_chk:
    test    rax, rax
    js      .embed_err_cleanup
    mov     r14, rax

.embed_tok_done:
    ; Enforce limit: if n > limit -> clamp if truncate (flags & 2), else ABI_ERROR
    mov     rax, [rel abi_embed_limit]
    cmp     r14, rax
    jbe     .embed_len_ok
    test    dword [rel abi_embed_flags], 2
    jz      .embed_err_cleanup
    mov     r14, rax
.embed_len_ok:
    lea     rbx, [rel g_ctx]
    mov     rbp, [rel abi_embed_tok_ptr]
    cmp     dword [rel abi_embed_want_eos], 0
    je      .embed_no_append_eos
    mov     eax, [rbx + CTX_EOS_1]
    mov     [rbp + r14*4], eax
    inc     r14
.embed_no_append_eos:
    test    r14, r14
    jnz     .embed_run_gpu
    mov     eax, [rbx + CTX_EOS_1]
    mov     [rbp], eax
    mov     r14d, 1

.embed_run_gpu:
    cmp     r14, 1
    je      .embed_single
    cmp     qword [rel cfg_pp_serial], 0
    jne     .embed_serial
    mov     rdi, rbp                    ; prompt_ids
    mov     rsi, r14                    ; n_tokens
    xor     edx, edx                    ; start_pos = 0 (zero prefix reuse)
    mov     ecx, 1                      ; compute_logits = 1 (k_copy_last_x + final RMSNorm)
    call    gpu_prefill_batch
    cmp     eax, -1
    je      .embed_err_cleanup
    jmp     .embed_read

.embed_single:
    mov     edi, [rbp]                  ; token_id
    xor     esi, esi                    ; pos = 0
    mov     edx, 1                      ; compute_logits = 1 (final RMSNorm)
    call    gpu_forward
    cmp     eax, -1
    je      .embed_err_cleanup
    jmp     .embed_read

.embed_serial:
    xor     r15d, r15d                  ; pos = 0
.embed_ser_lp:
    cmp     r15, r14
    jae     .embed_read
    mov     edi, [rbp + r15*4]
    mov     rsi, r15
    xor     edx, edx
    lea     rax, [r15 + 1]
    cmp     rax, r14
    jne     .embed_ser_go
    mov     edx, 1
.embed_ser_go:
    call    gpu_forward
    cmp     eax, -1
    je      .embed_err_cleanup
    inc     r15
    jmp     .embed_ser_lp

.embed_read:
    ; dst = out_ptr + 16 + idx * dim * 4
    mov     eax, [rel abi_embed_idx]
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     rax, [rel abi_embed_out_ptr]
    lea     rdi, [rax + 16]
    mov     esi, [rel abi_embed_flags]
    and     esi, 1                      ; bit 0 = l2_normalize
    call    gpu_read_embedding

    add     [rel abi_embed_total], r14
    inc     dword [rel abi_embed_idx]
    jmp     .embed_item_lp

.embed_send_ok:
    lea     rbx, [rel g_ctx]
    mov     rsi, [rel abi_embed_out_ptr]
    mov     eax, [rel abi_embed_count]
    mov     [rsi + 0], eax
    mov     eax, [rbx + CTX_DIM]
    mov     [rsi + 4], eax
    mov     rax, [rel abi_embed_total]
    mov     [rsi + 8], eax
    mov     dword [rsi + 12], 0

    mov     edi, ABI_EMBED_OK
    mov     edx, [rel abi_embed_out_len]
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    mov     r15, rax                    ; preserve send status
    call    .embed_cleanup
    test    r15, r15
    js      .exit_err
    jmp     .cmd_lp

.embed_drain_err:
    ; Drain r12d bytes from stdin in chunks so framing stays synchronized, then send ABI_ERROR
    mov     r15d, r12d
    cmp     r15, 64 * 1024 * 1024
    ja      .exit_err
.embed_drain_lp:
    test    r15, r15
    jz      .send_err
    mov     r14, r15
    mov     rax, ABI_PROMPT_CAP
    cmp     r14, rax
    cmova   r14, rax
    lea     rdi, [rel abi_rx_buf]
    mov     rsi, r14
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err
    sub     r15, r14
    jmp     .embed_drain_lp

.embed_err_cleanup:
    call    .embed_cleanup
    jmp     .send_err

.embed_fatal_cleanup:
    call    .embed_cleanup
    jmp     .exit_err

.embed_cleanup:
    mov     rdi, [rel abi_embed_tok_ptr]
    test    rdi, rdi
    jz      .ec_str
    mov     rsi, [rel abi_embed_tok_len]
    call    sys_munmap
    mov     qword [rel abi_embed_tok_ptr], 0
.ec_str:
    mov     rdi, [rel abi_embed_str_ptr]
    test    rdi, rdi
    jz      .ec_out
    mov     rsi, [rel abi_embed_str_len]
    call    sys_munmap
    mov     qword [rel abi_embed_str_ptr], 0
.ec_out:
    mov     rdi, [rel abi_embed_out_ptr]
    test    rdi, rdi
    jz      .ec_in
    mov     rsi, [rel abi_embed_out_len]
    call    sys_munmap
    mov     qword [rel abi_embed_out_ptr], 0
.ec_in:
    mov     rdi, [rel abi_embed_in_ptr]
    test    rdi, rdi
    jz      .ec_ret
    mov     rsi, [rel abi_embed_in_len]
    call    sys_munmap
    mov     qword [rel abi_embed_in_ptr], 0
.ec_ret:
    ret
%endif
