; ============================================================================
; runtime/ops/tok.asm - the tokenizers a graph program can name (its
; "tokenizer" line), behind one interface for the op runtime:
;   tok_init(edi = kind) -> rax 0 | -1      the GGUF's vocabulary and merges
;   tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax ids
;   tok_piece(edi = id) -> rax = bytes, rdx = length
;   tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
; and, for a host with asm-llm-gpu's command line (main.asm):
;   ops_encode_prompt(rdi = NUL-terminated text, rsi = ids out, rdx = room,
;       rcx = 1 raw | 0 chat template, r8 = think, r9 = 1 BOS) -> rax ids | -1
;   ops_is_eos(edi = id) -> eax 1 when it ends a turn
;   ops_bench_ids(rdi = ids out, rsi = count): --bench-pp's prompt
; Kind 1, dense: kernels/sm86/dense's tokenizer (gguf_loader's gg_parse,
; tokenizer_gguf's gg_encode_prompt), as asm-llm-gpu runs it, so a program
; gets the ids that engine gets. (Kind 2, Qwen3.5's, comes with its program.)
; ============================================================================
bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"

%define TEXT_CAP_DENSE  65536

extern gg_parse, gg_encode_prompt, gg_arch, gg_im_end, g_env
global tok_init, tok_encode, tok_piece, tok_special, g_ctx
global ops_encode_prompt, ops_is_eos, ops_bench_ids

section .text
; tok_init(edi = kind) -> rax 0 | -1
tok_init:
    mov [rel kind],edi
    cmp edi,1
    jne .bad
    mov rax,[rel g_env]
    mov rdi,[rax]                       ; bm_env +0: the GGUF
    mov rsi,[rax+8]                     ; +8: its bytes
    call gg_parse
    test eax,eax
    jnz .bad
    xor eax,eax
    ret
.bad:
    mov rax,-1
    ret

; tok_encode(rdi = text, rsi = bytes, rdx = ids out, rcx = room) -> rax = ids
tok_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    mov r12,rdx
    mov r13,rcx
    xor eax,eax
    test rsi,rsi
    jz .r
    test rcx,rcx
    jz .r
    mov ecx,TEXT_CAP_DENSE - 1
    cmp rsi,rcx
    cmova rsi,rcx
    mov rcx,rsi
    mov rsi,rdi
    lea rdi,[rel text_buf]
    rep movsb
    mov byte [rdi],0
    lea rdi,[rel text_buf]
    mov rsi,r12
    mov rdx,r13
    mov ecx,1                           ; the text alone, no template
    xor r8d,r8d
    xor r9d,r9d                         ; no BOS
    call gg_encode_prompt
    test rax,rax
    jns .r
    xor eax,eax
.r: add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ops_encode_prompt: gg_encode_prompt's arguments and result
ops_encode_prompt:
    jmp gg_encode_prompt

; ops_is_eos(edi = id) -> eax 1: asm-llm-gpu's end of a turn (the chat
; template's end token, or the GGUF's end-of-sequence ids)
ops_is_eos:
    mov eax,1
    cmp qword [rel gg_arch],0
    je .model
    cmp edi,[rel gg_im_end]
    je .r
.model:
    mov ecx,edi
    lea rdx,[rel g_ctx]
    cmp rcx,[rdx+CTX_EOS_1]
    je .r
    cmp rcx,[rdx+CTX_EOS_2]
    je .r
    xor eax,eax
.r: ret

; ops_bench_ids(rdi = ids out, rsi = count): asm-llm-gpu --bench-pp's
; prompt, (i + 100) & 0x3fff for id i, modulo the vocabulary
ops_bench_ids:
    lea rcx,[rel g_ctx]
    mov r8,[rcx+CTX_VOCAB_SIZE]
    xor ecx,ecx
.l: cmp rcx,rsi
    jae .r
    lea eax,[rcx+100]
    and eax,0x3fff
    cmp rax,r8
    jb .id
    xor edx,edx
    div r8
    mov eax,edx
.id:
    mov [rdi+rcx*4],eax
    inc rcx
    jmp .l
.r: ret

; tok_piece(edi = id) -> rax = bytes, rdx = length
tok_piece:
    lea rcx,[rel g_ctx]
    xor edx,edx
    lea rax,[rel empty]
    cmp rdi,[rcx+CTX_VOCAB_SIZE]
    jae .r
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov eax,[r8+rdi*4]
    mov edx,[r8+rdi*4+4]
    sub edx,eax
    add rax,[rcx+CTX_TOK_BYTES_PTR]
.r: ret

; tok_special(rdi = NUL-terminated) -> eax = its id (0: none)
tok_special:
    push rbx
    sub rsp,16
    lea rsi,[rsp]
    mov edx,4
    mov ecx,1
    xor r8d,r8d
    xor r9d,r9d
    call gg_encode_prompt
    cmp rax,1
    jne .no
    mov eax,[rsp]
    jmp .r
.no:
    xor eax,eax
.r: add rsp,16
    pop rbx
    ret

section .rodata
empty:          db 0

section .bss
alignb 16
g_ctx:          resb CTX_SIZE               ; the dense tokenizer's context
alignb 8
kind:           resd 1
alignb 16
text_buf:       resb TEXT_CAP_DENSE
