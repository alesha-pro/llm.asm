; Run the firmware HTTP handler against stdin. TCP writes go to stdout.
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define TH_YOU_FG 0
%macro say 1
%endmacro
%include "net/tcp_layout.inc"

section .text
%include "net/http_openai.inc"

_start:
    cmp qword [rsp],1
    je .with_token
    mov rsi,[rsp+16]
    cmp byte [rsi],'t'                  ; tools, entropy, or no-token
    je test_tools
    cmp byte [rsi],'e'
    je test_entropy
    cmp byte [rsi],'m'
    je .with_model
    cmp byte [rsi],'b'
    je .with_overflow
    jmp .slot
.with_model:
    lea rdi,[fixture_model]
    call http_set_model_name
    jmp .with_token
.with_token:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
.with_overflow:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate_overflow]
    call http_register_engine
    jmp .slot_conn
.slot:
    lea rdi,[fixture_generate]
    call http_register_engine
.slot_conn:
    lea rbx,[net_tcp_conns]
    mov byte [rbx+TCB_STATE],TCP_ESTABLISHED
    lea r12,[rx]
    mov [rbx+TCB_RX_PTR],r12
    xor ebp,ebp
.read:
    xor eax,eax
    xor edi,edi
    lea rsi,[r12+rbp]
    mov edx,TCP_RX_BUF_CAP
    sub edx,ebp
    syscall
    test eax,eax
    js fail
    jz .dispatch
    add ebp,eax
    jmp .read
.dispatch:
    mov [rbx+TCB_RX_LEN],ebp
    mov rdi,rbx
    call http_try_handle
    xor edi,edi
    cmp byte [rx+TCP_RX_BUF_CAP],0xa5
    je exit_process
fail:
    mov edi,1
exit_process:
    mov eax,60
    syscall

test_tools:
    ; Check the production permission gate, including the BSS boot default.
    mov byte [agent_tools_on],1
    xor edi,edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    mov byte [agent_http_tools],1
    call http_tools_allowed
    cmp eax,1
    jne fail
    inc edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    mov byte [agent_tools_on],0
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    jmp exit_process

test_entropy:
    call http_init_token
    cmp byte [http_token],0
    jne .check
    mov edi,77                          ; no hardware RNG available
    jmp exit_process
.check:
    lea rsi,[http_token]
    mov ecx,32
.hex:
    lodsb
    cmp al,'0'
    jb fail
    cmp al,'9'
    jbe .next
    cmp al,'a'
    jb fail
    cmp al,'f'
    ja fail
.next:
    loop .hex
    cmp byte [rsi],0
    jne fail
    ; A second network initialization must preserve the boot token.
    mov r12,[http_token]
    call http_init_token
    cmp r12,[http_token]
    jne fail
    xor edi,edi
    jmp exit_process

fixture_generate:
    mov eax,1
    ret

; Emits 8191 four-byte tokens (32764 B), then a 5-byte token that exceeds HTTP_GEN_BUF_CAP (32768 B).
; Verifies http_buf_token_cb returns 0 on overflow and http_handle_chat emits finish_reason="length".
fixture_generate_overflow:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; req
    mov r14,rsi                         ; stats
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],0
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    mov ebx,8191
.ov_lp:
    lea rdi,[fixture_tok4]
    mov esi,4
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
    dec ebx
    jnz .ov_lp
    ; Append 3 bytes ('ab' + 0xE2, lone lead byte of U+20AC) -> len=32767 (fits!)
    lea rdi,[fixture_tok_split]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
    ; Next 3-byte continuation piece (0x82 0xAC '.') overflows 32768 -> must return 0,
    ; NOT be counted, and trim the incomplete trailing 0xE2 so output is valid UTF-8 (len=32766).
    lea rdi,[fixture_tok_cont]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
.ov_stop:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .rodata
fixture_tok4:      db 'abcd'
fixture_tok_split: db 'ab', 0xe2
fixture_tok_cont:  db 0x82, 0xac, '.'
section .text

tcp_send:
    mov eax,1
    mov edi,1
    syscall
    cmp rax,rdx
    jne fail
    mov eax,1
    ret

net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    lea rax,[rdi+8]
    mov byte [rax],0
    ret

app_fs_find_web:
    lea rax,[fixture_app]
    mov edx,2
    ret

net_poll_rx_only:
tcp_flush_and_close:
nl:
ui_set_fg:
puts:
print_dec:
emit:
    ret

section .rodata
%include "net/net_data.inc"
%include "net/web_ui.inc"
fixture_token: db '0123456789abcdef0123456789abcdef'
fixture_app: db 'ok'
fixture_model: db 'bmnet-snp-mock',0

section .data
rx: times TCP_RX_BUF_CAP db 0
    db 0xa5

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
