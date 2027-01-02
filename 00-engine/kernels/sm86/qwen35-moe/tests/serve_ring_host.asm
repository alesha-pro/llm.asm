; CPU-only ABI peer: actual GGUF tokenizer and IPC; deterministic dummy head.
bits 64
default rel
%define SERVE_RING
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
%include "gguf_qwen35.asm"
%include "host_tokenizer.asm"
section .data
max_seq: dq 2048
section .bss
position: resq 1
vocab: resq 1
temperature: resd 1
sample_history: resd 65536
%include "serve_abi.inc"
global _start
_start:
    mov rdi,[rsp+24]                  ; -m fixture.gguf [--serve-ring]
    call gg_open
    call tokenizer_init
    mov rax,[rsp]
    mov rdi,[rsp+rax*8]
    cmp byte [rdi+8],'r'
    jne serve_abi_loop
    mov byte [ring_enabled],1
    call ring_init
    jmp serve_abi_loop
clear_state:
    mov qword [position],0
    ret
prefill_ids:
    mov [position],rdx
    ret
greedy_head:
    mov eax,[text_ids]
    ret
decode_step_and_head:
    inc qword [position]
    mov eax,32                         ; GPT byte mapping U+0120
    ret
init_sampling:
project_head:
flush_graph:
sample_logits:
fatal:
    jmp ring_fail
success:
    xor edi,edi
    mov eax,231
    syscall
