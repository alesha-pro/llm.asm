; CPU fixture for the real slot loop, scheduler and pipe framing. The
; stand-in model repeats the first input byte, one byte per token.
bits 64
default rel
%define Q4_MIXED
%define Q4_HTTP
%define TEXT_CAP 262144
%define CHUNK 512
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%include "host_slots.inc"

section .data
is_qwen4: db 1
max_seq: dq 4096
gen_count: dq 16
prefill_limit: dq CHUNK
tok_end: dd -1
ctrl: dq peer
state_va: dq local_state
delay: dq 0,2000000
section .bss
local_state: resb 16
peer: resb 0x5010
state_ptrs: resb 1024
position: resq 1
rope_va: resq 1
s_ple_emb: resq 1
s_ple_hist: resq 1
ple_prev: resq 1
dec_pool: resq 1
dec_long: resb 3
dec_fwd_cnt: resq 2
temperature: resd 1
ids_file: resq 1
hc_dim: resq 1
prompt_text: resq 1
processed: resq 1
text_ids: resd TEXT_CAP
input_line: resb TEXT_CAP+1
piece: resb 1
section .text
global _start
_start:
    mov rax,[rsp+16]
    cmp dword [rax+7],'http'
    sete al
    inc al
    mov [slots_on],al
    ; Exercise the ID copy bound independently of graph_init's max_seq cap.
    cmp al,1
    jne .normal
    mov qword [max_seq],131072
.normal:
    jmp slot_loop

alloc_checked:
allocate_history:
build_decode_graph:
prefill_ids:
    ret
clear_state:
    mov qword [position],0
    ret
build_turn:
%ifdef TRACE_TURNS
    ; One byte per uncached turn, for the CPU slot replay test.
    mov eax,1
    mov edi,2
    mov esi,input_line
    mov edx,1
    syscall
%endif
    mov eax,[slot_req+8]
    mov [processed],rax
    movzx eax,byte [input_line]
    mov [text_ids],eax
    ret
forward:
    add [position],rdx
    mov eax,[rsi]
    mov rdi,[state_va]
    mov [rdi+12],eax
    ret
decode_step_and_head:
    inc qword [position]
greedy_head:
    mov eax,35
    mov edi,delay
    xor esi,esi
    syscall
    mov rax,[state_va]
    mov eax,[rax+12]
    ret
decode_token_piece:
    mov [piece],dil
    mov esi,piece
    mov edx,1
    ret
usage_error:
fail_gpu:
    mov edi,1
    jmp exit
success:
    xor edi,edi
exit:
    mov eax,60
    syscall
