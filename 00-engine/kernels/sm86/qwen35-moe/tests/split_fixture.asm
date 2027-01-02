bits 64
default rel
; Real worker protocol + digest + copy order. Replace only GPU operations.
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%define QKV 0
%define PD_WINDOW 192
%define PAGED_KV
%include "split_worker.inc"

section .data
q4_has_indexer: db 0
idx_raw_va: dq 0,raw_k,0
idx_pool_va: dq 0,pools,0
is_qwen4: db 1
mtp_ready: db 0
temperature: dd 0
pd_mode: db 1
kv_half: db 0
use_imma: db 1
kq_gemm_off: db 0
nlayer: dq 3
nlinear: dq 2
conv_bytes: dq 64
ssm_bytes: dq 256
hc_dim: dq 16
vocab: dq 251
max_seq: dq 528
prefill_limit: dq 16
kvwidth: dq 32
file_base: dq model
file_end: dq model+65
ple_table_base:
ple_file_base: dq shard
ple_file_end: dq shard+59
model: times 65 db 42
shard: times 59 db 52
sass_begin: times 128 db 17
sass_end:
layers:
    dq 1
    times 312 db 0
    times 320 db 0
    dq 1
    times 312 db 0
state_ptrs: dq state0,state0+64,keys,values,state1,state1+64
s_ple_hist: dq history
sR: dq residual
section .bss
raw_k: resb 528*256
pools: resb 132*256
window: resb PD_WINDOW
position: resq 1
head_in: resq 1
ple_prev: resq 1
text_ids: resd 528
state0: resb 320
state1: resb 320
history: resb 576
residual: resb 128
keys: resb 528*128
values: resb 528*128
covered: resq 1
work: resq 1
fault: resb 1
abi_prompt_toks: resq 1
qmd_pool: resq 1
target_pool: resq 1
mtp_pos: resq 1
mtp_has_R: resb 1
mtp_verify_snap: resb 1
mtp_q_head: resd 1
mtp_q_tail: resd 1
mtp_draft_rounds: resq 1
mtp_draft_acc: resq 1
snapshots: resb 2*1280
allocated: resq 1
section .text
global _start
_start:
    mov rsi,[rsp+16]
    cmp qword [rsp],2
    jne usage_error
    cmp byte [rsi+1],'h'
    sete byte [kv_half]
    cmp byte [rsi+2],'i'
    sete byte [q4_has_indexer]
    cmp byte [rsi],'c'
    jne .producer
    mov al,[rsi+2]
    mov [fault],al
    mov byte [pd_mode],3
    jmp pd_loop
.producer:
    cmp byte [rsi],'a'
    jne .full
    mov byte [pd_append],1
    jmp pd_loop
.full:
    cmp byte [rsi],'p'
    jne .decoder
    mov al,[rsi+2]
    mov [fault],al
    jmp pd_loop
.decoder:
    mov byte [pd_mode],2
    cmp byte [rsi],'m'
    jne .ple
    inc byte [model+64]
.ple:
    cmp byte [rsi],'l'
    jne .sass
    inc byte [shard+58]
.sass:
    cmp byte [rsi],'k'
    jne pd_loop
    inc byte [sass_begin+127]
    jmp pd_loop
gpu_alloc:
    cmp rdi,1280
    jne usage_error
    mov rax,[allocated]
    cmp rax,1280
    ja usage_error
    add [allocated],rdi
    add rax,snapshots
    ret
emit_vram_copy:
    mov rcx,rdx
    rep movsd
    ret
flush_graph:
    ret
alloc_checked:
    cmp edi,PD_WINDOW
    jne usage_error
    mov eax,window
    ret
gpu_dma_copy:
    cmp rdx,PD_WINDOW
    ja usage_error
    mov rcx,rdx
    rep movsb
    ret
kv_cover:
    mov [covered],rdi
    ret
clear_state:
    mov qword [position],0
    mov qword [ple_prev],-1
    mov qword [head_in],residual+64
    xor eax,eax
    mov edi,state0
    mov ecx,320+320+576+128
    rep stosb
    ret
prefill_ids:
    add [work],rdx
.loop:
    lodsd
    mov edi,eax
    push rsi
    push rdx
    call update
    pop rdx
    pop rsi
    dec edx
    jnz .loop
    mov rax,[position]
    mov [covered],rax
    cmp byte [fault],'s'
    jne .older
    dec qword [position]
.older:
    cmp byte [fault],'h'
    jne .newer
    xor dword [ple_prev],1
.newer:
    cmp byte [fault],'n'
    jne .done
    xor dword [ple_prev+4],1
.done:
    ret
decode_step_and_head:
    call update
    mov rcx,[position]
    mov [covered],rcx
    jmp greedy_head

; A rolling state, growing KV and two prior tokens feed every update.
update:
    mov eax,[ple_prev]
    imul eax,3
    add eax,[ple_prev+4]
    add eax,edi
    add eax,[position]
    mov edx,[ple_prev+4]
    mov [ple_prev],edx
    mov [ple_prev+4],edi
    mov edi,state0
    mov ecx,1216
.next:
    imul edx,ecx,11
    add edx,eax
    add [rdi],dl
    inc rdi
    loop .next
    add al,[history]
    mov rdi,[head_in]
    mov ecx,64
    rep stosb
    mov rdi,[position]
    imul rdi,[pd_expected+pd.stride]
    lea rsi,[values+rdi]
    add rdi,keys
    mov rcx,[pd_expected+pd.stride]
    rep stosb
    not al
    mov rdi,rsi
    mov rcx,[pd_expected+pd.stride]
    rep stosb
    cmp byte [q4_has_indexer],0
    je .done
    mov rdi,[position]
    shl rdi,8
    add rdi,raw_k
    mov ecx,256
    rep stosb
    mov rdi,[position]
    and edi,3
    cmp edi,3
    jne .done
    mov rdi,[position]
    shr edi,2
    shl edi,8
    add rdi,pools
    mov ecx,256
    rep stosb
.done:
    inc qword [position]
    ret
greedy_head:
    mov rax,[position]
    cmp rax,[covered]
    ja usage_error
    mov eax,[ple_prev]
    add eax,[ple_prev+4]
    mov esi,state0
    mov ecx,1216
    call .sum
    mov rsi,[head_in]
    mov ecx,64
    call .sum
    mov esi,keys
    mov rcx,[position]
    imul rcx,[pd_expected+pd.stride]
    mov r8,rcx
    call .sum
    mov esi,values
    mov rcx,r8
    call .sum
    cmp byte [q4_has_indexer],0
    je .winner
    mov esi,pools
    mov rcx,[position]
    shr ecx,2
    shl ecx,8
    jz .raw
    call .sum
.raw:
    mov rsi,[position]
    mov ecx,esi
    and esi,-4
    shl esi,8
    add esi,raw_k
    and ecx,3
    shl ecx,8
    jz .winner
    call .sum
.winner:
    xor edx,edx
    div dword [vocab]
    mov eax,edx
    ret
.sum:
    imul eax,16777619
    xor al,[rsi]
    inc rsi
    loop .sum
    ret
fatal:
    mov esi,edi
    xor edx,edx
.len:
    cmp byte [rsi+rdx],0
    je .write
    inc edx
    jmp .len
.write:
    mov eax,1
    mov edi,2
    syscall
usage_error:
    mov edi,23
    jmp quit
success:
    cmp byte [fault],'r'
    jne .ok
    mov rax,[work]
    cmp rax,[pd_head+pd.id]
    jne usage_error
.ok:
    xor edi,edi
quit:
    mov eax,60
    syscall
