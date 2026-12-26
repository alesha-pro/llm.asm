; Link the real pipe parser and speculative state machine to an integer recurrence.
; The recurrence deliberately depends on every piece of restored state.
bits 64
%define QKV 16
%define DECODE_LONG_POSITION 64
default rel
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%include "tree_worker.inc"
section .data
max_seq: dq 80
vocab: dq 256
prefix_vram: dq 1
section .bss
text_ids: resd 80
prefix_ids: resd 80
position: resq 1
prefix_count: resq 1
prefix_head: resq 1
prefix_prev: resq 1
head_in: resq 1
ple_prev: resq 1
state: resq 1
snapshot: resq 1
section .text
global _start
_start:
    mov byte [tree_reuse],1
    jmp tree_loop
prefix_init: ret
clear_state:
    xor eax,eax
    mov [position],rax
    mov [state],rax
    mov [ple_prev],rax
    mov [head_in],rax
    ret
prefix_transfer:
    cmp r15,[prefix_vram]
    jne usage_error
    mov eax,[state]
    test ebx,ebx
    jz .save
    mov eax,[snapshot]
    mov [state],eax
    ret
.save:
    mov [snapshot],eax
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
.kv:
    mov eax,ecx
    shl eax,4
    mov esi,[keys+rax]
    cmp esi,[index_keys+rcx*4]
    jne usage_error
    add edx,esi
    add r8d,edx
    not esi
    cmp esi,[vals+rax+12]
    jne usage_error
    inc ecx
    cmp ecx,[position]
    jb .kv
    cmp edx,[snapshot]
    jne usage_error
    cmp r8d,[ple_prev]
    jne usage_error
    ret
prefill_ids:
    lodsd
    mov edi,eax
    call decode_step_and_head
    dec edx
    jnz prefill_ids
    ret
decode_step_and_head:
    mov eax,[position]
    mov [index_keys+rax*4],edi
    call write_kv
    inc qword [position]
    add [state],edi
    add [head_in],edi
    mov eax,[state]
    add [ple_prev],eax
greedy_head:
    mov eax,[state]
    add eax,[position]
    add eax,[head_in]
    add eax,[ple_prev]
    movzx eax,al
    ret
fail_gpu:
usage_error:
    mov edi,23
    jmp quit
success:
    xor edi,edi
quit:
    mov eax,60
    syscall

; Run the real table upload, recurrent copy planner, and row-head loop on RAM.
; ssm = sum of cumulative sums, conv = PLE = cumulative sum. The two state
; families run as separate layers and must reuse the same scratch safely.
%macro OP_EX 5
    call index_store
%endmacro
%include "host_tree.inc"
section .data
q4_has_indexer: db 1
s_idx_k: dq projected
hc_dim: dq 4
conv_bytes: dq 16
ssm_bytes: dq 32
nlinear: dq 2
cur_gdn_idx: dd 1
mtp_verify_snap: db 0
sR: dq rows
s_ple_hist: dq ple
state_ptrs: dq conv,ssm,keys,vals
nlayer: dq 2
layers: times QKV db 0
    dq 1
    times (640-QKV-8) db 0
kvwidth: dq 8
kv_half: db 1
qmd_pool: dq 0
section .bss
args: resq 5
projected: resb TREE_N*512
index_keys: resd 80
keys: resb 80*16
vals: resb 80*16
bar_page: resb 4096
copies: resb TREE_N*144
checkpoint: resb 240
rows: resb TREE_N*16
conv: resb 16
ssm: resb 32
ple: resb 144
winner: resd 1
target_pool: resq 1
section .text
alloc_checked:
    mov eax,copies
    test esi,esi
    jz .scratch
    mov eax,bar_page
.scratch:
    ret
emit_vram_copy:
    shl edx,2
stream_to_gpu:
    mov ecx,edx
    rep movsb
flush_graph:
    ret
emit_project_head:
    mov eax,[rdi]
    mov [winner],eax
    ret
emit_argmax_at:
    mov eax,[winner]
    mov [rdi],eax
    ret
index_store:
    mov rax,[args+0x20]
    mov eax,[rax+4]
    cmp eax,[prefix_count]
    jb usage_error
    cmp eax,80
    jae usage_error
    mov rdx,[args]
    mov edx,[rdx]
    mov [index_keys+rax*4],edx
    ret
forward:
    xor ecx,ecx
.project:
    mov eax,[text_ids+rcx*4]
    mov edx,ecx
    shl edx,9
    mov [projected+rdx],eax
    inc ecx
    cmp ecx,[tree_header+4]
    jb .project
    call tree_store_index
    mov qword [prefix_vram],checkpoint
    mov eax,[state]
    mov [checkpoint+48],eax
    mov [checkpoint+96],eax
    mov [conv],eax
    mov [ple],eax
    mov eax,[ple_prev]
    mov [checkpoint+64],eax
    mov [ssm],eax
    xor r12d,r12d
.ple:
    xor edi,edi
    call tree_load
    mov eax,[text_ids+r12*4]
    add [ple],eax
    mov edx,r12d
    shl edx,4
    mov eax,[ple]
    mov [rows+rdx],eax
    xor edi,edi
    call tree_save
    inc r12d
    cmp r12d,[tree_header+4]
    jb .ple
    xor r12d,r12d
    mov r14d,state_ptrs
.gdn:
    mov edi,1
    call tree_load
    mov edi,[text_ids+r12*4]
    mov eax,[prefix_count]
    add eax,r12d
    call write_kv
    add [conv],edi
    ; Independently walk the uploaded KV rows. They must visit the
    ; same tokens as the recurrent state, ending at this node.
    mov ecx,r12d
    shl ecx,6
    mov r8d,[bar_page+rcx]
    mov r9d,[snapshot]
.ancestor:
    mov eax,[bar_page+rcx+r8*4+4]
    sub eax,[prefix_count]
    cmp eax,r12d
    ja usage_error
    add r9d,[text_ids+rax*4]
    dec r8d
    jns .ancestor
    cmp r9d,[conv]
    jne usage_error
    mov eax,[conv]
    mov edx,r12d
    shl edx,4
    cmp eax,[rows+rdx]
    jne usage_error
    add [ssm],eax
    add eax,eax
    add eax,[ssm]
    add eax,[prefix_count]
    mov ecx,r12d
    shl ecx,6
    add eax,[bar_page+rcx]
    inc eax
    movzx eax,al
    mov [rows+rdx],eax
    mov edi,1
    call tree_save
    inc r12d
    cmp r12d,[tree_header+4]
    jb .gdn
    mov eax,[conv]
    mov [state],eax
    mov eax,[ssm]
    mov [ple_prev],eax
    mov eax,[ple]
    mov [head_in],eax
    mov dword [position],-1
    ret

write_kv:
    shl eax,4
    mov [keys+rax],edi
    mov ecx,edi
    not ecx
    mov [vals+rax+12],ecx
    ret
