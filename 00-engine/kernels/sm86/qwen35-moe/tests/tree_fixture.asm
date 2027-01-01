; Link the real pipe parser and speculative state machine to an integer recurrence.
; The recurrence deliberately depends on every piece of restored state.
bits 64
%define QKV 16
%define DECODE_LONG_POSITION 64
%define Q4_SPARSE_START 72
default rel
%include "engine_abi.inc"
%include "engine_abi_io.inc"
%include "tree_worker.inc"
section .data
max_seq: dq 80
vocab: dq 256
prefix_vram: dq 1
tree_mode: db 1
worker_opt: db '--tree-worker',0
worker_len equ $-worker_opt
auto_opt: db '--tree-auto',0
auto_len equ $-auto_opt
trace_opt: db '--trace',0
trace_len equ $-trace_opt
plain_opt: db '--trace-no-indexer',0
plain_len equ $-plain_opt
section .bss
trace_batches: resd 1
trace_split: resd 1
trace_serial: resd 1
trace_end:
trace_enabled: resb 1
alignb 8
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
mtp_pos: resq 1
mtp_draft_rounds: resq 1
mtp_draft_acc: resq 1
mtp_q_head: resd 1
mtp_q_tail: resd 1
section .text
global _start
_start:
    mov byte [tree_reuse],1
    cmp qword [rsp],1
    je tree_loop
    cmp qword [rsp],2
    jne usage_error
    mov rsi,[rsp+16]
    mov edi,worker_opt
    mov ecx,worker_len
    repe cmpsb
    je tree_loop
    mov rsi,[rsp+16]
    mov edi,auto_opt
    mov ecx,auto_len
    repe cmpsb
    jne .trace
    mov byte [tree_mode],2
    jmp tree_loop
.trace:
    mov byte [trace_enabled],1
    mov rsi,[rsp+16]
    mov edi,trace_opt
    mov ecx,trace_len
    repe cmpsb
    je tree_loop
    mov rsi,[rsp+16]
    mov edi,plain_opt
    mov ecx,plain_len
    repe cmpsb
    jne usage_error
    mov byte [q4_has_indexer],0
    jmp tree_loop
prefix_init: ret
clear_state:
    xor eax,eax
    mov [position],rax
    mov [state],rax
    mov [ple_prev],rax
    mov [head_in],rax
    mov [mtp_pos],rax
    mov [mtp_draft_rounds],rax
    mov [mtp_draft_acc],rax
    mov [mtp_q_head],eax
    mov [mtp_q_tail],eax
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
    call fixture_step
    dec edx
    jnz prefill_ids
    ret
tree_sync_mtp:
    add qword [mtp_pos],4
    ret
decode_step_and_head:
    inc dword [trace_serial]
    cmp byte [tree_mode],2
    jne fixture_step
    mov rax,[position]
    cmp [mtp_pos],rax
    jne usage_error
    ; Mock one queued draft on the first round of each prompt.
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jb .drain
    inc qword [mtp_draft_rounds]
    cmp qword [mtp_draft_rounds],1
    jne fixture_step
    inc qword [mtp_draft_acc]
    inc dword [mtp_q_tail]
    jmp fixture_step
.drain:
    inc dword [mtp_q_head]
fixture_step:
    inc qword [mtp_pos]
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
    cmp byte [trace_enabled],0
    je .done
    mov edi,trace_batches
    mov esi,trace_end-trace_batches
    call abi_write_exact
    test eax,eax
    js usage_error
.done:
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
batch: resq 1
state_va: resq 1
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
    inc dword [trace_batches]
    mov eax,[tree_split]
    mov [trace_split],eax
    ; Integer scores alone cannot expose a batch using two attention modes.
    ; EDX rows start at position; the first sparse row has n_kv = position+1.
    mov eax,[position]
    lea ecx,[rax+rdx]
    cmp dword [tree_split],0
    je .single
    cmp byte [q4_has_indexer],0
    je usage_error
    cmp eax,Q4_SPARSE_START-1
    jb usage_error
    jmp .pack
.single:
    cmp ecx,DECODE_LONG_POSITION
    jbe .pack
    cmp eax,DECODE_LONG_POSITION
    jb usage_error
    mov r8,[tree_leaf]
    dec edx
    cmp [r8],edx                    ; a long leaf must visit every row
    jne usage_error
    cmp ecx,Q4_SPARSE_START
    jb .pack
    cmp eax,Q4_SPARSE_START-1
    jb usage_error
.pack:
    xor ecx,ecx
.project:
    mov eax,[text_ids+rcx*4]
    mov edx,ecx
    shl edx,9
    mov [projected+rdx],eax
    inc ecx
    cmp ecx,[tree_header+4]
    jb .project
    mov ecx,[tree_split]
    test ecx,ecx
    jz .index
    mov esi,bar_page+TREE_RUN_STATES
    xor edi,edi
    call .span
    add esi,32
    mov edi,[tree_split]
    mov ecx,[tree_header+4]
    sub ecx,edi
    call .span
    jmp .checkpoint
.span:
    cmp [rsi+8],ecx
    jne usage_error
    mov eax,edi
    shl eax,6
    mov eax,[bar_page+rax]
    add eax,[prefix_count]
    cmp [rsi+4],eax
    jne usage_error
    mov [state_va],rsi
    mov [batch],rcx
    shl edi,9
    add edi,projected
    mov [args],rdi
    jmp tree_store_span
.index:
    call tree_store_index
.checkpoint:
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
    mov ecx,r12d
    shl ecx,6
    mov eax,r12d
    cmp dword [tree_split],0
    cmovne eax,[bar_page+rcx]
    add eax,[prefix_count]
    call write_kv
    add [conv],edi
    ; Independently walk the uploaded KV rows. They must visit the
    ; same tokens as the recurrent state, ending at this node.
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
    mov r8d,edi
    not r8d
    mov [vals+rax+12],r8d
    ret
