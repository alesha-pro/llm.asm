; The table and winners share one BAR page. Reuse a single scratch arena
; layer by layer: no copies for linear edges or leaves.
section .bss
alignb 8
tree_path_va: resq 1
tree_scratch: resq 1
tree_rope_rows: resq TREE_N
tree_leaf: resq 1
tree_live: resb 1                 ; 0 ordinary, 1 packed, 2 linear attention span
TREE_RUN equ 2
tree_fused: resb 1

section .text
; Only the final leaf can be reused. Its ancestors occupy arbitrary
; projection rows but consecutive logical positions. The B=1 kernel
; reads position at +4, so a baked chain also follows each new prefix.
%define TREE_INDEX_POS 2048
TREE_RUN_STATES equ 2176          ; two 32-byte records inside tree_path_va
tree_store_index:
    push rbx
    push rbp
    mov rbp,[tree_leaf]
    xor ebx,ebx
.row:
    mov eax,[rbp+rbx*4+4]
    sub eax,[prefix_count]
    shl eax,9                       ; 128 F32 values per projected key
    add rax,[s_idx_k]
    mov [args],rax
    mov rax,[tree_path_va]
    lea rax,[rax+TREE_INDEX_POS+rbx*4-4]
    mov [args+0x20],rax
    OP_EX k_idx_store_and_pool_b1,1,32,48,512
    inc ebx
    cmp ebx,[rbp]
    jbe .row
    pop rbp
    pop rbx
    ret

; Each span has its own logical positions. Recompute a completed pool
; after replacing a sibling, before that sibling's successor reads it.
tree_store_span:
    push rbx
    mov rax,[state_va]
    add rax,8
    mov [args+0x20],rax
    xor ebx,ebx
.store:
    OP_EX k_idx_store_and_pool_b1,1,32,48,512
    add qword [args],128*4
    add qword [args+0x20],4
    inc ebx
    cmp ebx,[batch]
    jb .store
    pop rbx
    ret

tree_verify_batch:
    cmp qword [tree_path_va],0
    jne .paths
    mov edi,4096
    mov esi,2|16
    call alloc_checked
    mov [tree_path_va],rax
.paths:
    cmp dword [tree_forks],0
    je .forward
    cmp qword [tree_scratch],0
    jne .forward
    mov rdi,[conv_bytes]
    add rdi,[ssm_bytes]
    imul rax,[hc_dim],36
    cmp rdi,rax
    cmovb rdi,rax
    imul rdi,TREE_N
    xor esi,esi
    call alloc_checked
    mov [tree_scratch],rax
.forward:
    mov rdi,[tree_path_va]
    cmp byte [q4_has_indexer],0
    je .upload
    mov ecx,[tree_split]
    test ecx,ecx
    jz .chain
    lea rsi,[rdi+TREE_RUN_STATES]
    mov eax,[prefix_count]
    call .state
    mov eax,[tree_parent+rcx*4]
    inc eax
    add eax,[prefix_count]
    neg ecx
    add ecx,[tree_header+4]
    add rsi,32
    call .state
    jmp .upload
.state:
    mov [rsi+4],eax
    mov [rsi+8],ecx
    xor edx,edx
.row:
    mov [rsi+12+rdx*4],eax
    inc eax
    inc edx
    cmp edx,ecx
    jb .row
    ret
.chain:
    mov eax,[prefix_count]
    xor ecx,ecx
.positions:
    mov [rdi+TREE_INDEX_POS+rcx*4],eax
    inc eax
    inc ecx
    cmp ecx,[tree_header+4]
    jb .positions
.upload:
    mov esi,tree_paths
    mov edx,[tree_header+4]
    shl edx,6
    call stream_to_gpu
    mov ecx,[tree_header+4]
    mov esi,text_ids
    mov edi,tree_probed
    rep movsd
    mov eax,[tree_header+4]
    dec eax
    shl eax,6
    add rax,tree_paths
    mov [tree_leaf],rax
    mov byte [tree_fused],0
    mov byte [tree_live],1
    mov byte [mtp_verify_snap],1
    mov esi,text_ids
    mov edx,[tree_header+4]
    call forward
    mov byte [mtp_verify_snap],0
    mov byte [tree_live],0
    cmp byte [tree_fused],0
    jne .readback
    ; All HC rows survive projection. Emit every winner before the one fence.
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
.head:
    imul rdi,[hc_dim],4
    imul rdi,r12
    add rdi,[sR]
    call emit_project_head
    mov rdi,[tree_path_va]
    lea rdi,[rdi+1024+r12*4]
    call emit_argmax_at
    inc r12d
    cmp r12d,[tree_header+4]
    jb .head
    call flush_graph
.readback:
    mov rsi,[tree_path_va]
    add rsi,1024
    mov edi,tree_scores
    mov ecx,[tree_header+4]
    rep movsd
    ret

; R12 = node, R14 = state_ptrs entry for GDN. EDI = 0 PLE, 1 GDN.
; On entry, the live state belongs to the preceding node (or the prefix).
tree_load:
    movsxd rdx,dword [tree_parent+r12*4]
    lea rax,[rdx+1]
    cmp rax,r12
    je tree_skip
    xor esi,esi
    jmp tree_state
tree_save:
    bt [tree_forks],r12d
    jnc tree_skip
    mov rdx,r12
    mov esi,1
tree_state:
    push rbx
    push rbp
    mov ebx,esi
    mov rbp,[conv_bytes]
    add rbp,[ssm_bytes]
    test edi,edi
    jnz .gdn
    imul rcx,[hc_dim],36
    test rdx,rdx
    js .ple_prefix
    imul rdx,rcx
    add rdx,[tree_scratch]
    mov rbp,rdx
    jmp .ple_copy
.ple_prefix:
    imul rbp,[nlinear]
    add rbp,[prefix_vram]
.ple_copy:
    mov rdx,rcx
    mov rsi,[s_ple_hist]
    call .copy
    jmp .done
.gdn:
    test rdx,rdx
    js .gdn_prefix
    imul rbp,rdx
    add rbp,[tree_scratch]
    jmp .gdn_copy
.gdn_prefix:
    mov eax,[cur_gdn_idx]
    imul rbp,rax
    add rbp,[prefix_vram]
.gdn_copy:
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    call .copy
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    call .copy
.done:
    pop rbp
    pop rbx
    ret
.copy:
    mov rdi,rbp
    add rbp,rdx
    shr rdx,2
    test ebx,ebx
    jnz emit_vram_copy
    xchg rsi,rdi
    jmp emit_vram_copy
tree_skip:
    ret

; The last physical node owns the live recurrent state, PLE history and
; head. Only its complete path can be committed without restoring a probe.
tree_match_leaf:
    cmp byte [tree_reuse],0
    je .miss
    mov rbp,[tree_leaf]
    mov ecx,[rbp]
    inc ecx
    cmp ecx,[tree_header+4]
    jne .miss
    xor ebx,ebx
.match:
    mov eax,[rbp+rbx*4+4]
    sub eax,[prefix_count]
    mov edx,[tree_probed+rax*4]
    cmp edx,[text_ids+rbx*4]
    jne .miss
    mov eax,[tree_scores+rax*4]
    inc ebx
    cmp ebx,ecx
    je .hit
    cmp eax,[text_ids+rbx*4]       ; each child must be the target winner
    je .match
.miss:
    xor ecx,ecx
.hit:
    ret

tree_commit_leaf:
    ; Parent indices increase strictly. Compact left to right so that
    ; neither a score nor a KV row overwrites an unread ancestor.
    mov r15,[kvwidth]
    shl r15,2
    mov cl,[kv_half]
    shr r15,cl
    xor ebx,ebx
.row:
    mov eax,[rbp+rbx*4+4]
    sub eax,[prefix_count]
    mov edx,[tree_scores+rax*4]
    mov [tree_scores+rbx*4],edx
    cmp dword [tree_split],0         ; both spans already wrote logical KV
    jne .next
    cmp eax,ebx
    je .next
    add rax,[prefix_count]
    imul rax,r15
    mov r13,rax
    mov r14,[prefix_count]
    add r14,rbx
    imul r14,r15
    xor r12d,r12d
.layer:
    imul rax,r12,320
    cmp qword [layers+rax+QKV],0
    jne .skip
    mov rax,r12
    shl rax,4
    mov rdi,[state_ptrs+rax]
    call .copy
    mov rax,r12
    shl rax,4
    mov rdi,[state_ptrs+rax+8]
    call .copy
.skip:
    inc r12
    cmp r12,[nlayer]
    jb .layer
.next:
    inc ebx
    cmp ebx,[tree_header+4]
    jb .row
    add rbx,[prefix_count]
    mov [position],rbx
    ret
.copy:
    lea rsi,[rdi+r13]
    add rdi,r14
    mov rdx,r15
    shr rdx,2
    jmp emit_vram_copy
