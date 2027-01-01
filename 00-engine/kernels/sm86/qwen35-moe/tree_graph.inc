; A four-row graph fixes both the attention geometry and the fork edge.
section .bss
alignb 8
tree_pool: resq 1
tree_qmds: resq 1
tree_geometry: resd 1

section .text
tree_run_four:
    mov edx,[position]
    call tree_window
    cmp eax,4
    jb bad_shape
    mov ecx,[tree_split]
    test ecx,ecx
    jz .key
    mov eax,[tree_parent+rcx*4]
    shl eax,16
    shl ecx,8
    or r8d,eax
    or r8d,ecx
.key:
    mov rax,[tree_pool]
    test rax,rax
    jz .allocate
    cmp r8d,[tree_geometry]
    je .run
    mov [tree_geometry],r8d
    jmp .bake
.allocate:
    mov [tree_geometry],r8d
    mov edi,8<<20
    mov esi,2|8|16
    call alloc_checked
    mov [tree_pool],rax
.bake:
    mov qword [pending],0
    mov [target_pool],rax
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rdi,[sR]
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    push rbx
    xor ebx,ebx
.winner:
    imul rsi,[vocab],4
    imul rsi,rbx
    add rsi,[logits]
    mov rdi,[tree_path_va]
    lea rdi,[rdi+1024+rbx*4]
    call emit_argmax_from
    inc ebx
    cmp ebx,4
    jb .winner
    pop rbx
    cmp qword [pending],8192
    ja bad_shape
    mov rdi,[tree_pool]
    call bake_static_pool
    mov [tree_qmds],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
.run:
    mov rdi,[tree_pool]
    mov rsi,[tree_qmds]
    call run_static_pool
    mov byte [tree_fused],1
    add qword [position],4
    imul rax,[hc_dim],12
    add rax,[sR]
    mov [head_in],rax
    ret

; Project all candidates together. Only QK, index selection and attention
; need separate causal extents. Run the side path first, then overwrite
; its suffix with the final path. The shared prefix stays in the cache.
tree_emit_runs:
    push qword [batch]
    push qword [state_va]
    mov byte [tree_live],TREE_RUN
    mov eax,[tree_split]
    mov [batch],rax
    mov rax,[tree_path_va]
    add rax,TREE_RUN_STATES
    mov [state_va],rax
    call emit_one_layer.fa_run

    mov ecx,[tree_split]
    mov eax,[tree_header+4]
    sub eax,ecx
    mov [batch],rax
    add qword [state_va],32
    push qword [position]
    mov eax,[tree_parent+rcx*4]
    inc eax
    add [position],rax              ; dynamic indexer grid includes the stem
    ; Shift only inputs and the final output. Q and indexer workspaces
    ; are scratch and can be reused once the first attention finishes.
    push qword [sx_norm]
    push qword [sqkv]
    push qword [sk]
    push qword [sv]
    push qword [snorm]
    push qword [rope_va]
    shl ecx,2
    mov rax,[dim]
    imul rax,rcx
    add [sx_norm],rax
    mov rax,[kvwidth]
    imul rax,rcx
    add [sk],rax
    add [sv],rax
    mov rax,[qwidth]
    imul rax,rcx
    add [snorm],rax
    add rax,rax
    add [sqkv],rax
    mov rax,[rope_dim]
    imul rax,rcx
    add [rope_va],rax
    call emit_one_layer.fa_run
    pop qword [rope_va]
    pop qword [snorm]
    pop qword [sv]
    pop qword [sk]
    pop qword [sqkv]
    pop qword [sx_norm]
    pop qword [position]
    pop qword [state_va]
    pop qword [batch]
    mov byte [tree_live],1
    ret
