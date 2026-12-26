; For a four-node chain the topology, buffers and attention kernel stay
; fixed before split-K. Bake the trunk and all four heads in one graph.
section .bss
alignb 8
tree_pool: resq 1
tree_qmds: resq 1

section .text
tree_run_chain:
    cmp qword [tree_pool],0
    jne .run
    mov edi,8<<20
    mov esi,2|8|16
    call alloc_checked
    mov [tree_pool],rax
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
