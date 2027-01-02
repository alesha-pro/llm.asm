; FORK(dst, src, input, limit) starts at the next decode boundary.
; The source's last reply has not entered its KV or recurrent state yet.
section .bss
fork_src: resd 1
fork_input: resd 1
fork_limit: resd 1
slot_saved: resd 1
slot_suffix: resd 1
fork_extra: resd 1
section .text
slot_fork:
    cmp byte [slots_on],1
    jne slot_discard
    cmp dword [temperature],0
    jne slot_discard
    mov eax,[slot_req+8]
    sub eax,12
    cmp dword [slot_req],13
    je .turn
    test eax,eax
    jnz slot_discard
.turn:
    cmp eax,4*turn_id_capacity
    ja slot_discard
    test al,3
    jnz slot_discard
    shr eax,2
    mov [fork_extra],eax
    mov edi,fork_src
    mov esi,12
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov ecx,[fork_extra]
    test ecx,ecx
    jz .source
    mov edi,text_ids
    lea esi,[rcx*4]
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov ecx,[fork_extra]
.check:
    dec ecx
    mov eax,[text_ids+rcx*4]
    cmp rax,[vocab]
    jae slot_reject
    test ecx,ecx
    jnz .check
.source:
    mov r13d,[slot_req+4]
    cmp r13d,[slot_count]
    jae slot_reject
    bt [slot_live],r13d
    jc slot_reject
    mov edi,[fork_src]
    cmp edi,[slot_count]
    jae slot_reject
    bt [slot_live],edi
    jnc slot_reject
    mov eax,[fork_input]
    cmp eax,-1
    jne .override
    mov eax,[slot_token+rdi*4]
    mov [fork_input],eax
    jmp .select
.override:
    cmp rax,[vocab]
    jae slot_reject
    cmp eax,[tok_end]
    je slot_reject
.select:
    call slot_select
    mov r12,[position]
    mov ecx,[fork_src]
    cmp r12d,[slot_prompt+rcx*4]
    jb slot_reject
    cmp qword [kv_used+rcx*8],0  ; a live source must still own its page table
    je slot_reject
    mov edi,[fork_limit]
    test edi,edi
    jz slot_reject
    add rdi,r12
    mov eax,[fork_extra]
    add rdi,rax
    cmp rdi,turn_id_capacity
    ja slot_reject
    cmp rdi,[max_seq]
    ja slot_reject
    cmp rdi,KV_NBLOCKS*256
    ja slot_reject
    KV_CHECK_INDEXED slot_reject
    ; Charge only the writable suffix. Every full block is still live.
    add rdi,255
    shr rdi,8
    mov r15,r12
    shr r15,8
    mov rcx,rdi
    sub rcx,r15
    cmp rcx,[radix_credit]
    ja slot_reject
    sub [radix_credit],rcx
    mov [radix_limit+r13*8],rdi
    mov qword [radix_path+r13*8],-1
    mov rdi,[slot_arena]
    mov esi,r13d
    mov edx,[fork_src]
    mov ecx,r12d
    call sb_clone
    test rax,rax
    jnz fail_gpu
    mov rdi,[slot_arena]
    mov esi,r13d
    mov edx,r12d
    mov ecx,[fork_limit]
    ; First input plus any continuation form the new prefill suffix.
    ; Its final row yields the first of the requested outputs.
    cmp dword [slot_req],13
    jne .admit
    add edx,[fork_extra]
    inc edx
    dec ecx
.admit:
    call sb_admit
    test rax,rax
    jnz fail_gpu

    mov ebx,[fork_src]
    shl ebx,8
    xor r14d,r14d
.bind:
    mov eax,ebx
    add eax,r14d
    mov rax,[kv_owned+rax*8]
    cmp r14,r15
    jae .attach
    mov qword [rax+kpage.full],1
.attach:
    call radix_bind
    inc r14
    mov eax,[fork_src]
    cmp r14,[kv_used+rax*8]
    jb .bind
    mov [kv_used+r13*8],r14

    ; Switching spills the source's private state pointers. Copy only
    ; recurrence and PLE, keeping the destination's page table and graph.
    push qword [ple_prev]
    mov edi,r13d
    call slot_select
    pop qword [ple_prev]
    mov [position],r12
    mov [slot_prompt+r13*4],r12d
%ifdef SERVE_REPLAY
    mov dword [slot_bytes_len+r13*4],0
%endif
    mov eax,[fork_limit]
    mov [slot_left+r13*8],rax
    mov eax,[fork_input]
    mov [slot_token+r13*4],eax
    mov dword [slot_nstop+r13*4],0
    cmp dword [slot_req],12
    jne .extend
    bts [slot_saved],r13d
    jmp .ready
.extend:
    cmp dword [slot_req],13
    jne .ready
    bts [slot_suffix],r13d
    imul edi,r13d,turn_id_capacity*4
    lea rdi,[rdi+r12*4+slot_ids]
    stosd
    mov esi,text_ids
    mov ecx,[fork_extra]
    lea eax,[r12+rcx+1]
    mov [slot_prompt+r13*4],eax
    rep movsd
.ready:

    mov rax,[qmd_pool]
    mov [target_pool],rax
    imul ebx,[fork_src],slot_stride
    add rbx,slot_contexts
    lea r14,[rbx+slot_state_offset]
    mov r15d,state_ptrs
    xor r12d,r12d
.layer:
    imul eax,r12d,320
    cmp qword [layers+rax+QKV],0
    je .next
    mov rdi,[r15]
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    shr rdx,2
    call emit_vram_copy
    mov rdi,[r15+8]
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    shr rdx,2
    call emit_vram_copy
.next:
    add r14,16
    add r15,16
    inc r12
    cmp r12,[nlayer]
    jb .layer
    mov rdi,[s_ple_hist]
    mov rsi,[rbx+slot_ple_offset]
    imul rdx,[hc_dim],9
    call emit_vram_copy
    call flush_graph
    mov eax,[slot_current]
    bts [slot_live],eax
    call radix_trace_fork
    jmp slot_done
