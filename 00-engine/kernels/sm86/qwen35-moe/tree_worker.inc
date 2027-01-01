; Qwen4 greedy verification worker. LE u32 (opcode,count,ids[count]).
; 1 begin prompt -> one winner; 2 score a path without committing;
; 3 append committed tokens; 4 probe greedily from ids[0] (zero padding).
; 2/3/4 return one winner per consumed token.
; The only KV rows overwritten by a probe are *after* the checkpoint.
section .bss
alignb 8
tree_header: resd 2
tree_scores: resd 64
tree_index:  resd 1
tree_dirty:  resd 1             ; 0 clean, 2 serial, 5 packed
tree_probed: resd 64
tree_reuse: resb 1
alignb 4
; Op 6 confirms a proposed path from its first known-correct token.
; It returns two u32s: actual consumed length and next winner.
tree_confirmed: resd 2
%include "tree_paths.inc"

section .text
tree_loop:
    call prefix_init
    cmp qword [prefix_vram],0
    je fail_gpu
.next:
    mov edi,tree_header
    mov esi,8
    call abi_read_exact
    test eax,eax
    jz success
    js usage_error
    mov eax,[tree_header]
    cmp eax,1
    jb usage_error
    cmp eax,7
    je tree_continue
    ja usage_error
    cmp byte [tree_mode],2
    jne .read
    cmp eax,1                       ; auto owns the entire continuation
    jne usage_error
.read:
    mov dword [tree_begin],0
    mov edx,[tree_header+4]
    test edx,edx
    jz usage_error
    cmp eax,1
    je .bounds
    cmp edx,64
    ja usage_error
    cmp eax,5
    jne .append
    cmp edx,TREE_N
    ja usage_error
.append:
    cmp qword [prefix_count],0
    je usage_error
    add rdx,[prefix_count]
.bounds:
    cmp rdx,[max_seq]
    ja usage_error
    mov edi,text_ids
    mov esi,[tree_header+4]
    shl esi,2
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov ecx,[tree_header+4]
.validate:
    mov eax,[text_ids+rcx*4-4]
    cmp rax,[vocab]
    jae usage_error
    dec ecx
    jnz .validate
    cmp dword [tree_header],1
    jne .path
    mov ecx,[tree_header+4]
    mov [tree_begin],ecx
    mov esi,text_ids
    mov edi,prefix_ids
    rep movsd
    call clear_state
    mov esi,text_ids
    mov edx,[tree_header+4]
    call prefill_ids
    call greedy_head
    mov [tree_scores],eax
    mov dword [tree_header+4],1
    jmp .save
.path:
    cmp dword [tree_dirty],0
    je .start
    ; A matching last probe already left all the recurrent and KV state
    ; in place. Keep its scores and run only the newly committed suffix.
    ; Op 4 records actual tokens, never its caller-supplied padding.
    cmp dword [tree_dirty],5
    jne .match_serial
    cmp dword [tree_header],3
    je .commit_leaf
    cmp dword [tree_header],6
    jne .restore
    call tree_match_leaf
    test ecx,ecx
    jnz .confirmed                 ; keep the leaf live for op 3
    jmp .restore
.commit_leaf:
    call tree_match_leaf
    test ecx,ecx
    jz .restore
    call tree_commit_leaf
    jmp .save
.match_serial:
    cmp dword [tree_header],3
    jne .restore
    mov ecx,[tree_index]
    cmp ecx,[tree_header+4]
    ja .restore
    mov esi,tree_probed
    mov edi,text_ids
    repe cmpsd
    jne .restore
    mov ecx,[tree_index]
    cmp ecx,[tree_header+4]
    je .save
    jmp .step
.restore:
    call .rollback
    jmp .start
.rollback:
    mov rax,[prefix_count]
    mov [position],rax
    mov rax,[prefix_prev]
    mov [ple_prev],rax
    mov rax,[prefix_head]
    mov [head_in],rax
    mov ebx,1
    mov r15,[prefix_vram]
    jmp prefix_transfer
.start:
    cmp dword [tree_header],5
    jne .serial
    call tree_read_paths
    ; A singleton can rebuild the persistent decode graph at a context
    ; threshold. Keep that graph independent of the transient path table.
    cmp dword [tree_header+4],1
    je .serial
    mov edx,[prefix_count]
    call tree_window
    mov ecx,[tree_header+4]
    cmp ecx,eax
    ja .paths
    cmp edx,DECODE_LONG_POSITION
    jb .packed
    cmp dword [tree_split],0
    jne .packed
    cmp ecx,4
    ja .paths
    lea eax,[rcx-1]
    mov esi,eax
    shl esi,6
    cmp [tree_paths+rsi],eax
    jne .paths
.packed:
    call tree_verify_batch
    mov dword [tree_dirty],5
    jmp .reply
.paths:
    ; Replay straddling batches and trees that revisit overwritten ancestors.
    mov dword [tree_index],0
.node:
    mov ebp,[tree_index]
    shl ebp,6
    add ebp,tree_paths
    xor ebx,ebx
.edge:
    mov eax,[rbp+rbx*4+4]
    sub eax,[prefix_count]
    mov edi,[text_ids+rax*4]
    push rbp
    push rbx
    call decode_step_and_head
    pop rbx
    pop rbp
    inc ebx
    cmp ebx,[rbp]
    jbe .edge
    mov ecx,[tree_index]
    mov [tree_scores+rcx*4],eax
    call .rollback
    inc dword [tree_index]
    mov eax,[tree_index]
    cmp eax,[tree_header+4]
    jb .node
    mov dword [tree_dirty],0
    jmp .reply
.serial:
    mov dword [tree_index],0
.step:
    mov ecx,[tree_index]
    mov edi,[text_ids+rcx*4]
    cmp dword [tree_header],4
    jne .force
    test ecx,ecx
    jz .force
    mov edi,[tree_scores+rcx*4-4]
.force:
    mov [tree_probed+rcx*4],edi
    call decode_step_and_head
    mov ecx,[tree_index]
    mov [tree_scores+rcx*4],eax
    inc ecx
    mov [tree_index],ecx
    cmp ecx,[tree_header+4]
    jae .scored
    cmp dword [tree_header],6
    jne .step
    cmp eax,[text_ids+rcx*4]
    je .step
    ; Disagreement: do not consume the rejected edge or its descendants.
    ; EAX is the ordinary decode winner after ECX valid inputs.
.confirm:
    mov dword [tree_dirty],2
.confirmed:
    mov [tree_confirmed],ecx
    mov [tree_confirmed+4],eax
    mov edi,tree_confirmed
    mov esi,8
    jmp .write
.scored:
    cmp dword [tree_header],6
    je .confirm
    mov eax,[tree_header]
    cmp eax,3
    je .save
    mov dword [tree_dirty],2           ; includes singleton opcode 5
    jmp .reply
.save:
    call .checkpoint
    mov dword [tree_dirty],0
    jmp .reply
.checkpoint:
    mov rax,[position]
    mov [prefix_count],rax
    mov rax,[ple_prev]
    mov [prefix_prev],rax
    mov rax,[head_in]
    mov [prefix_head],rax
    xor ebx,ebx
    mov r15,[prefix_vram]
    jmp prefix_transfer
.reply:
    mov edi,tree_scores
    mov esi,[tree_header+4]
    shl esi,2
.write:
    call abi_write_exact
    test eax,eax
    js usage_error
    jmp .next

; EDX = first input position. Return rows until the next decode
; geometry change and its graph key in R8D. The first sparse query
; has position Q4_SPARSE_START-1, counting the input at position zero.
tree_window:
    xor r8d,r8d
    mov eax,DECODE_LONG_POSITION
    cmp edx,eax
    jb .limit
    inc r8d
    cmp byte [q4_has_indexer],0
    je .capacity
    mov eax,Q4_SPARSE_START-1
    cmp edx,eax
    jb .limit
    inc r8d
.capacity:
    mov eax,[max_seq]
.limit:
    sub eax,edx
    ret

%include "tree_continue.inc"
