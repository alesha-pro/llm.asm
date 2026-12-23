; Op 7 immediately follows a prompt. The count includes its first winner.
; prefix_ids[position] holds the next known token, not an input already in KV.
section .bss
alignb 4
tree_begin: resd 1
tree_end: resd 1
tree_misses: resd 1
tree_pause: resd 1
tree_batches: resd 1
tree_branches: resd 1
tree_accepted: resd 1
tree_replays: resd 1
tree_greedy: resd 1
tree_stats_end:

section .text
tree_continue:
    mov eax,[tree_begin]
    test eax,eax
    jz usage_error
    mov ecx,[tree_header+4]
    test ecx,ecx
    jz usage_error
    add rcx,rax
    cmp rcx,[max_seq]
    ja usage_error
    dec ecx
    mov [tree_end],ecx
    mov ecx,[tree_scores]
    mov [prefix_ids+rax*4],ecx
    mov edi,tree_misses
    mov ecx,(tree_stats_end-tree_misses)/4
    xor eax,eax
    rep stosd
.next:
    mov edx,[position]
    mov ecx,[tree_end]
    sub ecx,edx
    jz .finish
    cmp byte [tree_reuse],0
    je .serial
    cmp dword [tree_pause],0
    je .try
    dec dword [tree_pause]
    jmp .serial
.try:
    mov eax,DECODE_LONG_POSITION
    sub eax,edx
    jbe .serial
    cmp ecx,eax
    cmova ecx,eax
    cmp ecx,2
    jb .serial
    call tree_propose
    test eax,eax
    jz .serial
    mov [tree_header+4],eax
    cmp rdx,[prefix_count]
    je .ready
    call tree_loop.checkpoint
.ready:
    call tree_build_paths
    call tree_verify_batch
    inc dword [tree_batches]
    mov rbp,[tree_leaf]
    mov ecx,[rbp]
    inc ecx
    cmp ecx,[tree_header+4]
    je .match
    inc dword [tree_branches]
    mov [tree_header+4],ecx
    dec ecx
    mov esi,text_ids+8
    mov edi,text_ids+4
    rep movsd
.match:
    call tree_match_leaf
    test ecx,ecx
    jz .miss
    mov dword [tree_misses],0
    add [tree_accepted],ecx
    call tree_commit_leaf
    call flush_graph
    mov rdi,[prefix_count]
    lea rdi,[prefix_ids+rdi*4+4]
    mov esi,tree_scores
    mov ecx,[tree_header+4]
    rep movsd
    jmp .next
.miss:
    inc dword [tree_replays]
    call tree_loop.rollback
    inc dword [tree_misses]
    cmp dword [tree_misses],2
    jb .serial
    mov dword [tree_pause],8
.serial:
    mov eax,[position]
    mov edi,[prefix_ids+rax*4]
    call decode_step_and_head
    mov rcx,[position]
    mov [prefix_ids+rcx*4],eax
    inc dword [tree_greedy]
    jmp .next
.finish:
    mov edi,[tree_begin]
    mov esi,[tree_end]
    sub esi,edi
    lea edi,[prefix_ids+rdi*4+4]
    shl esi,2
    jz .stats
    call abi_write_exact
    test eax,eax
    js usage_error
.stats:
    mov dword [tree_begin],0
    mov qword [prefix_count],0
    mov edi,tree_batches
    mov esi,tree_stats_end-tree_batches
    jmp tree_loop.write

; EDX = index of the known root, ECX = available rows. Rank suffixes by
; length, then recency. An overlapping occurrence continues periodically.
tree_propose:
    mov r8d,edx
    xor r9d,r9d
    xor r10d,r10d
    mov r11d,-1
.scan:
    dec r8d
    cmp r8d,2
    jl .ranked
    mov eax,edx
    sub eax,r8d
    cmp eax,512
    ja .ranked
    mov esi,r8d
    mov edi,edx
.compare:
    mov eax,[prefix_ids+rsi*4]
    cmp eax,[prefix_ids+rdi*4]
    jne .length
    dec esi
    dec edi
    test esi,esi
    js .length
    mov eax,edx
    sub eax,edi
    cmp eax,32
    jb .compare
.length:
    mov eax,edx
    sub eax,edi
    cmp eax,3
    jb .scan
    cmp eax,r9d
    jbe .other
    mov r9d,eax
    mov r11d,r10d
    lea r10d,[r8+1]
    cmp eax,32
    je .ranked
    jmp .scan
.other:
    mov eax,[prefix_ids+r8*4+4]
    cmp eax,[prefix_ids+r10*4]
    je .scan
    lea r11d,[r8+1]
    jmp .scan
.ranked:
    xor eax,eax
    test r9d,r9d
    jz .done
    mov eax,4
    cmp dword [tree_misses],0
    je .limit
    mov eax,2
.limit:
    cmp eax,ecx
    cmova eax,ecx
    mov esi,[prefix_ids+rdx*4]
    mov [text_ids],esi
    mov dword [tree_parent],-1
    mov ecx,1
    xor edi,edi
    cmp eax,4
    jb .chain
    test r11d,r11d
    jle .chain
    mov esi,[prefix_ids+r11*4]
    cmp esi,[prefix_ids+r10*4]
    je .chain
    mov [text_ids+4],esi
    mov dword [tree_parent+4],0
    inc ecx
.chain:
    mov r8d,r10d
.copy:
    mov esi,[prefix_ids+r8*4]
    mov [text_ids+rcx*4],esi
    mov [tree_parent+rcx*4],edi
    mov edi,ecx
    inc r8d
    cmp r8d,edx
    cmova r8d,r10d
    inc ecx
    cmp ecx,eax
    jb .copy
.done:
    ret
