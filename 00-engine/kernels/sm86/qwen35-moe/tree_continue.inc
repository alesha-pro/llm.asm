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
tree_mtp_rounds: resd 1
tree_mtp_hits: resd 1
tree_auto_end:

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
    cmp byte [tree_mode],2
    jne .backoff
    ; The GPU state can be ahead of position. Drain verified winners
    ; before starting a tree checkpoint at the committed boundary.
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jb .serial
.backoff:
    cmp dword [tree_pause],0
    je .try
    dec dword [tree_pause]
    jmp .serial
.try:
    call tree_window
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
    mov eax,[tree_scores]
    cmp eax,[text_ids+4]
    je .side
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
    cmp byte [tree_mode],2
    jne .record
    call tree_sync_mtp
.record:
    mov rdi,[prefix_count]
    lea rdi,[prefix_ids+rdi*4+4]
    mov esi,tree_scores
    mov ecx,[tree_header+4]
    rep movsd
    jmp .next
.side:
    ; The first child won, but the other child owns the live state.
    ; Rebuild [root, side, winner-after-side] as a linear batch. Both
    ; edges must pass tree_match_leaf again before any state can stick.
    mov eax,[tree_scores+4]
    mov [text_ids+8],eax
    mov dword [tree_parent+8],1
    mov dword [tree_header+4],3
    call tree_loop.rollback
    jmp .ready
.miss:
    inc dword [tree_replays]
    call tree_loop.rollback
    cmp byte [tree_mode],2
    je .pause
    inc dword [tree_misses]
    cmp dword [tree_misses],2
    jb .pause
    mov dword [tree_pause],32
    jmp .serial
.pause:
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
    cmp byte [tree_mode],2
    jne tree_loop.write
    mov eax,[mtp_draft_rounds]
    mov [tree_mtp_rounds],eax
    mov eax,[mtp_draft_acc]
    mov [tree_mtp_hits],eax
    mov esi,tree_auto_end-tree_batches
    jmp tree_loop.write

; EDX = index of the known root, ECX = available rows. Rank suffixes by
; length, then recency. An overlapping occurrence continues periodically.
tree_propose:
    mov r8d,edx
    xor r9d,r9d
    xor r10d,r10d
    xor r11d,r11d
    xor ebx,ebx
.scan:
    dec r8d
    test r8d,r8d
    js .ranked
    mov eax,edx
    sub eax,r8d
    cmp eax,512
    ja .ranked
    cmp byte [tree_mode],2
    jne .within
    cmp eax,32
    ja .ranked
.within:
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
    cmp byte [tree_mode],2
    jne .native
    ; A repeated phrase elsewhere is not a cycle. Require two adjacent
    ; periods and at least 16 tokens of evidence before leaving MTP.
    cmp eax,16
    jb .scan
    mov esi,edx
    sub esi,r8d
    cmp eax,esi
    jb .scan
    lea r10d,[r8+1]
    mov eax,4
    cmp ecx,eax
    jb .skip
    jmp .limit
.skip:
    xor eax,eax
    ret
.native:
    ; Keep the two best *distinct* successor IDs. Scanning newest
    ; first makes an equal-length match lose the tie.
    cmp eax,ebx
    jbe .scan
    mov esi,[prefix_ids+r8*4+4]
    cmp eax,r9d
    jbe .other
    test r9d,r9d
    jz .promote
    cmp esi,[prefix_ids+r10*4]
    je .promote
    mov ebx,r9d
    mov r11d,r10d
.promote:
    mov r9d,eax
    lea r10d,[r8+1]
    cmp eax,32
    jb .scan
    xor r11d,r11d                  ; saturated match: keep the long chain
    jmp .ranked
.other:
    cmp esi,[prefix_ids+r10*4]
    je .scan
    mov ebx,eax
    lea r11d,[r8+1]
    jmp .scan
.ranked:
    xor eax,eax
    ; A failed probe already cost a batch and a restore. Require
    ; another matching token until a prediction succeeds again.
    cmp r9d,3
    jb .done
    ja .width
    cmp dword [tree_misses],0
    jne .done
.width:
    cmp ecx,3
    jb .linear
    test r11d,r11d
    jz .linear
    lea esi,[r9+rbx]
    cmp esi,5                       ; evidence across both suffixes
    jb .done
    cmp edx,DECODE_LONG_POSITION
    jb .fork
    cmp byte [q4_has_indexer],0
    je .linear
    cmp edx,Q4_SPARSE_START-1
    jb .linear
.fork:
    ; For a short match spend the third row on breadth, not a second
    ; guess down the primary path. Either successor can win on its own.
    mov eax,3
    cmp r9d,6
    jb .limit
    inc eax
    jmp .limit
.linear:
    xor r11d,r11d
    cmp r9d,5
    jb .done
    mov eax,2
    cmp r9d,6
    jb .limit
    cmp dword [tree_misses],0
    jne .limit
    mov eax,4
.limit:
    cmp eax,ecx
    cmova eax,ecx
    mov esi,[prefix_ids+rdx*4]
    mov [text_ids],esi
    mov dword [tree_parent],-1
    mov ecx,1
    xor edi,edi
    test r11d,r11d
    jz .chain
    mov esi,[prefix_ids+r11*4]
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
