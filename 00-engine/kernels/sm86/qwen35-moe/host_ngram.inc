; Index the most recent four-token suffix with a full K-token continuation.
; End offsets fit in 16 bits (max_seq <= 65536); zero is never a valid end.
; Hash collisions evict an entry, but cannot manufacture a match.
%define NGRAM_BITS 14
section .bss
alignb 8
ngram_single: resq 1
ngram_resume: resd 1
ngram_delay: resd 1
ngram_ends: resw 1 << NGRAM_BITS
section .text

ngram_init:
    mov al,[mtp_ready]
    cmp byte [ngram_mode],0
    je .done
    cmp byte [mtp_disabled],0
    jne usage_error
    cmp byte [serve_abi_mode],0
    jne usage_error
    cmp byte [is_qwen4],0
    je usage_error
    cmp qword [nlayer],40
    jne usage_error
    mov al,1
.done:
    mov [verify_ready],al
    ret

ngram_clear:
    mov qword [ngram_single],0
    mov dword [ngram_resume],0
    mov dword [ngram_delay],8
    lea rdi,[ngram_ends]
    xor eax,eax
    mov ecx,(1 << NGRAM_BITS)/4
    rep stosq
    ret

; EDX = end offset, EAX = table slot. Mix all four u32 IDs in order.
ngram_hash:
    mov rax,[sample_history+rdx*4-12]
    rol rax,17
    xor rax,[sample_history+rdx*4-4]
    mov rcx,0x9e3779b97f4a7c15
    imul rax,rcx
    shr rax,64-NGRAM_BITS
    ret

; EDI = consumed input at EDX. Delay insertion by K so even short periods
; have a complete continuation. Never index unconsumed verifier outputs.
ngram_record:
    mov [sample_history+rdx*4],edi
    cmp edx,3+MTP_K
    jb .done
    sub edx,MTP_K
    call ngram_hash
    mov [ngram_ends+rax*2],dx
    add edx,MTP_K
.done:
    ret

; CF = 1 if mtp_vtoks[1..MTP_K] holds a proposal. Preserves EDI.
ngram_draft:
    mov edx,[position]
    cmp edx,3+MTP_K
    jb .miss
    cmp edx,[ngram_resume]
    jb .miss
    call ngram_hash
    movzx ecx,word [ngram_ends+rax*2]
    test ecx,ecx
    jz .miss
    lea rsi,[sample_history+rcx*4]
    mov rax,[rsi-12]
    cmp rax,[sample_history+rdx*4-12]
    jne .miss
    mov rax,[rsi-4]
    cmp rax,[sample_history+rdx*4-4]
    jne .miss
%assign i 1
%rep MTP_K
    mov eax,[rsi+i*4]
    mov [mtp_vtoks+i*4],eax
%assign i i+1
%endrep
%undef i
    stc
    ret
.miss:
    clc
    ret
