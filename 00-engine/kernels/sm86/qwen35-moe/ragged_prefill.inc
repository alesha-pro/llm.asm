; Consecutive prefill rows in slot_rows form one run. Offset is in tokens,
; not requests. The first forward submits the packed prefix. Its siblings
; consume disjoint views of the same CHUNK arenas after that fence.
section .bss
alignb 8
ragged_total: resq 1
ragged_offset: resq 1
ragged_chunk: resq 1
ragged_enabled: resb 1
%ifdef Q4_BATCH_TRACE
section .rodata
ragged_message: db 'Q4_RAGGED_PREFILL packed HC + GDN QKV/Z',10
.length equ $-ragged_message
%endif
section .text

%macro RAGGED_VIEW 1
    mov rax,[ragged_offset]
    shl rax,4
    %1 [s_hc_inj],rax
    shl rax,6
    %1 [s_hc_lo],rax
    shl rax,5
    %1 [sR],rax
    %1 [sR_norm],rax
    ; Layer zero writes all rows in one projection. Later layers must
    ; never reuse another request's yet-to-be-consumed activations.
    mov rcx,[ragged_offset]
    shl rcx,2
    mov rax,[dim]
    imul rax,rcx
    %1 [sx_norm],rax
    mov rax,[convwidth]
    imul rax,rcx
    %1 [sqkv],rax
    mov rax,[valuewidth]
    imul rax,rcx
    %1 [sz],rax
%endmacro

ragged_forward:
    cmp qword [ragged_total],0
    jne .consume
    cmp byte [ragged_enabled],0
    je forward
    ; Keep the same Q8 HMMA reduction as each separate chunk. Leave
    ; room for the last slice's rounded K-quant activation reads.
    cmp edx,16
    jb forward
    mov r8,[slot_cursor]
    mov r9d,edx
    mov r10d,[slot_budget]             ; first chunk already charged
.scan:
    add r8,work_size
    cmp r8,[slot_end]
    jae .checked
    cmp dword [r8+work.kind],SB_PREFILL
    jne .checked
    mov ecx,[r8+work.count]
    cmp ecx,16
    jb .checked
    sub r10d,ecx
    jc .checked
    lea eax,[r9+rcx]
    cmp eax,CHUNK/2
    ja .checked
    mov r9d,eax
    jmp .scan
.checked:
    cmp r9d,edx
    je forward
    mov [ragged_total],r9
    mov rdi,[token_ids_va]
    mov r11,[slot_cursor]
.copy:
    imul esi,[r11+work.slot],SLOT_IDS*4
    mov eax,[r11+work.pos]
    lea rsi,[rsi+rax*4+slot_ids]
    mov ecx,[r11+work.count]
.id:
    lodsd
    cmp rax,[vocab]
    jae bad_vocab
    stosd
    dec ecx
    jnz .id
    add r11,work_size
    cmp r11,r8
    jb .copy
    mov rsi,[slot_idptr]
.consume:
    RAGGED_VIEW add
    call forward
    RAGGED_VIEW sub
    mov rdx,[slot_cursor]
    mov eax,[rdx+work.count]
    add [ragged_offset],rax
    mov rax,[ragged_offset]
    cmp rax,[ragged_total]
    jb .done
    mov qword [ragged_total],0
    mov qword [ragged_offset],0
%ifdef Q4_BATCH_TRACE
    mov edi,2
    mov esi,ragged_message
    mov edx,ragged_message.length
    jmp sys_write_all
%endif
.done:
    ret
%unmacro RAGGED_VIEW 1
