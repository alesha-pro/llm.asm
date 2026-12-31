; Each selected decoder owns a two-row trunk. Splice its last two
; hidden-state copies into a packed pair, then run all paired heads
; at the end of the same submission. Odd rows keep the private path.
section .rodata
slot_mtp_opt: db '--slot-mtp',0
section .bss
slot_mtp_on: resb 1
alignb 8
slot_mtp_inputs: resq 1
slot_mtp_cut: resq SLOT_MAX
slot_mtp_roots: resq SLOT_MAX
slot_mtp_states: resq SLOT_MAX
slot_mtp_pool: resq 1
slot_mtp_tail: resq 1
slot_mtp_n: resd 1
slot_mtp_ids: resd SLOT_MAX
slot_mtp_cached: resd 1
slot_mtp_order: resd SLOT_MAX
section .text

slot_mtp_pack:
    mov ebx,[slot_current]
    mov rax,[state_va]
    mov [slot_mtp_states+rbx*8],rax
    mov rax,[mtp_verify_pool]
    mov [slot_mtp_roots+rbx*8],rax
%assign mtp_row 0
%rep 2
    mov edi,mtp_row
    shl edi,13
    add rdi,[slot_mtp_inputs]
    mov rsi,[snorm]
    add rsi,8192*mtp_row
    mov edx,2048
    call emit_vram_copy
%assign mtp_row mtp_row+1
%endrep
    mov rax,[pending]
    dec rax
    shl rax,10
    add rax,[mtp_verify_pool]
    mov [slot_mtp_cut+rbx*8],rax
    ret

slot_mtp_bake:
    imul edi,[slot_count],8*1024
    mov esi,2|8|16
    call alloc_checked
    mov [slot_mtp_pool],rax
    ret

slot_mtp_heads:
    mov ecx,[slot_mtp_n]
    cmp ecx,[slot_mtp_cached]
    jne .build
    mov esi,slot_mtp_ids
    mov edi,slot_mtp_order
    repe cmpsd
    je .done
.build:
    mov ecx,[slot_mtp_n]
    mov [slot_mtp_cached],ecx
    mov esi,slot_mtp_ids
    mov edi,slot_mtp_order
    rep movsd
    mov rax,[slot_mtp_pool]
    mov [target_pool],rax
    xor ebx,ebx
    mov qword [batch],2
    mov byte [mtp_verify_snap],1
.pair:
%assign mtp_row 0
%rep 2
    mov qword [decode_q_input],0
    mov qword [imma_input],0
    mov rdi,[lm_head]
    imul esi,ebx,16384
    add rsi,[slot_mtp_inputs]
    add rsi,16384*mtp_row
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov edi,[slot_mtp_ids+rbx*4]
    mov rdi,[slot_mtp_states+rdi*8]
    add rdi,0x20+4*mtp_row
    call emit_argmax_at
    mov edi,[slot_mtp_ids+rbx*4+4]
    mov rdi,[slot_mtp_states+rdi*8]
    add rdi,0x20+4*mtp_row
    mov rsi,[vocab]
    shl rsi,2
    add rsi,[logits]
    call emit_argmax_from
%assign mtp_row mtp_row+1
%endrep
    add ebx,2
    cmp ebx,[slot_mtp_n]
    jb .pair
    mov byte [mtp_verify_snap],0
    mov qword [batch],1
    imul eax,[slot_count],8
    cmp [pending],rax
    ja bad_shape
    mov rdi,[slot_mtp_pool]
    call bake_static_pool
    dec rax
    shl rax,10
    add rax,[slot_mtp_pool]
    mov [slot_mtp_tail],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
.done:
    ret

slot_mtp_submit:
    call slot_mtp_heads
    mov ecx,[slot_mtp_n]
    mov rax,[slot_mtp_pool]
.link:
    dec ecx
    mov edi,[slot_mtp_ids+rcx*4]
    mov rdx,[slot_mtp_cut+rdi*8]
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    ; The final two QMDs before the private head copy input then draft.
    mov eax,ecx
    shr eax,1
    shl eax,15
    test cl,1
    jz .even
    add eax,8192
.even:
    add rax,[slot_mtp_inputs]
    mov [rdx-1024+0x260],rax
    add rax,16384
    mov [rdx+0x260],rax
    mov rax,[slot_mtp_roots+rdi*8]
    test ecx,ecx
    jnz .link
    mov rdi,rax
    inc qword [sequence]
    mov rax,[sequence]
    mov rdx,[slot_mtp_tail]
    mov [rdx+104],rax
    sfence
    mov byte [dec_inv_all],1
    call submit_decode_and_wait
    mov ecx,[slot_mtp_n]
.restore:
    mov edx,[slot_mtp_ids+rcx*4-4]
    mov rdx,[slot_mtp_cut+rdx*8]
    lea rax,[rdx+1024]
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    loop .restore
    sfence
    mov byte [dec_inv_all],1
    mov eax,[slot_mtp_n]
    cmp eax,[slot_largest]
    jbe .done
    mov [slot_largest],eax
.done:
    ret

slot_mtp_eligible:
    cmp byte [mtp_has_R],0
    je .no
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jb .no
    mov eax,[slot_current]
    cmp qword [slot_left+rax*8],2
    jb .no
    mov rax,[position]
    cmp rax,DECODE_LONG_POSITION-1
    je .no
    add rax,3
    cmp rax,[max_seq]
    ja .no
    clc
    ret
.no:
    stc
    ret

slot_mtp_decode:
    mov r12,[slot_cursor]
    xor r13d,r13d
.scan:
    cmp r12,[slot_end]
    jae .ready
    cmp dword [r12+work.kind],SB_DECODE
    jne .ready
    mov edi,[r12+work.slot]
    mov [slot_mtp_ids+r13*4],edi
    call slot_select
    call slot_mtp_eligible
    jc .ready
    inc r13d
    add r12,work_size
    jmp .scan
.ready:
    and r13d,-2
    jz .back
    mov [slot_mtp_n],r13d
.stage:
    dec r13d
    mov edi,[slot_mtp_ids+r13*4]
    call slot_select
    mov esi,[slot_current]
    mov edi,[slot_token+rsi*4]
    call mtp_decode_step_and_head.stage
    test r13d,r13d
    jnz .stage
    call slot_mtp_submit
    xor r13d,r13d
.commit:
    mov edi,[slot_mtp_ids+r13*4]
    call slot_select
    call mtp_decode_step_and_head.finalize
    push r13
    call .record
    pop r13
    inc r13d
    cmp r13d,[slot_mtp_n]
    jae .done
    add qword [slot_cursor],work_size
    jmp .commit
.done:
    ret
.back:
    mov rax,[slot_cursor]
    mov edi,[rax+work.slot]
    call slot_select
.solo:
    mov esi,[slot_current]
    mov edi,[slot_token+rsi*4]
    call decode_step_and_head
.record:
    mov edi,[slot_current]
    lea rdx,[slot_token+rdi*4]
    mov [slot_idptr],rdx
    push rax
    call slot_complete
    inc dword [slot_decodes]
    pop rax
    jmp slot_emit

slot_is_stop:
    cmp eax,[tok_end]
    je .done
    mov ecx,[slot_nstop+rdi*4]
    jrcxz .done
    mov edx,edi
    shl edx,5
.next:
    dec ecx
    cmp eax,[slot_stops+rdx+rcx*4]
    je .done
    jrcxz .done
    jmp .next
.done:
    ret

section .data
slot_mtp_msg: db 'Q4_SLOT_MTP slot='
.slot: db '0 accept='
.acc: db '0',10
.len equ $-slot_mtp_msg
section .text
slot_mtp_trace:
    cmp byte [slot_mtp_on],0
    je .done
    cmp byte [slot_trace],0
    je .done
    mov eax,[slot_current]
    cmp al,10
    jb .digit
    add al,'a'-'0'-10
.digit:
    add al,'0'
    mov [slot_mtp_msg.slot],al
    lea eax,[rbx+'0']
    mov [slot_mtp_msg.acc],al
    mov eax,1
    mov edi,2
    mov esi,slot_mtp_msg
    mov edx,slot_mtp_msg.len
    syscall
.done:
    ret
