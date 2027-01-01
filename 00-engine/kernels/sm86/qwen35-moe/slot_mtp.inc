; Two slots, two verification rows each. The projection inputs are
; [input0,input1,draft0,draft1]; each B=2 GEMV shares weights across slots.
section .rodata
slot_mtp_opt: db '--slot-mtp',0
section .bss
slot_mtp_on: resb 1
alignb 8
slot_mtp_inputs: resq 1
slot_mtp_cut: resq 2
slot_mtp_roots: resq 2
slot_mtp_states: resq 2
slot_mtp_pool: resq 1
slot_mtp_tail: resq 1
section .text

slot_mtp_pack:
    mov ebx,[slot_current]
    mov rax,[state_va]
    mov [slot_mtp_states+rbx*8],rax
    mov rax,[mtp_verify_pool]
    mov [slot_mtp_roots+rbx*8],rax
%assign mtp_row 0
%rep 2
    lea edi,[rbx+2*mtp_row]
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
    mov edi,16*1024
    mov esi,2|8|16
    call alloc_checked
    mov [slot_mtp_pool],rax
    mov [target_pool],rax
    mov qword [batch],2
    mov byte [mtp_verify_snap],1
%assign mtp_row 0
%rep 2
    mov qword [decode_q_input],0
    mov qword [imma_input],0
    mov rdi,[lm_head]
    mov rsi,[slot_mtp_inputs]
    add rsi,16384*mtp_row
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[slot_mtp_states]
    add rdi,0x20+4*mtp_row
    call emit_argmax_at
    mov rdi,[slot_mtp_states+8]
    add rdi,0x20+4*mtp_row
    mov rsi,[vocab]
    shl rsi,2
    add rsi,[logits]
    call emit_argmax_from
%assign mtp_row mtp_row+1
%endrep
    mov byte [mtp_verify_snap],0
    mov qword [batch],1
    cmp qword [pending],16
    ja bad_shape
    mov rdi,[slot_mtp_pool]
    call bake_static_pool
    dec rax
    shl rax,10
    add rax,[slot_mtp_pool]
    mov [slot_mtp_tail],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    ret

slot_mtp_submit:
    mov rcx,[slot_mtp_cut]
    mov rdx,[slot_mtp_cut+8]
    mov rax,[slot_mtp_roots+8]
    shr rax,8
    mov [rcx+QMD_DEP0_PTR_OFF],eax
    mov rax,[slot_mtp_pool]
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    inc qword [sequence]
    mov rax,[sequence]
    mov rdx,[slot_mtp_tail]
    mov [rdx+104],rax
    sfence
    mov byte [dec_inv_all],1
    mov rdi,[slot_mtp_roots]
    call submit_decode_and_wait
    mov ecx,2
.restore:
    mov rdx,[slot_mtp_cut+rcx*8-8]
    lea rax,[rdx+1024]
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
    loop .restore
    sfence
    mov byte [dec_inv_all],1
    mov dword [slot_largest],2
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
    lea rcx,[rax+work_size]
    cmp rcx,[slot_end]
    jae .solo
    cmp dword [rcx+work.kind],SB_DECODE
    jne .solo
    call slot_mtp_eligible
    jc .solo
    mov edi,[rcx+work.slot]
    call slot_select
    call slot_mtp_eligible
    jc .back
    mov esi,[slot_current]
    mov edi,[slot_token+rsi*4]
    call mtp_decode_step_and_head.stage
    mov rax,[slot_cursor]
    mov edi,[rax+work.slot]
    call slot_select
    mov esi,[slot_current]
    mov edi,[slot_token+rsi*4]
    call mtp_decode_step_and_head.stage
    call slot_mtp_submit
    call mtp_decode_step_and_head.finalize
    call .record
    add qword [slot_cursor],work_size
    mov rax,[slot_cursor]
    mov edi,[rax+work.slot]
    call slot_select
    call mtp_decode_step_and_head.finalize
    jmp .record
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
