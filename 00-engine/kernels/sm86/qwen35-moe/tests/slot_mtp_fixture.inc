    mov esi,layers+39*320
    mov edi,layers+40*320
    mov ecx,40
    rep movsq
    mov byte [slot_trace],1
    mov byte [slot_mtp_on],1
    mov byte [mtp_ready],1
    mov qword [mtp_enorm_t],f32_w
    mov qword [mtp_hnorm_t],f32_w
    mov qword [mtp_eh_t],out_w
    mov qword [mtp_hcn_t],f32_w
    mov qword [mtp_hcd_t],hdown
    mov qword [mtp_hcu_t],mixup
    mov qword [conv_bytes],98304
    mov qword [ssm_bytes],2097152
    mov qword [qmd_pool],test_pool
    mov qword [slot_mtp_inputs],test_ple+32768
    mov dword [tok_end],104
    cmp dword [options+12],0
    je .no_stops
    mov dword [slot_nstop+4],1
    mov dword [slot_stops+32],111
.no_stops:
    mov edi,SLOT_MAX*128
    mov esi,[slot_count]
    mov edx,2048
    mov ecx,1
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz usage_error
    mov [slot_arena],rax
    mov eax,[options]
    mov [slot_live],eax
    xor ebx,ebx
.slot:
    mov edi,ebx
    call slot_select
    mov eax,ebx
    shl eax,8
    lea rcx,[test_states+rax]
    mov [state_va],rcx
    lea rcx,[test_ctrl+rax+0x6000]
    mov [token_ids_va],rcx
    lea rcx,[test_rope+rax*4]
    mov [rope_va],rcx
    shl eax,6
    lea rcx,[test_ple+rax]
    mov [s_ple_emb],rcx
    lea rcx,[test_ple+rax+65536]
    mov [sR],rcx
    imul eax,ebx,DECODE_QMDS*1024
    add eax,test_private
    mov [dec_pool],rax
    call allocate_mtp
    call build_decode_graph
    mov byte [mtp_has_R],1
    lea eax,[rbx+10]
    cmp dword [options+12],0
    je .short
    lea eax,[rbx*2+DECODE_LONG_POSITION-2]
.short:
    mov [position],rax
    dec eax
    mov [mtp_pos],rax
    lea eax,[rbx*8+100]
    mov [slot_token+rbx*4],eax
    mov qword [slot_left+rbx*8],16
    mov rdi,[slot_arena]
    mov esi,ebx
    mov edx,test_prompt
    xor ecx,ecx
    mov r8d,[position]
    call sb_extend
    test rax,rax
    jnz usage_error
    mov rdi,[slot_arena]
    mov esi,ebx
    mov edx,[position]
    mov ecx,16
    call sb_admit
    test rax,rax
    jnz usage_error
    inc ebx
    cmp ebx,[slot_count]
    jb .slot
    call slot_mtp_bake
    jmp slot_done
.buffers:
    stosq
    add rax,1<<26
    loop .buffers
    ret

section .bss
alignb 1024
test_static: resb 100<<20
test_used: resq 1
section .text
global __wrap_gpu_alloc
__wrap_gpu_alloc:
    mov eax,[slot_current]
    shl rax,28
    add rax,1<<29
    test esi,esi
    jz .done
    mov rax,[test_used]
    add [test_used],rdi
    cmp qword [test_used],100<<20
    ja usage_error
    add rax,test_static
.done:
    ret

; Follow the actual dependency chain. A draft on slot 0 predicts
; the next ID, slot 1 misses. Only reachable argmaxes produce IDs.
global __wrap_gpu_submit_compute
__wrap_gpu_submit_compute:
    mov r8d,[rdi+20]
    shl r8,8
    mov r9,r8
    mov ecx,SLOT_MAX*(MTP_VERIFY_QMDS+8)
    xor r10d,r10d
    xor r11d,r11d
.walk:
    dec ecx
    jz usage_error
    cmp r8,[slot_mtp_pool]
    jb .check_argmax
    cmp qword [r8+192],k_matvec_q6_k_pair
    jne .check_argmax
    inc r10d
.check_argmax:
    cmp qword [r8+192],k_argmax_fast_p2
    jne .dep
    inc r11d
    mov rdx,[r8+0x268]
    mov eax,edx
    sub eax,test_states
    shr eax,8
    cmp eax,[slot_count]
    jae usage_error
    mov esi,[slot_token+rax*4]
    inc esi
    cmp r9,[mtp_draft_pool0]
    jne .verify
    cmp dword [options+12],0
    jne .store
    add esi,eax
    jmp .store
.verify:
    test edx,4
    jz .store
    inc esi
.store:
    mov [rdx],esi
.dep:
    test dword [r8+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    jz .tail
    cmp dword [r8+100],0
    jne usage_error
    mov r8d,[r8+QMD_DEP0_PTR_OFF]
    shl r8,8
    jmp .walk
.tail:
    cmp r8,[slot_mtp_tail]
    jne .release
    cmp r10d,[slot_mtp_n]
    jne usage_error
    add r10d,r10d
    cmp r11d,r10d
    jne usage_error
    mov ecx,[slot_mtp_n]
.check_inputs:
    mov edi,[slot_mtp_ids+rcx*4-4]
    mov edx,edi
    shl edx,8
    mov eax,[test_ctrl+rdx+0x6000]
    cmp eax,[slot_token+rdi*4]
    jne usage_error
    loop .check_inputs
.release:
    cmp dword [r8+100],QMD_REL0_FLAGS_64B
    jne usage_error
    mov rax,[r8+104]
    mov edx,[r8+96]
    mov [rdx],rax
    ret

global __wrap_gpu_wait_u64
__wrap_gpu_wait_u64:
    cmp [rdi],rsi
    jne usage_error
    xor eax,eax
    ret
