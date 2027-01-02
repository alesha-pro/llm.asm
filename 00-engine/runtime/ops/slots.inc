; Two histories using qwen35's --slot-stream wire format.
%include "../http-server/engine_abi.inc"
%include "../http-server/engine_abi_io.inc"

section .bss
alignb 8
slot_ids:       resq 2
slot_prompt:    resq 2                  ; nonzero until the first STEP
slot_left:      resq 2
slot_token:     resd 2
slot_req:       resd 3
slot_reply:     resd 2
slot_text:      resb ABI_MAX_PROMPT + 1

section .text
slot_stream:
    call ops_second_slot
    test rax,rax
    jnz load_fail
    mov rdi,[rel ctx_max]
    shl rdi,3
    call sys_mmap_anon
    test rax,rax
    js load_fail
    mov [rel slot_ids],rax
    mov rcx,[rel ctx_max]
    lea rax,[rax+rcx*4]
    mov [rel slot_ids+8],rax
    xor r12d,r12d                       ; live mask
.done:
    mov edi,-1
    mov esi,r12d
    call .send
    lea rdi,[rel slot_req]
    mov esi,12
    call abi_read_exact
    test eax,eax
    jz exit_ok
    js .fatal
    mov r13d,[rel slot_req+4]
    mov r14d,[rel slot_req+8]
    cmp r14d,ABI_MAX_PROMPT
    ja .discard
    lea rdi,[rel slot_text]
    mov esi,r14d
    call abi_read_exact
    cmp eax,1
    jne .fatal
    cmp r13d,2
    jae .reject
    mov eax,[rel slot_req]
    cmp eax,1
    je .begin
    test r14d,r14d
    jnz .reject
    cmp eax,2
    je .step
    cmp eax,3
    jne .reject
    btr r12d,r13d
    jmp .done

.discard:
    mov esi,ABI_MAX_PROMPT
    cmp r14d,esi
    cmovb esi,r14d
    sub r14d,esi
    lea rdi,[rel slot_text]
    call abi_read_exact
    cmp eax,1
    jne .fatal
    test r14d,r14d
    jnz .discard
.reject:
    mov edi,-2
    mov esi,r13d
    call .send
    jmp .done

.begin:
    bt r12d,r13d
    jc .reject
    test r14d,r14d
    jz .reject
    lea rdi,[rel slot_text]
    mov ecx,r14d
    xor eax,eax
    repne scasb
    je .reject
    mov byte [rdi],0
    lea rdi,[rel slot_text]
    mov rsi,[slot_ids+r13*8]
    mov rdx,[rel ctx_max]
    mov rcx,[rel cfg_raw]
    mov r8,[rel cfg_think]
    mov r9d,1
    call ops_encode_prompt
    test rax,rax
    jle .reject
    mov rcx,[rel cfg_max_gen]
    mov rdx,[rel ctx_max]
    sub rdx,rax
    jc .reject
    cmp rcx,rdx
    ja .reject
    mov [slot_prompt+r13*8],rax
    mov [slot_left+r13*8],rcx
    bts r12d,r13d
    jmp .done

.step:
    xor r13d,r13d
.visit:
    bt r12d,r13d
    jnc .next
    mov edi,r13d
    call ops_select_slot
    cmp qword [slot_prompt+r13*8],0
    je .decode
    call [rel ops+LO_RESET]
    mov rdi,[slot_ids+r13*8]
    mov rsi,[slot_prompt+r13*8]
    mov qword [slot_prompt+r13*8],0
    call [rel ops+LO_PREFILL]
    call [rel ops+LO_HEAD]
    jmp .token
.decode:
    mov edi,[slot_token+r13*4]
    call [rel ops+LO_STEP]
.token:
    cmp dword [rel ops_gpu_hung],0
    jne .fatal
    mov [slot_token+r13*4],eax
    mov edi,eax
    call ops_is_eos
    test eax,eax
    jnz .retire
    mov edi,r13d
    mov esi,[slot_token+r13*4]
    call .send
    dec qword [slot_left+r13*8]
    jnz .next
.retire:
    btr r12d,r13d
.next:
    inc r13d
    cmp r13d,2
    jb .visit
    jmp .done

.send:
    mov [rel slot_reply],edi
    mov [rel slot_reply+4],esi
    lea rdi,[rel slot_reply]
    mov esi,8
    call abi_write_exact
    test eax,eax
    js .fatal
    ret
.fatal:
    mov edi,1
    jmp exit_rc
