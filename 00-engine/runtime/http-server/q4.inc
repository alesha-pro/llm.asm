; One command at a time. An ACK commits the new live mask; until then
; even a disconnected owner's slot cannot be reassigned.
%define Q4_BEGIN 1
%define Q4_STEP 2
%define Q4_CANCEL 3
struc Q4Slot
 .client: resq 1
 .limit: resd 1
 .prompt: resd 1
 .count: resq 1
 .length: resq 1
 .raw: resb ABI_MAX_PIECE * MAX_GEN
 .wire: resb ABI_MAX_PIECE * MAX_GEN * 6 + 8192
endstruc

section .bss
alignb 8
q4_slots: resb 2 * Q4Slot_size
q4_live: resq 1
q4_paired: resq 1
q4_cancels: resq 1
q4_ready: resq 1
q4_target: resd 1
q4_seen: resd 1

section .rodata
q4_keys: dq k_prompt, k_max, k_model, k_stream, k_temperature
q4_keys_end:

section .text
; Count only known scalar fields. Surplus nodes mean a duplicate key,
; unsupported parameter or nested value.
q4_validate:
    cmp dword [chat], 0
    jne .bad
    mov r12d, q4_keys
    mov r13d, nodes+J_SIZE
.key:
    mov edi, nodes
    mov rsi, [r12]
    call field
    test rax, rax
    jz .next
    add r13, 2*J_SIZE
    cmp qword [r12], k_stream
    jne .temperature
    cmp byte [rax+J_TYPE], 'f'
    jne .bad
.temperature:
    cmp qword [r12], k_temperature
    jne .next
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
.zero:
    lodsb
    or al, 32
    cmp al, 'e'
    je .next
    cmp al, '1'
    jae .bad
    loop .zero
.next:
    add r12, 8
    cmp r12, q4_keys_end
    jb .key
    cmp r13, [nodes+J_NEXT]
    jne .bad
    xor eax, eax
    ret
.bad:
    mov eax, 400
    ret

q4_detach:
    mov edi, q4_slots
    cmp [rdi+Q4Slot.client], rbx
    je .clear
    add rdi, Q4Slot_size
    cmp [rdi+Q4Slot.client], rbx
    jne .ret
.clear:
    mov qword [rdi+Q4Slot.client], 0
    cmp dword [rbx+Client.state], INFERRING
    jne .ret
    inc qword [aborted]
.ret:
    ret

; Prioritize cancellation, then admission, then one mixed scheduling round.
; CF clear: q4_target can accept the oldest queued request.
q4_available:
    mov ecx, 1
    mov edx, -1
.scan:
    imul eax, ecx, Q4Slot_size
    cmp qword [q4_slots+rax+Q4Slot.client], 0
    jne .next
    bt [q4_live], ecx
    jc .cancel
    mov edx, ecx
.next:
    dec ecx
    jns .scan
    test edx, edx
    js .full
    mov [q4_target], edx
    clc
    ret
.cancel:
    mov eax, Q4_CANCEL
    call q4_command
    stc
    ret
.full:
    call q4_step
    stc
    ret

q4_step:
    cmp dword [q4_live], 0
    je .ret
    mov eax, Q4_STEP
    xor ecx, ecx
    jmp q4_command
.ret:
    ret

begin_inference:
    mov rcx, [prompt_len]
    jrcxz .bad
    mov edi, prompt
    xor eax, eax
    repne scasb
    je .bad
    mov ecx, [q4_target]
    imul edi, ecx, Q4Slot_size
    add edi, q4_slots
    mov [rdi+Q4Slot.client], rbx
    mov eax, [max_tokens]
    mov [rdi+Q4Slot.limit], eax
    mov qword [rdi+Q4Slot.count], 0
    mov qword [rdi+Q4Slot.length], 0
    mov eax, Q4_BEGIN
    jmp q4_command
.bad:
    call bad_request
    jmp schedule_request

; eax opcode, ecx slot. BEGIN adds the token limit and prompt bytes.
q4_command:
    mov [outstanding], eax
    mov [ipc_tx], eax
    mov [ipc_tx+4], ecx
    mov dword [ipc_tx+8], 0
    mov edx, 12
    cmp eax, Q4_BEGIN
    jne engine_send
    mov ecx, [prompt_len]
    mov [ipc_tx+8], ecx
    mov eax, [max_tokens]
    mov [ipc_tx+12], eax
    lea edx, [rcx+16]
    mov edi, ipc_tx+16
    mov esi, prompt
    rep movsb
    jmp engine_send

q4_reply:
    mov rcx, [ipc_rx+8]
    mov edx, [ipc_rx+4]
    mov eax, [outstanding]
    cmp dword [ipc_rx], ABI_ACK
    je q4_ack
    cmp dword [ipc_rx], ABI_TOKEN
    jne fatal
    cmp eax, Q4_STEP
    jne fatal
    cmp rcx, 1
    ja fatal
    bt [q4_live], ecx
    jnc fatal
    bts [q4_seen], ecx
    jc fatal
    imul edi, ecx, Q4Slot_size
    add edi, q4_slots
    mov eax, [rdi+Q4Slot.count]
    cmp eax, [rdi+Q4Slot.limit]
    jae fatal
    inc qword [rdi+Q4Slot.count]
    inc qword [generated]
    mov rax, [rdi+Q4Slot.length]
    add [rdi+Q4Slot.length], rdx
    lea rdi, [rdi+Q4Slot.raw+rax]
    mov ecx, edx
    mov esi, ipc_rx+ABI_HEADER
    rep movsb
    ret

q4_ack:
    cmp rcx, 3
    ja fatal
    mov dword [outstanding], 0
    mov esi, [q4_live]
    cmp eax, Q4_BEGIN
    je .begin
    test edx, edx
    jnz fatal
    cmp eax, Q4_STEP
    je .step
    cmp eax, Q4_CANCEL
    je .cancel
    cmp eax, Q4_BOOT
    jne fatal
    test ecx, ecx
    jnz fatal
    mov qword [q4_ready], 1
    ret
.cancel:
    mov edi, [ipc_tx+4]
    btr esi, edi
    inc qword [q4_cancels]
    jmp .check
.begin:
    cmp edx, 4
    jne fatal
    mov edi, [q4_target]
    imul eax, edi, Q4Slot_size
    mov edx, [ipc_rx+ABI_HEADER]
    mov [q4_slots+rax+Q4Slot.prompt], edx
    test edx, edx
    jz .rejected
    bts esi, edi
.check:
    cmp esi, ecx
    jne fatal
    mov [q4_live], ecx
    ret
.rejected:
    cmp esi, ecx
    jne fatal
    mov rbx, [q4_slots+rax+Q4Slot.client]
    test rbx, rbx
    jz .gone
    mov eax, Q4_CONTEXT_ERROR
    jmp http_error
.gone:
    ret
.step:
    mov eax, ecx
    or eax, esi
    cmp eax, esi
    jne fatal
    mov [q4_live], ecx
    xor eax, eax
    xchg eax, [q4_seen]
    cmp eax, 3
    jne .clients
    inc qword [q4_paired]
.clients:
    mov r15d, q4_slots
    test esi, 1
    jz .second
    push rsi
    mov ecx, 0
    call q4_progress
    pop rsi
.second:
    test esi, 2
    jz .ret
    mov r15d, q4_slots+Q4Slot_size
    mov ecx, 1
    jmp q4_progress
.ret:
    ret

; r15 owns both the accumulated bytes and the HTTP response until the
; last socket write drains, including when both slots finish together.
q4_progress:
    mov rbx, [r15+Q4Slot.client]
    test rbx, rbx
    jz .ret
    mov rax, [now]
    mov [rbx+Client.touched], rax
    mov eax, [r15+Q4Slot.count]
    cmp eax, [r15+Q4Slot.limit]
    je .length
    bt [q4_live], ecx
    jc .ret
    mov dword [finished], 1
    jmp .render
.length:
    bt [q4_live], ecx
    jc fatal
    mov dword [finished], 2
.render:
    mov [completion_tokens], rax
    mov eax, [r15+Q4Slot.prompt]
    mov [prompt_tokens], rax
    mov rax, [r15+Q4Slot.length]
    mov [raw_len], rax
    mov eax, 201
    xor edi, edi
    syscall
    mov [created], rax
    mov dword [chat], 0
    jmp finish_response
.ret:
    ret
