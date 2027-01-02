; Linux x86-64, one trusted producer and one engine. Four in-place ABI
; frames in a size-sealed memfd (stdin). State at +0: free=0, command=1,
; reply=2, shutdown=3. Header at +8, payload at +24, stride rounded to 64.
; Aligned dword load/store acquire/release on x86. Futexes only park/wake.
%define RING_STRIDE ((8 + ABI_HEADER + 8 + ABI_MAX_PROMPT + 4 + 63) & ~63)
%define RING_SIZE (4 * RING_STRIDE)
section .bss
alignb 8
ring_base: resq 1
ring_slot: resq 1
ring_owner: resq 1
ring_enabled: resb 1

section .text
ring_init:
    ; The memfd has no EOF. Terminate with the spawning client even while idle.
    mov eax,157                        ; prctl(PR_SET_PDEATHSIG, SIGKILL)
    mov edi,1
    mov esi,9
    syscall
    test eax,eax
    js ring_fail
    mov eax,72                         ; fcntl(0, F_GET_SEALS)
    xor edi,edi
    mov esi,1034
    syscall
    test eax,eax
    js ring_fail
    and eax,6                          ; F_SEAL_SHRINK | F_SEAL_GROW
    cmp eax,6
    jne ring_fail
    mov eax,8                          ; lseek(0, 0, SEEK_END)
    xor esi,esi
    mov edx,2
    syscall
    cmp rax,RING_SIZE
    jne ring_fail
    mov eax,9                          ; mmap(NULL, size, RW, SHARED, 0, 0)
    mov esi,RING_SIZE
    mov edx,3
    mov r10d,1
    xor r8d,r8d
    xor r9d,r9d
    syscall
    cmp rax,-4095
    jae ring_fail
    mov [ring_base],rax
    mov [ring_slot],rax
    ; prctl cannot report a parent death before exec. Check the creator's PID.
    mov rdi,rax
    mov eax,110                        ; getppid
    syscall
    cmp eax,[rdi+RING_SIZE-4]
    jne ring_fail
    ret

ring_receive:
    mov rdi,[ring_slot]
.wait:
    mov eax,[rdi]
    cmp eax,1
    je .ready
    cmp eax,3
    je success
    cmp eax,2                          ; previous lap not collected yet
    je .park
    test eax,eax
    jnz ring_fail
.park:
    mov edx,eax
    xor esi,esi                        ; FUTEX_WAIT (shared)
    xor r10d,r10d
    mov eax,202
    syscall
    test eax,eax
    jz .wait
    cmp eax,-11                        ; value changed before wait
    je .wait
    cmp eax,-4
    je .wait
    jmp ring_fail
.ready:
    mov eax,[rdi+8]
    mov edx,[rdi+12]
    mov rcx,[rdi+16]
    cmp eax,ABI_BEGIN
    je .return                         ; only BEGIN may replace the owner
    test edx,edx
    jnz .error
    cmp rcx,[ring_owner]
    jne .error
    cmp eax,ABI_NEXT
    je .return
    cmp eax,ABI_CANCEL
    je .return
    cmp eax,0x1004                     ; ring-only PULL
    jne .error
    cmp dword [rdi+4],0
    jne .withdrawn
    cmp dword [abi_active],0
    je .ended                          ; extra credits after early EOS
    mov eax,ABI_NEXT
.return:
    ret
.withdrawn:
    mov edi,ABI_ACK
    jmp .reply
.ended:
    mov edi,ABI_END
    jmp .reply
.error:
    mov edi,ABI_ERROR
.reply:
    xor edx,edx
    call ring_send
    jmp ring_receive

ring_send:
    cmp byte [ring_enabled],0
    je abi_send_frame
    mov r8,[ring_slot]
    mov [r8+8],edi
    mov [r8+12],edx
    mov [r8+16],rcx
    cmp edi,ABI_READY
    jne .publish                       ; TOKEN already decoded in place
    mov [ring_owner],rcx
    mov rax,[rsi]
    mov [r8+24],rax
.publish:
    mov rdi,r8
    add r8,RING_STRIDE
    mov rax,[ring_base]
    lea rdx,[rax+RING_SIZE]
    cmp r8,rdx
    cmove r8,rax
    mov [ring_slot],r8
    mov dword [rdi],2
    mov eax,202
    mov esi,1                          ; FUTEX_WAKE
    mov edx,1
    syscall
    ret

ring_fail:
    mov edi,1
    mov eax,231
    syscall
