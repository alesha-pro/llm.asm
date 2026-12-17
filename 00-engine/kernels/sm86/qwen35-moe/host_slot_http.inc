; --slot-http keeps the slot command header. BEGIN inserts a u32 limit
; before the prompt. Replies use ABI framing, with a slot or mask as ID.
section .rodata
slot_http_opt: db '--slot-http',0
section .text
slot_http_limit:
    mov edi,gen_count
    mov esi,4
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov eax,[gen_count]
    mov [gen_count],rax
    ret

slot_http_token:
    mov edi,eax
    call decode_token_piece
    mov ecx,[slot_current]
    mov edi,ABI_TOKEN
    call abi_send_frame
    test eax,eax
    js usage_error
    ret

slot_http_reject:
    cmp dword [slot_req],1
    jne .error
    ; Preserve the existing zero-count BEGIN rejection contract.
    mov qword [processed],0
    jmp slot_done
.error:
    mov ecx,[slot_req+4]
    mov edi,ABI_ERROR
    xor edx,edx
    call abi_send_frame
    test eax,eax
    js usage_error
    jmp slot_done

slot_http_done:
    mov ecx,eax
    mov edi,ABI_ACK
    mov esi,processed
    xor edx,edx
    cmp dword [slot_req],1
    jne .send
    mov edx,4
.send:
    call abi_send_frame
    test eax,eax
    js usage_error
    jmp slot_read
