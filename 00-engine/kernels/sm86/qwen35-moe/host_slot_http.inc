; --slot-http keeps the slot command header. BEGIN inserts a u32 limit
; before the prompt. Replies use ABI framing, with a slot or mask as ID.
section .rodata
slot_http_opt: db '--slot-http',0
%ifdef Q4_SLOT_TOPK
slot_http_sample_opt: db '--slot-http-sampling',0
section .bss
slot_http_sampling: resb 1
section .text
; BEGIN_SAMPLE counts the limit and distribution so any rejection
; can drain the remainder without interpreting prompt bytes.
slot_http_sample:
    cmp dword [slot_req+8],20
    jbe slot_discard
    sub dword [slot_req+8],4
    call slot_http_limit
    dec eax
    cmp eax,2048
    jae slot_discard
    jmp slot_begin_topk.read
%endif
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

%macro SLOT_HTTP_IS_BEGIN 0
%ifdef Q4_SLOT_TOPK
    cmp byte [slot_http_sampling],0
    je %%plain
    cmp dword [slot_req],11
    je %%done
%%plain:
%endif
    cmp dword [slot_req],1
%ifdef Q4_SLOT_TOPK
%%done:
%endif
%endmacro

slot_http_reject:
    SLOT_HTTP_IS_BEGIN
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
    SLOT_HTTP_IS_BEGIN
    jne .send
    mov edx,4
.send:
    call abi_send_frame
    test eax,eax
    js usage_error
    jmp slot_read
