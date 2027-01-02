section .bss
alignb 1024
%ifdef Q4_WIDE_INDEXED
copy_pool: resb NORMAL_QMDS*1024
%else
copy_pool: resb 1024
%endif
test_tables: resb SLOT_MAX*40*4096
shared_tail: resq 2

section .text
test_table_alloc:
    imul eax,[slot_current],40*4096
    add eax,test_tables
    ret

test_block_alloc:
    mov rax,[kv_nfree]
    inc rax
    shl rax,23
    ret

test_setup_table:
    call kv_setup
    mov rax,[kv_table+rbx*8]
    add rax,3*4096
    mov edi,state_ptrs+3*16
    mov ecx,10
.layer:
    mov [rdi],rax
    add rax,2048
    mov [rdi+8],rax
    add rax,4*4096-2048
    add edi,4*16
    loop .layer
    cmp qword [qmd_pool],0
    jne .ready
    mov qword [qmd_pool],copy_pool
    mov edi,256
    call kv_reserve_pool
%ifdef Q4_WIDE_INDEXED
    mov qword [gqa_shift],2
    mov edi,2052
%ifdef Q4_RADIX
    call radix_admit
%else
    call kv_try_cover
%endif
    jnc usage_error
    mov qword [gqa_shift],3
%endif
.ready:
    ret

%ifdef Q4_WIDE_INDEXED
test_indexed_pages:
    mov qword [position],0
    push rax
    lea edi,[rax+15]
%ifdef Q4_RADIX
    call radix_admit
    jc usage_error
    mov rdi,[rsp]
    cmp edi,2051
    jne .private
    ; Slots 2 and 15 share the edge that completes page 7 and starts
    ; page 8. The second prefill restores the first slot's checkpoint.
    mov edi,2044
    call radix_cover
    mov qword [position],2044
    mov qword [slot_cursor],slot_rows
    mov dword [slot_rows+work.pos],2044
    mov dword [slot_rows+work.count],7
    mov qword [token_ids_va],test_prompt
    mov esi,test_prompt
    mov [slot_idptr],rsi
    mov edx,7
    push rbx
    call radix_prefill
    pop rbx
    cmp qword [position],2051
    jne usage_error
    jmp .done
.private:
    call radix_cover
%else
    call kv_try_cover
    jc usage_error
%endif
.done:
    pop rax
    ret
%else
; Two prompts end one token before a page boundary, at 255 and 1279.
test_shared_tail:
    mov r15d,ebx
    and r15d,1
    imul edi,r15d,1024
    add edi,255+16
    call radix_admit
    jc usage_error
    imul edi,r15d,1024
    call radix_cover
    mov rax,[shared_tail+r15*8]
    test rax,rax
    jnz .bind
    call radix_pop
    inc dword [rax+kpage.refs]       ; cache pin
    mov [shared_tail+r15*8],rax
.bind:
    mov r13d,ebx
    mov r14,[kv_used+rbx*8]
    call radix_bind
    inc qword [kv_used+rbx*8]
    imul eax,r15d,1024
    add eax,255
    ret

; Sample the writable K/V row from each submitted descriptor.
test_capture_pages:
    mov rsi,[rbx+0x260+72]
    mov ecx,[rbx+52]
    cmp ecx,4
    ja usage_error
    push rdi
    sub rdi,128
.row:
    mov rax,[rsi]
    mov eax,[rax+4]
    stosd
    mov edx,eax
    shr edx,8
    mov rax,[rsi+16]
    mov rax,[rax+rdx*8]
    stosq
    mov rax,[rsi+24]
    mov rax,[rax+rdx*8]
    stosq
    add rsi,64
    loop .row
    pop rdi
    ret
%endif
