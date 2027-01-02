; One parked decoder retains the non-KV state in its slot. Between STEP
; replies all graphs are fenced and no other request can mutate the pool.
section .bss
alignb 8
slot_swap: resq 1
slot_swap_limit: resq 1
slot_swap_used: resq 1
slot_suspended: resd 1

section .text
slot_suspend:
    cmp byte [slots_on],1
    jne slot_reject
    cmp dword [slot_suspended],0
    jne slot_reject
    bt [slot_live],edi
    jnc slot_reject
    call slot_select
    mov r13d,[slot_current]
    mov eax,[slot_prompt+r13*4]
    cmp [position],rax
    jb slot_reject                 ; a prefill may still own pinned edges
    mov r12,[kv_used+r13*8]
    test r12,r12
    jz slot_reject
    mov rdi,[kv_bytes_block]
    imul rdi,r12
    cmp rdi,256<<20
    ja slot_reject
    cmp qword [slot_swap],0
    jne .save
    ; Lazily provision a single reusable host extent, never larger than
    ; the physical pool, one context or 256 MiB.
    mov rdi,[max_seq]
    add rdi,255
    shr rdi,8
%ifdef Q4_POOL_BLOCKS
    mov eax,Q4_POOL_BLOCKS
    cmp rdi,rax
    cmova rdi,rax
%endif
    imul rdi,[kv_bytes_block]
    mov eax,256<<20
    cmp rdi,rax
    cmova rdi,rax
    mov esi,1                      ; GPU_ALLOC_SYSMEM
    call gpu_alloc
    test rax,rax
    jz slot_reject
    mov [slot_swap],rax
.save:
    mov [slot_swap_used],r12
    mov rax,[radix_limit+r13*8]
    mov [slot_swap_limit],rax
    xor r14d,r14d
    mov r15,[slot_swap]
.page:
    mov eax,r13d
    shl eax,8
    add eax,r14d
    mov rax,[kv_owned+rax*8]
    mov rsi,[rax+kpage.va]
    mov rdi,r15
    mov rdx,[kv_bytes_block]
    call gpu_dma_copy
    add r15,[kv_bytes_block]
    inc r14
    cmp r14,r12
    jb .page
    bts [slot_suspended],r13d
    mov edi,r13d
    call radix_release
    call radix_trace_suspend
    jmp slot_done

slot_resume:
    bt [slot_suspended],edi
    jnc slot_reject
    ; A peer may still own a shared page. Reserve enough to restore
    ; every page privately before touching the free list or the grant.
    mov rax,[slot_swap_limit]
    cmp [radix_credit],rax
    jb slot_reject
    sub [radix_credit],rax
    mov [radix_limit+rdi*8],rax
    mov qword [radix_path+rdi*8],-1
    mov r13d,edi
    xor r14d,r14d
    mov r15,[slot_swap]
.page:
    call radix_pop
    mov rbx,rax
    mov rdi,[rax+kpage.va]
    mov rsi,r15
    mov rdx,[kv_bytes_block]
    call gpu_dma_copy
    mov rax,rbx
    call radix_bind
    add r15,[kv_bytes_block]
    inc r14
    cmp r14,[slot_swap_used]
    jb .page
    mov [kv_used+r13*8],r14
    btr [slot_suspended],r13d
    call radix_trace_resume
    jmp slot_done
