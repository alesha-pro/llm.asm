; One FP16 plane takes 1 MiB per 512 positions.
%define PAGED_KV
%include "tests/slot_http.asm"
%define QKV 24
section .data
kv_span: dq 2<<20
kv_half: db 1
kvwidth: dq 1024
nlayer: dq 1
section .rodata
expected_maps:
%assign base 0x1000000
%rep SLOT_MAX
    dd base,base+0x200000
%assign base base+0x400000
%endrep
%rep SLOT_MAX
%assign base base-0x400000
    dd base+0x100000,base+0x300000
%endrep
section .bss
layers: resb 320
kv_backed: resq 1
maps: resd 1
section .text
%include "kv_cover.inc"
gpu_commit_kv:
    cmp rdi,1<<20
    jne bad_map
    mov eax,[maps]
    cmp eax,4*SLOT_MAX
    jae bad_map
    mov eax,[expected_maps+rax*4]
    cmp rsi,rax
    jne bad_map
    inc dword [maps]
    ret

global check_slot_kv
check_slot_kv:
    xor ebx,ebx
.first:
    mov edi,ebx
    call slot_select
    imul eax,ebx,0x400000
    add eax,0x1000000
    mov [state_ptrs],rax
    add eax,0x200000
    mov [state_ptrs+8],rax
    mov edi,1
    call kv_cover
    inc ebx
    cmp ebx,SLOT_MAX
    jb .first
    cmp dword [maps],2*SLOT_MAX
    jne bad_map
.grow:
    dec ebx
    mov edi,ebx
    call slot_select
    mov edi,513
    call kv_cover
    test ebx,ebx
    jnz .grow
    cmp dword [maps],4*SLOT_MAX
    jne bad_map
.reuse:
    mov edi,ebx
    call slot_select
    mov edi,513
    call kv_cover
    inc ebx
    cmp ebx,SLOT_MAX
    jb .reuse
    jmp success

; Report the number of mapping calls completed at the first mismatch.
bad_map:
    mov edi,[maps]
    test edi,edi
    jnz exit
    jmp fail_gpu
