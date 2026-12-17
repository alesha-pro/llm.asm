; Exercise the real slot switch and KV growth code with two disjoint K/V
; spans. One FP16 plane takes 1 MiB per 512 positions.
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
    dd 0x1000000,0x2000000,0x1100000,0x2100000
    dd 0x3000000,0x4000000,0x3100000,0x4100000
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
    cmp eax,8
    jae bad_map
    mov eax,[expected_maps+rax*4]
    cmp rsi,rax
    jne bad_map
    inc dword [maps]
    ret

global check_slot_kv
check_slot_kv:
    mov qword [state_ptrs],0x1000000
    mov qword [state_ptrs+8],0x2000000
    mov edi,513
    call kv_cover
    mov edi,1
    call slot_select
    mov qword [state_ptrs],0x3000000
    mov qword [state_ptrs+8],0x4000000
    mov edi,1
    call kv_cover
    cmp dword [maps],6
    jne bad_map
    xor edi,edi
    call slot_select
    mov edi,513
    call kv_cover
    cmp dword [maps],6
    jne bad_map
    mov edi,1
    call slot_select
    mov edi,513
    call kv_cover
    cmp dword [maps],8
    jne bad_map
    jmp success

; Report the number of mapping calls completed at the first mismatch.
bad_map:
    mov edi,[maps]
    test edi,edi
    jnz exit
    jmp fail_gpu
