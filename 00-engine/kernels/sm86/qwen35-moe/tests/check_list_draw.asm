; Exercise the real host draw with a full logit vector and a compact GPU list.
%include "main.asm"
section .data
align 64
test_logits: dd 0.0, 1.0, 1.0, -0.5
    times 60 dd -2.0
test_pairs: dd 0x407fffff,1, 0x407fffff,2, 0x7fffffff,0, 0xbf000000,3
%assign i 4
%rep 60
    dd 0xc0000000,i
%assign i i+1
%endrep
test_seed: dq 1
test_next: dq 0
test_id: dd 0

section .text
global check_list_draw, __wrap_gpu_dma_copy
__wrap_gpu_dma_copy:
    ; Only the reference path should request the full vector.
    cmp qword [resident_pairs],0
    jne .bad
    ret
.bad:
    jmp list_mismatch

check_list_draw:
    mov qword [stage],test_logits
    mov qword [vocab],64
    mov dword [temperature],__float32__(0.7)
    mov dword [sample_p],__float32__(0.9)
    mov dword [sample_k],1
.next:
    mov qword [resident_pairs],0
    mov rax,[test_seed]
    mov [rng_state],rax
    call sample_logits
    mov [test_id],eax
    mov rax,[rng_state]
    mov [test_next],rax

    ; Poison the host copy so a missing unpack cannot reuse the old result.
    mov edi,sample_logit_buf
    mov ecx,64
    mov eax,0x7fc00000
    rep stosd
    mov qword [resident_pairs],test_pairs-DRAW_STATE
    mov rax,[test_seed]
    mov [rng_state],rax
    call sample_logits
    cmp eax,[test_id]
    jne list_mismatch
    mov rax,[rng_state]
    cmp rax,[test_next]
    jne list_mismatch
    mov [test_seed],rax
    inc dword [sample_k]
    cmp dword [sample_k],64
    jbe .next
    jmp success
list_mismatch:
    mov edi,1
    mov eax,231
    syscall
