; Exercise the same PCI table and read-only VRAM accounting as the EFI UI.
bits 64
default rel
global _start

section .text
_start:
    call gpu_display_name
    lea rsi,[unidentified]
    call check_name

    mov eax,0x250410de
    call gpu_match_pci_id
    test rax,rax
    jz fail
    call gpu_set_display
    call gpu_display_name
    lea rsi,[rtx3060]
    call check_name

    mov eax,0x220410de
    call gpu_match_pci_id
    test rax,rax
    jz fail
    call gpu_set_display
    call gpu_display_name
    lea rsi,[rtx3090]
    call check_name

    mov eax,0xffff10de
    call gpu_match_pci_id
    test rax,rax
    jnz fail

    call gpu_vram_mib
    or rax,rcx
    or rax,rdx
    jnz fail
    mov rax,12 << 30
    mov [m1_usable_fb],rax
    call gpu_vram_mib                  ; capacity register ready, arena missing
    or rax,rcx
    or rax,rdx
    jnz fail
    mov rax,10 << 30
    mov [m2_vram_limit],rax
    mov rax,2 << 30
    mov [m2_vram_cur],rax
    call gpu_vram_mib
    cmp rax,12288
    jne fail
    cmp rcx,4096
    jne fail
    cmp rdx,8192
    jne fail

    mov rax,24 << 30
    mov [m1_usable_fb],rax
    mov [m2_vram_cur],rax              ; limit below cursor must not wrap
    call gpu_vram_mib
    cmp rax,24576
    jne fail
    cmp rcx,rax
    jne fail
    test rdx,rdx
    jnz fail

    mov rax,32 << 30
    mov [m2_vram_limit],rax
    mov qword [m2_vram_cur],0
    call gpu_vram_mib
    cmp rdx,rax                        ; remaining cannot exceed capacity
    jne fail
    test rcx,rcx
    jnz fail

    mov eax,1
    mov edi,1
    lea rsi,[pass_msg]
    mov edx,pass_len
    syscall
    xor edi,edi
    jmp exit
fail:
    mov edi,1
exit:
    mov eax,60
    syscall

check_name:
    mov dl,[rsi]
    cmp [rax],dl
    jne fail
    inc rsi
    inc rax
    test dl,dl
    jnz check_name
    ret

%include "hal/gpu_ops.inc"
section .rodata
unidentified: db "Unidentified GPU",0
rtx3060: db "RTX 3060 GA106",0
rtx3090: db "RTX 3090 GA102",0
pass_msg: db "GPU display: PCI identity and usable VRAM accounting PASS",10
pass_len equ $ - pass_msg
%include "drivers/nvidia_ga10x/pci_ids.inc"

section .bss
gpu_name_ptr: resq 1
gpu_arch_ptr: resq 1
gpu_tdp_ptr: resq 1
m1_usable_fb: resq 1
m2_vram_limit: resq 1
m2_vram_cur: resq 1
