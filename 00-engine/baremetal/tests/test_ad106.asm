; Host-only PCI matching. Run with and without GPU_TARGET_AD106.
bits 64
default rel
section .rodata
%include "drivers/nvidia_ad10x/pci_ids.inc"
section .text
%include "hal/gpu_ops.inc"
%macro CHECK_ID 2
    mov eax,%1
    call gpu_match_pci_id
    test rax,rax
%if %2
    jz .fail
    cmp dword [rax+GPU_PCI_DEV_VENDOR],%1
    jne .fail
    cmp dword [rax+GPU_PCI_FLAGS],1
    jne .fail
%else
    jnz .fail
%endif
%endmacro
global _start
_start:
%ifdef GPU_TARGET_AD106
    %assign ti 1
%else
    %assign ti 0
%endif
    CHECK_ID 0x280310de,ti
    CHECK_ID 0x280510de,ti
    CHECK_ID 0x268410de,!ti
    CHECK_ID 0x26b910de,!ti
    CHECK_ID 0x27b810de,!ti
    CHECK_ID 0x288210de,0
    CHECK_ID 0x28051002,0
    xor edi,edi
    jmp .exit
.fail:
    mov edi,1
.exit:
    mov eax,60
    syscall
