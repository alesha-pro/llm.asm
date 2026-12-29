; ============================================================================
; tests/native_nv23_discovery.asm - Host ELF64 shared library harness for
; drivers/amd_navi23/navi23_discovery.inc and drivers/amd_navi23/pci_ids.inc
;
; Exports SysV x86-64 functions called via ctypes from test_nv23_discovery.py:
;   nv23_checksum16(ptr, len) -> u32
;   nv23_parse_discovery(bin_ptr, bin_len, out_info) -> u32
;   nv23_slot_reg_byte_off(info, slot_idx, base_idx, reg_dword_off) -> s32
;   nv23_match_pci_id(dev_vendor) -> ptr or 0
; ============================================================================

bits 64
default rel

%include "drivers/amd_navi23/navi23_regs.inc"

section .text
global nv23_checksum16
global nv23_parse_discovery
global nv23_slot_reg_byte_off
global nv23_match_pci_id

%include "hal/gpu_ops.inc"
%include "drivers/amd_navi23/navi23_discovery.inc"

; SysV wrapper: edi = (device_id << 16) | vendor_id -> rax = entry ptr or 0
nv23_match_pci_id:
    mov eax,edi
    jmp gpu_match_pci_id

section .rodata
%include "drivers/amd_navi23/pci_ids.inc"
