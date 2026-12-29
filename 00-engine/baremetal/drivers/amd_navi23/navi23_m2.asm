; ============================================================================
; drivers/amd_navi23/navi23_m2.asm - Bare-Metal AMD Navi 23 M2 Bring-Up
;
; Standalone UEFI Boot Services application (pure NASM, zero Linux, zero
; ExitBootServices, zero port I/O, zero direct PCI config writes):
;   B0-B2: PCI/BAR discovery + IP_DISCOVERY read/parse + FB_LOCATION check
;   B3:    Load & parse signed Navi 23 firmware containers from \NV23\*.BIN
;          (SOS v1.3 -> KDB/SPL/SysDrv/SOS/TOC, TA v2.0 -> ASD, SMC v2.0,
;          RLC v2.4, MEC v1.0 [JT skipped], SDMA v1.0 [JT skipped])
;   B4:    Allocate 1 MiB coherent DMA arena (PciIo AllocateBuffer + Map) and
;          enable Bus Master (always restored off on every exit path)
;   B5:    Build & self-verify Context0 flat GART + Context1 4-level GFX10
;          GPUVM page tables, program full GFXHUB v2.1 + MMHUB v2.0 apertures/
;          L1/L2/fault/identity/PT registers, and flush TLBs
;   B6:    Boot PSP v11.0.12 (KDB -> SPL -> SysDrv -> SOS -> KM ring ->
;          LOAD_TOC -> LOAD_IP_FW(SMC) -> SETUP_TMR ->
;          LOAD_IP_FW(RLC/MEC/SDMA) -> AUTOLOAD_RLC + wait CP_STAT==0 &
;          RLC_BOOTLOAD_COMPLETE -> LOAD_ASD)
;   B7:    Clean teardown (DESTROY_TMR, stop PSP ring, disable GFXHUB/MMHUB
;          contexts & L1/L2, Bus Master off, unmap/free DMA)
;
; Note: GART sits at VRAM +16 MiB and TMR at +32 MiB, assuming any UEFI
; console scanout framebuffer stays below 16 MiB (<= 2560x1440x4).
;
; Test seams (never present in hardware images; rejected by nv23_m2_audit.py):
;   -DNV23_SIM        Simulated Navi 23 behind QEMU edu PCI device (1234:11e8).
;   -DNV23_M2_ESP_TEST=1  With NV23_SIM, read synthetic \NV23\*.BIN via esp_read_file.
;   -DNV23_M2_FAULT=N Fault injection N in SIM mode.
;   -DNV23_HOLD_S=N   Hold seconds before returning EFI_SUCCESS (default 10).
; ============================================================================

%include "efi_header.inc"
%ifdef NV23_MAP
[map symbols NV23_MAP]
%endif

%ifndef NV23_HOLD_S
%define NV23_HOLD_S 10
%endif
%ifdef NV23_SIM
%define NV23_SIM_ID 0x11e81234
%endif
%define NV23_STAGE_STR 'M2'
%define NV23_NEED_BAR0_WR 1

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_efi_io.inc"

; ----------------------------------------------------------------------------
; UEFI entry point (MS x64 ABI: rcx = ImageHandle, rdx = SystemTable)
; ----------------------------------------------------------------------------
entry:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    cld

    mov [image_handle],rcx
    mov rax,[rdx+ST_CON_IN]
    mov [con_in],rax
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax

    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call

    say k_banner
%ifdef NV23_SIM
    say k_sim_banner
%endif

    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc_err
    jmp .done_hold

.relocated:
    call run_m2

.done_hold:
    call hold_capture
    say k_exit_x0
    xor eax,eax
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Reusable driver modules (shared across M1-M4 and native tests)
; ----------------------------------------------------------------------------
%include "hal/gpu_ops.inc"
%include "drivers/amd_navi23/navi23_discovery.inc"
%include "drivers/amd_navi23/navi23_ucode.inc"
%include "drivers/amd_navi23/navi23_psp.inc"
%include "drivers/amd_navi23/navi23_gpuvm.inc"
NV23_EFI_IO_HELPERS
%include "drivers/amd_navi23/navi23_b0_b6.inc"
%ifdef NV23_SIM
%include "drivers/amd_navi23/navi23_m2_sim.inc"
%endif

; ----------------------------------------------------------------------------
; run_m2: Execute B0 -> B1 -> B2 -> B3 -> B4 -> B5 -> B6 -> B7 (always teardown)
; ----------------------------------------------------------------------------
run_m2:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 B -> aligned

    mov byte [bm_enabled],0
    mov byte [dma_mapped],0
    mov byte [dma_alloced],0
    mov byte [psp_ring_up],0
    mov byte [tmr_up],0
    mov byte [vm_up],0

    call step_b0_pci
    test eax,eax
    jz .out

    call step_b1_mmio_pre
    test eax,eax
    jz .out

    call step_b2_discovery
    test eax,eax
    jz .out

    call step_b3_load_fw
    test eax,eax
    jz .out

    call step_b4_dma_bm
    test eax,eax
    jz .teardown

    call step_b5_gpuvm
    test eax,eax
    jz .teardown

    call step_b6_psp_boot
    test eax,eax
    jz .teardown

    call step_b7_teardown
    test eax,eax
    jz .out

    say k_m2_pass
    jmp .out

.teardown:
    call step_b7_teardown

.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B7: Clean teardown (destroy PSP ring, Bus Master off, unmap + free DMA).
; ----------------------------------------------------------------------------
step_b7_teardown:
    push rbx                            ; 1 push (8 B) -> rsp % 16 == 0
    mov ebx,1
    NV23_TEARDOWN_COMMON
%ifdef NV23_SIM
    call sim_verify_teardown
    and ebx,eax
%endif
    test ebx,ebx
    jz .td_fail
    say k_b7_done
    jmp .td_out
.td_fail:
    say k_b7_fail
.td_out:
    mov eax,ebx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Read-only data (code ends before gpu_pci_id_table)
; ----------------------------------------------------------------------------
align 8, db 0
%include "drivers/amd_navi23/pci_ids.inc"
NV23_B0_B6_RODATA

k_banner:       db 'NV23 M2: AMD Navi 23 PSP v11.0.12 + GFXHUB/MMHUB GPUVM bring-up',10,0
%ifdef NV23_SIM
k_sim_banner:   db 'NV23 M2 SIM: QEMU edu stand-in mode enabled (never for hardware)',10,0
%endif
k_b7_done:      db 'B7 teardown complete: PSP ring stopped, VMHUBs off, Bus Master off, DMA freed.',10,0
k_b7_fail:      db 'NV23 M2 FAIL step=B7 reason=teardown_error',10,0
k_m2_pass:      db 'NV23 M2 PASS: PSP v11.0.12 + signed FW + GFXHUB/MMHUB GPUVM verified',10,0

%ifdef NV23_SIM
NV23_M2_SIM_DATA
%endif

; ----------------------------------------------------------------------------
; PE32+ .reloc section
; ----------------------------------------------------------------------------
align 4096, db 0
reloc_page:
    dd data_page - image
    dd 12
    dw (10 << 12) | 0
    dw 0

; ----------------------------------------------------------------------------
; PE32+ .data + BSS section
; ----------------------------------------------------------------------------
align 4096, db 0
data_page:
    dq PREFERRED_BASE + entry - image
data_end:

absolute data_end
NV23_B0_B6_BSS

%ifdef NV23_SIM
NV23_M2_SIM_BSS
%endif

alignb 4096
virtual_end:
