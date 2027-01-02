; ============================================================================
; drivers/amd_navi23/navi23_m3.asm - Bare-Metal AMD Navi 23 M3 Compute Bring-Up
;
; Standalone UEFI Boot Services application (pure NASM, zero Linux, zero
; ExitBootServices, zero port I/O, zero direct PCI config writes):
;   B0-B6: Shared PCI/BAR2 + IP_DISCOVERY + FW load + DMA/BM + GFXHUB/MMHUB
;          GPUVM + PSP v11.0.12 boot (reuses navi23_efi_io.inc, navi23_b0_b6.inc)
;   B7:    Enable BAR2 doorbell aperture, bring up SDMA0 v5.2 ring (RMW), run
;          4 KiB sysmem -> VRAM -> sysmem COPY_LINEAR + FENCE64 self-test
;   B8:    Program VMID 0 SH_MEM_CONFIG/BASES, bring up GFX10.3 MEC ME1/P0/Q0
;          HQD, load real in-tree RDNA2 hello_kernel.inc and gemv_q8_kernel.inc,
;          dispatch via PM4 IB + RELEASE_MEM64, verify all 1024 Wave32 hello
;          outputs and 32x1024 Q8_0 SoA GEMV against exact SSE2 CPU reference
;   B9:    Clean teardown (deactivate HQD, halt SDMA0, disable doorbell
;          aperture, DESTROY_TMR, stop PSP ring, disable GFXHUB/MMHUB,
;          Bus Master off, unmap/free DMA)
;
; Note: GART sits at VRAM +16 MiB, TMR at +32 MiB, and SDMA scratch at +48 MiB,
; assuming any UEFI console scanout framebuffer stays below 16 MiB (<= 2560x1440x4).
; B6 loads SMC between LOAD_TOC and SETUP_TMR and sends CP_MEC without its jump table.
;
; Test seams (never present in hardware images; rejected by nv23_m3_audit.py):
;   -DNV23_SIM        Simulated Navi 23 behind QEMU edu PCI device (1234:11e8).
;   -DNV23_M3_FAULT=N Fault injection N in SIM mode.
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
%define NV23_STAGE_STR 'M3'
%define NV23_NEED_BAR2 1
%define NV23_NEED_BAR0_WR 1

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_m3_regs.inc"
%include "../kernels/gfx1032/rdna2.inc"
%include "drivers/amd_navi23/navi23_efi_io.inc"

; M3 DMA arena extensions (1 MiB = 256 x 4 KiB pages)
%define DMA_OFF_SDMA0_RING              0x15000     ; 4 KiB SDMA0 ring (1024 dw)
%define DMA_OFF_SDMA0_WB                0x16000     ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)
%define DMA_OFF_SDMA_SRC                0x17000     ; 4 KiB SDMA copy src
%define DMA_OFF_SDMA_DST                0x18000     ; 4 KiB SDMA copy dst
%define DMA_OFF_MEC_MQD                 0x19000     ; 4 KiB (2 KiB v10_compute_mqd)
%define DMA_OFF_MEC_PQ                  0x1a000     ; 4 KiB MEC PQ ring (1024 dw)
%define DMA_OFF_MEC_EOP                 0x1b000     ; 4 KiB MEC EOP buffer
%define DMA_OFF_MEC_WB                  0x1c000     ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)
%define DMA_OFF_MEC_IB                  0x1d000     ; 4 KiB PM4 Indirect Buffer
%define DMA_OFF_KARG_BUF                0x1e000     ; 4 KiB (+0 hello, +40 gemv)
%define DMA_OFF_KERN_CODE               0xa0000     ; 16 KiB (+0 hello, +1000 gemv)
%define DMA_OFF_HELLO_OUT               0xa4000     ; 4 KiB (1024 x u32)
%define DMA_OFF_GEMV_WQ                 0xa5000     ; 32 KiB (32 x 1024 int8)
%define DMA_OFF_GEMV_WD                 0xad000     ; 4 KiB (32 x 32 f16)
%define DMA_OFF_GEMV_X                  0xae000     ; 4 KiB (1024 f32)
%define DMA_OFF_GEMV_Y                  0xaf000     ; 4 KiB (32 f32)

; M3 Context0 GART mappings
%define GART_VA_SDMA0_RING              0x00005000
%define GART_VA_SDMA0_RPTR              0x00006000
%define GART_VA_SDMA0_WPTR              0x00006040
%define GART_VA_SDMA0_FENCE             0x00006080
%define GART_VA_SDMA_SRC                0x00007000
%define GART_VA_SDMA_DST                0x00008000
%define GART_VA_MEC_MQD                 0x00009000
%define GART_VA_MEC_PQ                  0x0000a000
%define GART_VA_MEC_EOP                 0x0000b000
%define GART_VA_MEC_RPTR                0x0000c000
%define GART_VA_MEC_WPTR                0x0000c040
%define GART_VA_MEC_FENCE               0x0000c080
%define GART_VA_MEC_IB                  0x0000d000
%define GART_VA_KARG_HELLO              0x0000e000
%define GART_VA_KARG_GEMV               0x0000e040
%define GART_VA_HELLO_CODE              0x00180000
%define GART_VA_GEMV_CODE               0x00181000
%define GART_VA_HELLO_OUT               0x00184000
%define GART_VA_GEMV_WQ                 0x00185000
%define GART_VA_GEMV_WD                 0x0018d000
%define GART_VA_GEMV_X                  0x0018e000
%define GART_VA_GEMV_Y                  0x0018f000

; VRAM & compute self-test parameters
%define VRAM_SDMA_SCRATCH_OFF           0x03000000  ; 48 MiB (4 KiB SDMA round-trip)
%define HELLO_GROUPS                    4
%define HELLO_THREADS                   (HELLO_GROUPS * 256)
%define HELLO_ADD_CONST                 0x00012345
%define GEMV_N                          32
%define GEMV_K                          1024
%define GEMV_BLOCKS                     (GEMV_K / 32)
%define SDMA_FENCE_SEQ_LO               0x4d410001
%define SDMA_FENCE_SEQ_HI               0x00005344
%define MEC_FENCE_HELLO_LO              0x43000001
%define MEC_FENCE_HELLO_HI              0x00004d45
%define MEC_FENCE_GEMV_LO               0x43000002
%define MEC_FENCE_GEMV_HI               0x00004d45
%define KD_OFF_RSRC3                    0x2c
%define KD_OFF_RSRC1                    0x30
%define KD_OFF_RSRC2                    0x34

; Extra GART hook invoked inside step_b5_gpuvm (r12=dma_cpu, r13=dma_dev)
%macro NV23_EXTRA_GART_HOOK 0
    xor ebx,ebx
%%ctrl_lp:
    cmp ebx,10
    jae %%ctrl_done
    mov eax,ebx
    shl eax,12
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    lea rdx,[rax+GART_VA_SDMA0_RING]
    lea rcx,[r13+DMA_OFF_SDMA0_RING]
    add rcx,rax
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
    inc ebx
    jmp %%ctrl_lp
%%ctrl_done:
    xor ebx,ebx
%%comp_lp:
    cmp ebx,16
    jae %%comp_done
    mov eax,ebx
    shl eax,12
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    lea rdx,[rax+GART_VA_HELLO_CODE]
    lea rcx,[r13+DMA_OFF_KERN_CODE]
    add rcx,rax
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
    inc ebx
    jmp %%comp_lp
%%comp_done:
%endmacro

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
    call run_m3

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
%include "drivers/amd_navi23/navi23_sdma.inc"
%include "drivers/amd_navi23/navi23_mec.inc"
NV23_EFI_IO_HELPERS
%include "drivers/amd_navi23/navi23_b0_b6.inc"
%include "drivers/amd_navi23/navi23_engines.inc"
%ifdef NV23_SIM
%include "drivers/amd_navi23/navi23_m3_sim.inc"
%endif

; ----------------------------------------------------------------------------
; run_m3: Execute B0 -> B1 -> B2 -> B3 -> B4 -> B5 -> B6 -> B7 -> B8 -> B9
; ----------------------------------------------------------------------------
run_m3:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 B -> aligned

    mov byte [bm_enabled],0
    mov byte [dma_mapped],0
    mov byte [dma_alloced],0
    mov byte [psp_ring_up],0
    mov byte [tmr_up],0
    mov byte [vm_up],0
    mov byte [db_aper_up],0
    mov byte [sdma_up],0
    mov byte [mec_up],0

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

    call step_b7_sdma
    test eax,eax
    jz .teardown

    call step_b8_mec_compute
    test eax,eax
    jz .teardown

    call step_b9_teardown
    test eax,eax
    jz .out

    say k_m3_pass
    jmp .out

.teardown:
    call step_b9_teardown

.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B7: Enable BAR2 doorbell aperture, bring up SDMA0 v5.2, 4 KiB round-trip test
; ----------------------------------------------------------------------------
step_b7_sdma:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    say k_b7_hdr
    mov rax,VRAM_SDMA_SCRATCH_OFF + 4096
    cmp rax,[vram_bytes]
    ja .fail_vram
    call nv23_sdma0_bringup
    test eax,eax
    jz .fail_timeout

    lea r14,[sdma0_ring]

    ; Fill 4 KiB SDMA_SRC pattern, poison SDMA_DST, clear fence
    mov rbx,[dma_cpu]
    add rbx,DMA_OFF_SDMA_SRC
    mov r15,[dma_cpu]
    add r15,DMA_OFF_SDMA_DST
    xor ecx,ecx
.fill_src:
    cmp ecx,1024
    jae .fill_done
    mov eax,ecx
    imul eax,0x01010101
    xor eax,0x5a3c96a5
    mov [rbx+rcx*4],eax
    mov dword [r15+rcx*4],0xdeadbeef
    inc ecx
    jmp .fill_src
.fill_done:
    mov rax,[dma_cpu]
    add rax,DMA_OFF_SDMA0_WB + 0x80
    mov qword [rax],0

    ; Emit COPY_LINEAR (GART_SRC -> VRAM_SCRATCH -> GART_DST) + FENCE64
    mov rdi,r14
    mov rsi,GART_VA_SDMA_SRC
    mov rdx,[fb_mc_base]
    add rdx,VRAM_SDMA_SCRATCH_OFF
    mov ecx,4096
    call nv23_sdma_emit_copy_linear
    test eax,eax
    jnz .fail_timeout

    mov rdi,r14
    mov rsi,[fb_mc_base]
    add rsi,VRAM_SDMA_SCRATCH_OFF
    mov rdx,GART_VA_SDMA_DST
    mov ecx,4096
    call nv23_sdma_emit_copy_linear
    test eax,eax
    jnz .fail_timeout

    mov rdx,SDMA_FENCE_SEQ_HI
    shl rdx,32
    mov eax,SDMA_FENCE_SEQ_LO
    or rdx,rax
    mov [expected_fence],rdx

    mov rdi,r14
    mov rsi,GART_VA_SDMA0_FENCE
    call nv23_sdma_emit_fence64
    test eax,eax
    jnz .fail_timeout

    mov rdi,r14
    call nv23_sdma_commit_wptr
    mov edi,NV23_DB_SDMA0_IDX * 4
    mov rsi,rax
    call bar2_wr64
    test eax,eax
    jz .fail_timeout

    ; Bounded poll on SDMA0 64-bit fence (2000 x 500 us = 1 s)
    mov r13,[dma_cpu]
    add r13,DMA_OFF_SDMA0_WB + 0x80
    mov rdx,[expected_fence]
    mov ecx,2000
.poll_sdma:
    lfence
    cmp [r13],rdx
    je .sdma_fenced
    push rcx
    push rdx
    mov edi,500
    boot_call BS_STALL
    pop rdx
    pop rcx
    dec ecx
    jnz .poll_sdma
    jmp .fail_timeout

.sdma_fenced:
    xor ecx,ecx
.cmp_loop:
    cmp ecx,1024
    jae .cmp_ok
    mov eax,[rbx+rcx*4]
    cmp eax,[r15+rcx*4]
    jne .fail_mismatch
    inc ecx
    jmp .cmp_loop

.cmp_ok:
    say k_b7_ok
    mov eax,1
    jmp .out
.fail_timeout:
    say k_fail_b7_to
    xor eax,eax
    jmp .out
.fail_vram:
    say k_fail_b7_vram
    xor eax,eax
    jmp .out
.fail_mismatch:
    say k_fail_b7_cmp
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B8: Bring up GFX10.3 MEC HQD + dispatch hello_kernel.inc and gemv_q8_kernel.inc
; ----------------------------------------------------------------------------
step_b8_mec_compute:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    say k_b8_hdr
    call nv23_mec0_bringup
    test eax,eax
    jz .fail_hqd
    mov r12d,eax                        ; gc_base0
    lea r15,[mec0_ring]

    ; Copy real in-tree RDNA2 ISA code from .data into DMA KERN_CODE buffer
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_KERN_CODE
    lea rsi,[amd_hello_code]
    mov ecx,amd_hello_end - amd_hello_code
    rep movsb

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_KERN_CODE + 0x1000
    lea rsi,[amd_gemv_q8_code]
    mov ecx,amd_gemv_q8_end - amd_gemv_q8_code
    rep movsb
    sfence

    ; --- Dispatch 1: hello_kernel.inc (4 x 256 = 1024 Wave32 threads) ---
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_HELLO_OUT
    mov eax,0xcccccccc
    mov ecx,HELLO_THREADS
    rep stosd

    mov rbx,[dma_cpu]
    add rbx,DMA_OFF_KARG_BUF
    mov qword [rbx+0],GART_VA_HELLO_OUT
    mov dword [rbx+8],HELLO_ADD_CONST
    mov dword [rbx+12],0

    lea r13,[disp_params]
    mov qword [r13+DISP_CODE_VA],GART_VA_HELLO_CODE
    mov qword [r13+DISP_KARG_VA],GART_VA_KARG_HELLO
    lea rdx,[amd_hello_kd]
    mov eax,[rdx+KD_OFF_RSRC1]
    mov [r13+DISP_RSRC1],eax
    mov eax,[rdx+KD_OFF_RSRC2]
    mov [r13+DISP_RSRC2],eax
    mov eax,[rdx+KD_OFF_RSRC3]
    mov [r13+DISP_RSRC3],eax
    mov dword [r13+DISP_INITIATOR],COMPUTE_INITIATOR_WAVE32
    mov dword [r13+DISP_DIM_X],HELLO_GROUPS
    mov dword [r13+DISP_DIM_Y],1
    mov dword [r13+DISP_DIM_Z],1
    mov dword [r13+DISP_NTHR_X],256
    mov dword [r13+DISP_NTHR_Y],1
    mov dword [r13+DISP_NTHR_Z],1
    mov [r13+DISP_GC_BASE0],r12d

    mov rax,[dma_cpu]
    add rax,DMA_OFF_MEC_WB + 0x80
    mov qword [rax],0

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_IB
    call nv23_pm4_emit_acquire_mem
    mov ebx,eax

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_IB
    lea rdi,[rdi+rbx*4]
    mov rsi,r13
    call nv23_pm4_fill_dispatch
    test eax,eax
    js .fail_hello_to
    add ebx,eax

    mov rdi,r15
    mov rsi,GART_VA_MEC_IB
    mov edx,ebx
    xor ecx,ecx
    call nv23_mec_ring_emit_ib
    test eax,eax
    jnz .fail_hello_to

    mov rdx,MEC_FENCE_HELLO_HI
    shl rdx,32
    mov eax,MEC_FENCE_HELLO_LO
    or rdx,rax
    mov [expected_fence],rdx

    mov rdi,r15
    mov rsi,GART_VA_MEC_FENCE
    call nv23_mec_ring_emit_release_mem64
    test eax,eax
    jnz .fail_hello_to

    mov rdi,r15
    call nv23_mec_commit_wptr
    mov edi,NV23_DB_MEC_RING0_IDX * 4
    mov rsi,rax
    call bar2_wr64
    test eax,eax
    jz .fail_hello_to

    mov rdi,[expected_fence]
    call poll_mec_fence
    test eax,eax
    jz .fail_hello_to

    mov rbx,[dma_cpu]
    add rbx,DMA_OFF_HELLO_OUT
    xor ecx,ecx
.chk_hello:
    cmp ecx,HELLO_THREADS
    jae .hello_ok
    lea eax,[ecx+ecx*2]
    add eax,HELLO_ADD_CONST
    cmp eax,[rbx+rcx*4]
    jne .fail_hello_cmp
    inc ecx
    jmp .chk_hello

.hello_ok:
    say k_b8_hello_ok

    ; --- Dispatch 2: gemv_q8_kernel.inc (32 x 1024 Q8_0 SoA, 1 x 256 Wave32) ---
    call prepare_gemv_q8_inputs

    mov rbx,[dma_cpu]
    add rbx,DMA_OFF_KARG_BUF + 0x40
    mov qword [rbx+0],GART_VA_GEMV_WQ
    mov qword [rbx+8],GART_VA_GEMV_WD
    mov qword [rbx+16],GART_VA_GEMV_X
    mov qword [rbx+24],GART_VA_GEMV_Y
    mov dword [rbx+32],GEMV_K >> 10
    mov dword [rbx+36],GEMV_K
    mov dword [rbx+40],0
    mov dword [rbx+44],0

    lea r13,[disp_params]
    mov qword [r13+DISP_CODE_VA],GART_VA_GEMV_CODE
    mov qword [r13+DISP_KARG_VA],GART_VA_KARG_GEMV
    lea rdx,[amd_gemv_q8_kd]
    mov eax,[rdx+KD_OFF_RSRC1]
    mov [r13+DISP_RSRC1],eax
    mov eax,[rdx+KD_OFF_RSRC2]
    mov [r13+DISP_RSRC2],eax
    mov eax,[rdx+KD_OFF_RSRC3]
    mov [r13+DISP_RSRC3],eax
    mov dword [r13+DISP_INITIATOR],COMPUTE_INITIATOR_WAVE32
    mov dword [r13+DISP_DIM_X],(GEMV_N * 8) / 256
    mov dword [r13+DISP_DIM_Y],1
    mov dword [r13+DISP_DIM_Z],1
    mov dword [r13+DISP_NTHR_X],256
    mov dword [r13+DISP_NTHR_Y],1
    mov dword [r13+DISP_NTHR_Z],1
    mov [r13+DISP_GC_BASE0],r12d

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_IB
    call nv23_pm4_emit_acquire_mem
    mov ebx,eax

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_IB
    lea rdi,[rdi+rbx*4]
    mov rsi,r13
    call nv23_pm4_fill_dispatch
    test eax,eax
    js .fail_gemv_to
    add ebx,eax

    mov rdi,r15
    mov rsi,GART_VA_MEC_IB
    mov edx,ebx
    xor ecx,ecx
    call nv23_mec_ring_emit_ib
    test eax,eax
    jnz .fail_gemv_to

    mov rdx,MEC_FENCE_GEMV_HI
    shl rdx,32
    mov eax,MEC_FENCE_GEMV_LO
    or rdx,rax
    mov [expected_fence],rdx

    mov rdi,r15
    mov rsi,GART_VA_MEC_FENCE
    call nv23_mec_ring_emit_release_mem64
    test eax,eax
    jnz .fail_gemv_to

    mov rdi,r15
    call nv23_mec_commit_wptr
    mov edi,NV23_DB_MEC_RING0_IDX * 4
    mov rsi,rax
    call bar2_wr64
    test eax,eax
    jz .fail_gemv_to

    mov rdi,[expected_fence]
    call poll_mec_fence
    test eax,eax
    jz .fail_gemv_to

    call verify_gemv_q8_outputs
    test eax,eax
    jz .fail_gemv_cmp

    say k_b8_gemv_ok
    say k_b8_ok
    mov eax,1
    jmp .out

.fail_hqd:
    say k_fail_b8_hqd
    jmp .ret0
.fail_hello_to:
    say k_fail_b8_hto
    jmp .ret0
.fail_hello_cmp:
    say k_fail_b8_hcmp
    jmp .ret0
.fail_gemv_to:
    say k_fail_b8_gto
    jmp .ret0
.fail_gemv_cmp:
    say k_fail_b8_gcmp
.ret0:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

prepare_gemv_q8_inputs:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,[dma_cpu]
    add r12,DMA_OFF_GEMV_WQ
    mov r13,[dma_cpu]
    add r13,DMA_OFF_GEMV_WD
    mov r14,[dma_cpu]
    add r14,DMA_OFF_GEMV_X
    mov r15,[dma_cpu]
    add r15,DMA_OFF_GEMV_Y
    lea rbx,[k_f16_scales]

    xor ecx,ecx
.x_loop:
    cmp ecx,GEMV_K
    jae .x_done
    lea eax,[ecx*4+ecx+3]
    and eax,7
    sub eax,3
    cvtsi2ss xmm0,eax
    movss [r14+rcx*4],xmm0
    inc ecx
    jmp .x_loop
.x_done:

    xor r8d,r8d
.r_loop:
    cmp r8d,GEMV_N
    jae .r_done
    xor r9d,r9d
.b_loop:
    cmp r9d,GEMV_BLOCKS
    jae .b_done
    lea eax,[r8d+r9d]
    and eax,3
    movzx edx,word [rbx+rax*2]
    mov eax,r8d
    shl eax,5
    add eax,r9d
    mov [r13+rax*2],dx

    mov eax,r8d
    shl eax,10
    mov ecx,r9d
    shl ecx,5
    add eax,ecx
    lea r10,[r12+rax]
    xor ecx,ecx
.j_loop:
    cmp ecx,32
    jae .j_done
    mov eax,r8d
    imul eax,7
    lea edx,[r9d+r9d*2]
    add eax,edx
    add eax,ecx
    and eax,15
    sub eax,8
    mov [r10+rcx],al
    inc ecx
    jmp .j_loop
.j_done:
    inc r9d
    jmp .b_loop
.b_done:
    mov dword [r15+r8*4],0x7fc00000
    inc r8d
    jmp .r_loop
.r_done:
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

verify_gemv_q8_outputs:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,[dma_cpu]
    add r12,DMA_OFF_GEMV_WQ
    mov r13,[dma_cpu]
    add r13,DMA_OFF_GEMV_X
    mov r14,[dma_cpu]
    add r14,DMA_OFF_GEMV_Y
    lea rbx,[k_f32_scales]
    movss xmm4,[k_gemv_eps]
    movd xmm5,[k_f32_abs_mask]

    xor r8d,r8d
.row_loop:
    cmp r8d,GEMV_N
    jae .all_ok
    xorps xmm0,xmm0
    xor r9d,r9d
.blk_loop:
    cmp r9d,GEMV_BLOCKS
    jae .cmp_row
    lea eax,[r8d+r9d]
    and eax,3
    movss xmm1,[rbx+rax*4]

    mov eax,r8d
    shl eax,10
    mov ecx,r9d
    shl ecx,5
    add eax,ecx
    lea r10,[r12+rax]
    lea r11,[r13+rcx*4]

    xorps xmm2,xmm2
    xor ecx,ecx
.elem_loop:
    cmp ecx,32
    jae .blk_done
    movsx eax,byte [r10+rcx]
    cvtsi2ss xmm3,eax
    mulss xmm3,[r11+rcx*4]
    addss xmm2,xmm3
    inc ecx
    jmp .elem_loop
.blk_done:
    mulss xmm2,xmm1
    addss xmm0,xmm2
    inc r9d
    jmp .blk_loop

.cmp_row:
    lfence
    movss xmm1,[r14+r8*4]
    subss xmm1,xmm0
    andps xmm1,xmm5
    ucomiss xmm1,xmm4
    jp .mismatch
    ja .mismatch
    inc r8d
    jmp .row_loop

.all_ok:
    mov eax,1
    jmp .out
.mismatch:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B9: Clean teardown (HQD, SDMA0, doorbell aperture, PSP ring, BM off, DMA)
; ----------------------------------------------------------------------------
step_b9_teardown:
    push rbx                            ; 1 push (8 B) -> aligned
    call nv23_engines_teardown
    mov ebx,eax
    NV23_TEARDOWN_COMMON
%ifdef NV23_SIM
    call sim_verify_teardown
    and ebx,eax
%endif
    test ebx,ebx
    jz .td_fail
    say k_b9_done
    jmp .td_out
.td_fail:
    say k_b9_fail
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

align 4, db 0
k_f16_scales:   dw 0x3400, 0x3800, 0x3c00, 0xbc00   ; 0.25, 0.5, 1.0, -1.0
k_f32_scales:   dd 0x3e800000, 0x3f000000, 0x3f800000, 0xbf800000
k_gemv_eps:     dd 0x38d1b717                       ; 1.0e-4f
k_f32_abs_mask: dd 0x7fffffff

k_banner:       db 'NV23 M3: AMD Navi 23 SDMA v5.2 + GFX10.3 MEC/HQD compute bring-up',10,0
%ifdef NV23_SIM
k_sim_banner:   db 'NV23 M3 SIM: QEMU edu stand-in mode enabled (never for hardware)',10,0
%endif
k_b7_hdr:       db 'B7 SDMA0 v5.2 ring and VRAM copy self-test',10,0
k_b7_ok:        db 'B7 ok: SDMA0 v5.2 round-trip 4096 B via VRAM verified.',10,0
k_fail_b7_to:   db 'NV23 M3 FAIL step=B7 reason=sdma_fence_timeout',10,0
k_fail_b7_vram: db 'NV23 M3 FAIL step=B7 reason=vram_too_small',10,0
k_fail_b7_cmp:  db 'NV23 M3 FAIL step=B7 reason=sdma_copy_mismatch',10,0

k_b8_hdr:       db 'B8 GFX10.3 MEC HQD Wave32 compute dispatches',10,0
k_b8_hello_ok:  db '  hello_kernel.inc ok: 1024/1024 Wave32 outputs verified.',10,0
k_b8_gemv_ok:   db '  gemv_q8_kernel.inc ok: 32x1024 Q8_0 SoA GEMV matched CPU ref.',10,0
k_b8_ok:        db 'B8 ok: MEC HQD Wave32 compute dispatches verified.',10,0
k_fail_b8_hqd:  db 'NV23 M3 FAIL step=B8 reason=hqd_activate',10,0
k_fail_b8_hto:  db 'NV23 M3 FAIL step=B8 reason=hello_fence_timeout',10,0
k_fail_b8_hcmp: db 'NV23 M3 FAIL step=B8 reason=hello_mismatch',10,0
k_fail_b8_gto:  db 'NV23 M3 FAIL step=B8 reason=gemv_fence_timeout',10,0
k_fail_b8_gcmp: db 'NV23 M3 FAIL step=B8 reason=gemv_mismatch',10,0

k_b9_done:      db 'B9 teardown complete: MEC HQD stopped, SDMA0 halted, PSP ring stopped, VMHUBs off, Bus Master off, DMA freed.',10,0
k_b9_fail:      db 'NV23 M3 FAIL step=B9 reason=teardown_error',10,0
k_m3_pass:      db 'NV23 M3 PASS: SDMA v5.2 + MEC HQD + hello_kernel + gemv_q8 verified',10,0

%ifdef NV23_SIM
NV23_M3_SIM_DATA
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
; Real in-tree RDNA2 (gfx1032) GPU ISA kernels placed in .data (not .text)
%include "../kernels/gfx1032/hello_kernel.inc"
%include "../kernels/gfx1032/gemv_q8_kernel.inc"
data_end:

absolute data_end
NV23_B0_B6_BSS

alignb 8
expected_fence: resq 1
db_aper_up:     resb 1
sdma_up:        resb 1
mec_up:         resb 1
alignb 8
sdma0_ring:     resb SDMA_RING_STRUCT_SIZE
mec0_ring:      resb MEC_RING_STRUCT_SIZE
mqd_params:     resb MQDP_STRUCT_SIZE
disp_params:    resb DISP_STRUCT_SIZE

%ifdef NV23_SIM
NV23_M3_SIM_BSS
%endif

alignb 4096
virtual_end:
