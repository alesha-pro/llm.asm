; ============================================================================
; drivers/amd_navi23/navi23_engines.inc - Shared SDMA0 v5.2 & GFX10.3 MEC/HQD
;
; Shared across M3 and M4 UEFI applications.
; Implements hardware-safe bring-up & teardown verified against Linux amdgpu:
;   - nv23_sdma0_bringup: NBIO BAR2 doorbell aperture + SDMA0 v5.2 init using
;     Read-Modify-Write (ip_rmw32) on every control register so hardware reset
;     fields (REQL2_CREDIT, VADDR_WATERMK, DMA_PAGE_SIZE, FREQUENCY, etc.) are
;     preserved, plus sdma0_ring descriptor initialization.
;   - nv23_mec0_bringup: VMID 0 SH_MEM_CONFIG (64-bit addressing) +
;     SH_MEM_BASES via GRBM_GFX_CNTL, MEC unhalt + 50 us settle stall,
;     v10_compute_mqd init, ME1/P0/Q0 HQD programming (RMW on control fields),
;     CP_HQD_ACTIVE readback check, plus mec0_ring descriptor initialization.
;   - nv23_engines_teardown: HQD dequeue wait, SDMA0 disable & F32 halt (RMW),
;     NBIO doorbell aperture disable. Returns eax = 1 ok / 0 err.
;
; Copyright notice for adapted AMD sdma_v5_2.c / gfx_v10_0.c sequences:
;
; Copyright (C) 2019 Advanced Micro Devices, Inc.
;
; Permission is hereby granted, free of charge, to any person obtaining a
; copy of this software and associated documentation files (the "Software"),
; to deal in the Software without restriction, including without limitation
; the rights to use, copy, modify, merge, publish, distribute, sublicense,
; and/or sell copies of the Software, and to permit persons to whom the
; Software is furnished to do so, subject to the following conditions:
;
; The above copyright notice and this permission notice shall be included in
; all copies or substantial portions of the Software.
;
; THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
; IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
; FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
; THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
; OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
; ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
; OTHER DEALINGS IN THE SOFTWARE.
; ============================================================================

%macro GC_WR32 2
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,%1
    mov ecx,%2
    call ip_wr32
%endmacro

%macro GC_RMW32 3
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,%1
    mov ecx,%2
    mov r8d,%3
    call ip_rmw32
%endmacro

%macro GC_WR32_CHK 2
    GC_WR32 %1, %2
    test eax,eax
    jz .err
%endmacro

%macro GC_RMW32_CHK 3
    GC_RMW32 %1, %2, %3
    test eax,eax
    jz .err
%endmacro

; ----------------------------------------------------------------------------
; nv23_sdma0_bringup() -> eax = 1 ok / 0 err
; Brings up NBIO v2.3 BAR2 doorbell aperture + SDMA0 v5.2 ring and initializes
; [sdma0_ring]. Sets [db_aper_up]=1 and [sdma_up]=1 as each comes up.
; ----------------------------------------------------------------------------
nv23_sdma0_bringup:
    push rbx
    push r14
    sub rsp,8                           ; 16 + 8 = 24 B -> 16-byte aligned

    ; 1. Enable NBIO v2.3 BAR2 doorbell aperture + SDMA0 doorbell range (RMW)
    mov edi,NV23_SLOT_NBIF
    mov esi,2
    mov edx,NBIO_RCC_DOORBELL_APER_EN_OFF
    mov ecx,NBIO_DOORBELL_APER_EN_BIT
    mov r8d,NBIO_DOORBELL_APER_EN_BIT
    call ip_rmw32
    test eax,eax
    jz .err
    mov byte [db_aper_up],1

    mov edi,NV23_SLOT_NBIF
    mov esi,2
    mov edx,NBIO_BIF_SDMA0_DB_RANGE_OFF
    mov ecx,NBIO_SDMA_DB_RANGE_CLR
    mov r8d,(NV23_DB_SDMA0_IDX << NBIO_SDMA_DB_OFFSET_SHIFT) | (NV23_DB_SDMA_RANGE_SZ << NBIO_SDMA_DB_SIZE_SHIFT)
    call ip_rmw32
    test eax,eax
    jz .err

    ; 2. Configure SDMA0 v5.2 ring (sdma_v5_2_gfx_resume_instance, RMW on controls)
    GC_WR32_CHK GC_SDMA0_SEM_WAIT_TIMER_OFF, 0
    GC_RMW32_CHK GC_SDMA0_GFX_RB_CNTL_OFF, SDMA0_RB_CNTL_CLR, (10 << SDMA0_RB_SIZE_SHIFT) | SDMA0_RB_RPTR_WB_ENABLE
    GC_WR32_CHK GC_SDMA0_GFX_RB_RPTR_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_RB_RPTR_HI_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_RB_WPTR_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_RB_WPTR_HI_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_WPTR_POLL_LO_OFF, GART_VA_SDMA0_WPTR
    GC_WR32_CHK GC_SDMA0_GFX_WPTR_POLL_HI_OFF, 0
    GC_RMW32_CHK GC_SDMA0_GFX_WPTR_POLL_CNTL_OFF, SDMA0_WPTR_POLL_F32_EN, SDMA0_WPTR_POLL_F32_EN
    GC_WR32_CHK GC_SDMA0_GFX_RPTR_ADDR_HI_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_RPTR_ADDR_LO_OFF, GART_VA_SDMA0_RPTR
    GC_WR32_CHK GC_SDMA0_GFX_RB_BASE_OFF, GART_VA_SDMA0_RING >> 8
    GC_WR32_CHK GC_SDMA0_GFX_RB_BASE_HI_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_MINOR_PTR_UPD_OFF, 1
    GC_WR32_CHK GC_SDMA0_GFX_RB_WPTR_OFF, 0
    GC_WR32_CHK GC_SDMA0_GFX_RB_WPTR_HI_OFF, 0
    GC_RMW32_CHK GC_SDMA0_GFX_DOORBELL_OFF, SDMA0_DOORBELL_ENABLE, SDMA0_DOORBELL_ENABLE
    GC_RMW32_CHK GC_SDMA0_GFX_DB_OFFSET_OFF, SDMA0_DB_OFFSET_CLR, NV23_DB_SDMA0_IDX << SDMA0_DB_OFFSET_SHIFT
    GC_WR32_CHK GC_SDMA0_GFX_MINOR_PTR_UPD_OFF, 0
    GC_RMW32_CHK GC_SDMA0_CNTL_OFF, 0, SDMA0_CNTL_UTC_L1_EN | SDMA0_CNTL_MIDCMD_PREEMPT_EN
    GC_RMW32_CHK GC_SDMA0_UTCL1_CNTL_OFF, SDMA0_UTCL1_CNTL_CLR, SDMA0_UTCL1_CNTL_SET
    GC_RMW32_CHK GC_SDMA0_UTCL1_PAGE_OFF, SDMA0_UTCL1_PAGE_CLR, SDMA0_UTCL1_PAGE_LLC_NOALLOC
    GC_RMW32_CHK GC_SDMA0_F32_CNTL_OFF, SDMA0_F32_CNTL_HALT, 0
    GC_RMW32_CHK GC_SDMA0_GFX_RB_CNTL_OFF, SDMA0_RB_ENABLE, SDMA0_RB_ENABLE
    GC_RMW32_CHK GC_SDMA0_GFX_IB_CNTL_OFF, SDMA0_IB_ENABLE, SDMA0_IB_ENABLE
    mov byte [sdma_up],1

    ; 3. Initialize NV23_SDMA_RING descriptor
    lea r14,[sdma0_ring]
    mov rax,[dma_cpu]
    add rax,DMA_OFF_SDMA0_RING
    mov [r14+SDMA_RING_CPU],rax
    mov qword [r14+SDMA_RING_GPU],GART_VA_SDMA0_RING
    mov qword [r14+SDMA_RING_RPTR_GPU],GART_VA_SDMA0_RPTR
    mov rax,[dma_cpu]
    add rax,DMA_OFF_SDMA0_WB + 0x40
    mov [r14+SDMA_RING_WPTR_CPU],rax
    mov qword [r14+SDMA_RING_WPTR_GPU],GART_VA_SDMA0_WPTR
    mov dword [r14+SDMA_RING_DW_MASK],1023
    mov dword [r14+SDMA_RING_DB_IDX],NV23_DB_SDMA0_IDX
    mov qword [r14+SDMA_RING_WPTR_DW],0

    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_mec0_bringup() -> eax = gc_base0 (dword offset, e.g. 0x1260), or 0 err
; Configures VMID 0 SH_MEM_CONFIG/SH_MEM_BASES (64-bit GPU pointers), unhalts
; MEC with 50 us settle stall, initializes MQD & ME1/P0/Q0 HQD, verifies
; CP_HQD_ACTIVE == 1, and initializes [mec0_ring].
; ----------------------------------------------------------------------------
nv23_mec0_bringup:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> 16-byte aligned

    ; Resolve GC base[0] dword offset for PM4 SET_SH_REG encoding
    lea rdi,[disc_info]
    mov esi,NV23_SLOT_GC
    xor edx,edx
    xor ecx,ecx
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .err
    shr eax,2
    mov r12d,eax                        ; gc_base0 (0x1260 on Navi 23)

    ; 1. Program Compute VMID 0 SH_MEM_CONFIG & SH_MEM_BASES (64-bit pointers)
    ;    Matches gfx_v10_0_init_compute_vmid: select VMID 0 via GRBM_GFX_CNTL.
    GC_WR32_CHK GC_GRBM_GFX_CNTL_OFF, (0 << GRBM_GFX_CNTL_VMID_SHIFT)
    GC_WR32_CHK GC_SH_MEM_BASES_OFF, DEFAULT_SH_MEM_BASES
    GC_WR32_CHK GC_SH_MEM_CONFIG_OFF, DEFAULT_SH_MEM_CONFIG
    GC_WR32_CHK GC_GRBM_GFX_CNTL_OFF, 0

    ; 2. Unhalt MEC + 50 us settle stall (gfx_v10_0_cp_compute_enable)
    GC_WR32_CHK GC_CP_MEC_CNTL_OFF, 0
    mov byte [mec_up],1
    mov edi,50
    boot_call BS_STALL

    ; 3. Populate 2 KiB v10_compute_mqd at DMA_OFF_MEC_MQD
    lea r13,[mqd_params]
    mov qword [r13+MQDP_MQD_GPU],GART_VA_MEC_MQD
    mov qword [r13+MQDP_PQ_GPU],GART_VA_MEC_PQ
    mov qword [r13+MQDP_EOP_GPU],GART_VA_MEC_EOP
    mov qword [r13+MQDP_RPTR_GPU],GART_VA_MEC_RPTR
    mov qword [r13+MQDP_WPTR_GPU],GART_VA_MEC_WPTR
    mov dword [r13+MQDP_PQ_SIZE],4096
    mov dword [r13+MQDP_EOP_SIZE],4096
    mov dword [r13+MQDP_DB_IDX],NV23_DB_MEC_RING0_IDX
    mov dword [r13+MQDP_VMID],0
    mov dword [r13+MQDP_FLAGS],1

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_MQD
    mov rsi,r13
    call nv23_mqd_init
    test eax,eax
    jnz .err

    ; 4. Program MEC ME1 / Pipe 0 / Queue 0 HQD via GRBM_GFX_CNTL
    mov r14,[dma_cpu]
    add r14,DMA_OFF_MEC_MQD

    GC_WR32_CHK GC_GRBM_GFX_CNTL_OFF, (1 << GRBM_GFX_CNTL_ME_SHIFT)
    GC_WR32_CHK GC_CP_PQ_WPTR_POLL_CNTL_OFF, 0
    GC_RMW32_CHK GC_CP_HQD_PQ_DB_CTRL_OFF, CP_HQD_DB_ENABLE, 0

%macro HQD_WR 2
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,%1
    mov ecx,[r14+%2]
    call ip_wr32
    test eax,eax
    jz .err
%endmacro

%macro HQD_RMW 3
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,%1
    mov ecx,%3
    mov r8d,[r14+%2]
    call ip_rmw32
    test eax,eax
    jz .err
%endmacro

    HQD_WR  GC_CP_HQD_EOP_BASE_OFF,        MQD_OFF_CP_HQD_EOP_BASE_LO
    HQD_WR  GC_CP_HQD_EOP_BASE_HI_OFF,     MQD_OFF_CP_HQD_EOP_BASE_HI
    HQD_RMW GC_CP_HQD_EOP_CONTROL_OFF,     MQD_OFF_CP_HQD_EOP_CTRL, 0x0000001f
    HQD_WR  GC_CP_MQD_BASE_ADDR_OFF,       MQD_OFF_CP_MQD_BASE_LO
    HQD_WR  GC_CP_MQD_BASE_ADDR_HI_OFF,    MQD_OFF_CP_MQD_BASE_HI
    HQD_RMW GC_CP_MQD_CONTROL_OFF,         MQD_OFF_CP_MQD_CTRL, 0x0000001f
    HQD_WR  GC_CP_HQD_PQ_BASE_OFF,         MQD_OFF_CP_HQD_PQ_BASE_LO
    HQD_WR  GC_CP_HQD_PQ_BASE_HI_OFF,      MQD_OFF_CP_HQD_PQ_BASE_HI
    HQD_RMW GC_CP_HQD_PQ_CONTROL_OFF,      MQD_OFF_CP_HQD_PQ_CTRL, 0xf000ff3f
    HQD_WR  GC_CP_HQD_PQ_RPTR_ADDR_OFF,    MQD_OFF_CP_HQD_RPTR_ADDR_LO
    HQD_WR  GC_CP_HQD_PQ_RPTR_ADDR_HI_OFF, MQD_OFF_CP_HQD_RPTR_ADDR_HI
    HQD_WR  GC_CP_HQD_PQ_WPTR_POLL_OFF,    MQD_OFF_CP_HQD_WPTR_POLL_LO
    HQD_WR  GC_CP_HQD_PQ_WPTR_POLL_HI_OFF, MQD_OFF_CP_HQD_WPTR_POLL_HI

    GC_WR32_CHK GC_CP_MEC_DB_RANGE_LO_OFF, NV23_DB_KIQ_IDX << 2
    GC_WR32_CHK GC_CP_MEC_DB_RANGE_HI_OFF, NV23_DB_USERQ_END_IDX << 2

    HQD_RMW GC_CP_HQD_PQ_DB_CTRL_OFF,      MQD_OFF_CP_HQD_DB_CTRL, 0x703ffffc
    HQD_WR  GC_CP_HQD_PQ_WPTR_LO_OFF,      MQD_OFF_CP_HQD_PQ_WPTR_LO
    HQD_WR  GC_CP_HQD_PQ_WPTR_HI_OFF,      MQD_OFF_CP_HQD_PQ_WPTR_HI
    HQD_WR  GC_CP_HQD_PQ_RPTR_OFF,         MQD_OFF_CP_HQD_PQ_RPTR
    HQD_WR  GC_CP_HQD_VMID_OFF,            MQD_OFF_CP_HQD_VMID
    HQD_RMW GC_CP_HQD_PERSISTENT_STATE_OFF, MQD_OFF_CP_HQD_PERSISTENT, 0x0000ff00
    HQD_WR  GC_CP_HQD_ACTIVE_OFF,          MQD_OFF_CP_HQD_ACTIVE
    GC_RMW32_CHK GC_CP_PQ_STATUS_OFF, CP_PQ_STATUS_DB_ENABLE, CP_PQ_STATUS_DB_ENABLE

    ; Verify CP_HQD_ACTIVE readback == 1, then restore GRBM_GFX_CNTL = 0
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,GC_CP_HQD_ACTIVE_OFF
    call ip_rd32
    mov ebx,eax
    mov r13d,edx
    GC_WR32_CHK GC_GRBM_GFX_CNTL_OFF, 0

    test r13d,r13d
    jnz .err
    test ebx,1
    jz .err

    ; 5. Initialize NV23_MEC_RING descriptor
    lea r15,[mec0_ring]
    mov rax,[dma_cpu]
    add rax,DMA_OFF_MEC_PQ
    mov [r15+MEC_RING_CPU],rax
    mov qword [r15+MEC_RING_GPU],GART_VA_MEC_PQ
    mov qword [r15+MEC_RING_RPTR_GPU],GART_VA_MEC_RPTR
    mov rax,[dma_cpu]
    add rax,DMA_OFF_MEC_WB + 0x40
    mov [r15+MEC_RING_WPTR_CPU],rax
    mov qword [r15+MEC_RING_WPTR_GPU],GART_VA_MEC_WPTR
    mov dword [r15+MEC_RING_DW_MASK],1023
    mov dword [r15+MEC_RING_DB_IDX],NV23_DB_MEC_RING0_IDX
    mov qword [r15+MEC_RING_WPTR_DW],0

    mov eax,r12d
    jmp .out
.err:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; poll_mec_fence(rdi = expected_u64) -> eax = 1 ok / 0 timeout
; ----------------------------------------------------------------------------
poll_mec_fence:
    push rbx
    push r12
    sub rsp,8
    mov r12,rdi
    mov rbx,[dma_cpu]
    add rbx,DMA_OFF_MEC_WB + 0x80
    mov ecx,2000
.loop:
    lfence
    cmp [rbx],r12
    je .ok
    push rcx
    sub rsp,8
    mov edi,500
    boot_call BS_STALL
    add rsp,8
    pop rcx
    dec ecx
    jnz .loop
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_engines_teardown: Deactivate MEC HQD, disable/halt SDMA0 (RMW), and
; disable NBIO doorbell aperture. Returns eax = 1 ok / 0 on any error.
; ----------------------------------------------------------------------------
nv23_engines_teardown:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 B -> 16-byte aligned
    mov ebx,1

    cmp byte [mec_up],0
    je .sdma_off
    GC_WR32 GC_GRBM_GFX_CNTL_OFF, (1 << GRBM_GFX_CNTL_ME_SHIFT)
    and ebx,eax
    GC_WR32 GC_CP_HQD_DEQUEUE_REQ_OFF, 1
    and ebx,eax
    mov r12d,100
.wait_deq:
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,GC_CP_HQD_ACTIVE_OFF
    call ip_rd32
    test edx,edx
    jnz .deq_err
    test eax,1
    jz .deq_done
    mov edi,100
    boot_call BS_STALL
    dec r12d
    jnz .wait_deq
.deq_err:
    xor ebx,ebx
.deq_done:
    GC_RMW32 GC_CP_HQD_PQ_DB_CTRL_OFF, CP_HQD_DB_ENABLE, 0
    and ebx,eax
    GC_WR32 GC_GRBM_GFX_CNTL_OFF, 0
    and ebx,eax
    GC_WR32 GC_CP_MEC_CNTL_OFF, (CP_MEC_CNTL_ME1_HALT | CP_MEC_CNTL_ME2_HALT)
    and ebx,eax
    mov byte [mec_up],0

.sdma_off:
    cmp byte [sdma_up],0
    je .aper_off
    GC_RMW32 GC_SDMA0_GFX_RB_CNTL_OFF, SDMA0_RB_ENABLE, 0
    and ebx,eax
    GC_RMW32 GC_SDMA0_GFX_DOORBELL_OFF, SDMA0_DOORBELL_ENABLE, 0
    and ebx,eax
    GC_RMW32 GC_SDMA0_F32_CNTL_OFF, SDMA0_F32_CNTL_HALT, SDMA0_F32_CNTL_HALT
    and ebx,eax
    mov byte [sdma_up],0

.aper_off:
    cmp byte [db_aper_up],0
    je .done
    mov edi,NV23_SLOT_NBIF
    mov esi,2
    mov edx,NBIO_RCC_DOORBELL_APER_EN_OFF
    mov ecx,NBIO_DOORBELL_APER_EN_BIT
    xor r8d,r8d
    call ip_rmw32
    and ebx,eax
    mov byte [db_aper_up],0

.done:
    mov eax,ebx
    add rsp,8
    pop r12
    pop rbx
    ret
