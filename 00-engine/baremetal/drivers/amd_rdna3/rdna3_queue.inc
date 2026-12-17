; ============================================================================
; drivers/amd_rdna3/rdna3_queue.inc - MEC HQD compute queue + AQL submission
;
; WHAT THIS IS AND WHAT IT IS NOT.  In mainline Linux a gfx11 *user* queue is
; added through adev->mes.funcs->add_hw_queue (kfd_device_queue_manager.c:274),
; so MES owns the queue's lifecycle.  The CP_HQD_* registers themselves are
; still programmed directly, though: gfx_v11_0_kiq_init_register()
; (gfx_v11_0.c:4544-4645) does it for the kernel IB queue and hqd_load_v11()
; (amdgpu_amdkfd_gfx_v11.c:165-262) does it for every KFD queue after MES has
; reserved the slot.  This file writes that same register sequence directly,
; which is the path amdgpu still uses.  It does not talk to MES, and it has
; never been run on real RDNA3 silicon.
;
; Field values come from gfx_v11_0_compute_mqd_init() (gfx_v11_0.c:4399-4533)
; and kfd_mqd_manager_v11.c init_mqd()/update_mqd(), because an AQL queue needs
; the slot-based-WPTR bits the IB-based KIQ queue does not.
;
; THE THREE THINGS THAT WEDGE THE QUEUE IF GOT WRONG:
;
;   1. CP_HQD_PQ_RPTR_REPORT_ADDR and CP_HQD_PQ_WPTR_POLL_ADDR must name
;      *mapped* memory.  Once CP_HQD_ACTIVE is set the MEC writes RPTR there;
;      a zero address is outside the aperture and raises an immediate UTCL2
;      page fault.  Both point inside the block allocated below.
;   2. The HQD block is written under a GRBM window.  soc21_grbm_select()
;      builds GRBM_GFX_CNTL *from zero* (soc21.c) - it is not a read-modify-
;      write - and hqd_load_v11() tags RLC_CP_SCHEDULERS.scheduler1 for VMID 0
;      before the block write.  release_queue() clears the window again.
;   3. NBIO has to accept the doorbell at all:
;      nbio_v7_7_enable_doorbell_aperture() sets
;      RCC_DEV0_EPF0_0_RCC_DOORBELL_APER_EN.BIF_DOORBELL_APER_EN, and GC routes
;      a BAR2 offset to MEC only inside [CP_MEC_DOORBELL_RANGE_LOWER .. UPPER].
;      nbio_v7_7_funcs has no gc_doorbell_init, so the S2A_DOORBELL_ENTRY_*
;      writes some bring-up notes list do not apply to this IP version.
;
; Two things those notes ask for are deliberately NOT done here:
;
;   * COMPUTE_STATIC_THREAD_MGMT_SE0..SE3 are MQD *fields* on gfx11
;     (mqd->compute_static_thread_mgmt_se0..se7 = 0xffffffff, and that is
;     exactly how they are set below).  gfx_v11_0.c never writes them as MMIO
;     registers; only gfx_v9_4_2 / gfx_v9_4_3 have them in a register-init
;     table.
;   * SH_MEM_BASES is written only for VMIDs != 0 (gfx_v11_0.c:2281-2287) and
;     this driver uses VMID 0, so only SH_MEM_CONFIG is written - and that
;     already happens in rd_gfxhub_identity().
; ============================================================================

; One 2 MiB block, carved below.  Every sub-buffer is 4 KiB apart so a single
; driver_alloc covers the queue and no sub-buffer shares a page with another.
QUEUE_OFF_MQD         equ 0x0000    ; v11_compute_mqd image
QUEUE_OFF_WB          equ 0x1000    ; RPTR report + WPTR poll scratch
QUEUE_OFF_EOP         equ 0x2000    ; EOP / HPD buffer, GFX11_MEC_HPD_SIZE
QUEUE_OFF_RING        equ 0x3000    ; RING_BYTES of AQL packets
QUEUE_OFF_PROG        equ 0x4000    ; kernel descriptor + ISA
QUEUE_OFF_CBUF        equ 0x5000    ; kernarg segment (cbuf0)
QUEUE_BLK_SIZE        equ 0x6000

; ----------------------------------------------------------------------------
; rd_cpu_of(rdi = GPU VA) -> rax = CPU pointer into the BAR0 aperture, or 0 if
; the VA is outside the VRAM window.
;
; A VRAM buffer's GPU VA is rd_vram_start + vram_offset (amdgpu_bo_gpu_offset_
; no_check() == (resource->start << PAGE_SHIFT) + amdgpu_ttm_domain_start(), and
; that domain start is gmc.vram_start, amdgpu_ttm.c:729), and the CPU reaches
; the same bytes at rd_vram + vram_offset (amdgpu_device_aper_access).
; ----------------------------------------------------------------------------
rd_cpu_of:
    mov rax,[rd_vram_start]
    test rax,rax
    jz .zero
    cmp rdi,rax
    jb .zero
    sub rdi,rax
    mov rax,[rd_vram_visible]
    test rax,rax
    jz .zero
    cmp rdi,rax
    jae .zero
    mov rax,[rd_vram]
    test rax,rax
    jz .zero
    add rax,rdi
    ret
.zero:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; rd_vram_off(rdi = GPU VA) -> rax = offset into the VRAM aperture, or -1 if the
; VA is outside it.  -1 rather than 0 because offset 0 is a legitimate value:
; the first driver_alloc hands out rd_vram_start itself.
; ----------------------------------------------------------------------------
rd_vram_off:
    mov rax,[rd_vram_start]
    test rax,rax
    jz .zero
    cmp rdi,rax
    jb .zero
    sub rdi,rax
    mov rax,[rd_vram_visible]
    test rax,rax
    jz .zero
    cmp rdi,rax
    jae .zero
    mov rax,rdi
    ret
.zero:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; rd_mqd_build(rdi = mqd_gpu_va, rsi = ring_gpu_va, rdx = wb_gpu_va,
;              rcx = eop_gpu_va)
;
; Fills the CPU-side v11_compute_mqd image at [rd_mqd_img].  hqd_load_v11()
; reads exactly that image back out of memory when it writes the HQD, so this
; is the single place every HQD field is decided.
; ----------------------------------------------------------------------------
rd_mqd_build:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                             ; mqd_gpu_va
    mov r13,rsi                             ; ring_gpu_va
    mov r14,rdx                             ; wb_gpu_va
    ; rcx = eop_gpu_va, used at the end. REP STOSD below counts in ecx, so it
    ; has to be saved: without this the EOP base came out of a zeroed rcx and
    ; the HQD got a null EOP buffer.
    push rcx

    ; Zero the whole image first: the HQD block write covers dwords 128..183
    ; and every gap in that span has to be 0, not stale memory.
    mov rdi,rd_mqd_img
    mov ecx,MQD_IMG_DWORDS
    xor eax,eax
    rep stosd

    mov dword [rd_mqd_img + MQD_DW_HEADER*4],MQD_HEADER_VALUE
    mov dword [rd_mqd_img + MQD_DW_PIPELINESTAT_ENABLE*4],1
    mov ebx,MQD_DW_SE0
.se_loop:
    mov dword [rd_mqd_img + rbx*4],MQD_SE_ALL
    inc ebx
    cmp ebx,MQD_DW_MISC_RESERVED
    jb .se_loop
    mov dword [rd_mqd_img + MQD_DW_MISC_RESERVED*4],MQD_MISC_RESERVED

    ; --- the HQD block proper, dwords 128..183 ----------------------------
    ; CP_MQD_BASE_ADDR takes `addr & 0xfffffffc` (gfx_v11_0_compute_mqd_init),
    ; not addr >> 2: the field's __SHIFT 2 says its LSB is bit 2, so the
    ; address is written in place with its low two bits required to be zero.
    mov rax,r12
    and rax,MQD_ADDR_ALIGN_4
    mov dword [rd_mqd_img + MQD_DW_MQD_BASE_LO*4],eax
    shr rax,32
    mov dword [rd_mqd_img + MQD_DW_MQD_BASE_HI*4],eax

    ; Everything the C code leaves at 0, written explicitly so the block can
    ; never carry a stale value into a register gap.
    xor eax,eax
    mov dword [rd_mqd_img + MQD_DW_HQD_ACTIVE*4],eax    ; ACTIVE comes last
    mov dword [rd_mqd_img + MQD_DW_VMID*4],eax
    mov dword [rd_mqd_img + MQD_DW_PQ_RPTR*4],eax       ; PQ_RPTR_DEFAULT
    mov dword [rd_mqd_img + MQD_DW_RESERVED_144*4],eax
    mov dword [rd_mqd_img + MQD_DW_IB_BASE_LO*4],eax
    mov dword [rd_mqd_img + MQD_DW_IB_BASE_HI*4],eax
    mov dword [rd_mqd_img + MQD_DW_IB_RPTR*4],eax
    mov dword [rd_mqd_img + MQD_DW_IQ_TIMER*4],eax
    mov dword [rd_mqd_img + MQD_DW_IQ_RPTR*4],eax
    mov dword [rd_mqd_img + MQD_DW_DEQUEUE_REQUEST*4],eax
    mov dword [rd_mqd_img + MQD_DW_PQ_WPTR_LO*4],eax
    mov dword [rd_mqd_img + MQD_DW_PQ_WPTR_HI*4],eax

    mov dword [rd_mqd_img + MQD_DW_PERSISTENT_STATE*4],HQD_PERSISTENT_STATE_AQL
    mov dword [rd_mqd_img + MQD_DW_PIPE_PRIORITY*4],MQD_PIPE_QUEUE_PRIORITY
    mov dword [rd_mqd_img + MQD_DW_QUEUE_PRIORITY*4],MQD_PIPE_QUEUE_PRIORITY
    mov dword [rd_mqd_img + MQD_DW_QUANTUM*4],HQD_QUANTUM_AQL
    mov dword [rd_mqd_img + MQD_DW_IB_CONTROL*4],HQD_IB_CONTROL_AQL
    mov dword [rd_mqd_img + MQD_DW_HQ_STATUS0*4],HQD_HQ_STATUS0_AQL
    mov dword [rd_mqd_img + MQD_DW_MQD_CONTROL*4],HQD_MQD_CONTROL_AQL
    mov dword [rd_mqd_img + MQD_DW_EOP_CONTROL*4],HQD_EOP_CONTROL_AQL
    mov dword [rd_mqd_img + MQD_DW_AQL_CONTROL*4],1     ; CONTROL0 = AQL mode
    mov dword [rd_mqd_img + MQD_DW_PQ_CONTROL*4],HQD_PQ_CONTROL_AQL
    mov dword [rd_mqd_img + MQD_DW_PQ_DOORBELL_CONTROL*4],HQD_DOORBELL_CONTROL_AQL

    ; --- CP_HQD_PQ_BASE: the ring, in 256-byte units ----------------------
    mov rax,r13
    shr rax,8                               ; hqd_gpu_addr >> 8, field shift 0
    mov dword [rd_mqd_img + MQD_DW_PQ_BASE_LO*4],eax
    shr rax,32
    mov dword [rd_mqd_img + MQD_DW_PQ_BASE_HI*4],eax

    ; --- writeback scratch: both masked, both hi clamped to 16 bits -------
    mov rax,r14
    and rax,MQD_ADDR_ALIGN_4
    mov dword [rd_mqd_img + MQD_DW_RPTR_REPORT_LO*4],eax
    mov rax,r14
    shr rax,32
    and eax,0xFFFF
    mov dword [rd_mqd_img + MQD_DW_RPTR_REPORT_HI*4],eax

    lea rax,[r14+QUEUE_WB_WPTR]
    and rax,MQD_ADDR_ALIGN_4
    mov dword [rd_mqd_img + MQD_DW_WPTR_POLL_LO*4],eax
    lea rax,[r14+QUEUE_WB_WPTR]
    shr rax,32
    and eax,0xFFFF
    mov dword [rd_mqd_img + MQD_DW_WPTR_POLL_HI*4],eax

    ; --- EOP buffer, in 256-byte units ------------------------------------
    pop rcx                                 ; eop_gpu_va, intact again
    mov rax,rcx
    shr rax,8
    mov dword [rd_mqd_img + MQD_DW_EOP_BASE_LO*4],eax
    shr rax,32
    mov dword [rd_mqd_img + MQD_DW_EOP_BASE_HI*4],eax

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_queue_init() -> eax = 1 live / 0 failed
; ----------------------------------------------------------------------------
rd_queue_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    cmp byte [rd_gpuvm_ready],0
    je .fail
    mov rax,[rd_vram_start]
    test rax,rax
    jz .fail

    ; --- one block, carved below ------------------------------------------
    ; Every sub-buffer is 4 KiB apart, so no two of them share a page and the
    ; MEC's RPTR writeback can never land on ring or MQD bytes.
    mov edi,QUEUE_BLK_SIZE
    mov esi,2                                 ; flags bit 1 = CPU+GPU coherent
    call driver_alloc
    test rax,rax
    jz .fail

    lea r12,[rax+QUEUE_OFF_MQD]
    mov [rd_mqd_va],r12
    lea r12,[rax+QUEUE_OFF_WB]
    mov [rd_wb_va],r12
    lea r12,[rax+QUEUE_OFF_EOP]
    mov [rd_eop_va],r12
    lea r12,[rax+QUEUE_OFF_RING]
    mov [rd_ring_va],r12
    lea r12,[rax+QUEUE_OFF_PROG]
    mov [rd_prog_va],r12
    lea r12,[rax+QUEUE_OFF_CBUF]
    mov [rd_cbuf_va],r12

    ; CPU side of every sub-buffer, all of which must resolve.
    mov rdi,[rd_mqd_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_mqd_cpu],rax
    mov rdi,[rd_wb_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_wb_cpu],rax
    mov rdi,[rd_eop_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_eop_cpu],rax
    mov rdi,[rd_ring_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_ring_cpu],rax
    mov rdi,[rd_prog_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_prog_cpu],rax
    mov rdi,[rd_cbuf_va]
    call rd_cpu_of
    test rax,rax
    jz .fail
    mov [rd_cbuf_cpu],rax

    ; --- zero the writeback scratch, the EOP buffer and cbuf0 -------------
    ; These are written straight through the BAR0 aperture, which is exactly
    ; what rd_vram_write does (memcpy_toio then mb() then flush_hdp), so one
    ; flush at the end of the group covers all three.
    mov rdi,[rd_wb_cpu]
    mov ecx,QUEUE_WB_SIZE / 8
    xor eax,eax
    rep stosq
    mov rdi,[rd_eop_cpu]
    mov ecx,GFX11_MEC_HPD_SIZE / 8
    xor eax,eax
    rep stosq
    mov rdi,[rd_cbuf_cpu]
    mov ecx,0x100 / 8
    xor eax,eax
    rep stosq

    ; --- prefill the ring with INVALID packets ----------------------------
    ; A zero header is a VENDOR_SPECIFIC packet to the CP, which is how a
    ; fresh queue gets wedged; this is what ROCr and the project's own
    ; kernels/gfx1032/kfd.asm:440-446 do.  The invalid header has to be the
    ; first dword of every 64-byte slot, so the store is 64-byte strided.
    mov rdi,[rd_ring_cpu]
    mov ecx,RING_BYTES / AQL_PACKET_BYTES
.ring_init:
    mov dword [rdi],AQL_TYPE_INVALID
    add rdi,AQL_PACKET_BYTES
    dec ecx
    jnz .ring_init

    ; --- CPU-side write_dispatch_id, in packets ---------------------------
    mov qword [rd_wptr_dwords],0
    mov rdi,[rd_wb_cpu]
    mov qword [rdi+QUEUE_WB_WPTR],0
    call rd_hdp_flush

    ; --- NBIO: let BAR2 doorbell writes reach the internal bus ------------
    RRMW R_RCC_DEV0_EPF0_0_RCC_DOORBELL_APER_EN,~(1 << F_RCC_DOORBELL_APER_EN), \
         (1 << F_RCC_DOORBELL_APER_EN)

    ; --- MEC: take ME1 out of halt (gfx_v11_0_cp_compute_enable) ----------
    RRMW R_CP_MEC_CNTL, \
         ~((1 << F_CP_MEC_CNTL_MEC_ME1_HALT) | (1 << F_CP_MEC_CNTL_MEC_ME2_HALT)),0

    ; --- WPTR polling off: this queue is doorbell driven ------------------
    RRMW R_CP_PQ_WPTR_POLL_CNTL,~(1 << F_CP_PQ_WPTR_POLL_CNTL_EN),0

    ; --- GC MEC doorbell range (gfx_v11_0_cp_set_doorbell_range) ----------
    mov ecx,DOORBELL_RANGE_LOWER_VAL
    RSTORE R_CP_MEC_DOORBELL_RANGE_LOWER,ecx
    mov ecx,DOORBELL_RANGE_UPPER_VAL
    RSTORE R_CP_MEC_DOORBELL_RANGE_UPPER,ecx

    ; --- build the MQD image and put it in VRAM ---------------------------
    mov rdi,[rd_mqd_va]
    mov rsi,[rd_ring_va]
    mov rdx,[rd_wb_va]
    mov rcx,[rd_eop_va]
    call rd_mqd_build

    mov rdi,[rd_mqd_va]
    call rd_vram_off
    cmp rax,-1
    je .fail
    mov rbx,rax
    mov rdi,rbx
    mov rsi,rd_mqd_img
    mov edx,MQD_IMG_DWORDS * 4
    call rd_vram_write

    ; --- acquire_queue(): soc21_grbm_select(me=1, pipe=0, queue=0, vmid=0) -
    ; lock_srbm() derives mec = pipe_id / num_pipe_per_mec + 1 and
    ; pipe = pipe_id % num_pipe_per_mec, so pipe_id 0 is ME1 pipe 0.
    mov ecx,(0 << F_GRBM_GFX_CNTL_PIPEID) | (1 << F_GRBM_GFX_CNTL_MEID) | \
            (0 << F_GRBM_GFX_CNTL_VMID) | (0 << F_GRBM_GFX_CNTL_QUEUEID)
    RSTORE R_GRBM_GFX_CNTL,ecx

    ; --- hqd_load_v11: VMID 0 means tag RLC_CP_SCHEDULERS.scheduler1 ------
    RRMW R_RLC_CP_SCHEDULERS,~0x0000FF00, \
         (((1 << 5) | (0 << 3) | 0 | 0x80) << 8)

    ; --- the contiguous HQD block, CP_MQD_BASE_ADDR .. CP_HQD_PQ_WPTR_HI --
    ; for (reg = hqd_base; reg <= CP_HQD_PQ_WPTR_HI; reg++)
    ;     WREG32(reg, mqd_hqd[reg - hqd_base]);
    ; mqd_hqd = &mqd->cp_mqd_base_addr_lo, i.e. dword 128, and the register
    ; span 0x1fa9..0x1fe0 is the same 56 dwords.
    xor ebx,ebx
.hqd_block:
    mov ecx,[rd_mqd_img + (MQD_DW_MQD_BASE_LO + rbx)*4]
    mov edi,R_CP_MQD_BASE_ADDR_I
    add edi,ebx
    mov esi,R_CP_MQD_BASE_ADDR_B
    mov edx,R_CP_MQD_BASE_ADDR_P
    call rd_reg_write
    inc ebx
    cmp ebx,MQD_HQD_BLOCK_DWORDS
    jb .hqd_block

    ; --- activate the doorbell logic before any WPTR write ----------------
    mov ecx,HQD_DOORBELL_CONTROL_AQL
    RSTORE R_CP_HQD_PQ_DOORBELL_CONTROL,ecx

    ; --- guessed WPTR: rptr 0 and wptr_lo 0 give 0, which is where a fresh
    ;     queue starts fetching.  CP_PQ_WPTR_POLL_CNTL1 still gets the queue
    ;     mask, as hqd_load_v11 does.
    xor ecx,ecx
    RSTORE R_CP_HQD_PQ_WPTR_LO,ecx
    RSTORE R_CP_HQD_PQ_WPTR_HI,ecx
    mov ecx,CP_PQ_WPTR_POLL_CNTL1_QUEUE0      ; get_queue_mask(pipe 0, queue 0)
    RSTORE R_CP_PQ_WPTR_POLL_CNTL1,ecx

    ; --- start the EOP fetcher, then bring the queue up -------------------
    mov ecx,(1 << F_HQD_EOP_RPTR_INIT_FETCHER)
    RSTORE R_CP_HQD_EOP_RPTR,ecx
    mov ecx,1                                 ; CP_HQD_ACTIVE__ACTIVE
    RSTORE R_CP_HQD_ACTIVE,ecx

    ; --- release_queue(): clear the GRBM window ---------------------------
    xor ecx,ecx
    RSTORE R_GRBM_GFX_CNTL,ecx

    ; --- global doorbell enable (gfx_v11_0_kiq_init_register tail) --------
    RRMW R_CP_PQ_STATUS,~(1 << F_CP_PQ_STATUS_DOORBELL_ENABLE), \
         (1 << F_CP_PQ_STATUS_DOORBELL_ENABLE)

    mov byte [rd_queue_ready],1
    mov eax,1
    jmp .out

.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_queue_submit() -> eax = 1 rung / 0 no queue
;
; Publishes write_dispatch_id and rings the doorbell with the index of the
; LAST packet enqueued, which is what kernels/gfx1032/kfd.asm:818-830 does on
; gfx10.3 and what the slot-based-WPTR mode on gfx11 expects.  The order is
; store wptr -> mfence -> doorbell.
; ----------------------------------------------------------------------------
rd_queue_submit:
    cmp byte [rd_queue_ready],0
    je .fail
    mov r12,[rd_wptr_dwords]
    test r12,r12
    jz .fail

    ; Mirror the pointer into the writeback scratch so the CPU can read RPTR
    ; back and so WPTR_POLL_ADDR sees a value if the poll path is ever on.
    mov r13,[rd_wb_cpu]
    test r13,r13
    jz .fail
    mov qword [r13+QUEUE_WB_WPTR],r12
    mfence

    mov rdi,QUEUE0_DOORBELL_BYTE              ; byte offset into BAR2
    lea rsi,[r12-1]                           ; last packet index
    call rd_doorbell_write
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; rd_aql_slot(rdi = packet index) -> rax = CPU address of that ring slot, or 0.
;
; Same wrap arithmetic as kfd.asm: slot = ((index & (RING_BYTES/64 - 1)) << 6)
; + ring.
; ----------------------------------------------------------------------------
rd_aql_slot:
    mov rax,[rd_ring_cpu]
    test rax,rax
    jz .fail
    mov ecx,RING_BYTES / AQL_PACKET_BYTES
    dec ecx
    and rdi,rcx
    shl rdi,6
    add rax,rdi
    ret
.fail:
    xor eax,eax
    ret
