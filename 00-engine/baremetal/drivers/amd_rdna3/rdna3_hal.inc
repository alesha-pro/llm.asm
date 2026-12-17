; ============================================================================
; drivers/amd_rdna3/rdna3_hal.inc - AMD RDNA 3 (gfx1100) HAL implementation
;
; Implements the 8 functions of hal/gpu_ops.inc + drivers/template/driver.inc.
; Bring-up order for this driver is:
;
;   1. probe + VRAM sizing + allocator        (rdna3_probe.inc)
;   2. GPUVM / VMID 0 aperture                (rdna3_gmc.inc)
;   3. MEC HQD compute queue + doorbell       (rdna3_queue.inc)
;   4. AQL kernel dispatch                    (this file + rdna3_smoke.inc)
;   5. PSP / SMU firmware load                (TODO: needs mp_13_0_0 impl)
;   6. SDMA copy                              (TODO: needs sdma_v7_0 impl)
;
; Steps 1-4 are implemented.  Steps 5-6 return the documented failure value
; rather than touching a register whose offset has not been verified against
; the shipped gfx1100 headers; see rdna3_regs.inc for what *is* verified.
;
; THE ADDRESS CONTRACT.  driver_alloc hands out GPU virtual addresses, and a
; VRAM buffer's GPU VA is rd_vram_start + vram_offset, not the bare offset:
; amdgpu_bo_gpu_offset_no_check() is
;     (resource->start << PAGE_SHIFT) + amdgpu_ttm_domain_start(...)
; with amdgpu_ttm_domain_start(TTM_PL_VRAM) == gmc.vram_start (amdgpu_ttm.c:729)
; and vram_start = mmhub.get_fb_location() (gmc_v11_0_vram_gtt_location reads
; the *mmhub* FB location).  rd_gfxhub_identity / rd_mmhub_identity program
; VMID 0 as the depth-0 system-aperture domain, so a VA inside
; [rd_vram_start .. rd_vram_end] passes through as the MC address unchanged.
; driver_dma_copy subtracts rd_vram_start back out to reach the BAR0 aperture.
; ============================================================================

; ----------------------------------------------------------------------------
; driver_init_hw() -> eax = 1 ok / 0 fail
;
; Publishes the allocator contract.  rdna3_probe already sized VRAM and wrote
; m1_usable_fb / m2_vram_base / m2_vram_cur / m2_vram_limit, so init_hw only
; has to confirm the GPU was found and the size is sane.
; ----------------------------------------------------------------------------
driver_init_hw:
    mov rax,[rd_mmio]
    test rax,rax
    jz .fail
    mov rax,[rd_vram_visible]
    test rax,rax
    jz .fail
    mov rax,[rd_vram_start]
    test rax,rax
    jz .fail                        ; FB_LOCATION_BASE unprogrammed: no aperture
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_alloc(rdi = size_bytes, rsi = flags) -> rax = GPU VA (0 on failure)
;   bit 1 of flags = CPU+GPU coherent / identity-mapped
;
; Bump allocator over [m2_vram_base, m2_vram_limit), which rdna3_probe
; publishes as GPU virtual addresses.  All allocations are 2 MiB aligned so a
; single large page can back them, and every returned VA is inside the VMID 0
; system aperture, so it is CPU-readable through BAR0 with no page tables.
; ----------------------------------------------------------------------------
driver_alloc:
    push rbx
    mov rax,rdi
    test rax,rax
    jz .fail
    add rax,0x1fffff
    and rax,-0x200000               ; round up to 2 MiB
    mov rbx,[m2_vram_cur]
    mov rdx,rbx
    add rdx,rax
    jc .fail
    cmp rdx,[m2_vram_limit]
    ja .fail
    mov [m2_vram_cur],rdx
    mov rax,rbx
    pop rbx
    ret
.fail:
    xor eax,eax
    pop rbx
    ret

; ----------------------------------------------------------------------------
; driver_dma_copy(rdi = dst_gpu_va, rsi = src_gpu_va, rdx = size_bytes) -> eax
;
; CPU-side copy through the BAR0 aperture, which is what
; amdgpu_device_aper_access() does: memcpy_toio, mb(), flush_hdp.  SDMA v7_0
; has no shipped header set on this machine, so the DMA engine itself is not
; used; the copy is correct, just not offloaded.
;
; dst must be a GPU VA inside the VRAM window.  src is resolved as a GPU VA
; first (so a GPU-to-GPU copy reads through the aperture) and falls back to
; being a plain host pointer, which is what a host-to-VRAM upload needs.
; ----------------------------------------------------------------------------
driver_dma_copy:
    test rdx,rdx
    jz .fail0
    push rbx
    push r12
    push r13
    mov r12,rsi                             ; src, unresolved
    mov r13,rdx                             ; size
    call rd_vram_off                        ; rdi = dst gpu va
    cmp rax,-1
    je .fail_pop
    mov rbx,rax                             ; dst vram offset

    mov rdi,r12
    call rd_cpu_of
    test rax,rax
    jnz .src_resolved
    mov rax,r12                             ; not a GPU VA: host pointer
.src_resolved:
    mov rdi,rbx
    mov rsi,rax
    mov rdx,r13
    call rd_vram_write
    test rax,rax
    jz .fail_pop
    mov eax,1
    jmp .out
.fail_pop:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret
.fail0:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_submit_compute(rdi = aql_packet_cpu, rsi = num_dwords)
;
; The "command buffer" for an AQL queue *is* the dispatch packet, so this
; enqueues the 64-byte packet the caller filled in with driver_fill_launch into
; the next ring slot and rings the MEC doorbell.
;
; The header dword is copied LAST, which is what preserves the publish-last
; invariant: the CP polls each slot's header, so a half-written slot must never
; look valid.  The doorbell then carries wptr - 1, the index of the last packet
; enqueued, exactly as kernels/gfx1032/kfd.asm:818-830 does on gfx10.3.
; ----------------------------------------------------------------------------
driver_submit_compute:
    cmp byte [rd_queue_ready],0
    je .fail
    cmp esi,AQL_PACKET_DWORDS
    jb .fail
    ; Validate the ring and the writeback before anything is published. Checking
    ; rd_wb_cpu only after the copy would leave the packet in the slot and
    ; rd_wptr_dwords advanced with no writeback and no doorbell, so the CP and the
    ; driver would disagree about the ring from here on and the next submit would
    ; skip a slot.
    mov rax,[rd_ring_cpu]
    test rax,rax
    jz .fail
    mov rax,[rd_wb_cpu]
    test rax,rax
    jz .fail
    push rbx
    push r12
    push r13
    mov r12,rdi                             ; source packet

    ; Slot address = ((index & (slots - 1)) << 6) + ring.
    mov rbx,[rd_wptr_dwords]
    mov r13,rbx
    and r13,RING_BYTES / AQL_PACKET_BYTES - 1
    shl r13,6
    add r13,[rd_ring_cpu]

    ; dwords 1..15 first, header last.
    mov rsi,r12
    add rsi,4
    mov rdi,r13
    add rdi,4
    mov ecx,AQL_PACKET_DWORDS - 1
    rep movsd
    mov eax,[r12]
    mov [r13],eax
    sfence

    inc rbx
    mov [rd_wptr_dwords],rbx
    mov r13,[rd_wb_cpu]                     ; validated non-null above
    mov [r13+QUEUE_WB_WPTR],rbx
    mfence

    mov rdi,QUEUE0_DOORBELL_BYTE
    lea rsi,[rbx-1]
    call rd_doorbell_write
    mov eax,1
.out:
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_wait_u64(rdi = sem_cpu_ptr, rsi = target_val) -> eax = 1 ok / 0 timeout
; ----------------------------------------------------------------------------
driver_wait_u64:
    mov ecx,0x0fffffff
.spin:
    cmp qword [rdi],rsi
    jae .ok
    loop .spin
    xor eax,eax
    ret
.ok:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; driver_fill_launch(rdi = aql_desc, rsi = prog_va, rdx = prog_sz,
;                    rcx = cbuf0_va, r8d = num_regs, r9d = shmem, r10 = cbuf0_cpu)
;
; Fills a 64-byte AQL kernel-dispatch packet.  Layout derived by compiling the
; real HSA header (hsa_kernel_dispatch_packet_t) with -DHSA_LARGE_MODEL, which
; is what every AMDGPU producer defines; with it there is no reserved1 hole and
; sizeof is exactly 64.  The same offsets are what this project already uses on
; gfx10.3 in kernels/gfx1032/kfd_consts.inc.
;
; Field mapping from the vendor-neutral contract:
;   prog_va   -> kernel_object      (CP reads the 64-byte kernel descriptor
;                                    here; see AMD_KD in kernels/gfx1100/rdna3.inc)
;   cbuf0_va  -> kernarg_address    (AMD has no constant buffer; the kernarg
;                                    segment *is* cbuf0)
;   shmem     -> group_segment_size (LDS bytes per workgroup)
;   num_regs  -> unused here: the kernarg size lives in the kernel descriptor at
;                +0x08, which AMD_KD emits, not in the packet.
;   cbuf0_cpu -> unused here: it is the CPU-side alias of kernarg_address, and
;                the caller already has it from driver_alloc + rd_cpu_of.
;
; The grid is one workgroup of one Wave32 wave, because the contract carries no
; grid size.  A caller that needs a real grid patches AQL_OFF_GRID_X before
; calling driver_submit_compute, which is what rd_smoke_run() does.
;
; The header dword is written last, in a single 32-bit store together with
; setup, so the slot can never be seen half-built.
; ----------------------------------------------------------------------------
driver_fill_launch:
    test rdi,rdi
    jz .fail
    push rbx
    mov rbx,rdi

    ; Zero the slot, then fill it.  reserved0 / reserved2 must be 0.
    ; REP STOSQ counts in ecx, which is where cbuf0_va arrived, so save it
    ; across the loop; storing rcx afterwards wrote a null kernarg_address.
    push rcx
    xor eax,eax
    mov ecx,AQL_PACKET_BYTES / 8
    mov rdi,rbx
    rep stosq
    pop rcx                                 ; cbuf0_va, intact again

    mov word [rbx + AQL_OFF_WG_X],32        ; Wave32
    mov word [rbx + AQL_OFF_WG_Y],1
    mov word [rbx + AQL_OFF_WG_Z],1
    mov word [rbx + AQL_OFF_RESV0],0
    mov dword [rbx + AQL_OFF_GRID_X],32
    mov dword [rbx + AQL_OFF_GRID_Y],1
    mov dword [rbx + AQL_OFF_GRID_Z],1
    mov dword [rbx + AQL_OFF_PRIVATE_SEG],0
    mov [rbx + AQL_OFF_GROUP_SEG],r9d
    mov [rbx + AQL_OFF_KERNEL_OBJECT],rsi
    mov [rbx + AQL_OFF_KERNARG_ADDRESS],rcx
    mov qword [rbx + AQL_OFF_RESV2],0
    mov qword [rbx + AQL_OFF_COMPLETION_SIGNAL],0
    sfence
    mov eax,AQL_DISPATCH_HDR | AQL_SETUP_1D
    mov [rbx + AQL_OFF_HEADER],eax          ; publish
    mov eax,1
    pop rbx
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_query_telemetry(rdi = flags) -> updates [hud_temp_c], [hud_pstate_num]
;
; Reads the IMU telemetry temperature register, whose offset and field are both
; verified against the shipped gfx1100 headers, and reports CP busy/idle from
; GRBM_STATUS as the HUD's activity indicator.
;
; The power-state *index* needs the SMU 13.0.0 GetMetricsTable mailbox, whose
; implementation header is unavailable here, so no index is claimed.
; ----------------------------------------------------------------------------
driver_query_telemetry:
    mov rax,[rd_mmio]
    test rax,rax
    jz .done
    RLOAD R_GFX_IMU_TELEMETRY_TEMPERATURE
    and eax,M_IMU_TELEMETRY_TEMPERATURE
    mov [hud_temp_c],eax
    RLOAD R_GRBM_STATUS
    shr eax,F_GRBM_STATUS_CP_BUSY
    and eax,1
    mov [hud_pstate_num],eax
.done:
    ret

; ----------------------------------------------------------------------------
; rd_selftest() -> eax = 1 every check passed / 0 something failed
;
; console.inc's `selftest` prints GPU_SELFTEST, which for this target reads
; "RDNA3 VRAM sizing / allocator selftest PASS". That claim is only honest if
; those two things were actually exercised, so this is the check behind it.
;
; Both are pure software checks over what rdna3_probe published, which is what
; makes them runnable without touching the queue or the smoke kernel:
;
;   VRAM sizing  - the gmc_v11_0_mc_init + amdgpu_gmc_vram_location invariants:
;                  a non-zero size, visible clamped against both mc_vram_size and
;                  the BAR0 aperture, vram_end == vram_start + size - 1, and both
;                  FB addresses 16 MiB aligned because they are counted in 16 MiB
;                  units. The second is the one that catches a 32-bit shift: a
;                  `shl eax,24` of a 24-bit FB_LOCATION_BASE truncates to 0 and
;                  leaves vram_start with the low 24 bits clear only by accident.
;
;   allocator    - driver_alloc's published contract (m2_vram_base ==
;                  rd_vram_start, m2_vram_limit == base + visible, cur inside) and
;                  then its actual behaviour: a 2 MiB allocation comes back 2 MiB
;                  aligned and inside the window and advances the bump pointer by
;                  exactly 2 MiB, and an over-large allocation is refused without
;                  moving the bump pointer. The pointer is restored afterwards, so
;                  the block is not really taken and the HQD ring keeps its home.
;
; With no gfx1100 VRAM sized there is nothing to check, and reporting PASS for
; checks that never ran is exactly what this function exists to prevent, so that
; case returns 0.
; ----------------------------------------------------------------------------
rd_selftest:
    push rbx
    push r12
    mov rax,[rd_vram_visible]
    test rax,rax
    jz .fail                        ; probe found no gfx1100: nothing was sized
    mov rax,[rd_vram_size]
    test rax,rax
    jz .fail
    ; visible = min(mc_vram_size, aper_size), so it cannot exceed either.
    mov rdx,[rd_vram_size]
    mov rax,[rd_vram_visible]
    cmp rax,rdx
    ja .fail
    mov rdx,[rd_vram_len]
    test rdx,rdx
    jz .sized_ok                    ; no BAR0 length recorded: nothing to clamp to
    cmp rax,rdx
    ja .fail
.sized_ok:
    ; vram_end = vram_start + mc_vram_size - 1
    mov rcx,[rd_vram_start]
    mov rdx,[rd_vram_size]
    lea rdx,[rcx+rdx-1]
    cmp rdx,[rd_vram_end]
    jne .fail
    ; FB_LOCATION_BASE and FB_OFFSET are both counted in 16 MiB units, so the
    ; byte addresses they produce have the low 24 bits clear.
    test rcx,0xffffff
    jnz .fail
    mov rcx,[rd_vram_mc_off]
    test rcx,0xffffff
    jnz .fail

    ; --- allocator contract ------------------------------------------------
    mov rax,[rd_vram_start]
    cmp rax,[m2_vram_base]
    jne .fail
    mov rdx,[rd_vram_visible]
    add rax,rdx
    cmp rax,[m2_vram_limit]
    jne .fail
    mov rcx,[m1_usable_fb]
    mov rdx,[rd_vram_visible]
    cmp rcx,rdx
    jne .fail
    mov rax,[m2_vram_cur]
    mov rcx,[m2_vram_base]
    cmp rax,rcx
    jb .fail
    cmp rax,[m2_vram_limit]
    ja .fail

    ; --- driver_alloc behaviour --------------------------------------------
    ; Save the bump pointer so the probe can be re-run and the ring keeps its
    ; block: this exercises the allocator, it does not consume VRAM.
    mov r12,[m2_vram_cur]
    mov rdi,0x200000                        ; exactly 2 MiB
    xor esi,esi
    call driver_alloc
    test rax,rax
    jz .fail
    test rax,0x1fffff
    jnz .fail                             ; not 2 MiB aligned
    cmp rax,[m2_vram_base]
    jb .fail
    cmp rax,[m2_vram_limit]
    jae .fail                             ; outside the window
    mov rbx,[m2_vram_cur]
    sub rbx,r12
    cmp rbx,0x200000
    jne .fail                             ; bump moved by the wrong amount
    ; A request that does not fit has to be refused *and* leave the pointer alone.
    mov rdi,[m2_vram_limit]
    sub rdi,r12
    inc rdi                                 ; one byte past the end of the window
    xor esi,esi
    call driver_alloc
    test rax,rax
    jnz .fail
    mov rax,[m2_vram_cur]
    cmp rax,r12
    jne .fail
    mov [m2_vram_cur],r12                   ; hand the block back
    pop r12
    pop rbx
    mov eax,1
    ret
.fail:
    pop r12
    pop rbx
    xor eax,eax
    ret
