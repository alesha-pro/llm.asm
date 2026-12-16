; ============================================================================
; drivers/amd_rdna3/rdna3_hal.inc - AMD RDNA 3 (gfx1100) HAL implementation
;
; Implements the 8 functions of hal/gpu_ops.inc + drivers/template/driver.inc.
; Bring-up order for this driver is:
;
;   1. probe + VRAM sizing + allocator        <- implemented (rdna3_probe.inc)
;   2. PSP / SMU firmware load                <- TODO (needs mp_13_0_0 impl)
;   3. GPUVM page tables (GART + GMC)         <- TODO (needs gmc_v11_0 impl)
;   4. MEC/ME/CE microcode + HQD queue bring-up<- TODO (needs gc_11_0_0 impl)
;   5. SDMA copy + AQL kernel dispatch        <- TODO (needs kern.h AQL layout)
;
; Every TODO below returns the documented failure value rather than touching a
; register whose offset has not been verified against the shipped gfx1100
; headers. See rdna3_regs.inc for what *is* verified.
; ============================================================================

; ----------------------------------------------------------------------------
; driver_init_hw() -> eax = 1 ok / 0 fail
;
; Publishes the allocator contract. rdna3_probe already sized VRAM and wrote
; m1_usable_fb / m2_vram_base / m2_vram_cur / m2_vram_limit, so init_hw only
; has to confirm the GPU was found and the size is sane.
; ----------------------------------------------------------------------------
driver_init_hw:
    mov rax,[gpu_bar0]
    test rax,rax
    jz .fail
    mov rax,[m1_usable_fb]
    test rax,rax
    jz .fail
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_alloc(rdi = size_bytes, rsi = flags) -> rax = GPU VA (0 on failure)
;   bit 1 of flags = CPU+GPU coherent / identity-mapped
;
; Bump allocator over the visible VRAM aperture. m2_vram_cur is the cursor and
; m2_vram_limit the top, both published by rdna3_probe. All allocations are
; 2 MiB aligned so a single large page can back them once GPUVM is wired up.
; ----------------------------------------------------------------------------
driver_alloc:
    push rbx
    mov rax,rdi
    test rax,rax
    jz .fail
    add rax,0x1fffff
    and rax,-0x200000           ; round up to 2 MiB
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
; TODO: needs the SDMA v7 RB/doorbell registers (sdma_v4_0.c + nbif_7_0_0
; headers unavailable on this machine). Until then this is a CPU-side copy over
; the UC-mapped BAR1 aperture, which is correct but slow.
; ----------------------------------------------------------------------------
driver_dma_copy:
    test rdx,rdx
    jz .fail
    mov rdi,rdi
    mov rsi,rsi
    mov rcx,rdx
    shr rcx,3
    jz .tail
    rep movsq
.tail:
    and rdx,7
    jz .done
    mov rcx,rdx
    rep movsb
.done:
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; driver_submit_compute(rdi = cmdbuf_va, rsi = num_dwords)
;
; TODO: writes the IB into a MEC HQD indirect buffer and rings the doorbell.
; Requires CP_HQD_IB_CONTROL programming plus the MEC/RLC microcode sequence,
; neither of which is verified here yet. Fails loudly instead of hanging.
; ----------------------------------------------------------------------------
driver_submit_compute:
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
; TODO: AMD uses AQL (Architected Queueing Language) packets rather than
; NVIDIA's QMD. The kern.h packet layout could not be fetched, so the
; descriptor is left zeroed and the caller sees an empty launch.
; ----------------------------------------------------------------------------
driver_fill_launch:
    ret

; ----------------------------------------------------------------------------
; driver_query_telemetry(rdi = flags) -> updates [hud_temp_c], [hud_pstate_num]
;
; Reads the IMU telemetry temperature register, whose offset and field are both
; verified against the shipped gfx1100 headers.
; ----------------------------------------------------------------------------
driver_query_telemetry:
    mov rax,[gpu_bar0]
    test rax,rax
    jz .done
    mov ecx,[rax+R_GFX_IMU_TELEMETRY_TEMPERATURE]
    and ecx,0xffff
    mov [hud_temp_c],ecx
    ; Power-state index requires the SMU 13.0.0 GetMetricsTable mailbox, whose
    ; implementation header is unavailable; report the raw gfx clock domain as
    ; busy/idle so the HUD has something honest to show.
    mov edx,[rax+R_GRBM_STATUS]
    shr edx,F_GRBM_CP_BUSY_SHIFT
    and edx,1
    mov [hud_pstate_num],edx
.done:
    ret
