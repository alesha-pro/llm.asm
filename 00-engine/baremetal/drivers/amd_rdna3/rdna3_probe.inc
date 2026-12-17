; ============================================================================
; drivers/amd_rdna3/rdna3_probe.inc - Live gfx1100 (Navi 31) PCI probe
;
; Mirrors the structure of drivers/nvidia_ga10x/ga10x_probe.inc: walk pci_list
; through the HAL gpu_match_pci_id (which only ever sees this build's
; gpu_pci_id_table, so exactly one SKU family can match), enable PCI memory +
; bus master, publish the BAR map, then size VRAM and publish the allocator
; contract symbols.
;
; THE BAR MAP IS NOT THE NVIDIA ONE.  amdgpu takes its three windows from
; three different BARs:
;
;   BAR5 -> rmmio_base / rmmio_size      (amdgpu_device.c:3941-3942)  MMIO
;   BAR0 -> aper_base / aper_size        (gmc_v11_0_mc_init)          VRAM
;   BAR2 -> doorbell.base / doorbell.size (amdgpu_doorbell_mgr.c)     doorbells
;
; The base layer hands gpu_bar0 / gpu_bar1 / gpu_bar3 to code that assumes
; gpu_bar0 is the MMIO window (the NVIDIA convention, ga10x_probe.inc:64-68),
; so this driver maps AMD BAR5 -> gpu_bar0, AMD BAR0 -> gpu_bar1 and AMD BAR2
; -> gpu_bar3.  That repurposing is vendor-local: gpu_bar1 is only ever read
; through bar1_watch_en, which only ga10x_probe sets, so nothing NVIDIA reads
; an AMD address.
;
; VRAM SIZING HAS NOTHING TO DO WITH FB_LOCATION_TOP.  gmc_v11_0_mc_init does:
;
;   mc_vram_size     = nbio.get_memsize() * 1024 * 1024   (MEMSIZE is MiB)
;   visible_vram_size = min(aper_size, mc_vram_size)
;
; GCMC_VM_FB_LOCATION_TOP is never read by amdgpu, and FB_LOCATION_BASE is
; counted in 16 MiB units, not 256 MiB, so the (TOP - BASE) heuristic the first
; revision of this file used was wrong twice over and is gone.
; ============================================================================

; Safe helper: print label rdi + hex qword rsi (never clobbered by say/puts).
;
; It cannot tail-call hex: hex leaves eax holding the last digit it emitted, and
; gpu_probe prints a stage result and then tests it, so a tail call turned a
; failure return of 0 into ASCII '0' and the stage read as success. That is how a
; transient bring-up failure could set rd_bringup_done and disable every retry.
; Save the caller's rax and hand it back.
rd_field_reg:
    push rax
    push rsi
    call puts
    pop rax
    call hex
    pop rax
    ret

%macro rd_show32 2
    mov esi,%2
    lea rdi,[%1]
    call rd_field_reg
%endmacro

%macro rd_show64 2
    mov rsi,%2
    lea rdi,[%1]
    call rd_field_reg
%endmacro

gpu_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Locate the compiled-in RDNA3 SKU in pci_list via the HAL matcher.
    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor ebx,ebx
.find_gpu:
    cmp ebx,r13d
    jae .no_gpu
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jnz .found_gpu
    add r12,64
    inc ebx
    jmp .find_gpu
.no_gpu:
    say k_rd_no_gpu
    jmp .done

.found_gpu:
    mov ecx,[r12+4]
    mov [gpu_pci_id],ecx
    lea rsi,[gpu_pci_id_table]
    mov edx,[rax+GPU_PCI_NAME_OFF]
    add rdx,rsi
    mov [gpu_name_ptr],rdx
    mov edx,[rax+GPU_PCI_ARCH_OFF]
    add rdx,rsi
    mov [gpu_arch_ptr],rdx
    mov edx,[rax+GPU_PCI_TDP_OFF]
    add rdx,rsi
    mov [gpu_tdp_ptr],rdx

    ; BAR lengths live in bar_lengths, indexed in lockstep with pci_list:
    ; 64 bytes per device, 8 bytes per BAR starting at +8.
    lea rbp,[bar_lengths]
    mov rax,rbx
    shl rax,6
    add rbp,rax

    ; Enable PCI Memory Space (bit 1) + Bus Master (bit 2) via ECAM.
    mov r14,[gpu_ecam]
    test r14,r14
    jz .bars
    mov ax,[r14+4]
    or ax,0x0006
    mov [r14+4],ax
    movzx esi,word [r14+4]
    lea rdi,[k_rd_pci_cmd]
    call rd_field_reg
    call nl

.bars:
    ; AMD BAR5 -> gpu_bar0 (MMIO), AMD BAR0 -> gpu_bar1 (VRAM), AMD BAR2 ->
    ; gpu_bar3 (doorbells).  A 64-bit BAR is merged into slot n by
    ; discovery.inc and 0 is written into slot n+1, so the length of a merged
    ; pair is read from slot n as well.
    mov rax,[r12+48]                 ; BAR5
    mov [gpu_bar0],rax
    mov [rd_mmio],rax
    mov rax,[rbp+8+5*8]
    mov [rd_mmio_len],rax

    mov rax,[r12+8]                   ; BAR0
    mov [gpu_bar1],rax
    mov [rd_vram],rax
    mov rax,[rbp+8]
    mov [rd_vram_len],rax

    mov rax,[r12+24]                  ; BAR2
    mov [gpu_bar3],rax
    mov [rd_doorbell],rax
    mov rax,[rbp+8+2*8]
    mov [rd_doorbell_len],rax

    rd_show64 k_rd_bar_mmio,[rd_mmio]
    rd_show64 k_rd_bar_mmio_len,[rd_mmio_len]
    call nl
    rd_show64 k_rd_bar_vram,[rd_vram]
    rd_show64 k_rd_bar_vram_len,[rd_vram_len]
    call nl
    rd_show64 k_rd_bar_dbl,[rd_doorbell]
    rd_show64 k_rd_bar_dbl_len,[rd_doorbell_len]
    call nl

    ; Bail out if BAR5 came back empty - nothing below can reach the GPU without
    ; the MMIO window. The test is on the *value* in rd_mmio, not on the address of
    ; the variable, which is never zero and would make this dead.
    mov rax,[rd_mmio]
    test rax,rax
    jz .done

    ; Seed the ip_base table with the documented fallbacks, then let the IP
    ; discovery table overwrite whatever it actually reports.
    call rd_ip_base_seed
    call rd_discovery_load
    movzx eax,byte [rd_disc_ok]
    rd_show32 k_rd_disc,eax
    mov rsi,[rd_disc_off]
    rd_show64 k_rd_disc_off,rsi
    call nl

    ; --- VRAM sizing, exactly gmc_v11_0_mc_init ---------------------------
    mov edi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_I
    mov esi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_B
    mov edx,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_P
    call rd_reg_read
    mov [rd_memsize_mib],rax
    mov rcx,rax
    shl rcx,20
    mov [rd_vram_size],rcx
    mov rdx,[rd_vram_len]
    mov rax,rcx
    cmp rax,rdx
    cmova rax,rdx                     ; visible = min(mc_vram_size, aper_size)
    mov [rd_vram_visible],rax

    ; FB location and the mc2pa bias, both read from MMHUB in 16 MiB units.
    mov edi,R_MMMC_VM_FB_LOCATION_BASE_I
    mov esi,R_MMMC_VM_FB_LOCATION_BASE_B
    mov edx,R_MMMC_VM_FB_LOCATION_BASE_P
    call rd_reg_read
    and eax,GMC_FB_LOCATION_BASE_MASK
    ; FB_LOCATION_BASE is in 16 MiB units, so the shift needs the full 64-bit
    ; register: a 24-bit field shifted left by 24 reaches bit 47, and `shl eax,24`
    ; would drop everything above bit 31 (0x8000 would become 0, not 0x80_0000_0000).
    ; The FB_OFFSET read below already does it this way.
    mov rcx,rax
    shl rcx,GPU_FB_UNIT_SHIFT
    mov [rd_vram_start],rcx
    ; vram_end = vram_start + mc_vram_size - 1  (amdgpu_gmc_vram_location)
    mov rdx,[rd_vram_size]
    lea rdx,[rcx+rdx-1]
    mov [rd_vram_end],rdx

    mov edi,R_MMMC_VM_FB_OFFSET_I
    mov esi,R_MMMC_VM_FB_OFFSET_B
    mov edx,R_MMMC_VM_FB_OFFSET_P
    call rd_reg_read
    and eax,GMC_FB_LOCATION_BASE_MASK
    mov rcx,rax
    shl rcx,GPU_FB_UNIT_SHIFT
    mov [rd_vram_mc_off],rcx

    rd_show32 k_rd_memsize,[rd_memsize_mib]
    rd_show64 k_rd_vram,[rd_vram_size]
    rd_show64 k_rd_vram_vis,[rd_vram_visible]
    call nl
    rd_show64 k_rd_fb_start,[rd_vram_start]
    rd_show64 k_rd_fb_end,[rd_vram_end]
    rd_show64 k_rd_fb_off,[rd_vram_mc_off]
    call nl

    ; --- allocator contract ----------------------------------------------
    ; m2_vram_base / m2_vram_cur / m2_vram_limit are GPU VIRTUAL ADDRESSES, not
    ; VRAM offsets, because that is what the HAL alloc() contract returns and
    ; what every consumer treats m2_vram_limit as (an END address:
    ; ga10x_m2.inc:865-875 publishes base/cur/limit the same way, and
    ; os/wm_split.inc:523, ui/tui_hud.inc:1327, agent_harness.inc:983 all read
    ; them as addresses).  The first revision of this file stored a size in
    ; m2_vram_limit, which is what made the free-space arithmetic wrong.
    ;
    ; A VRAM buffer's GPU VA is vram_start + offset, not the bare offset:
    ; amdgpu_bo_gpu_offset_no_check() is
    ;     (resource->start << PAGE_SHIFT) + amdgpu_ttm_domain_start(...)
    ; and amdgpu_ttm_domain_start(TTM_PL_VRAM) == gmc.vram_start
    ; (amdgpu_ttm.c:729), with vram_start = mmhub.get_fb_location() ==
    ; (MMMC_VM_FB_LOCATION_BASE & 0xFFFFFF) << 24 (gmc_v11_0_vram_gtt_location
    ; reads the *mmhub* FB location).  driver_alloc therefore hands out
    ; rd_vram_start + offset and driver_dma_copy subtracts it back out.
    mov rax,[rd_vram_visible]
    mov [m1_usable_fb],rax                 ; m1_usable_fb is a SIZE
    mov rax,[rd_vram_start]
    mov [m2_vram_base],rax
    ; Only rewind the bump pointer on a first pass.  gpu_probe is re-callable
    ; (the `gpu` shell verb), and re-issuing m2_vram_cur would orphan the block
    ; the HQD queue is already running out of.
    cmp byte [rd_bringup_done],0
    jne .keep_cur
    mov [m2_vram_cur],rax
.keep_cur:
    add rax,[rd_vram_visible]
    mov [m2_vram_limit],rax
    rd_show64 k_rd_vram_use,[m2_vram_limit]
    call nl

    ; --- status registers worth printing ----------------------------------
    RLOAD R_GRBM_STATUS
    rd_show32 k_rd_grbm,eax
    mov ecx,eax
    shr ecx,F_GRBM_STATUS_ANY_ACTIVE
    and ecx,1
    rd_show32 k_rd_any_act,ecx
    mov ecx,eax
    shr ecx,F_GRBM_STATUS_CP_BUSY
    and ecx,1
    rd_show32 k_rd_cp_busy,ecx
    call nl

    RLOAD R_CP_MEC_CNTL
    rd_show32 k_rd_mec_cntl,eax
    RLOAD R_CP_HQD_ACTIVE
    rd_show32 k_rd_hqd_act,eax
    RLOAD R_CP_HQD_PQ_DOORBELL_CONTROL
    rd_show32 k_rd_hqd_dbl,eax
    call nl

    RLOAD R_GFX_IMU_C2PMSG_35
    rd_show32 k_rd_imu35,eax
    RLOAD R_GFX_IMU_C2PMSG_36
    rd_show32 k_rd_imu36,eax
    RLOAD R_GFX_IMU_TELEMETRY_TEMPERATURE
    and eax,M_IMU_TELEMETRY_TEMPERATURE
    rd_show32 k_rd_imu_temp,eax
    call nl

    ; Report the embedded linux-firmware set that this build carries.
    rd_show64 k_rd_fw_sos,AMD_PSP_13_0_0_SOS_SIZE
    rd_show64 k_rd_fw_ta,AMD_PSP_13_0_0_TA_SIZE
    rd_show64 k_rd_fw_smu,AMD_SMU_13_0_0_SIZE
    rd_show64 k_rd_fw_imu,AMD_GC_11_0_0_IMU_SIZE
    rd_show64 k_rd_fw_pfp,AMD_GC_11_0_0_PFP_SIZE
    rd_show64 k_rd_fw_me,AMD_GC_11_0_0_ME_SIZE
    rd_show64 k_rd_fw_mec,AMD_GC_11_0_0_MEC_SIZE
    rd_show64 k_rd_fw_rlc,AMD_GC_11_0_0_RLC_SIZE
    rd_show64 k_rd_fw_sdma,AMD_SDMA_7_0_0_SIZE
    call nl
    rd_show64 k_rd_fw_total,AMD_FW_TOTAL
    call nl

    ; --- bring-up: HAL init, VMID 0 aperture, compute queue, smoke test ---
    ; gpu_probe is the only entry point the base calls into a driver
    ; (loader.asm:331 and the `gpu` shell verb), so the whole sequence is
    ; driven from here rather than from a new shell verb.  Each stage reports
    ; honestly and the next one is skipped if it failed.
    ;
    ; RUN IT ONCE.  The `gpu` verb re-enters gpu_probe, and re-running this
    ; sequence would rewrite the HQD block while CP_HQD_ACTIVE is set - the one
    ; thing that wedges a live queue - and leak the block the queue is running
    ; out of.  On a second pass, report the state instead.
    cmp byte [rd_bringup_done],0
    jne .already_up
    call driver_init_hw
    rd_show32 k_rd_init_hw,eax
    test eax,eax
    jz .done

    ; From here down hardware is being touched, so this is the last safe retry
    ; point: mark the sequence as run before the first register write.
    mov byte [rd_bringup_done],1
    call rd_gpuvm_init
    rd_show32 k_rd_gpuvm_ok,eax
    test eax,eax
    jz .done
    rd_show64 k_rd_gpuvm_lo,[rd_vram_start]
    rd_show64 k_rd_gpuvm_hi,[rd_vram_end]
    call nl

    call rd_queue_init
    rd_show32 k_rd_queue_ok,eax
    test eax,eax
    jz .done
    rd_show64 k_rd_queue_ring,[rd_ring_va]
    rd_show32 k_rd_queue_dbl,QUEUE0_DOORBELL_BYTE
    call nl

    call rd_smoke_run
    rd_show32 k_rd_smoke_ok,eax
    rd_show64 k_rd_smoke_val,[rd_smoke_result]
    say k_rd_smoke_want
    call nl
    jmp .done

.already_up:
    say k_rd_bringup_up
    ; rd_queue_ready is one byte; rd_show32 would load four, so widen it here.
    movzx esi,byte [rd_queue_ready]
    lea rdi,[k_rd_queue_ok]
    call rd_field_reg
    rd_show64 k_rd_queue_ring,[rd_ring_va]
    rd_show32 k_rd_queue_dbl,QUEUE0_DOORBELL_BYTE
    rd_show64 k_rd_smoke_val,[rd_smoke_result]
    call nl

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_ip_base_seed()
;
; The fallback ip_base values, in dwords, validated two ways: they match
; navi10_ip_offset.h (GC_BASE__INST0_SEG0 0x1260, SEG1 0xA000,
; MMHUB_BASE__INST0_SEG0 0x1A000, NBIO_BASE__INST0_SEG0/1/2 0x0/0x14/0xD20),
; and resolving a register with them reproduces the dword constants amdgpu
; hardcodes as "consistent across all the SOCs" in amdgpu_discovery.c:147-158
; - RCC_CONFIG_MEMSIZE (0xC3, SEG2) -> 0xD20+0xC3 = 0xDE3.
; ----------------------------------------------------------------------------
rd_ip_base_seed:
    mov edi,IP_GC
    mov esi,0
    mov edx,IPBASE_GC_SEG0
    call rd_ip_base_set
    mov edi,IP_GC
    mov esi,1
    mov edx,IPBASE_GC_SEG1
    call rd_ip_base_set
    mov edi,IP_MMHUB
    xor esi,esi
    mov edx,IPBASE_MMHUB_SEG0
    call rd_ip_base_set
    mov edi,IP_NBIO
    xor esi,esi
    mov edx,IPBASE_NBIO_SEG0
    call rd_ip_base_set
    mov edi,IP_NBIO
    mov esi,1
    mov edx,IPBASE_NBIO_SEG1
    call rd_ip_base_set
    mov edi,IP_NBIO
    mov esi,2
    mov edx,IPBASE_NBIO_SEG2
    call rd_ip_base_set
    ret
