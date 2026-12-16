; ============================================================================
; drivers/amd_rdna3/rdna3_probe.inc - Live gfx1100 (Navi 31) BAR0 probe
;
; Mirrors the structure of drivers/nvidia_ga10x/ga10x_probe.inc: walk pci_list
; through the HAL gpu_match_pci_id (which only ever sees this build's
; gpu_pci_id_table, so exactly one SKU family can match), enable PCI memory +
; bus master, dump verified BAR0 registers, then size VRAM and publish the
; allocator contract symbols.
;
; Only registers whose offsets were derived from the shipped gfx1100 headers
; are touched (see rdna3_regs.inc). Everything else is left for driver.inc.
; ============================================================================

; Safe helper: print label rdi + hex qword rsi (never clobbered by say/puts).
rd_field_reg:
    push rsi
    call puts
    pop rax
    jmp hex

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
    mov rax,[r12+8]              ; BAR0
    mov [gpu_bar0],rax
    mov rax,[r12+16]             ; BAR1
    mov [gpu_bar1],rax
    mov rax,[r12+32]             ; BAR3
    mov [gpu_bar3],rax

    ; Remember this device's BAR lengths (bar_lengths is indexed in lockstep
    ; with pci_list, 64 bytes per device, 8 bytes per BAR starting at +8).
    mov r15,[pci_count]
    lea rbp,[bar_lengths]
    mov rax,rbx
    shl rax,6
    add rbp,rax

    ; Enable PCI Memory Space (bit 1) + Bus Master (bit 2) via ECAM.
    mov r14,[gpu_ecam]
    test r14,r14
    jz .bar0_regs
    mov ax,[r14+4]
    or ax,0x0006
    mov [r14+4],ax
    movzx esi,word [r14+4]
    lea rdi,[k_rd_pci_cmd]
    call rd_field_reg
    call nl

.bar0_regs:
    mov r14,[gpu_bar0]
    rd_show64 k_rd_bar0,r14
    rd_show64 k_rd_bar1,[gpu_bar1]
    rd_show64 k_rd_bar3,[gpu_bar3]
    call nl
    test r14,r14
    jz .size_vram

    ; Engine status + IMU mailbox/telemetry.
    rd_show32 k_rd_grbm,[r14+R_GRBM_STATUS]
    mov eax,[r14+R_GRBM_STATUS]
    shr eax,F_GRBM_CP_BUSY_SHIFT
    and eax,1
    rd_show32 k_rd_cp_busy,eax
    mov eax,[r14+R_GRBM_STATUS]
    shr eax,F_GRBM_ANY_ACTIVE_SHIFT
    and eax,1
    rd_show32 k_rd_any_act,eax
    rd_show32 k_rd_gfx_idx,[r14+R_GRBM_GFX_INDEX]
    rd_show32 k_rd_mec_cntl,[r14+R_CP_MEC_CNTL]
    call nl

    rd_show32 k_rd_imu35,[r14+R_GFX_IMU_C2PMSG_35]
    rd_show32 k_rd_imu36,[r14+R_GFX_IMU_C2PMSG_36]
    mov eax,[r14+R_GFX_IMU_TELEMETRY_TEMPERATURE]
    and eax,0xffff
    rd_show32 k_rd_imu_temp,eax
    rd_show32 k_rd_sdma_cfg,[r14+R_SDMA0_GB_ADDR_CONFIG]
    call nl

    ; HQD (hardware queue descriptor) block as left by the VBIOS/PMFW.
    rd_show32 k_rd_hqd_act,[r14+R_CP_HQD_ACTIVE]
    mov eax,[r14+R_CP_HQD_VMID]
    and eax,0xf
    rd_show32 k_rd_hqd_vmid,eax
    rd_show32 k_rd_hqd_base,[r14+R_CP_HQD_PQ_BASE]
    rd_show32 k_rd_hqd_rptr,[r14+R_CP_HQD_PQ_RPTR]
    rd_show32 k_rd_hqd_wptr,[r14+R_CP_HQD_PQ_WPTR_LO]
    rd_show32 k_rd_hqd_dbl,[r14+R_CP_HQD_PQ_DOORBELL_CONTROL]
    rd_show32 k_rd_hqd_ctl,[r14+R_CP_HQD_PQ_CONTROL]
    rd_show32 k_rd_hqd_st0,[r14+R_CP_HQD_HQ_STATUS0]
    rd_show32 k_rd_hqd_st1,[r14+R_CP_HQD_HQ_STATUS1]
    call nl

.size_vram:
    ; amdgpu sizes gfx1100 VRAM from NBIO (nbio.get_memsize()); that header is
    ; not available on this machine, so v1 derives the size the way gmc_v11_0
    ; derives visible_vram_size: from the GART-visible FB window, clamped to
    ; the PCI BAR0 aperture length that discovery already measured.
    ;   visible_vram_size = min(aper_size, real_vram_size)   [gmc11.c:711-713]
    mov r14,[gpu_bar0]
    test r14,r14
    jz .use_bar
    mov eax,[r14+R_GCMC_VM_FB_LOCATION_TOP]
    and eax,0x00ffffff
    mov ecx,[r14+R_GCMC_VM_FB_LOCATION_BASE]
    and ecx,0x00ffffff
    sub eax,ecx                 ; FB window in 256 MiB units
    js .use_bar
    mov rsi,rax
    shl rsi,GPU_FB_UNIT_SHIFT   ; units -> bytes
    rd_show64 k_rd_vram,rsi
    jmp .clamp_bar
.use_bar:
    xor esi,esi
    rd_show64 k_rd_vram,rsi
.clamp_bar:
    ; BAR0 aperture length as measured by report_pci's sizing pass.
    mov rsi,[rbp+8]             ; BAR0 length
    rd_show64 k_rd_vram_bar,rsi

    ; usable = min(FB window, BAR0 aperture); fall back to BAR0 alone when the
    ; FB window reads as zero (BIOS has not programmed GART yet).
    mov rdi,[rbp+8]
    test rsi,rsi
    jz .have_usable
    cmp rsi,rdi
    jae .have_usable
    mov rdi,rsi
.have_usable:
    rd_show64 k_rd_vram_use,rdi
    mov [m1_usable_fb],rdi
    mov [m2_vram_limit],rdi
    mov rax,[gpu_bar1]
    mov [m2_vram_base],rax
    mov [m2_vram_cur],rax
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

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
