; ============================================================================
; drivers/amd_rdna3/rdna3_gmc.inc - gmc_v11_0 identity VM for VMID 0
;
; WHY NO PAGE TABLE.  The obvious design - a PDE0 table of 2 MiB PDE_PTE
; entries mapping GPU VA 0..N onto VRAM - is what a first pass reaches for, and
; it has two problems on gmc_v11_0:
;
;   1. gmc_v11_0_get_vm_pde() applies amdgpu_gmc_vram_mc2pa() to every
;      non-PDE_PTE, non-system entry, and *skips* it when PDE_PTE is set.  So a
;      PDE_PTE entry has to carry the already-converted MC address, which is
;      offset + (MMMC_VM_FB_OFFSET << 24), not the raw VRAM offset.  Getting
;      that backwards produces a table that walks cleanly and reads garbage.
;   2. translate_further is FALSE on gfx11, so there is no second chance to
;      fix the address at a lower level.
;
; amdgpu does not need any of that for VMID 0.  gfxhub_v3_0_init_gart_aperture_
; regs() programs GCVM_CONTEXT0 with PAGE_TABLE_DEPTH = 0, and
; gfxhub_v3_0_enable_system_domain() leaves it at 0, so VMID 0 is the
; untranslated system-aperture domain: a GPU VA inside the aperture is passed
; through as the MC address.  That is the identity mapping, and it needs no
; memory for page tables at all.  The cost is that the VA base is not 0 - it is
; gmc.vram_start, i.e. (MMMC_VM_FB_LOCATION_BASE & 0xFFFFFF) << 24 - so this
; driver hands out GPU VAs as vram_start + vram_offset.
;
; THE DUAL-HUB TRAP.  gmc_v11_0_gart_enable() calls gfxhub.funcs->gart_enable()
; *and* mmhub.funcs->gart_enable().  GC and MMHUB have separate page-table
; walkers, and MMHUB owns MMMC_VM_FB_LOCATION_BASE plus the system aperture
; that SDMA, display and PSP use.  Programming only the GC hub leaves the other
; walker with an aperture that brackets nothing, and a GLOBAL_STORE that GC is
; happy with can still be dropped on the MM side.  Both hubs are programmed
; here, from the same values.
;
; Which context VMID 0 uses is settled by amdgpu_gmc.c:1146 -
; amdgpu_gmc_set_vm_fault_masks() walks
;     hub->vm_context0_cntl + hub->ctx_distance * i   for i = 0..15
; and gfxhub_v3_0_setup_vm_pt_regs() writes
;     CONTEXT0_PAGE_TABLE_BASE + hub->ctx_addr_distance * vmid
; so VMID i is CONTEXT i and VMID 0 is GCVM_CONTEXT0.  CONTEXT1..15 are VMIDs
; 1..14 and stay disabled: this driver has exactly one address space.
; ============================================================================

; ----------------------------------------------------------------------------
; rd_gpuvm_init() -> eax = 1 mapped / 0 no usable window
;
; Publishes rd_gpuvm_ready and, on success, the GPU VA base that
; driver_alloc hands out (rd_vram_start).
; ----------------------------------------------------------------------------
rd_gpuvm_init:
    push rbx
    push r12

    mov rax,[rd_vram_visible]
    test rax,rax
    jz .fail
    mov rax,[rd_vram_start]
    test rax,rax
    jz .fail                        ; FB_LOCATION_BASE unprogrammed: no aperture

    ; ---- GC hub ----------------------------------------------------------
    ; Both hubs report whether their invalidate ACK actually arrived. A hub whose
    ; TLB never acknowledges has not flushed the old translations, so publishing
    ; rd_gpuvm_ready anyway would let the queue and the smoke kernel run against a
    ; walker that may still hold stale entries - and rd_bringup_done would then
    ; stop gpu_probe from ever trying again.
    call rd_gfxhub_identity
    test eax,eax
    jz .fail
    ; ---- MM hub ----------------------------------------------------------
    call rd_mmhub_identity
    test eax,eax
    jz .fail

    mov byte [rd_gpuvm_ready],1
    mov eax,1
    jmp .out
.fail:
    mov byte [rd_gpuvm_ready],0
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_gfxhub_identity() -> eax = 1 TLB flushed / 0 invalidate ACK timed out
;
; gfxhub_v3_0_gart_enable() for a depth-0 VMID 0, in the order the C code runs
; it: init_gart_aperture_regs, init_system_aperture_regs, init_tlb_regs,
; init_cache_regs, enable_system_domain, disable_identity_aperture,
; program_invalidation.  setup_vmid_config is deliberately skipped - it
; programs CONTEXT1..15, which are VMIDs 1..14, and this driver never uses one.
; ----------------------------------------------------------------------------
rd_gfxhub_identity:
    ; vram_end = vram_start + mc_vram_size - 1, already computed in the probe.
    mov r12,[rd_vram_end]

    ; --- init_gart_aperture_regs: CONTEXT0 page table window --------------
    ; With PAGE_TABLE_DEPTH = 0 the walker never reads a table, so the base is
    ; written as 0 rather than pointing at memory that does not exist.
    ; START = 0, END = (vram_end >> 12) in 4 KiB page units.
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,0
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,0
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,0
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,0
    ; The high word is derived from the source value again rather than by
    ; shifting rax a second time: RSTORE calls rd_reg_write, which overwrites rax
    ; with the resolved register address and then the MMIO read value, so a
    ; `shr rax,32` after it would store BAR5-derived data. >>44 is >>12 then >>32.
    mov rax,[rd_vram_start]
    shr rax,12
    mov ecx,eax
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,ecx
    mov rax,[rd_vram_start]
    shr rax,44
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,eax
    mov rax,r12
    shr rax,12
    mov ecx,eax
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32,ecx
    mov rax,r12
    shr rax,44
    RSTORE R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32,eax

    ; --- init_system_aperture_regs ----------------------------------------
    ; No GART/AGP window exists, so amdgpu_gmc_set_agp_default() leaves
    ; agp_start = 0xffffffffffff and agp_end = 0, which makes BOT > TOP and
    ; disables the AGP aperture.  Mirror that exactly.
    RSTORE R_GCMC_VM_AGP_BASE,0
    mov eax,0x00FFFFFF
    RSTORE R_GCMC_VM_AGP_BOT,eax
    RSTORE R_GCMC_VM_AGP_TOP,0
    ; SYSTEM_APERTURE_LOW  = min(fb_start, agp_start) >> 18  == fb_start >> 18
    ; SYSTEM_APERTURE_HIGH = max(fb_end,  agp_end)   >> 18  == fb_end   >> 18
    mov rax,[rd_vram_start]
    shr rax,18
    mov ecx,eax
    RSTORE R_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR,ecx
    mov rax,r12
    shr rax,18
    mov ecx,eax
    RSTORE R_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR,ecx
    ; The default-address registers point a fault at a scratch page.  This
    ; driver has no scratch page, so 0 is honest: a fault reads address 0.
    RSTORE R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB,0
    RSTORE R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB,0
    RSTORE R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32,0
    RSTORE R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32,0
    ; PTE read retry + retry interrupt enable (gfxhub_v3_0 uses
    ; GCVM_L2_PROTECTION_FAULT_CNTL2 for exactly these two fields).
    RRMW R_GCVM_L2_PROTECTION_FAULT_CNTL2, \
         ~((1 << F_GCVM_FAULT_CNTL2_PTE_READ_RETRY) | (1 << F_GCVM_FAULT_CNTL2_RETRY_INT_EN)), \
         ((1 << F_GCVM_FAULT_CNTL2_PTE_READ_RETRY) | (1 << F_GCVM_FAULT_CNTL2_RETRY_INT_EN))

    ; --- init_tlb_regs ----------------------------------------------------
    ; ENABLE_L1_TLB=1, SYSTEM_ACCESS_MODE=3, ADV_DRIVER_MODEL=1,
    ; SYSTEM_APERTURE_UNMAPPED_ACCESS=0, ECO_BITS=0, MTYPE=MTYPE_UC=3.
    mov ecx,(1 << F_GCMC_L1_TLB_ENABLE) | \
            (3 << F_GCMC_L1_TLB_SYS_ACCESS_MODE) | \
            (1 << F_GCMC_L1_TLB_ADV_DRIVER_MODEL) | \
            (MTYPE_UC << F_GCMC_L1_TLB_MTYPE)
    RSTORE R_GCMC_VM_MX_L1_TLB_CNTL,ecx

    ; --- init_cache_regs --------------------------------------------------
    ; L2 on, fragment 0, default page out 1, PDE0 tag gen 0, PDE fault class 0,
    ; CONTEXT1 identity mode 1, identity fragment size 0.
    mov ecx,(1 << F_GCVM_L2_CNTL_ENABLE_L2) | \
            (1 << F_GCVM_L2_CNTL_DEFAULT_PAGE_OUT) | \
            (1 << F_GCVM_L2_CNTL_CTX1_IDENTITY_MODE)
    RSTORE R_GCVM_L2_CNTL,ecx
    ; CNTL2: self-cleaning invalidate-all-L1 + invalidate-L2 request bits.
    mov ecx,(1 << F_GCVM_L2_CNTL2_INVAL_ALL_L1) | (1 << F_GCVM_L2_CNTL2_INVAL_L2)
    RSTORE R_GCVM_L2_CNTL2,ecx
    ; CNTL3 = DEFAULT_SH_MEM_CONFIG-style reset value with BANK_SELECT=9 and
    ; BIGK_FRAG_SIZE=6 (the non-translate_further branch; translate_further is
    ; false on gfx11).
    mov ecx,(9 << F_GCVM_L2_CNTL3_BANK_SELECT) | (6 << F_GCVM_L2_CNTL3_BIGK_FRAG_SIZE)
    RSTORE R_GCVM_L2_CNTL3,ecx
    RSTORE R_GCVM_L2_CNTL4,0
    RSTORE R_GCVM_L2_CNTL5,0

    ; --- enable_system_domain ---------------------------------------------
    ; ENABLE_CONTEXT=1, PAGE_TABLE_DEPTH=0, RETRY_FAULT=0.
    mov ecx,(1 << F_GCVM_CONTEXT_CNTL_ENABLE)
    RSTORE R_GCVM_CONTEXT0_CNTL,ecx

    ; --- disable_identity_aperture ----------------------------------------
    ; An empty window: LOW > HIGH, physical offset 0.
    mov ecx,0xFFFFFFFF
    RSTORE R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32,ecx
    mov ecx,0x0000000F
    RSTORE R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32,ecx
    RSTORE R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32,0
    RSTORE R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32,0
    RSTORE R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32,0
    RSTORE R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32,0

    ; --- program_invalidation ---------------------------------------------
    ; Every invalidate engine sees the whole address space, then VMID 0 is
    ; flushed on both L1 and L2. The ACK status is parked in r12d because the
    ; SH_MEM_CONFIG store below runs through rd_reg_write, which overwrites eax.
    ; r12 is the caller's (rd_gpuvm_init pushes it) and vram_end has no further
    ; use here.
    call rd_gfxhub_invalidate_all
    mov r12d,eax

    ; --- shader aperture for VMID 0 ---------------------------------------
    ; gfx_v11_0_init_compute_vmid() writes SH_MEM_CONFIG for every VMID
    ; including 0, but SH_MEM_BASES only for VMIDs != 0, so VMID 0 keeps the
    ; reset bases.  64-bit address mode, unaligned allowed, prefetch 3.
    mov ecx,DEFAULT_SH_MEM_CONFIG
    RSTORE R_SH_MEM_CONFIG,ecx
    mov eax,r12d
    ret

; ----------------------------------------------------------------------------
; rd_gfxhub_invalidate_all() -> eax = 1 ACK seen / 0 timed out
;
; gfxhub_v3_0_program_invalidation(): for i = 0..17 write
; GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32 + i = 0xFFFFFFFF and the HI32 pair =
; 0x1F, then request an L1+L2 invalidate for VMID 0 and wait for the ACK.
; eng_distance is 1 dword and eng_addr_distance is 1 dword, both derived from
; the header in rdna3_regs.inc.
; ----------------------------------------------------------------------------
rd_gfxhub_invalidate_all:
    xor ebx,ebx                     ; engine index
.eng:
    cmp ebx,VM_NUM_INVALIDATE_ENG
    jae .req
    mov eax,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_I
    add eax,ebx
    mov edi,eax
    mov esi,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_B
    mov edx,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_P
    mov ecx,0xFFFFFFFF
    call rd_reg_write
    mov eax,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_I
    add eax,ebx
    mov edi,eax
    mov esi,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_B
    mov edx,R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_P
    mov ecx,0x1F
    call rd_reg_write
    inc ebx
    jmp .eng
.req:
    ; PER_VMID bit 0 (VMID 0) | INVALIDATE_L2_PTES | INVALIDATE_L1_PTES
    mov ecx,(1 << F_GCVM_INVALIDATE_REQ_PER_VMID) | \
            (1 << F_GCVM_INVALIDATE_REQ_INVAL_L2_PTES) | \
            (1 << F_GCVM_INVALIDATE_REQ_INVAL_L1_PTES)
    RSTORE R_GCVM_INVALIDATE_ENG0_REQ,ecx
    xor ebx,ebx
.ack:
    RLOAD R_GCVM_INVALIDATE_ENG0_ACK
    test eax,1
    jnz .acked
    inc ebx
    cmp ebx,0x1000000
    jb .ack
    mov eax,0                           ; no ACK: the TLB was not flushed
    ret
.acked:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; rd_mmhub_identity() -> eax = 1 TLB flushed / 0 invalidate ACK timed out
;
; mmhub_v3_0 mirrors gfxhub_v3_0 register for register, with MMVM_* / MMMC_VM_*
; names and invalidate engine 17 as the last entry.  Same values, same order.
; ----------------------------------------------------------------------------
rd_mmhub_identity:
    mov r12,[rd_vram_end]

    RSTORE R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,0
    RSTORE R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,0
    mov rax,[rd_vram_start]
    shr rax,18
    mov ecx,eax
    RSTORE R_MMMC_VM_SYSTEM_APERTURE_LOW_ADDR,ecx
    mov rax,r12
    shr rax,18
    mov ecx,eax
    RSTORE R_MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR,ecx
    RSTORE R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB,0
    RSTORE R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB,0
    RSTORE R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32,0
    RSTORE R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32,0
    RRMW R_MMVM_L2_PROTECTION_FAULT_CNTL2,~(1 << F_GCVM_FAULT_CNTL2_PTE_READ_RETRY), \
         (1 << F_GCVM_FAULT_CNTL2_PTE_READ_RETRY)

    ; MMVM_L2_CNTL / MX_L1_TLB_CNTL use the same field positions as GC.
    mov ecx,(1 << F_GCMC_L1_TLB_ENABLE) | \
            (3 << F_GCMC_L1_TLB_SYS_ACCESS_MODE) | \
            (1 << F_GCMC_L1_TLB_ADV_DRIVER_MODEL) | \
            (MTYPE_UC << F_GCMC_L1_TLB_MTYPE)
    RSTORE R_MMMC_VM_MX_L1_TLB_CNTL,ecx
    mov ecx,(1 << F_GCVM_L2_CNTL_ENABLE_L2) | \
            (1 << F_GCVM_L2_CNTL_DEFAULT_PAGE_OUT) | \
            (1 << F_GCVM_L2_CNTL_CTX1_IDENTITY_MODE)
    RSTORE R_MMVM_L2_CNTL,ecx
    mov ecx,(1 << F_GCVM_L2_CNTL2_INVAL_ALL_L1) | (1 << F_GCVM_L2_CNTL2_INVAL_L2)
    RSTORE R_MMVM_L2_CNTL2,ecx
    mov ecx,(9 << F_GCVM_L2_CNTL3_BANK_SELECT) | (6 << F_GCVM_L2_CNTL3_BIGK_FRAG_SIZE)
    RSTORE R_MMVM_L2_CNTL3,ecx
    RSTORE R_MMVM_L2_CNTL4,0
    mov ecx,(1 << F_GCVM_CONTEXT_CNTL_ENABLE)
    RSTORE R_MMVM_CONTEXT0_CNTL,ecx

    ; Invalidate engine 17 (the MM hub's last entry) for VMID 0.
    mov ecx,0xFFFFFFFF
    RSTORE R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_LO32,ecx
    mov ecx,0x1F
    RSTORE R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_HI32,ecx
    mov ecx,(1 << F_MMVM_INVALIDATE_REQ_PER_VMID)
    RSTORE R_MMVM_INVALIDATE_ENG17_REQ,ecx
    xor ebx,ebx
.mm_ack:
    RLOAD R_MMVM_INVALIDATE_ENG17_ACK
    test eax,1
    jnz .mm_acked
    inc ebx
    cmp ebx,0x1000000
    jb .mm_ack
    xor eax,eax                         ; no ACK: the MM TLB was not flushed
    ret
.mm_acked:
    mov eax,1
    ret
