; ============================================================================
; drivers/amd_rdna3/rdna3_access.inc - gfx1100 register + VRAM access layer
;
; Two things have to be right here or every constant in rdna3_regs.inc is
; worthless:
;
; 1. HOW A REGISTER IS ADDRESSED.  Linux uses
;       SOC15_REG_OFFSET(ip, inst, reg)
;         = adev->reg_offset[ip_HWIP][inst][reg_BASE_IDX] + reg_index   (dwords)
;     and then multiplies by 4 for the byte offset into BAR5
;     (amdgpu/soc15_common.h:34).  reg_offset comes from the IP discovery
;     table, so the address is only known at run time.  This file keeps the
;     same (index, BASE_IDX, IP slot) triple per register and resolves it the
;     same way, which is also what makes the driver survive a SKU whose block
;     bases differ from the fallbacks in rdna3_regs.inc.
;
; 2. WHICH PATH REACHES THE REGISTER.  amdgpu_device_rreg()/wreg() use the
;     plain BAR5 offset when (reg * 4) < rmmio_size and otherwise fall back to
;     the PCIE_INDEX2 / PCIE_DATA2 indirect pair (amdgpu_reg_access.c:365-390,
;     :555-580, :590-606).  nbio_v7_7_get_pcie_index_offset() returns
;     SOC15_REG_OFFSET(NBIO,0,regBIF_BX0_PCIE_INDEX2) == 0xE and the data
;     offset 0xF, i.e. BAR5+0x38 and BAR5+0x3C.  The write of the address is
;     followed by a readl() of the same index register before the data read,
;     and that ordering is load-bearing.
;
; VRAM is a third path again: the BAR0 aperture, clamped to
; visible_vram_size, with the NBIO MM_INDEX/MM_INDEX_HI/MM_DATA window used for
; whatever lies past it (amdgpu_device.c:824-901).  Writes go through the HDP:
; hdp_v6_0 (the gfx11 HDP) has no invalidate_hdp and nv_asic_funcs has none
; either, so amdgpu_hdp_invalidate() is a no-op on RDNA3 and only the flush
; exists - a zero written to the BAR5 MMIO hole at 0x1FC00
; (nbio_v7_7_set_reg_remap: MMIO_REG_HOLE_OFFSET = 0x80000 - PAGE_SIZE,
; KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL = 0), followed by get_memsize() as a read
; barrier (amdgpu_hdp_generic_flush).
; ============================================================================

; ----------------------------------------------------------------------------
; rd_byte_read(rdi = byte offset from BAR5) -> eax
; rd_byte_write(rdi = byte offset from BAR5, esi = value)
;
; The direct/indirect split, exactly as amdgpu_device_rreg() does it.
; ----------------------------------------------------------------------------
rd_byte_read:
    mov rax,[rd_mmio]
    test rax,rax
    jz .rd_zero
    cmp rdi,[rd_mmio_len]
    jb .rd_direct
    mov [rax+RSMU_PCIE_INDEX_BYTE],edi
    ; Read the index back before the data register, as amdgpu does. That read has
    ; to land in rax, which is holding the BAR5 base, so reload the base for the
    ; data read instead of adding another clobber - rdx is live in rd_mm_vram_read,
    ; which reaches here through BLOAD.
    mov eax,[rax+RSMU_PCIE_INDEX_BYTE]
    mov rax,[rd_mmio]
    mov eax,[rax+RSMU_PCIE_DATA_BYTE]
    ret
.rd_direct:
    mov eax,[rax+rdi]
    ret
.rd_zero:
    xor eax,eax
    ret

rd_byte_write:
    mov rax,[rd_mmio]
    test rax,rax
    jz .rd_done
    cmp rdi,[rd_mmio_len]
    jb .wr_direct
    mov [rax+RSMU_PCIE_INDEX_BYTE],edi
    mov [rax+RSMU_PCIE_DATA_BYTE],esi
    mov eax,[rax+RSMU_PCIE_INDEX_BYTE]      ; posted-write barrier, as amdgpu does
    ret
.wr_direct:
    mov [rax+rdi],esi
.rd_done:
    ret

; ----------------------------------------------------------------------------
; rd_reg_read(edi = reg index, esi = BASE_IDX, edx = IP slot) -> eax
; rd_reg_write(edi = reg index, esi = BASE_IDX, edx = IP slot, ecx = value)
;
; byte = (ip_base[slot * IP_SEG_COUNT + BASE_IDX] + index) * 4
; ----------------------------------------------------------------------------
rd_reg_read:
    mov r8d,edi                             ; index
    mov eax,edx                             ; IP slot
    imul eax,IP_SEG_COUNT
    add eax,esi                             ; + BASE_IDX
    mov eax,[rd_ip_base+rax*4]
    add eax,r8d
    shl eax,2
    mov edi,eax
    jmp rd_byte_read

rd_reg_write:
    mov r8d,edi                             ; index
    mov eax,edx                             ; IP slot
    imul eax,IP_SEG_COUNT
    add eax,esi
    mov eax,[rd_ip_base+rax*4]
    add eax,r8d
    shl eax,2
    mov edi,eax
    mov esi,ecx
    jmp rd_byte_write

; ----------------------------------------------------------------------------
; rd_reg_rmw(edi = index, esi = BASE_IDX, edx = IP slot,
;            r8d = preserve mask, r9d = set value)  ->  reg = (reg & mask) | value
;
; REG_SET_FIELD() in C, minus the shift: the caller passes an already shifted
; value, which is how every amdgpu call site reads.
;
; The second argument is the mask the old value is ANDed with, so it *keeps* the
; bits it has set. Clearing a field therefore means passing the complement of
; that field, ~(...), not the field itself - passing the field would preserve the
; very bit being cleared and drop every unrelated bit.
; ----------------------------------------------------------------------------
rd_reg_rmw:
    push rbx
    push r12
    push r13
    mov rbx,r8                              ; rd_reg_read clobbers r8, so stash
    mov r12,r9
    mov r13,rdx                             ; IP slot
    push rdi
    push rsi
    call rd_reg_read                        ; edi/esi/edx already set
    pop rsi
    pop rdi
    and eax,ebx
    or eax,r12d
    mov ecx,eax
    mov edx,r13d
    call rd_reg_write
    pop r13
    pop r12
    pop rbx
    ret

; --- Call-site sugar --------------------------------------------------------
; RLOAD R_GRBM_STATUS              -> eax = GRBM_STATUS
; RSTORE R_GRBM_GFX_CNTL, val      -> GRBM_GFX_CNTL = val
; RRMW R_RLC_CP_SCHEDULERS, m, val -> reg = (reg & m) | val   (m = bits to keep)
;
; The argument is the *whole* symbol stem, so the paste is %{1}_I rather than
; R_%1_I; nasm resolves the braced form to the concatenated name.
%macro RLOAD 1
    mov edi,%{1}_I
    mov esi,%{1}_B
    mov edx,%{1}_P
    call rd_reg_read
%endmacro
%macro RSTORE 2
    mov edi,%{1}_I
    mov esi,%{1}_B
    mov edx,%{1}_P
    mov ecx,%2
    call rd_reg_write
%endmacro
%macro RRMW 3
    mov edi,%{1}_I
    mov esi,%{1}_B
    mov edx,%{1}_P
    mov r8d,%2
    mov r9d,%3
    call rd_reg_rmw
%endmacro
; ----------------------------------------------------------------------------
; rd_delay_ms(edi = milliseconds)
;
; The base has no shared delay helper - every driver package carries its own
; (pol_delay_ms, e1000_delay_ms, stall_ms, xk_mdelay) - so this is the RDNA3
; one. It uses net_now_ms, which is pure RDTSC and needs no I/O port, so it
; works whether or not an ACPI PM timer was found.
; ----------------------------------------------------------------------------
rd_delay_ms:
    push rbx
    push r12
    mov r12d,edi
    call net_now_ms
    mov rbx,rax
.w:
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,r12
    jbe .w
    pop r12
    pop rbx
    ret

; BLOAD/BSTORE for the early registers amdgpu reads as raw BAR5 dword offsets.
%macro BLOAD 1
    mov edi,%1
    call rd_byte_read
%endmacro
%macro BSTORE 2
    mov edi,%1
    mov esi,%2
    call rd_byte_write
%endmacro

; ----------------------------------------------------------------------------
; rd_hdp_flush()
;
; amdgpu_hdp_generic_flush(): WREG32((rmmio_remap.reg_offset +
; KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL) >> 2, 0), then nbio.get_memsize() as the
; read that pushes the write out over PCIe.
; ----------------------------------------------------------------------------
rd_hdp_flush:
    mov rax,[rd_mmio]
    test rax,rax
    jz .done
    mov dword [rax+HDP_MEM_FLUSH_BYTE],0
    mov edi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_I
    mov esi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_B
    mov edx,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_P
    call rd_reg_read
.done:
    ret

; ----------------------------------------------------------------------------
; rd_vram_read(rdi = vram offset, rsi = cpu dst, rdx = size)
; rd_vram_write(rdi = vram offset, rsi = cpu src, rdx = size) -> eax = bytes
;
; amdgpu_device_vram_access(): try the BAR0 aperture up to visible_vram_size,
; then hand the remainder to the MM window.  The MM window needs both the
; offset and the length 4-byte aligned (amdgpu_device.c:737-740), so the tail
; that the aperture could not cover is only walked dword by dword when it
; happens to be aligned; otherwise it is reported as not transferred rather
; than silently corrupted.
; ----------------------------------------------------------------------------
rd_vram_read:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                             ; vram offset
    mov r12,rsi                             ; cpu dst
    mov r13,rdx                             ; total size
    xor r14d,r14d                           ; bytes transferred
    ; count = min(pos + size, visible_vram_size) - pos
    mov rax,rbx
    add rax,r13
    mov r15,[rd_vram_visible]
    cmp rax,r15
    cmova rax,r15
    sub rax,rbx
    jbe .mm_tail
    ; rep movsq and rep movsb copy rsi -> rdi, so the aperture is the *source*
    ; here and the caller's buffer the destination. rd_vram_write below is the
    ; same shape with the two reversed, which is the only difference between them.
    mov rsi,[rd_vram]
    add rsi,rbx
    mov rdi,r12
    mov rcx,rax
    shr rcx,3
    jz .rd_bytes
    rep movsq
.rd_bytes:
    mov rcx,rax
    and rcx,7
    rep movsb
    add r14,rax
.mm_tail:
    ; Anything past visible_vram_size needs the MM window, and that path needs
    ; both the offset and the length dword aligned.  rd_mm_vram_read takes
    ; (rdi = vram offset, rsi = CPU pointer, edx = length): the CPU pointer is
    ; the caller's buffer advanced by what the aperture already copied, not the
    ; remaining length. Passing the length in rsi made the window read write to
    ; address <length>, which for discovery's four-byte signature read is
    ; address 4 rather than rd_sig_tmp.
    cmp r14,r13
    jae .done
    mov r9,r13
    sub r9,r14                              ; remaining bytes
    jz .done
    mov rdi,rbx
    add rdi,r14                             ; vram offset of the tail
    test edi,3
    jnz .done
    test r9d,3
    jnz .done
    mov rsi,r12
    add rsi,r14                             ; cpu dst of the tail
    mov edx,r9d
    call rd_mm_vram_read
    add r14,rdx
.done:
    mov eax,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_vram_write(rdi = vram offset, rsi = cpu src, rdx = size) -> eax = bytes
;
; Same split as the read, plus the HDP flush after the aperture copy:
; memcpy_toio, mb(), flush_hdp, in that order (amdgpu_device_aper_access).
; ----------------------------------------------------------------------------
rd_vram_write:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx
    xor r14d,r14d
    mov rax,rbx
    add rax,r13
    mov r15,[rd_vram_visible]
    cmp rax,r15
    cmova rax,r15
    sub rax,rbx
    jbe .mm_tail
    mov rdi,[rd_vram]
    add rdi,rbx
    mov rsi,r12
    mov rcx,rax
    shr rcx,3
    jz .wr_bytes
    rep movsq
.wr_bytes:
    mov rcx,rax
    and rcx,7
    rep movsb
    add r14,rax
    call rd_hdp_flush
.mm_tail:
    ; Same argument shape as the read tail: rsi is the caller's source advanced
    ; by whatever the aperture already pushed, edx is the remaining length.
    cmp r14,r13
    jae .done
    mov r9,r13
    sub r9,r14                              ; remaining bytes
    jz .done
    mov rdi,rbx
    add rdi,r14                             ; vram offset of the tail
    test edi,3
    jnz .done
    test r9d,3
    jnz .done
    mov rsi,r12
    add rsi,r14                             ; cpu src of the tail
    mov edx,r9d
    call rd_mm_vram_write
    ; rd_mm_vram_write flushes the HDP on the way out, and the flush runs through
    ; rd_reg_read, which clobbers rdx. Take the count back in eax instead.
    add r14,rax
.done:
    mov eax,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_mm_vram_read(rdi = vram offset, rsi = cpu ptr, edx = size)
; rd_mm_vram_write(rdi = vram offset, rsi = cpu ptr, edx = size)
;
; amdgpu_device_mm_access(): per dword, MM_INDEX = (u32)pos | 0x80000000,
; MM_INDEX_HI = pos >> 31 whenever it changes, then MM_DATA.  Both offsets are
; early constants (dword 0x0, 0x6, 0x1 from BAR5), not SOC15 offsets.
; Caller guarantees pos and size are 4-byte aligned.
; ----------------------------------------------------------------------------
rd_mm_vram_read:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi                             ; pos
    mov r12,rsi                             ; cpu ptr
    mov r13d,edx                            ; remaining bytes
    mov r14d,-1                             ; hi = ~0 so the first write always lands
.mm_rd:
    test r13d,r13d
    jz .mm_rd_done
    ; hi = pos >> 31 of the *full* 64-bit position (WREG32(mmMM_INDEX_HI, pos >> 31)).
    ; Deriving it from ebx alone reports every offset below 4 GiB and every one
    ; between 4 and 8 GiB as hi = 0, so a window walk past 4 GiB would keep
    ; addressing the first 4 GiB of VRAM.
    mov rax,rbx
    shr rax,31
    cmp eax,r14d
    je .mm_rd_idx
    mov r14d,eax
    BSTORE MM_INDEX_HI_BYTE,eax
.mm_rd_idx:
    mov eax,ebx
    or eax,MM_INDEX_VRAM_SEL
    BSTORE MM_INDEX_BYTE,eax
    BLOAD MM_DATA_BYTE
    mov [r12],eax
    add r12,4
    add rbx,4
    sub r13d,4
    jmp .mm_rd
.mm_rd_done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

rd_mm_vram_write:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    mov r14d,-1
.mm_wr:
    test r13d,r13d
    jz .mm_wr_done
    mov rax,rbx                             ; hi from the full position, as above
    shr rax,31
    cmp eax,r14d
    je .mm_wr_idx
    mov r14d,eax
    BSTORE MM_INDEX_HI_BYTE,eax
.mm_wr_idx:
    mov eax,ebx
    or eax,MM_INDEX_VRAM_SEL
    BSTORE MM_INDEX_BYTE,eax
    mov eax,[r12]
    BSTORE MM_DATA_BYTE,eax
    add r12,4
    add rbx,4
    sub r13d,4
    jmp .mm_wr
.mm_wr_done:
    call rd_hdp_flush
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; rd_doorbell_write(rdi = doorbell index (byte offset into BAR2), rsi = wptr)
;
; amdgpu_mm_wdoorbell64() writes the 64-bit WPTR at doorbell.cpu_addr + index,
; and doorbell.base is PCI BAR2.  struct amdgpu_doorbell declares that cpu_addr
; as uint32_t * (amdgpu_doorbell.h:42), so ring->doorbell_index is a *dword*
; index: compute ring 0 is (AMDGPU_NAVI10_DOORBELL_MEC_RING0 + 0) << 1 == 6,
; i.e. BAR2 + 24.  Callers pass the already-scaled byte offset from
; QUEUE0_DOORBELL_BYTE so that the scaling is written down exactly once.
; ----------------------------------------------------------------------------
rd_doorbell_write:
    mov rax,[rd_doorbell]
    test rax,rax
    jz .done
    add rax,rdi
    mov [rax],rsi
    mfence
.done:
    ret

; ----------------------------------------------------------------------------
; rd_ip_base_set(rdi = IP slot, esi = BASE_IDX, edx = base in dwords)
; ----------------------------------------------------------------------------
rd_ip_base_set:
    mov eax,edi
    imul eax,IP_SEG_COUNT
    add eax,esi
    mov [rd_ip_base+rax*4],edx
    ret

; ----------------------------------------------------------------------------
; rd_ip_base_get(rdi = IP slot, esi = BASE_IDX) -> eax = base in dwords
; ----------------------------------------------------------------------------
rd_ip_base_get:
    mov eax,edi
    imul eax,IP_SEG_COUNT
    add eax,esi
    mov eax,[rd_ip_base+rax*4]
    ret
