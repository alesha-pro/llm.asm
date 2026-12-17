; ============================================================================
; drivers/amd_rdna3/rdna3_discovery.inc - read the IP discovery table from VRAM
;
; This is what makes the (index, BASE_IDX, IP slot) register layer resolve to
; real addresses instead of the fallbacks in rdna3_regs.inc.  amdgpu does the
; same thing before it touches a single GC register:
;
;   amdgpu_discovery_get_tmr_info()  (amdgpu_discovery.c:307-396)
;     - waits up to 2 s for MP0_SMN_C2PMSG_33 bit 31 (IFWI init)
;     - vram_size_MiB = RREG32(mmRCC_CONFIG_MEMSIZE); 0 means no VRAM
;     - default TMR: offset = (vram_size << 20) - DISCOVERY_TMR_OFFSET,
;                    size   = DISCOVERY_TMR_SIZE (10 KiB)
;     - if the signature at that offset is BINARY_SIGNATURE, use it as-is
;     - else DRIVER_SCRATCH_2 gives a TMR size and DRIVER_SCRATCH_0/1 the
;       64-bit offset, which amdgpu calls the "preferred" interface
;   amdgpu_discovery_init()
;     - checks binary_signature == BINARY_SIGNATURE (0x28211407)
;   amdgpu_discovery_reg_base_init()  (:1835-2056)
;     - table_info[IP_DISCOVERY] from binary_header (v0/v1) or binary_header_v2
;     - ip_discovery_header at that offset, signature DISCOVERY_TABLE_SIGNATURE
;     - per die: die_header at die_info[i].die_offset, then num_ips entries
;     - per entry: hw_id, instance, num_base_address, then num_base_address
;       base addresses (32-bit, or 64-bit truncated to the low 30 bits)
;     - stride is 8 + 4*n for 32-bit bases and 8 + 8*n for 64-bit bases
;
; The three IPs this driver addresses are GC (HWID 11), MMHUB (34) and NBIF
; (108); everything else in the table is skipped.
; ============================================================================

; ----------------------------------------------------------------------------
; rd_discovery_load() -> eax = 1 table parsed / 0 not available
;
; Fills rd_ip_base[] for IP_GC, IP_MMHUB and IP_NBIO.  Whatever the table does
; not provide keeps the fallback rdna3_probe seeded, so a partial table still
; leaves a driver that addresses something sane rather than nothing.
; ----------------------------------------------------------------------------
rd_discovery_load:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; --- wait for IFWI, the same 2 s bound amdgpu uses ---------------------
    xor ebx,ebx
.ifwi:
    cmp ebx,2000
    jae .tmr
    BLOAD R_EARLY_MP0_SMN_C2PMSG_33_BYTE
    test eax,0x80000000
    jnz .tmr
    inc ebx
    jmp .ifwi

.tmr:
    ; --- default TMR location from MEMSIZE ---------------------------------
    mov edi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_I
    mov esi,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_B
    mov edx,R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_P
    call rd_reg_read
    cmp eax,0xFFFFFFFF
    je .fail
    test eax,eax
    jz .fail                        ; no VRAM: the TMR lives in system RAM
    mov rcx,rax
    shl rcx,20
    sub rcx,DISCOVERY_TMR_OFFSET    ; offset = vram_bytes - 64 KiB
    mov [rd_disc_off],rcx
    mov qword [rd_disc_size],DISCOVERY_TMR_SIZE

    ; --- if that offset already carries the signature, use it as-is --------
    mov rdi,rcx
    lea rsi,[rd_sig_tmp]
    mov edx,4
    call rd_vram_read
    cmp eax,4
    jb .scratch_tmr
    mov eax,[rd_sig_tmp]
    cmp eax,DISCOVERY_BINARY_SIGNATURE
    je .read_tmr

    ; --- otherwise DRIVER_SCRATCH_2 gives a size, 0/1 the 64-bit offset ----
.scratch_tmr:
    BLOAD R_EARLY_DRIVER_SCRATCH_2_BYTE
    test eax,eax
    jz .fail                        ; no TMR described anywhere
    mov [rd_disc_size],rax
    cmp rax,DISCOVERY_TMR_SIZE
    jbe .size_ok
    mov qword [rd_disc_size],DISCOVERY_TMR_SIZE
.size_ok:
    BLOAD R_EARLY_DRIVER_SCRATCH_0_BYTE
    mov [rd_disc_off],rax
    BLOAD R_EARLY_DRIVER_SCRATCH_1_BYTE
    shl rax,32
    or [rd_disc_off],rax

.read_tmr:
    ; --- pull the TMR into the static buffer -------------------------------
    mov rdi,[rd_disc_off]
    lea rsi,[rd_disc_buf]
    mov rdx,[rd_disc_size]
    call rd_vram_read
    mov rcx,[rd_disc_size]
    cmp rax,rcx
    jb .fail                        ; short read
    mov eax,[rd_disc_buf+BH_BINARY_SIGNATURE]
    cmp eax,DISCOVERY_BINARY_SIGNATURE
    jne .fail

    ; --- table_info[IP_DISCOVERY]: v0/v1 header or v2 header --------------
    movzx eax,word [rd_disc_buf+BH_VERSION_MAJOR]
    mov ebx,BH_TABLE_LIST
    cmp eax,2
    jb .have_list
    ja .fail                        ; amdgpu rejects anything above 2 as well
    mov ebx,BH2_TABLE_LIST
.have_list:
    ; IP_DISCOVERY is table 0, so its table_info sits at the start of the list.
    movzx rbx,word [rd_disc_buf+rbx+TI_OFFSET]

    ; --- ip_discovery_header -----------------------------------------------
    mov eax,[rd_disc_buf+rbx+IDH_SIGNATURE]
    cmp eax,DISCOVERY_TABLE_SIGNATURE
    jne .fail
    movzx r12d,word [rd_disc_buf+rbx+IDH_VERSION]
    movzx r13d,word [rd_disc_buf+rbx+IDH_NUM_DIES]
    test r13d,r13d
    jz .fail
    cmp r13d,16
    jbe .dies_ok
    mov r13d,16                     ; die_info[] only has 16 slots
.dies_ok:
    ; base_addr_64_bit only exists from version 4; amdgpu reads the bit
    ; unconditionally, and a v<=3 header leaves that byte as zero padding.
    xor r14d,r14d
    cmp r12d,4
    jb .no64
    movzx r14d,byte [rd_disc_buf+rbx+IDH_BASE_ADDR_64_BIT]
    and r14d,1
.no64:
    xor r15d,r15d                   ; die index
.die:
    cmp r15d,r13d
    jae .done
    movzx ecx,word [rd_disc_buf+rbx+IDH_DIE_INFO+r15*4] ; die_info[i].die_offset
    movzx edx,word [rd_disc_buf+rcx+2]                  ; die_header.num_ips
    lea r12,[rd_disc_buf+rcx+DIE_HEADER_SIZE]           ; first ip entry
    xor ebx,ebx                       ; ip index
.ip:
    cmp ebx,edx
    jae .next_die
    movzx eax,word [r12+IPH_HW_ID]
    movzx r8d,byte [r12+IPH_NUM_BASE_ADDR]
    cmp eax,HWID_GC
    je .slot_gc
    cmp eax,HWID_MMHUB
    je .slot_mmhub
    cmp eax,HWID_NBIF
    je .slot_nbif
    jmp .next_ip
.slot_gc:
    mov r9d,IP_GC
    jmp .base
.slot_mmhub:
    mov r9d,IP_MMHUB
    jmp .base
.slot_nbif:
    mov r9d,IP_NBIO
.base:
    xor ecx,ecx                       ; BASE_IDX
.base_loop:
    cmp ecx,r8d
    jae .next_ip
    cmp ecx,IP_SEG_COUNT
    jae .next_ip
    cmp r14d,0
    jz .base32
    mov eax,[r12+IPH_BASE_ADDR+rcx*8]     ; 64-bit base, low 32 bits
    and eax,IP_BASE_ADDR_MASK             ; amdgpu keeps only bits [29:0]
    jmp .base_store
.base32:
    mov eax,[r12+IPH_BASE_ADDR+rcx*4]
.base_store:
    mov edi,r9d
    mov esi,ecx
    mov edx,eax
    call rd_ip_base_set
    inc ecx
    jmp .base_loop

.next_ip:
    ; stride = 8 + (4 or 8) * num_base_address
    movzx eax,byte [r12+IPH_NUM_BASE_ADDR]
    cmp r14d,0
    jz .stride32
    shl eax,3
    jmp .stride_go
.stride32:
    shl eax,2
.stride_go:
    add eax,IPH_HEADER_SIZE
    add r12,rax
    inc ebx
    jmp .ip

.next_die:
    inc r15d
    jmp .die

.done:
    mov byte [rd_disc_ok],1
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
