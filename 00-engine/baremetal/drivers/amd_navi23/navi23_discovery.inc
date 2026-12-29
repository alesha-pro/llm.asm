; ============================================================================
; drivers/amd_navi23/navi23_discovery.inc - Pure x86-64 NASM IP_DISCOVERY parser
;
; Reusable across UEFI Boot Services (M1-M3), bare-metal loader (M4), and host
; ELF64 unit tests. Zero UEFI or OS dependencies. Standard SysV x86-64 ABI.
;
; Public functions:
;   nv23_checksum16(rdi = ptr, rsi = byte_len) -> eax (16-bit byte sum)
;   nv23_parse_discovery(rdi = bin_ptr, rsi = bin_len, rdx = out_info) -> eax
;       Returns NV23_DISC_OK (0) on success, or NV23_DISC_ERR_* (1..14).
;       Always zeroes `out_info` (NV23_DISC_INFO_SIZE bytes) when non-NULL.
;   nv23_slot_reg_byte_off(rdi = info, esi = slot_idx, edx = base_idx,
;                          ecx = reg_dword_off) -> eax (BAR5 byte offset, or -1)
; ============================================================================

; ----------------------------------------------------------------------------
; nv23_checksum16(rdi = ptr, rsi = len) -> eax = uint16_t sum of bytes
; Leaf function; preserves all callee-saved registers.
; ----------------------------------------------------------------------------
nv23_checksum16:
    xor eax,eax
    test rsi,rsi
    jz .done
    xor ecx,ecx
.loop:
    movzx edx,byte [rdi+rcx]
    add eax,edx
    inc rcx
    cmp rcx,rsi
    jb .loop
    and eax,0xffff
.done:
    ret

; ----------------------------------------------------------------------------
; nv23_hwid_to_slot(edi = hw_id) -> eax = slot index 0..11, or -1
; Leaf function; clobbers eax only.
; ----------------------------------------------------------------------------
nv23_hwid_to_slot:
    cmp edi,HWID_GC
    je .s_gc
    cmp edi,HWID_SDMA0
    je .s_sdma0
    cmp edi,HWID_SDMA1
    je .s_sdma1
    cmp edi,HWID_MP0
    je .s_mp0
    cmp edi,HWID_MP1
    je .s_mp1
    cmp edi,HWID_MMHUB
    je .s_mmhub
    cmp edi,HWID_ATHUB
    je .s_athub
    cmp edi,HWID_OSSSYS
    je .s_osssys
    cmp edi,HWID_HDP
    je .s_hdp
    cmp edi,HWID_NBIF
    je .s_nbif
    cmp edi,HWID_SMUIO
    je .s_smuio
    cmp edi,HWID_THM
    je .s_thm
    mov eax,-1
    ret
.s_gc:      mov eax,NV23_SLOT_GC
            ret
.s_sdma0:   mov eax,NV23_SLOT_SDMA0
            ret
.s_sdma1:   mov eax,NV23_SLOT_SDMA1
            ret
.s_mp0:     mov eax,NV23_SLOT_MP0
            ret
.s_mp1:     mov eax,NV23_SLOT_MP1
            ret
.s_mmhub:   mov eax,NV23_SLOT_MMHUB
            ret
.s_athub:   mov eax,NV23_SLOT_ATHUB
            ret
.s_osssys:  mov eax,NV23_SLOT_OSSSYS
            ret
.s_hdp:     mov eax,NV23_SLOT_HDP
            ret
.s_nbif:    mov eax,NV23_SLOT_NBIF
            ret
.s_smuio:   mov eax,NV23_SLOT_SMUIO
            ret
.s_thm:     mov eax,NV23_SLOT_THM
            ret

; ----------------------------------------------------------------------------
; nv23_slot_reg_byte_off(rdi = info, esi = slot_idx, edx = base_idx,
;                        ecx = reg_dword_off) -> eax = BAR5 byte offset, or -1
; Rejects missing slots, out-of-range base_idx, or overflow past 32-bit byte off.
; ----------------------------------------------------------------------------
nv23_slot_reg_byte_off:
    test rdi,rdi
    jz .bad
    cmp esi,NV23_SLOT_COUNT
    jae .bad
    cmp edx,NV23_MAX_BASES
    jae .bad
    mov eax,esi
    shl eax,5                           ; slot_idx * 32
    lea r8,[rdi+NV23_DISC_SLOTS+rax]
    cmp byte [r8+NV23_SLOT_PRESENT],0
    je .bad
    movzx eax,byte [r8+NV23_SLOT_NUM_BASES]
    cmp edx,eax
    jae .bad
    mov eax,[r8+NV23_SLOT_BASES+rdx*4]  ; base dword offset
    mov r9d,ecx
    add rax,r9                          ; 64-bit dword sum
    cmp rax,0x3fffffff                  ; must fit in positive u32 after *4
    ja .bad
    shl eax,2
    ret
.bad:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; nv23_parse_discovery(rdi = bin_ptr, rsi = bin_len, rdx = out_info) -> eax
;
; Stack frame: 6 pushes (48 B) + sub rsp, 24 = 72 B (entry rsp % 16 == 8 ->
; rsp % 16 == 0 before every call).
; Locals:
;   [rsp+0]  = qword bin_size (validated <= bin_len)
;   [rsp+8]  = qword elem_stride (4 or 8 bytes per base_address)
;   [rsp+16] = dword num_dies
;   [rsp+20] = dword die_idx
; ----------------------------------------------------------------------------
nv23_parse_discovery:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24

    mov r12,rdi                         ; r12 = bin_ptr
    mov r13,rsi                         ; r13 = bin_len
    mov r14,rdx                         ; r14 = out_info

    ; Always zero out_info if non-NULL
    test r14,r14
    jz .err_null
    mov rdi,r14
    xor eax,eax
    mov ecx,NV23_DISC_INFO_SIZE/8
    rep stosq

    test r12,r12
    jz .err_null
    cmp r13,BHDR_V2_PREFIX_SIZE
    jb .err_too_small

    ; 1. Validate binary_header signature & version
    cmp dword [r12+BHDR_SIGNATURE],BINARY_SIGNATURE
    jne .err_bin_sig

    movzx eax,word [r12+BHDR_VER_MAJOR]
    movzx ecx,word [r12+BHDR_VER_MINOR]
    mov [r14+NV23_DISC_BIN_MAJ],ax
    mov [r14+NV23_DISC_BIN_MIN],cx

    movzx ebx,word [r12+BHDR_BINARY_SIZE]
    mov [r14+NV23_DISC_BIN_SIZE],bx
    cmp rbx,r13
    ja .err_bin_size
    mov [rsp+0],rbx                     ; saved binary_size

    ; Locate table_list[0] (IP_DISCOVERY) based on version_major (0/1 vs 2)
    cmp eax,2
    je .ver2
    cmp eax,1
    ja .err_bin_ver
    cmp rbx,BHDR_V1_MIN_SIZE
    jb .err_bin_size
    lea r15,[r12+BHDR_TABLE_LIST_V1]    ; r15 = &table_list[IP_DISCOVERY]
    jmp .check_bin_csum

.ver2:
    cmp rbx,BHDR_V2_PREFIX_SIZE+TINFO_ENTRY_SIZE
    jb .err_bin_size
    movzx ecx,word [r12+BHDR_V2_NUM_TABLES]
    test ecx,ecx
    jz .err_bin_size
    lea rax,[rcx*8+BHDR_V2_PREFIX_SIZE]
    cmp rax,rbx
    ja .err_bin_size
    lea r15,[r12+BHDR_TABLE_LIST_V2]

.check_bin_csum:
    ; 2. Verify binary_header 16-bit byte checksum over [BHDR_CSUM_START .. binary_size)
    lea rdi,[r12+BHDR_CSUM_START]
    mov rsi,[rsp+0]
    sub rsi,BHDR_CSUM_START
    call nv23_checksum16
    movzx ecx,word [r12+BHDR_CHECKSUM]
    cmp eax,ecx
    jne .err_bin_csum

    ; 3. Validate IP_DISCOVERY table_info bounds and header
    movzx ebp,word [r15+TINFO_OFFSET]   ; rbp = ipd_off
    movzx ecx,word [r15+TINFO_SIZE]     ; rcx = table_info.size (informational)
    test ebp,ebp
    jz .err_tbl_bounds
    mov rax,[rsp+0]                     ; binary_size
    lea rdx,[rbp+IHDR_STRUCT_SIZE]
    cmp rdx,rax
    ja .err_tbl_bounds

    lea rbx,[r12+rbp]                   ; rbx = ip_discovery_header*
    cmp dword [rbx+IHDR_SIGNATURE],DISCOVERY_TABLE_SIGNATURE
    jne .err_ipd_sig

    movzx edx,word [rbx+IHDR_SIZE]      ; ihdr->size
    cmp edx,IHDR_STRUCT_SIZE
    jb .err_tbl_bounds
    lea rax,[rbp+rdx]
    cmp rax,[rsp+0]
    ja .err_tbl_bounds

    mov [r14+NV23_DISC_IPD_OFF],ebp
    mov [r14+NV23_DISC_IPD_SIZE],edx
    movzx eax,word [rbx+IHDR_VERSION]
    mov [r14+NV23_DISC_IPD_VER],ax
    mov eax,[rbx+IHDR_ID]
    mov [r14+NV23_DISC_IPD_ID],eax

    ; 4. Verify IP_DISCOVERY table checksum (matches amdgpu_discovery_table_check)
    mov rdi,rbx
    mov rsi,rdx                         ; ihdr->size
    call nv23_checksum16
    movzx ecx,word [r15+TINFO_CHECKSUM]
    cmp eax,ecx
    jne .err_ipd_csum

    ; Determine 32-bit vs 64-bit base_address stride (v4 bit 0)
    mov qword [rsp+8],4
    cmp word [rbx+IHDR_VERSION],4
    jne .chk_dies
    test word [rbx+IHDR_FLAGS],1
    jz .chk_dies
    mov qword [rsp+8],8
    mov dword [r14+NV23_DISC_FLAGS],1

.chk_dies:
    movzx eax,word [rbx+IHDR_NUM_DIES]
    test eax,eax
    jz .err_num_dies
    cmp eax,DISCOVERY_MAX_DIES
    ja .err_num_dies
    mov [r14+NV23_DISC_NUM_DIES],ax
    mov [rsp+16],eax                    ; num_dies
    mov dword [rsp+20],0                ; die_idx = 0

    ; 5. Walk each die and its variable-length IP entries
    ; rbx = ihdr, r12 = bin_ptr, r14 = out_info
.die_loop:
    mov ecx,[rsp+20]
    cmp ecx,[rsp+16]
    jae .dies_done

    ; die_info[die_idx] at rbx + IHDR_DIE_INFO + die_idx*4
    movzx eax,word [rbx+IHDR_DIE_INFO+rcx*4+DINFO_DIE_OFFSET]
    lea rdx,[rax+DHDR_STRUCT_SIZE]
    cmp rdx,[rsp+0]
    ja .err_die_bounds

    ; die_header at r12 + die_offset
    lea rsi,[r12+rax]
    movzx edx,word [rsi+DHDR_DIE_ID]
    cmp edx,ecx
    jne .err_die_id

    movzx r15d,word [rsi+DHDR_NUM_IPS]  ; r15d = remaining IPs on this die
    lea rbp,[rax+DHDR_STRUCT_SIZE]      ; rbp = current ip_offset in discovery_bin

.ip_loop:
    test r15d,r15d
    jz .next_die

    lea rdx,[rbp+IP_BASE_ADDRS]
    cmp rdx,[rsp+0]
    ja .err_ip_bounds

    lea rsi,[r12+rbp]                   ; rsi = struct ip*
    movzx r8d,byte [rsi+IP_NUM_BASES]   ; r8 = num_base_address
    mov rax,r8
    imul rax,[rsp+8]                    ; num_bases * (4 or 8)
    add rdx,rax                         ; rdx = next_ip_offset
    cmp rdx,[rsp+0]
    ja .err_ip_bounds

    inc word [r14+NV23_DISC_TOTAL_IPS]

    movzx edi,word [rsi+IP_HW_ID]
    cmp edi,HWID_UMC
    jne .chk_slot
    inc word [r14+NV23_DISC_UMC_COUNT]
    jmp .advance_ip

.chk_slot:
    ; Track instance 0 for each core IP block (all Navi 23 core blocks are inst 0)
    cmp byte [rsi+IP_INSTANCE],0
    jne .advance_ip
    call nv23_hwid_to_slot
    test eax,eax
    js .advance_ip

    ; Populate slot: r9 = &out_info->slots[eax]
    mov ecx,eax
    mov r10d,1
    shl r10d,cl
    or [r14+NV23_DISC_TRACKED_MASK],r10w
    shl eax,5                           ; * 32
    lea r9,[r14+NV23_DISC_SLOTS+rax]

    mov byte [r9+NV23_SLOT_PRESENT],1
    mov al,[rsi+IP_MAJOR]
    mov [r9+NV23_SLOT_MAJOR],al
    mov al,[rsi+IP_MINOR]
    mov [r9+NV23_SLOT_MINOR],al
    mov al,[rsi+IP_REVISION]
    mov [r9+NV23_SLOT_REV],al
    mov [r9+NV23_SLOT_ORIG_BASES],r8b
    mov [r9+NV23_SLOT_HW_ID],di

    ; Copy up to NV23_MAX_BASES (6) base addresses as u32
    mov ecx,r8d
    cmp ecx,NV23_MAX_BASES
    jbe .cnt_ok
    mov ecx,NV23_MAX_BASES
.cnt_ok:
    mov [r9+NV23_SLOT_NUM_BASES],cl
    xor r10d,r10d
    mov r11,[rsp+8]                     ; stride 4 or 8
    lea rdi,[rsi+IP_BASE_ADDRS]
.copy_base:
    cmp r10d,ecx
    jae .advance_ip
    cmp r11,8
    jne .copy_lo
    cmp dword [rdi+4],0                 ; reject v4 64-bit base_address > 4 GiB dwords
    jne .err_ip_bounds
.copy_lo:
    mov eax,[rdi]                       ; low 32 bits of base address (dword index)
    mov [r9+NV23_SLOT_BASES+r10*4],eax
    add rdi,r11
    inc r10d
    jmp .copy_base

.advance_ip:
    mov rbp,rdx                         ; ip_offset = next_ip_offset
    dec r15d
    jmp .ip_loop

.next_die:
    inc dword [rsp+20]
    jmp .die_loop

.dies_done:
    ; Verify minimum required IP blocks for Navi 23 compute are present
    movzx eax,word [r14+NV23_DISC_TRACKED_MASK]
    and eax,NV23_REQUIRED_MASK
    cmp eax,NV23_REQUIRED_MASK
    jne .err_missing_ip

    xor eax,eax                         ; NV23_DISC_OK
    jmp .out

.err_null:       mov eax,NV23_DISC_ERR_NULL
                 jmp .out
.err_too_small:  mov eax,NV23_DISC_ERR_TOO_SMALL
                 jmp .out
.err_bin_sig:    mov eax,NV23_DISC_ERR_BIN_SIG
                 jmp .out
.err_bin_ver:    mov eax,NV23_DISC_ERR_BIN_VER
                 jmp .out
.err_bin_size:   mov eax,NV23_DISC_ERR_BIN_SIZE
                 jmp .out
.err_bin_csum:   mov eax,NV23_DISC_ERR_BIN_CSUM
                 jmp .out
.err_tbl_bounds: mov eax,NV23_DISC_ERR_TBL_BOUNDS
                 jmp .out
.err_ipd_sig:    mov eax,NV23_DISC_ERR_IPD_SIG
                 jmp .out
.err_ipd_csum:   mov eax,NV23_DISC_ERR_IPD_CSUM
                 jmp .out
.err_num_dies:   mov eax,NV23_DISC_ERR_NUM_DIES
                 jmp .out
.err_die_bounds: mov eax,NV23_DISC_ERR_DIE_BOUNDS
                 jmp .out
.err_die_id:     mov eax,NV23_DISC_ERR_DIE_ID
                 jmp .out
.err_ip_bounds:  mov eax,NV23_DISC_ERR_IP_BOUNDS
                 jmp .out
.err_missing_ip: mov eax,NV23_DISC_ERR_MISSING_IP

.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
