; ============================================================================
; drivers/amd_navi23/navi23_m1.asm - Bare-Metal AMD Navi 23 M1 UEFI Probe
;
; Standalone UEFI Boot Services application (pure NASM, zero Linux, zero
; ExitBootServices, zero port I/O, zero PCI config writes).
;
; Default build is 100% strictly read-only:
;   - PCI config reads only via EFI_PCI_IO_PROTOCOL.Pci.Read
;   - BAR discovery only via EFI_PCI_IO_PROTOCOL.GetBarAttributes
;   - MMIO / VRAM reads only via EFI_PCI_IO_PROTOCOL.Mem.Read (BAR5 / BAR0)
;   - Optional -DNV23_ALLOW_MM_INDEX=1 enables non-ReBAR indirect VRAM read
;     writing ONLY mmMM_INDEX (BAR5+0x0000) and mmMM_INDEX_HI (BAR5+0x0018).
;
; Steps:
;   B0: PCI enumeration, Navi 23 SKU match, BAR0/BAR2/BAR5 validation.
;   B1: Pre-discovery BAR5 MMIO audit (RCC_CONFIG_MEMSIZE, IFWI C2PMSG_33).
;   B2: Read 10 KiB IP_DISCOVERY from VRAM top - 64 KiB and parse all IPs.
;   B3: IP-resolved BAR5 MMIO audit (NBIF, GC/GFXHUB, MMHUB, MP0/PSP, HDP, THM).
;
; Test seams (never present in hardware images; rejected by nv23_audit.py):
;   -DNV23_SIM       Simulated Navi 23 behind QEMU edu PCI device (1234:11e8).
;   -DNV23_FAULT=N   Inject fault N in SIM mode.
;   -DNV23_HOLD_S=N  Hold seconds before returning EFI_SUCCESS (default 10).
; ============================================================================

%include "efi_header.inc"
%ifdef NV23_MAP
[map symbols NV23_MAP]
%endif

%ifndef NV23_HOLD_S
%define NV23_HOLD_S 10
%endif
%ifdef NV23_SIM
%define NV23_SIM_ID 0x11e81234          ; QEMU edu PCI device (1234:11e8)
%endif

%include "drivers/amd_navi23/navi23_regs.inc"

; UEFI 2.10 Boot Services and Protocol member offsets (x86-64)
%define ST_CON_IN                       48
%define ST_CON_OUT                      64
%define ST_BOOT_SERVICES                96
%define BS_FREE_POOL                    72
%define BS_CREATE_EVENT                 80
%define BS_SET_TIMER                    88
%define BS_WAIT_FOR_EVENT               96
%define BS_CLOSE_EVENT                  112
%define BS_HANDLE_PROTOCOL              152
%define BS_STALL                        248
%define BS_LOCATE_HANDLE_BUFFER         312
%define CON_IN_READ_KEY                 8
%define CON_IN_WAIT_FOR_KEY             16
%define CON_OUT_OUTPUT_STRING           8
%define CON_OUT_CLEAR_SCREEN            48
%define PCI_IO_MEM_READ                 16
%define PCI_IO_MEM_WRITE                24
%define PCI_IO_PCI_READ                 48
%define PCI_IO_GET_LOCATION             112
%define PCI_IO_GET_BAR_ATTRIBUTES       128
%define WIDTH_UINT32                    2
%define BY_PROTOCOL                     2
%define EVT_TIMER                       0x80000000
%define TIMER_RELATIVE                  2
%define WIDE_CHARS                      160
%define BAR0_READ_CHUNK_DW              256     ; 1 KiB per PciIo->Mem.Read call

; ----------------------------------------------------------------------------
; efi_call: rax = EFI function pointer, args in SysV (rdi, rsi, rdx, rcx, r8, r9)
; Single indirect call site in the entire binary (verified by nv23_audit.py).
; ----------------------------------------------------------------------------
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,48
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
    call rax
    leave
    ret

%macro boot_call 1
    mov rax,[bs]
    mov rax,[rax+%1]
    call efi_call
%endmacro

%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro

; ----------------------------------------------------------------------------
; UEFI entry point (MS x64 ABI: rcx = ImageHandle, rdx = SystemTable)
; 8 pushes (64 B) + sub rsp, 8 = 72 B -> rsp % 16 == 0 before every call.
; ----------------------------------------------------------------------------
entry:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    cld

    mov rax,[rdx+ST_CON_IN]
    mov [con_in],rax
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax

    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call

    say k_banner
%ifdef NV23_SIM
    say k_sim_banner
%endif
%ifdef NV23_ALLOW_MM_INDEX
    say k_mmidx_banner
%endif

    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc_err
    jmp .done_hold

.relocated:
    call run_m1

.done_hold:
    call hold_capture
    say k_exit_x0
    xor eax,eax                         ; EFI_SUCCESS
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Reusable driver modules (shared across M1-M4 and native tests)
; Included before step_b0_pci so GPU_PCI_* constants are defined before use.
; ----------------------------------------------------------------------------
%include "hal/gpu_ops.inc"
%include "drivers/amd_navi23/navi23_discovery.inc"
%ifdef NV23_SIM
%include "drivers/amd_navi23/navi23_sim.inc"
%endif

; ----------------------------------------------------------------------------
; run_m1: Execute B0 -> B1 -> B2 -> B3 sequentially.
; ----------------------------------------------------------------------------
run_m1:
    push rbx
    push r12
    sub rsp,8                           ; 16 B + 8 B = 24 B -> aligned

    call step_b0_pci
    test eax,eax
    jz .out

    call step_b1_mmio_pre
    test eax,eax
    jz .out

    call step_b2_discovery
    test eax,eax
    jz .out

    call step_b3_mmio_audit
    test eax,eax
    jz .out

    say k_m1_pass
    cmp byte [used_mm_index],0
    je .pass_ro
    say k_mode_mmidx
    jmp .pass_nl
.pass_ro:
    say k_mode_ro
.pass_nl:
    say k_nl

.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; step_b0_pci: Locate Navi 23 PCI display controller, print SKU + BAR0..BAR5.
; Returns eax = 1 on success, 0 on failure / no GPU found.
; ----------------------------------------------------------------------------
step_b0_pci:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b0_hdr
    mov byte [found_gpu],0
    mov byte [used_mm_index],0

    ; Clear recorded BAR tables (6 entries * 8 B)
    lea rdi,[bar_base]
    xor eax,eax
    mov ecx,18                          ; bar_base(6) + bar_len(6) + bar_flags(6)
    rep stosq

    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jns .located
    mov r12,rax
    say k_e_locate
    mov rax,r12
    mov ecx,16
    call print_hex
    say k_nl
    xor eax,eax
    jmp .out

.located:
    say k_pci_handles
    mov rax,[handle_count]
    call print_dec
    say k_nl

    xor ebx,ebx
.scan:
    cmp rbx,[handle_count]
    jae .scan_done

    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .next_handle

    xor edx,edx
    lea r8,[cfg_id]
    call cfg_read32
    js .next_handle

    mov edx,8
    lea r8,[cfg_class]
    call cfg_read32
    js .next_handle

%ifdef NV23_SIM
    cmp dword [cfg_id],NV23_SIM_ID
    jne .chk_disp_print
    jmp .matched
.chk_disp_print:
    cmp byte [cfg_class+3],3
    jne .next_handle
    call show_pci_dev
    say k_skip_nl
    jmp .next_handle
%else
    cmp byte [cfg_class+3],3
    jne .next_handle
    call show_pci_dev
    mov eax,[cfg_id]
    call gpu_match_pci_id
    test rax,rax
    jnz .matched_hw
    say k_skip_nl
    jmp .next_handle
%endif

.matched_hw:
    mov [sku_entry],rax
    say k_match_nl
    mov byte [found_gpu],1
    jmp .scan_done

%ifdef NV23_SIM
.matched:
    call show_pci_dev
    say k_sim_match_nl
    mov eax,0x73ff1002
    call gpu_match_pci_id
    mov [sku_entry],rax
    mov byte [found_gpu],1
    jmp .scan_done
%endif

.next_handle:
    inc rbx
    jmp .scan

.scan_done:
    mov rdi,[handles]
    test rdi,rdi
    jz .chk_found
    boot_call BS_FREE_POOL
.chk_found:
    cmp byte [found_gpu],0
    jne .inspect_gpu
    say k_no_gpu
    xor eax,eax
    jmp .out

.inspect_gpu:
%ifdef NV23_SIM
    call sim_setup
%endif
    ; Print SKU metadata from gpu_pci_id_table
    mov r12,[sku_entry]
    test r12,r12
    jz .read_cfg
    lea r13,[gpu_pci_id_table]
    say k_sku_lbl
    mov edx,[r12+GPU_PCI_NAME_OFF]
    lea rdi,[r13+rdx]
    call puts
    say k_space
    mov edx,[r12+GPU_PCI_TDP_OFF]
    lea rdi,[r13+rdx]
    call puts
    say k_nl
    say k_indent
    mov edx,[r12+GPU_PCI_ARCH_OFF]
    lea rdi,[r13+rdx]
    call puts
    say k_nl

.read_cfg:
    mov edx,0x2c
    lea r8,[cfg_subsys]
    call cfg_read32
    mov edx,4
    lea r8,[cfg_cmd]
    call cfg_read32
%ifdef NV23_SIM
    call sim_patch_cfg
%endif

    say k_subsys_lbl
    movzx eax,word [cfg_subsys]
    mov ecx,4
    call print_hex
    say k_colon
    movzx eax,word [cfg_subsys+2]
    mov ecx,4
    call print_hex
    say k_cmd_lbl
    movzx eax,word [cfg_cmd]
    mov ecx,4
    call print_hex
    say k_stat_lbl
    movzx eax,word [cfg_cmd+2]
    mov ecx,4
    call print_hex
    say k_nl

    ; Enumerate BAR0..BAR5 via PciIo->GetBarAttributes
    xor r12d,r12d
.bar_loop:
    mov rdi,[pci_io]
    mov esi,r12d
    xor edx,edx
    lea rcx,[bar_desc_ptr]
    mov rax,[rdi+PCI_IO_GET_BAR_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .next_bar
    call record_bar
    mov rdi,[bar_desc_ptr]
    boot_call BS_FREE_POOL
.next_bar:
    inc r12d
    cmp r12d,6
    jb .bar_loop

%ifdef NV23_SIM
    call sim_setup_bars
%endif

    ; Print all populated BARs (use RIP-relative base pointers for PIC safety)
    xor r12d,r12d
.print_bar:
    lea r13,[bar_len]
    mov rax,[r13+r12*8]
    test rax,rax
    jz .next_pbar
    say k_bar_lbl
    mov eax,r12d
    mov ecx,1
    call print_hex
    lea r13,[bar_flags]
    mov r14,[r13+r12*8]
    test r14b,1
    jnz .pbar_io
    say k_mem_lbl
    test r14b,2
    jz .pbar_addr
    say k_pref_lbl
    jmp .pbar_addr
.pbar_io:
    say k_io_lbl
.pbar_addr:
    say k_base_lbl
    lea r13,[bar_base]
    mov rax,[r13+r12*8]
    mov ecx,16
    call print_hex
    say k_len_lbl
    lea r13,[bar_len]
    mov rax,[r13+r12*8]
    mov ecx,16
    call print_hex
    say k_nl
.next_pbar:
    inc r12d
    cmp r12d,6
    jb .print_bar

    ; Dynamically map UEFI PciIo BAR indices (EDK2 compresses 64-bit BARs:
    ; VRAM=0, Doorbell=1, IO=2, MMIO=3; raw PCI/SIM uses 0, 2, 5).
    mov dword [vram_bar_idx],-1
    mov dword [db_bar_idx],-1
    mov dword [mmio_bar_idx],-1
    xor r12d,r12d
.resolve_bars:
    lea r13,[bar_len]
    mov rax,[r13+r12*8]
    test rax,rax
    jz .next_rbar
    lea r13,[bar_flags]
    mov r14,[r13+r12*8]
    test r14b,1                         ; skip I/O BARs
    jnz .next_rbar
    test r14b,2                         ; prefetchable vs non-prefetchable MEM
    jnz .rbar_pref
    cmp rax,NV23_MMIO_MIN_LEN
    jb .next_rbar
    cmp dword [mmio_bar_idx],-1
    jne .next_rbar
    mov [mmio_bar_idx],r12d
    jmp .next_rbar
.rbar_pref:
    cmp dword [vram_bar_idx],-1
    jne .rbar_db
    cmp rax,0x10000000                  ; at least 256 MiB VRAM window
    jb .rbar_db
    mov [vram_bar_idx],r12d
    jmp .next_rbar
.rbar_db:
    cmp dword [db_bar_idx],-1
    jne .next_rbar
    cmp rax,0x1000
    jb .next_rbar
    mov [db_bar_idx],r12d
.next_rbar:
    inc r12d
    cmp r12d,6
    jb .resolve_bars

    ; Validate PCI MEM_DECODE, MMIO BAR (>= 1 MiB), VRAM BAR (>= 256 MiB)
    test word [cfg_cmd],2
    jnz .chk_bar5
    say k_fail_b0_decode
    xor eax,eax
    jmp .out

.chk_bar5:
    cmp dword [mmio_bar_idx],-1
    jne .chk_bar0
    say k_fail_b0_bar5
    xor eax,eax
    jmp .out

.chk_bar0:
    cmp dword [vram_bar_idx],-1
    jne .b0_ok
    say k_fail_b0_bar0
    xor eax,eax
    jmp .out

.b0_ok:
    say k_b0_ok
    mov eax,1

.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; record_bar: r12d = BAR index, [bar_desc_ptr] = ACPI QWORD descriptor.
record_bar:
    mov r13,[bar_desc_ptr]
    cmp byte [r13],0x8a                 ; ACPI QWORD Address Space Descriptor
    jne .done
    mov rax,[r13+38]                    ; AddressLength
    test rax,rax
    jz .done
    lea rcx,[bar_len]
    mov [rcx+r12*8],rax
    mov rax,[r13+14]                    ; AddressRangeMinimum (base)
    lea rcx,[bar_base]
    mov [rcx+r12*8],rax
    xor eax,eax
    cmp byte [r13+3],0                  ; ResourceType: 0 = MEM, 1 = IO
    je .is_mem
    or al,1
    jmp .store_f
.is_mem:
    mov dl,[r13+5]                      ; TypeSpecificFlags (bits 2:1 = cache)
    and dl,6
    cmp dl,6
    jne .store_f
    or al,2                             ; prefetchable
.store_f:
    lea rcx,[bar_flags]
    mov [rcx+r12*8],rax
.done:
    ret

; ----------------------------------------------------------------------------
; step_b1_mmio_pre: Read RCC_CONFIG_MEMSIZE and IFWI MP0_SMN_C2PMSG_33.
; Returns eax = 1 on success, 0 on failure.
; ----------------------------------------------------------------------------
step_b1_mmio_pre:
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 B -> aligned

    say k_b1_hdr
    mov edi,mmRCC_CONFIG_MEMSIZE*4
    call bar5_rd32
    test edx,edx
    jnz .fail_io
    cmp eax,0xffffffff
    je .fail_dead
    test eax,eax
    jz .fail_memsize
    cmp eax,65536                       ; sanity cap: 64 GiB
    ja .fail_memsize

    mov [vram_mib],eax
    mov ebx,eax
    mov rax,rbx
    shl rax,20                          ; MiB -> bytes
    mov [vram_bytes],rax
    sub rax,DISCOVERY_TMR_OFFSET
    mov [disc_vram_off],rax

    say k_vram_lbl
    mov eax,[vram_mib]
    call print_dec
    say k_mib_rebar
    mov eax,[vram_bar_idx]
    lea rcx,[bar_len]
    mov rax,[rcx+rax*8]
    cmp rax,[vram_bytes]
    jae .rebar_yes
    say k_no
    jmp .show_doff
.rebar_yes:
    say k_yes
.show_doff:
    say k_doff_lbl
    mov rax,[disc_vram_off]
    mov ecx,16
    call print_hex
    say k_nl

    ; Check IFWI boot-complete mailbox (MP0_SMN_C2PMSG_33, bit 31 = ready)
    mov edi,mmMP0_SMN_C2PMSG_33_ABS*4
    call bar5_rd32
    test edx,edx
    jnz .fail_io
    mov ebx,eax
    say k_ifwi_lbl
    mov eax,ebx
    mov ecx,8
    call print_hex
    say k_nl

    say k_b1_ok
    mov eax,1
    jmp .out

.fail_io:
    say k_fail_b1_io
    xor eax,eax
    jmp .out
.fail_dead:
    say k_fail_b1_dead
    xor eax,eax
    jmp .out
.fail_memsize:
    say k_fail_b1_mem
    xor eax,eax

.out:
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; step_b2_discovery: Read 10 KiB IP_DISCOVERY from VRAM and parse it.
; Returns eax = 1 on success, 0 on failure.
; ----------------------------------------------------------------------------
step_b2_discovery:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b2_hdr

    ; Choose BAR0 direct read (ReBAR, 100% RO) vs MM_INDEX fallback
    mov eax,[vram_bar_idx]
    lea rcx,[bar_len]
    mov rax,[rcx+rax*8]
    cmp rax,[vram_bytes]
    jb .non_rebar

    ; Direct BAR0 read in 256-dword chunks (total 2560 dwords = 10 KiB)
    mov r12,[disc_vram_off]             ; current BAR0 byte offset
    lea r13,[disc_buf]                  ; destination pointer
    mov r14d,DISCOVERY_TMR_SIZE/4       ; remaining dwords
.bar0_chunk:
    test r14d,r14d
    jz .bar0_done
    mov ebx,r14d
    cmp ebx,BAR0_READ_CHUNK_DW
    jbe .cnt_ok
    mov ebx,BAR0_READ_CHUNK_DW
.cnt_ok:
    mov rdi,r12                         ; offset in BAR0
    mov esi,ebx                         ; dword count
    mov rdx,r13                         ; dst buffer
    call bar0_rd32_buf
    test eax,eax
    jz .fail_read
    mov eax,ebx
    shl eax,2                           ; bytes read
    add r12,rax
    add r13,rax
    sub r14d,ebx
    jmp .bar0_chunk

.bar0_done:
    say k_b2_src_bar0
    jmp .parse

.non_rebar:
%ifdef NV23_ALLOW_MM_INDEX
    mov byte [used_mm_index],1
    mov r12,[disc_vram_off]
    lea r13,[disc_buf]
    mov r14d,DISCOVERY_TMR_SIZE/4
.mmidx_loop:
    test r14d,r14d
    jz .mmidx_done
    mov rdi,r12
    call vram_rd32_mm_index
    test edx,edx
    jnz .fail_read
    mov [r13],eax
    add r12,4
    add r13,4
    dec r14d
    jmp .mmidx_loop
.mmidx_done:
    say k_b2_src_mmidx
    jmp .parse
%else
    say k_fail_b2_norebar
    xor eax,eax
    jmp .out
%endif

.parse:
    lea rdi,[disc_buf]
    mov esi,DISCOVERY_TMR_SIZE
    lea rdx,[disc_info]
    call nv23_parse_discovery
    test eax,eax
    jz .parsed_ok

    mov ebx,eax
    say k_fail_b2_parse
    mov eax,ebx
    call print_dec
    say k_nl
    xor eax,eax
    jmp .out

.parsed_ok:
    ; Print discovery summary
    say k_disc_sum1
    movzx eax,word [disc_info+NV23_DISC_BIN_MAJ]
    call print_dec
    say k_dot
    movzx eax,word [disc_info+NV23_DISC_BIN_MIN]
    call print_dec
    say k_disc_size
    movzx eax,word [disc_info+NV23_DISC_BIN_SIZE]
    call print_dec
    say k_disc_ipdv
    movzx eax,word [disc_info+NV23_DISC_IPD_VER]
    call print_dec
    say k_disc_dies
    movzx eax,word [disc_info+NV23_DISC_NUM_DIES]
    call print_dec
    say k_disc_ips
    movzx eax,word [disc_info+NV23_DISC_TOTAL_IPS]
    call print_dec
    say k_disc_umc
    movzx eax,word [disc_info+NV23_DISC_UMC_COUNT]
    call print_dec
    say k_nl

    ; Print every populated tracked IP slot
    xor ebx,ebx
.slot_loop:
    cmp ebx,NV23_SLOT_COUNT
    jae .slots_done
    mov eax,ebx
    shl eax,5
    lea r12,[disc_info+NV23_DISC_SLOTS]
    add r12,rax
    cmp byte [r12+NV23_SLOT_PRESENT],0
    je .next_slot

    say k_indent
    lea r13,[slot_names]
    lea rdi,[r13+rbx*8]
    call puts
    say k_ver_prefix
    movzx eax,byte [r12+NV23_SLOT_MAJOR]
    call print_dec
    say k_dot
    movzx eax,byte [r12+NV23_SLOT_MINOR]
    call print_dec
    say k_dot
    movzx eax,byte [r12+NV23_SLOT_REV]
    call print_dec
    say k_bases_lbl
    movzx r14d,byte [r12+NV23_SLOT_NUM_BASES]
    mov eax,r14d
    call print_dec
    say k_lbrack

    xor r13d,r13d
.base_loop:
    cmp r13d,r14d
    jae .base_done
    test r13d,r13d
    jz .no_sp
    say k_space
.no_sp:
    mov eax,[r12+NV23_SLOT_BASES+r13*4]
    mov ecx,8
    call print_hex
    inc r13d
    jmp .base_loop
.base_done:
    say k_rbrack_nl

.next_slot:
    inc ebx
    jmp .slot_loop

.slots_done:
    say k_b2_ok
    mov eax,1
    jmp .out

.fail_read:
    say k_fail_b2_read
    xor eax,eax

.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; step_b3_mmio_audit: Read key BAR5 registers using IP_DISCOVERY resolved bases.
; Returns eax = 1 on success, 0 on failure.
; ----------------------------------------------------------------------------
step_b3_mmio_audit:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b3_hdr
    lea r12,[audit_regs]
    mov r13d,AUDIT_REG_COUNT
    xor r14d,r14d                       ; first entry is NBIF RCC_CONFIG_MEMSIZE

.reg_loop:
    test r13d,r13d
    jz .audit_ok

    ; Entry layout (24 bytes):
    ;   +0: u8 slot, +1: u8 base_idx, +2: u16 reg_dword, +4: char name[20]
    lea rdi,[disc_info]
    movzx esi,byte [r12+0]
    movzx edx,byte [r12+1]
    movzx ecx,word [r12+2]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .skip_reg

    ; Bounds check against MMIO BAR length
    mov ebx,eax
    mov ecx,[mmio_bar_idx]
    lea rdx,[bar_len]
    lea rax,[rbx+4]
    cmp rax,[rdx+rcx*8]
    ja .skip_oob

    mov edi,ebx
    call bar5_rd32
    test edx,edx
    jnz .fail_io
    mov [audit_val],eax

    say k_indent
    lea rdi,[r12+4]
    call puts
    say k_at_bar5
    mov eax,ebx
    mov ecx,6
    call print_hex
    say k_eq
    mov eax,[audit_val]
    mov ecx,8
    call print_hex
    say k_nl

    ; Cross-check first entry (NBIF RCC_CONFIG_MEMSIZE) against B1 vram_mib
    test r14d,r14d
    jnz .next_reg
    mov eax,[audit_val]
    cmp eax,[vram_mib]
    jne .fail_mismatch
    jmp .next_reg

.skip_reg:
    say k_indent
    lea rdi,[r12+4]
    call puts
    say k_skip_ip_nl
    jmp .next_reg

.skip_oob:
    say k_indent
    lea rdi,[r12+4]
    call puts
    say k_skip_oob_nl

.next_reg:
    inc r14d
    add r12,24
    dec r13d
    jmp .reg_loop

.audit_ok:
    say k_b3_ok
    mov eax,1
    jmp .out

.fail_io:
    say k_fail_b3_io
    xor eax,eax
    jmp .out

.fail_mismatch:
    say k_fail_b3_mismatch
    xor eax,eax

.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Hardware / SIM I/O helpers
; ----------------------------------------------------------------------------

; cfg_read32(edx = config byte offset, r8 = dst u32 ptr) -> rax = EFI_STATUS
cfg_read32:
    sub rsp,8
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov ecx,1
    mov rax,[rdi+PCI_IO_PCI_READ]
    call efi_call
    add rsp,8
    test rax,rax
    ret

; bar5_rd32(edi = byte offset in BAR5) -> eax = value, edx = 0 ok / 1 err
bar5_rd32:
%ifdef NV23_SIM
    jmp sim_bar5_rd32
%else
    sub rsp,8
    mov dword [io_u32],0
    mov ecx,edi                         ; Offset
    mov rdi,[pci_io]                    ; This
    mov esi,WIDTH_UINT32                ; Width
    mov edx,[mmio_bar_idx]              ; Resolved MMIO BarIndex
    mov r8d,1                           ; Count = 1
    lea r9,[io_u32]                     ; Buffer
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    test rax,rax
    js .err
    mov eax,[io_u32]
    xor edx,edx
    add rsp,8
    ret
.err:
    xor eax,eax
    mov edx,1
    add rsp,8
    ret
%endif

; bar0_rd32_buf(rdi = byte offset in BAR0, esi = dword count, rdx = dst buf)
; Returns eax = 1 ok / 0 err.
bar0_rd32_buf:
%ifdef NV23_SIM
    jmp sim_bar0_rd32_buf
%else
    sub rsp,8
    mov r9,rdx                          ; Buffer
    mov r8d,esi                         ; Count
    mov rcx,rdi                         ; Offset
    mov rdi,[pci_io]                    ; This
    mov esi,WIDTH_UINT32                ; Width
    mov edx,[vram_bar_idx]              ; Resolved VRAM BarIndex
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    test rax,rax
    js .err
    mov eax,1
    add rsp,8
    ret
.err:
    xor eax,eax
    add rsp,8
    ret
%endif

%ifdef NV23_ALLOW_MM_INDEX
; bar5_wr32_mm_index(edi = BAR5 byte offset (0x0000 or 0x0018), esi = u32 val)
; Strictly allow-listed to mmMM_INDEX (0x0000) and mmMM_INDEX_HI (0x0018).
; Returns eax = 1 ok / 0 err.
bar5_wr32_mm_index:
    cmp edi,mmMM_INDEX*4
    je .allowed
    cmp edi,mmMM_INDEX_HI*4
    je .allowed
    xor eax,eax
    ret
.allowed:
%ifdef NV23_SIM
    jmp sim_bar5_wr32_mm_index
%else
    sub rsp,8
    mov [io_u32],esi
    mov ecx,edi                         ; Offset
    mov rdi,[pci_io]                    ; This
    mov esi,WIDTH_UINT32                ; Width
    mov edx,[mmio_bar_idx]              ; Resolved MMIO BarIndex
    mov r8d,1                           ; Count = 1
    lea r9,[io_u32]                     ; Buffer
    mov rax,[rdi+PCI_IO_MEM_WRITE]
    call efi_call
    test rax,rax
    js .err
    mov eax,1
    add rsp,8
    ret
.err:
    xor eax,eax
    add rsp,8
    ret
%endif

; vram_rd32_mm_index(rdi = VRAM byte offset) -> eax = dword, edx = 0 ok / 1 err
vram_rd32_mm_index:
    push rbx
    mov rbx,rdi
    ; Write MM_INDEX_HI = offset >> 31
    mov edi,mmMM_INDEX_HI*4
    mov rsi,rbx
    shr rsi,31
    call bar5_wr32_mm_index
    test eax,eax
    jz .err
    ; Write MM_INDEX = (offset & 0x7fffffff) | 0x80000000
    mov edi,mmMM_INDEX*4
    mov esi,ebx
    and esi,0x7fffffff
    or esi,MM_INDEX_VRAM_APERTURE
    call bar5_wr32_mm_index
    test eax,eax
    jz .err
    ; Read MM_DATA
    mov edi,mmMM_DATA*4
    call bar5_rd32
    pop rbx
    ret
.err:
    xor eax,eax
    mov edx,1
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Console / formatting helpers (ConOut only; OVMF mirrors to serial)
; ----------------------------------------------------------------------------
show_pci_dev:
    push rbx
    say k_disp_lbl
    mov rdi,[pci_io]
    lea rsi,[pci_loc]
    lea rdx,[pci_loc+8]
    lea rcx,[pci_loc+16]
    lea r8,[pci_loc+24]
    mov rax,[rdi+PCI_IO_GET_LOCATION]
    call efi_call
    test rax,rax
    js .ids
    mov rax,[pci_loc]
    mov ecx,4
    call print_hex
    say k_colon
    mov rax,[pci_loc+8]
    mov ecx,2
    call print_hex
    say k_colon
    mov rax,[pci_loc+16]
    mov ecx,2
    call print_hex
    say k_dot
    mov rax,[pci_loc+24]
    mov ecx,1
    call print_hex
.ids:
    say k_space
    movzx eax,word [cfg_id]
    mov ecx,4
    call print_hex
    say k_colon
    movzx eax,word [cfg_id+2]
    mov ecx,4
    call print_hex
    say k_rev_lbl
    movzx eax,byte [cfg_class]
    mov ecx,2
    call print_hex
    say k_cls_lbl
    mov eax,[cfg_class]
    shr eax,8
    mov ecx,6
    call print_hex
    pop rbx
    ret

; puts(rdi = NUL-terminated ASCII string); translates LF -> CRLF in UTF-16.
puts:
    push rbx
    push rsi
    push rdi
    mov rsi,rdi
.chunk:
    lea rdi,[wide_buf]
    xor ecx,ecx
.fill:
    movzx eax,byte [rsi]
    test eax,eax
    jz .flush
    cmp eax,10
    jne .plain
    cmp ecx,WIDE_CHARS-2
    jae .flush
    mov word [rdi+rcx*2],13
    inc ecx
    mov word [rdi+rcx*2],10
    inc ecx
    inc rsi
    jmp .fill
.plain:
    cmp ecx,WIDE_CHARS-1
    jae .flush
    mov [rdi+rcx*2],ax
    inc ecx
    inc rsi
    jmp .fill
.flush:
    test ecx,ecx
    jz .done
    mov word [rdi+rcx*2],0
    mov rbx,rsi
    mov rdi,[con_out]
    lea rsi,[wide_buf]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    call efi_call
    mov rsi,rbx
    cmp byte [rsi],0
    jne .chunk
.done:
    pop rdi
    pop rsi
    pop rbx
    ret

; print_hex(rax = value, ecx = nibble count 1..16)
print_hex:
    push rbx
    sub rsp,32                          ; 8 + 32 = 40 B -> aligned
    mov rbx,rax
    cmp ecx,16
    jbe .cnt_ok
    mov ecx,16
.cnt_ok:
    mov byte [rsp+rcx],0
    mov r8d,ecx
.dig:
    dec r8d
    js .emit
    mov eax,ebx
    and eax,15
    cmp eax,10
    jb .num
    add eax,'A'-10
    jmp .put
.num:
    add eax,'0'
.put:
    mov [rsp+r8],al
    shr rbx,4
    jmp .dig
.emit:
    mov rdi,rsp
    call puts
    add rsp,32
    pop rbx
    ret

; print_dec(rax = unsigned 64-bit integer)
print_dec:
    push rbx
    sub rsp,32                          ; 8 + 32 = 40 B -> aligned
    lea rdi,[rsp+31]
    mov byte [rdi],0
    mov rbx,10
.lp:
    xor edx,edx
    div rbx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .lp
    call puts
    add rsp,32
    pop rbx
    ret

; hold_capture: Wait up to NV23_HOLD_S seconds or until any key is pressed.
hold_capture:
%if NV23_HOLD_S == 0
    ret
%else
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 B -> aligned
    say k_hold_msg
    mov eax,NV23_HOLD_S
    call print_dec
    say k_hold_tail

    ; Drain pending keystrokes
    mov ebx,64
.drain:
    mov rdi,[con_in]
    lea rsi,[efi_key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    js .drained
    dec ebx
    jnz .drain

.drained:
    mov edi,EVT_TIMER
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    lea r8,[timer_ev]
    boot_call BS_CREATE_EVENT
    test rax,rax
    js .stall_fallback

    mov rdi,[timer_ev]
    mov esi,TIMER_RELATIVE
    mov rdx,NV23_HOLD_S * 10000000
    boot_call BS_SET_TIMER
    test rax,rax
    js .close_fallback

    mov rax,[con_in]
    mov rax,[rax+CON_IN_WAIT_FOR_KEY]
    mov [wait_evs],rax
    mov rax,[timer_ev]
    mov [wait_evs+8],rax
    mov edi,2
    lea rsi,[wait_evs]
    lea rdx,[wait_idx]
    boot_call BS_WAIT_FOR_EVENT

    mov rdi,[timer_ev]
    boot_call BS_CLOSE_EVENT
    jmp .out

.close_fallback:
    mov rdi,[timer_ev]
    boot_call BS_CLOSE_EVENT
.stall_fallback:
    mov rdi,NV23_HOLD_S * 1000000
    boot_call BS_STALL
.out:
    add rsp,16
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Read-only data (audit checks code stops before gpu_pci_id_table / pci_io_guid)
; ----------------------------------------------------------------------------
align 8, db 0
%include "drivers/amd_navi23/pci_ids.inc"

pci_io_guid:
    dd 0x4cf5b200
    dw 0x68b8, 0x4ca5
    db 0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a

; Fixed 8-byte names indexed by NV23_SLOT_* (0..11)
slot_names:
    db 'GC     ',0
    db 'SDMA0  ',0
    db 'SDMA1  ',0
    db 'MP0    ',0
    db 'MP1    ',0
    db 'MMHUB  ',0
    db 'ATHUB  ',0
    db 'OSSSYS ',0
    db 'HDP    ',0
    db 'NBIF   ',0
    db 'SMUIO  ',0
    db 'THM    ',0

; B3 IP-resolved BAR5 read-only audit table (24 bytes/entry):
;   db slot_idx, db base_idx, dw reg_dword_off, db name[20]
%macro AUDIT_REG 4
    db %1, %2
    dw %3
%%s: db %4,0
    times 20-($-%%s) db 0
%endmacro

audit_regs:
    AUDIT_REG NV23_SLOT_NBIF,  regRCC_CONFIG_MEMSIZE_BASE_IDX, regRCC_CONFIG_MEMSIZE,      'NBIF.RCC_MEMSIZE'
    AUDIT_REG NV23_SLOT_NBIF,  regBIF_FB_EN_BASE_IDX,          regBIF_FB_EN,               'NBIF.BIF_FB_EN'
    AUDIT_REG NV23_SLOT_GC,    regGRBM_STATUS_BASE_IDX,        regGRBM_STATUS,             'GC.GRBM_STATUS'
    AUDIT_REG NV23_SLOT_GC,    regGRBM_STATUS2_BASE_IDX,       regGRBM_STATUS2,            'GC.GRBM_STATUS2'
    AUDIT_REG NV23_SLOT_GC,    regGCMC_VM_FB_LOCATION_BASE_IDX,regGCMC_VM_FB_LOCATION_BASE,'GC.FB_LOC_BASE'
    AUDIT_REG NV23_SLOT_GC,    regGCMC_VM_FB_LOCATION_TOP_IDX, regGCMC_VM_FB_LOCATION_TOP, 'GC.FB_LOC_TOP'
    AUDIT_REG NV23_SLOT_GC,    regRLC_CNTL_BASE_IDX,           regRLC_CNTL,                'GC.RLC_CNTL'
    AUDIT_REG NV23_SLOT_MMHUB, regMMMC_VM_FB_LOCATION_BASE_IDX,regMMMC_VM_FB_LOCATION_BASE,'MMHUB.FB_LOC_BASE'
    AUDIT_REG NV23_SLOT_MMHUB, regMMMC_VM_FB_LOCATION_TOP_IDX, regMMMC_VM_FB_LOCATION_TOP, 'MMHUB.FB_LOC_TOP'
    AUDIT_REG NV23_SLOT_MP0,   regMP0_SMN_C2PMSG_BASE_IDX,     regMP0_SMN_C2PMSG_35,       'MP0.C2PMSG_35'
    AUDIT_REG NV23_SLOT_MP0,   regMP0_SMN_C2PMSG_BASE_IDX,     regMP0_SMN_C2PMSG_37,       'MP0.C2PMSG_37'
    AUDIT_REG NV23_SLOT_MP0,   regMP0_SMN_C2PMSG_BASE_IDX,     regMP0_SMN_C2PMSG_64,       'MP0.C2PMSG_64'
    AUDIT_REG NV23_SLOT_MP0,   regMP0_SMN_C2PMSG_BASE_IDX,     regMP0_SMN_C2PMSG_81,       'MP0.C2PMSG_81'
    AUDIT_REG NV23_SLOT_HDP,   regHDP_NONSURFACE_BASE_IDX,     regHDP_NONSURFACE_BASE,     'HDP.NONSURF_LO'
    AUDIT_REG NV23_SLOT_HDP,   regHDP_NONSURFACE_BASE_IDX,     regHDP_NONSURFACE_BASE_HI,  'HDP.NONSURF_HI'
    AUDIT_REG NV23_SLOT_THM,   regCG_MULT_THERMAL_STATUS_IDX,  regCG_MULT_THERMAL_STATUS,  'THM.MULT_THERM'
AUDIT_REG_COUNT equ ($ - audit_regs) / 24

k_banner:       db 'NV23 M1: AMD Navi 23 (RDNA2 / gfx1032) bare-metal probe',10,0
%ifdef NV23_SIM
k_sim_banner:   db 'NV23 SIM: QEMU edu stand-in mode enabled (never for hardware)',10,0
%endif
%ifdef NV23_ALLOW_MM_INDEX
k_mmidx_banner: db 'NV23 MODE: non-ReBAR MM_INDEX fallback enabled (BAR5+0x0000/0x0018)',10,0
%endif
k_reloc_err:    db 'NV23 M1 FAIL step=INIT reason=reloc_mismatch',10,0
k_b0_hdr:       db 'B0 PCI discovery and BAR enumeration',10,0
k_pci_handles:  db '  PCI I/O handles: ',0
k_e_locate:     db 'NV23 M1 FAIL step=B0 reason=locate_pci_io status=',0
k_disp_lbl:     db '  display ',0
k_rev_lbl:      db ' rev ',0
k_cls_lbl:      db ' class ',0
k_skip_nl:      db ' (skip)',10,0
k_match_nl:     db ' (MATCH Navi 23)',10,0
%ifdef NV23_SIM
k_sim_match_nl: db ' (SIM MATCH Navi 23)',10,0
%endif
k_no_gpu:       db 'No Navi 23 GPU found.',10,0
k_sku_lbl:      db '  SKU: ',0
k_subsys_lbl:   db '  subsys ',0
k_cmd_lbl:      db ' cmd ',0
k_stat_lbl:     db ' status ',0
k_bar_lbl:      db '  BAR',0
k_mem_lbl:      db ' MEM',0
k_pref_lbl:     db ' PREF',0
k_io_lbl:       db ' IO  ',0
k_base_lbl:     db ' base=',0
k_len_lbl:      db ' len=',0
k_fail_b0_decode: db 'NV23 M1 FAIL step=B0 reason=mem_decode_off',10,0
k_fail_b0_bar5: db 'NV23 M1 FAIL step=B0 reason=bar5_invalid',10,0
k_fail_b0_bar0: db 'NV23 M1 FAIL step=B0 reason=bar0_invalid',10,0
k_b0_ok:        db 'B0 ok: Navi 23 PCI and BAR0/BAR5 verified.',10,0

k_b1_hdr:       db 'B1 pre-discovery BAR5 MMIO audit',10,0
k_vram_lbl:     db '  VRAM ',0
k_mib_rebar:    db ' MiB, ReBAR=',0
k_yes:          db 'yes',0
k_no:           db 'no',0
k_doff_lbl:     db ', disc_vram_off=',0
k_ifwi_lbl:     db '  IFWI MP0_C2PMSG_33=',0
k_fail_b1_io:   db 'NV23 M1 FAIL step=B1 reason=mmio_read_err',10,0
k_fail_b1_dead: db 'NV23 M1 FAIL step=B1 reason=mmio_dead',10,0
k_fail_b1_mem:  db 'NV23 M1 FAIL step=B1 reason=memsize_bad',10,0
k_b1_ok:        db 'B1 ok: VRAM size and BAR5 MMIO live.',10,0

k_b2_hdr:       db 'B2 IP_DISCOVERY read and parse',10,0
k_b2_src_bar0:  db '  IP_DISCOVERY read via BAR0 (read-only)',10,0
%ifdef NV23_ALLOW_MM_INDEX
k_b2_src_mmidx: db '  IP_DISCOVERY read via MM_INDEX (indirect)',10,0
%else
k_fail_b2_norebar: db 'NV23 M1 FAIL step=B2 reason=norebar_ro',10,0
%endif
k_fail_b2_read: db 'NV23 M1 FAIL step=B2 reason=vram_read_err',10,0
k_fail_b2_parse: db 'NV23 M1 FAIL step=B2 reason=parse_err code=',0
k_disc_sum1:    db '  IP_DISCOVERY bin v',0
k_disc_size:    db ' size=',0
k_disc_ipdv:    db ' ipd_v',0
k_disc_dies:    db ' dies=',0
k_disc_ips:     db ' total_ips=',0
k_disc_umc:     db ' umc=',0
k_ver_prefix:   db ' v',0
k_bases_lbl:    db ' bases=',0
k_lbrack:       db ' [',0
k_rbrack_nl:    db ']',10,0
k_b2_ok:        db 'B2 ok: IP_DISCOVERY checksums and core IPs verified.',10,0

k_b3_hdr:       db 'B3 IP-resolved BAR5 MMIO audit',10,0
k_at_bar5:      db ' @BAR5+',0
k_eq:           db ' = ',0
k_skip_ip_nl:   db ' (ip absent, skip)',10,0
k_skip_oob_nl:  db ' (outside BAR5, skip)',10,0
k_fail_b3_io:   db 'NV23 M1 FAIL step=B3 reason=mmio_read_err',10,0
k_fail_b3_mismatch: db 'NV23 M1 FAIL step=B3 reason=memsize_mismatch',10,0
k_b3_ok:        db 'B3 ok: IP-resolved BAR5 audit complete.',10,0

k_m1_pass:      db 'NV23 M1 PASS: PCI/BAR/MMIO + IP_DISCOVERY verified ',0
k_mode_ro:      db '(read-only)',0
k_mode_mmidx:   db '(mm_index)',0
k_hold_msg:     db 'Holding for capture (',0
k_hold_tail:    db ' s or any key)...',10,0
k_exit_x0:      db 'Exit X0: Returning EFI_SUCCESS.',10,0
k_indent:       db '  ',0
k_colon:        db ':',0
k_dot:          db '.',0
k_space:        db ' ',0
k_nl:           db 10,0

%ifdef NV23_SIM
NV23_SIM_DATA
%endif

; ----------------------------------------------------------------------------
; PE32+ .reloc section (single DIR64 fixup for data_page -> entry)
; ----------------------------------------------------------------------------
align 4096, db 0
reloc_page:
    dd data_page - image
    dd 12
    dw (10 << 12) | 0
    dw 0

; ----------------------------------------------------------------------------
; PE32+ .data + BSS section
; ----------------------------------------------------------------------------
align 4096, db 0
data_page:
    dq PREFERRED_BASE + entry - image   ; patched by UEFI loader on relocation
data_end:

absolute data_end
alignb 8
con_in:         resq 1
con_out:        resq 1
bs:             resq 1
handles:        resq 1
handle_count:   resq 1
pci_io:         resq 1
sku_entry:      resq 1
bar_desc_ptr:   resq 1
pci_loc:        resq 4
bar_base:       resq 6
bar_len:        resq 6
bar_flags:      resq 6
vram_bytes:     resq 1
disc_vram_off:  resq 1
timer_ev:       resq 1
wait_evs:       resq 2
wait_idx:       resq 1
efi_key:        resq 1

cfg_id:         resd 1
cfg_class:      resd 1
cfg_subsys:     resd 1
cfg_cmd:        resd 1
vram_mib:       resd 1
vram_bar_idx:   resd 1
db_bar_idx:     resd 1
mmio_bar_idx:   resd 1
io_u32:         resd 1
audit_val:      resd 1
found_gpu:      resb 1
used_mm_index:  resb 1

alignb 8
wide_buf:       resw WIDE_CHARS
disc_info:      resb NV23_DISC_INFO_SIZE
alignb 16
disc_buf:       resb DISCOVERY_TMR_SIZE

%ifdef NV23_SIM
NV23_SIM_BSS
%endif

alignb 4096
virtual_end:
