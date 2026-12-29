; ============================================================================
; drivers/amd_navi23/navi23_efi_io.inc - Shared UEFI I/O, MMIO & console
;
; Shared across Navi 23 M2, M3, and M4 UEFI applications.
; Provides:
;   - Single indirect call gate `efi_call` (verified by binary audits)
;   - IP-resolved BAR5 helpers `ip_rd32`, `ip_wr32`, `ip_rmw32`
;   - PCI config / BAR5 / BAR0 (+ optional BAR2 / BAR0 write) primitives
;   - UEFI ConOut helpers (`puts`, `print_hex`, `print_dec`, `hold_capture`)
;
; Optional build-time feature flags:
;   NV23_NEED_BAR2     Enable `bar2_wr64` (doorbell BAR2 writes, M3/M4)
;   NV23_NEED_BAR0_WR  Enable `bar0_wr32_buf` (VRAM BAR0 writes, M2/M3/M4)
; ============================================================================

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
%define LOADED_IMAGE_DEVICE             24
%define SFS_OPEN_VOLUME                 8
%define FILE_OPEN                       8
%define FILE_CLOSE                      16
%define FILE_READ                       32
%define FILE_GET_INFO                   64
%define FILE_MODE_READ                  1
%define FILE_INFO_SIZE                  8
%define PCI_IO_MEM_READ                 16
%define PCI_IO_MEM_WRITE                24
%define PCI_IO_PCI_READ                 48
%define PCI_IO_MAP                      72
%define PCI_IO_UNMAP                    80
%define PCI_IO_ALLOCATE_BUFFER          88
%define PCI_IO_FREE_BUFFER              96
%define PCI_IO_GET_LOCATION             112
%define PCI_IO_ATTRIBUTES               120
%define PCI_IO_GET_BAR_ATTRIBUTES       128
%define WIDTH_UINT32                    2
%define WIDTH_UINT64                    3
%define BY_PROTOCOL                     2
%define ATTR_GET                        0
%define ATTR_ENABLE                     2
%define ATTR_DISABLE                    3
%define ATTR_BUS_MASTER                 0x0400
%define OP_BUS_MASTER_COMMON_BUFFER     2
%define ALLOCATE_ANY_PAGES              0
%define EFI_BOOT_SERVICES_DATA          4
%define EVT_TIMER                       0x80000000
%define TIMER_RELATIVE                  2
%define WIDE_CHARS                      160
%define BAR0_READ_CHUNK_DW              256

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
; efi_call: single indirect call site in the entire binary (verified by audit).
; Must be emitted immediately before `entry:` so efi_call <= call rax < entry.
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

; ----------------------------------------------------------------------------
; NV23_EFI_IO_HELPERS: Emit MMIO, PCI, and console helpers after `entry:`.
; ----------------------------------------------------------------------------
%macro NV23_EFI_IO_HELPERS 0

; ----------------------------------------------------------------------------
; IP-resolved BAR5 MMIO helpers
; ----------------------------------------------------------------------------
; ip_rd32(edi = slot, esi = base_idx, edx = reg_dw) -> eax = val, edx = 0 ok / 1 err
ip_rd32:
    sub rsp,8
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .bad
    mov edi,eax
    call bar5_rd32
    add rsp,8
    ret
.bad:
    xor eax,eax
    mov edx,1
    add rsp,8
    ret

; ip_wr32(edi = slot, esi = base_idx, edx = reg_dw, ecx = val) -> eax = 1 ok / 0 err
ip_wr32:
    push rbx                            ; 1 push (8 B) -> rsp % 16 == 0
    mov ebx,ecx
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .bad
    mov edi,eax
    mov esi,ebx
    call bar5_wr32
    pop rbx
    ret
.bad:
    xor eax,eax
    pop rbx
    ret

; ip_rmw32(edi = slot, esi = base_idx, edx = reg_dw, ecx = clear_mask, r8d = set_mask) -> eax = 1 ok / 0 err
; Read-Modify-Write helper preserving hardware reset fields outside clear_mask.
ip_rmw32:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0
    mov r12d,ecx                        ; clear_mask
    mov r13d,r8d                        ; set_mask
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .bad
    mov ebx,eax                         ; BAR5 byte offset
    mov edi,ebx
    call bar5_rd32
    test edx,edx
    jnz .bad
    not r12d
    and eax,r12d
    or eax,r13d
    mov edi,ebx
    mov esi,eax
    call bar5_wr32
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Hardware / SIM PCI & MMIO primitives
; ----------------------------------------------------------------------------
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

bar5_rd32:
%ifdef NV23_SIM
    jmp sim_bar5_rd32
%else
    sub rsp,8
    mov dword [io_u32],0
    mov ecx,edi
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,[mmio_bar_idx]
    mov r8d,1
    lea r9,[io_u32]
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

bar5_wr32:
%ifdef NV23_SIM
    jmp sim_bar5_wr32
%else
    sub rsp,8
    mov [io_u32],esi
    mov ecx,edi
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,[mmio_bar_idx]
    mov r8d,1
    lea r9,[io_u32]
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

%ifdef NV23_NEED_BAR2
; bar2_wr64(rdi = byte_off in BAR2 doorbell aperture, rsi = val64) -> eax = 1 ok / 0 err
bar2_wr64:
%ifdef NV23_SIM
    jmp sim_bar2_wr64
%else
    sub rsp,8
    mov [io_u64],rsi
    mov rcx,rdi
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT64
    mov edx,[db_bar_idx]
    mov r8d,1
    lea r9,[io_u64]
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
%endif

bar0_rd32_buf:
%ifdef NV23_SIM
    jmp sim_bar0_rd32_buf
%else
    sub rsp,8
    mov r9,rdx
    mov r8d,esi
    mov rcx,rdi
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,[vram_bar_idx]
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

%ifdef NV23_NEED_BAR0_WR
bar0_wr32_buf:
%ifdef NV23_SIM
    jmp sim_bar0_wr32_buf
%else
    sub rsp,8
    mov r9,rdx
    mov r8d,esi
    mov rcx,rdi
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,[vram_bar_idx]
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
%endif

; ----------------------------------------------------------------------------
; Console helpers (ConOut only)
; ----------------------------------------------------------------------------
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

print_hex:
    push rbx
    sub rsp,32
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

print_dec:
    push rbx
    sub rsp,32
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

hold_capture:
%if NV23_HOLD_S == 0
    ret
%else
    push rbx
    sub rsp,16
    say k_hold_msg
    mov eax,NV23_HOLD_S
    call print_dec
    say k_hold_tail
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
    js .stall_fb
    mov rdi,[timer_ev]
    mov esi,TIMER_RELATIVE
    mov rdx,NV23_HOLD_S * 10000000
    boot_call BS_SET_TIMER
    test rax,rax
    js .close_fb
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
.close_fb:
    mov rdi,[timer_ev]
    boot_call BS_CLOSE_EVENT
.stall_fb:
    mov rdi,NV23_HOLD_S * 1000000
    boot_call BS_STALL
.out:
    add rsp,16
    pop rbx
    ret
%endif
%endmacro
