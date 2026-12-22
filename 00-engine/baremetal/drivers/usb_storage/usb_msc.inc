; ============================================================================
; drivers/usb_storage/usb_msc.inc - USB mass storage: Bulk-Only Transport, SCSI
;
; Reads and writes 512-byte blocks of one USB disk (LUN 0), and finds the
; partition the machine booted from. Pure x86-64 NASM, no section directives.
;
;   msc_attach()                          -> eax = MSC_OK or MSC_E_*
;       INQUIRY, wait until the unit is ready, READ CAPACITY. Call once the
;       transport below can reach the device.
;   msc_read(rdi = LBA, esi = blocks, rdx = to)    -> eax
;   msc_write(rdi = LBA, esi = blocks, rdx = from) -> eax
;   msc_flush() -> eax                    SYNCHRONIZE CACHE; MSC_OK too when the disk has no such command
;   msc_find_part()                       -> eax = 0: msc_part_lba / _secs set
;       The partition named by boot_part_* (see usb_msc_state.inc). When the
;       machine was not booted from a partition: the first EFI System
;       Partition of a GPT disk, else the first FAT partition of an MBR disk,
;       else the whole disk if block 0 is a FAT boot sector.
;   msc_err_text(eax = MSC_E_*)           -> rsi = a sentence
;
; The includer provides the transport, which moves bytes to and from memory
; the host controller can reach ([msc_io], [msc_buf]):
;   msc_x_bulk(edi = 1 device-to-host / 0 host-to-device, rsi = buffer,
;              edx = bytes, ecx = timeout ms) -> eax = MSC_X_*, edx = bytes moved
;   msc_x_clear_halt(edi = 1 IN / 0 OUT endpoint)   after MSC_X_STALL
;   msc_x_reset() -> eax = 0 ok           Bulk-Only Mass Storage Reset, then
;                                         both endpoints cleared
;   msc_x_delay(ecx = ms)
; They may change any register but rbx, rbp, rsp and r12-r15.
;
; A device that does not answer within the timeout gets reset recovery. One
; that is silent twice with no good command in between, or cannot be reset,
; is given up (msc_dead): every later call returns MSC_E_DEAD until
; msc_attach is called again.
; ============================================================================

%define MSC_OK          0
%define MSC_E_NODISK    1               ; nothing attached
%define MSC_E_IO        2               ; the transfer kept failing
%define MSC_E_CHECK     3               ; the disk refused the command (msc_sense says why)
%define MSC_E_RANGE     4               ; past the end of the disk
%define MSC_E_WP        5               ; write-protected
%define MSC_E_DEAD      6               ; the disk stopped answering
%define MSC_E_BLOCK     7               ; blocks are not 512 bytes
%define MSC_E_NOTREADY  8               ; no medium, or it never became ready
%define MSC_E_TYPE      9               ; not a disk
%define MSC_E_LAST      9

; msc_probe_err, besides MSC_E_*: why the transport kept no drive
MSC_P_OTHER equ 0xff                    ; a disk, but not the one booted from
MSC_P_NOHID equ 0xfe                    ; the boot disk, on a controller that was shut down
                                        ; (equ: xhci_kbd.inc, included earlier, uses them)

%define MSC_X_OK        0
%define MSC_X_STALL     1
%define MSC_X_ERR       2
%define MSC_X_TIMEOUT   3

%define MSC_CHUNK       8               ; blocks per command: [msc_buf] is 4 KiB
%define MSC_TRIES       4               ; per command
%define MSC_T_CBW       2000            ; ms
%define MSC_T_DATA      10000
%define MSC_T_CSW       10000
%define MSC_READY_TRIES 30              ; TEST UNIT READY, MSC_READY_MS apart
%define MSC_READY_MS    100
%define MSC_GPT_MAX     128             ; partition entries looked at

; ----------------------------------------------------------------------------
; msc_cmd(rsi = CDB, edx = its length (1..16), ecx = data bytes, edi = 1 the
; data comes from the device, r8 = data buffer) -> eax = MSC_OK, MSC_E_CHECK
; (the device ran the command and reports failure), MSC_E_IO (the exchange
; went wrong; reset recovery was done) or MSC_E_DEAD; edx = data bytes moved,
; less what the status says the device left out (dCSWDataResidue). One try.
; ----------------------------------------------------------------------------
msc_cmd:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    xor ebp,ebp                         ; data bytes moved
    cmp byte [msc_dead],0
    jne .dead
    mov r12d,ecx
    mov r13d,edi
    mov r14,r8
    mov rbx,[msc_io]
    ; Command Block Wrapper
    mov dword [rbx],0x43425355          ; "USBC"
    mov eax,[msc_tag]
    inc eax
    mov [msc_tag],eax
    mov [rbx+4],eax
    mov [rbx+8],r12d
    xor eax,eax
    test r12d,r12d
    jz .flags
    test r13d,r13d
    jz .flags
    mov al,0x80
.flags:
    mov [rbx+12],al
    mov byte [rbx+13],0                 ; LUN 0
    mov [rbx+14],dl
    xor eax,eax
    mov [rbx+15],rax
    mov [rbx+23],rax
    mov ecx,edx
    lea rdi,[rbx+15]
    rep movsb
    xor edi,edi
    mov rsi,rbx
    mov edx,31
    mov ecx,MSC_T_CBW
    call msc_x_bulk
    cmp eax,MSC_X_TIMEOUT
    je .silent
    test eax,eax
    jnz .recover
    cmp edx,31
    jne .recover
    ; data stage
    test r12d,r12d
    jz .status
    mov edi,r13d
    mov rsi,r14
    mov edx,r12d
    mov ecx,MSC_T_DATA
    call msc_x_bulk
    cmp eax,MSC_X_TIMEOUT
    je .silent
    cmp eax,MSC_X_STALL
    jne .data_done
    mov edi,r13d                        ; the device has no (more) data: the status says why
    call msc_x_clear_halt
    jmp .status
.data_done:
    test eax,eax
    jnz .recover
    mov ebp,edx
.status:
    mov r12d,2                          ; a stalled status is read once more
.status_try:
    mov edi,1
    lea rsi,[rbx+32]
    mov edx,13
    mov ecx,MSC_T_CSW
    call msc_x_bulk
    cmp eax,MSC_X_TIMEOUT
    je .silent
    cmp eax,MSC_X_STALL
    jne .status_got
    mov edi,1
    call msc_x_clear_halt
    dec r12d
    jnz .status_try
    jmp .recover
.status_got:
    test eax,eax
    jnz .recover
    cmp edx,13
    jne .recover
    cmp dword [rbx+32],0x53425355       ; "USBS"
    jne .recover
    mov eax,[rbx+36]
    cmp eax,[msc_tag]
    jne .recover
    mov byte [msc_silent],0
    ; dCSWDataResidue: bytes of the data stage the device did not use or send.
    ; More than was asked for is a known firmware fault and is ignored.
    mov eax,[rbx+8]
    sub eax,[rbx+40]                    ; wraps to a huge count then: no limit
    cmp ebp,eax
    jbe .residue_done
    mov ebp,eax
.residue_done:
    movzx eax,byte [rbx+44]
    test eax,eax
    jz .out
    cmp eax,1
    jne .recover                        ; phase error
    mov eax,MSC_E_CHECK
    jmp .out
.silent:                                ; no answer: a drive can stop taking commands
    inc byte [msc_silent]               ; until it is reset; twice in a row it is gone
    cmp byte [msc_silent],2
    jae .died
.recover:
    call msc_x_reset
    test eax,eax
    jnz .died
    mov eax,MSC_E_IO
    jmp .out
.died:
    mov byte [msc_dead],1
    mov byte [msc_ready],0
.dead:
    mov eax,MSC_E_DEAD
.out:
    mov edx,ebp
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; msc_get_sense: REQUEST SENSE into msc_sense (key 0xff when it cannot be read)
msc_get_sense:
    push rbx
    sub rsp,16
    mov qword [rsp],0
    mov byte [rsp],0x03
    mov byte [rsp+4],18
    mov rbx,[msc_io]
    mov rsi,rsp
    mov edx,6
    mov ecx,18
    mov edi,1
    lea r8,[rbx+64]
    call msc_cmd
    mov byte [msc_sense],0xff
    mov word [msc_sense+1],0
    test eax,eax
    jnz .out
    cmp edx,14
    jb .out
    mov al,[rbx+64+2]
    and al,0x0f
    mov [msc_sense],al
    mov al,[rbx+64+12]
    mov [msc_sense+1],al
    mov al,[rbx+64+13]
    mov [msc_sense+2],al
.out:
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; msc_do: msc_cmd (same arguments) until it works, at most MSC_TRIES times.
; All the data must move. -> eax = MSC_OK or MSC_E_*
; ----------------------------------------------------------------------------
msc_do:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov rax,[rsi]                       ; keep the CDB: the caller's may be on a
    mov [rsp],rax                       ; stack this code reuses
    mov rax,[rsi+8]
    mov [rsp+8],rax
    mov r12d,edx
    mov r13d,ecx
    mov r14d,edi
    mov r15,r8
    mov ebx,MSC_TRIES
    mov ebp,MSC_E_IO
.try:
    mov rsi,rsp
    mov edx,r12d
    mov ecx,r13d
    mov edi,r14d
    mov r8,r15
    call msc_cmd
    cmp eax,MSC_E_DEAD
    je .out
    cmp eax,MSC_E_CHECK
    je .check
    mov ebp,MSC_E_IO
    test eax,eax
    jnz .next
    cmp edx,r13d
    jne .next
    xor eax,eax
    jmp .out
.check:
    mov ebp,MSC_E_CHECK
    call msc_get_sense
    cmp byte [msc_dead],0
    jne .gone
    mov al,[msc_sense]
    cmp al,7                            ; DATA PROTECT
    je .wp
    cmp al,2                            ; NOT READY
    je .wait
    cmp al,6                            ; UNIT ATTENTION
    jne .next
.wait:
    mov ecx,MSC_READY_MS
    call msc_x_delay
.next:
    dec ebx
    jnz .try
    mov eax,ebp
    jmp .out
.wp:
    mov eax,MSC_E_WP
    jmp .out
.gone:
    mov eax,MSC_E_DEAD
.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; msc_attach() -> eax = MSC_OK or MSC_E_*
; ----------------------------------------------------------------------------
msc_attach:
    push rbx
    push r12
    sub rsp,24
    mov byte [msc_ready],0
    mov byte [msc_dead],0
    mov byte [msc_silent],0
    mov byte [msc_nosync],0
    mov qword [msc_blocks],0
    mov byte [msc_name],0
    mov word [msc_sense],0
    mov byte [msc_sense+2],0
    ; INQUIRY
    mov qword [rsp],0
    mov qword [rsp+8],0
    mov byte [rsp],0x12
    mov byte [rsp+4],36
    mov rsi,rsp
    mov edx,6
    mov ecx,36
    mov edi,1
    mov r8,[msc_buf]
    call msc_do
    test eax,eax
    jnz .out
    mov rbx,[msc_buf]
    mov al,[rbx]
    and al,0x1f
    mov eax,MSC_E_TYPE
    jnz .out                            ; not a direct-access device
    lea rdi,[msc_name]
    lea rsi,[rbx+8]                     ; vendor
    mov ecx,8
    call .field
    lea rax,[msc_name]
    cmp rdi,rax
    je .no_gap
    mov byte [rdi],' '
    inc rdi
.no_gap:
    lea rsi,[rbx+16]                    ; product
    mov ecx,16
    call .field
    mov byte [rdi],0
    ; TEST UNIT READY until it is
    mov r12d,MSC_READY_TRIES
.ready:
    mov qword [rsp],0
    mov rsi,rsp
    mov edx,6
    xor ecx,ecx
    xor edi,edi
    xor r8d,r8d
    call msc_cmd
    test eax,eax
    jz .is_ready
    cmp eax,MSC_E_DEAD
    je .out
    cmp eax,MSC_E_CHECK
    jne .ready_wait
    call msc_get_sense
    cmp byte [msc_dead],0
    jne .is_dead
.ready_wait:
    dec r12d
    jz .not_ready
    mov ecx,MSC_READY_MS
    call msc_x_delay
    jmp .ready
.is_ready:
    ; READ CAPACITY(10)
    mov qword [rsp],0
    mov qword [rsp+8],0
    mov byte [rsp],0x25
    mov rsi,rsp
    mov edx,10
    mov ecx,8
    mov edi,1
    mov r8,[msc_buf]
    call msc_do
    test eax,eax
    jnz .out
    mov eax,[rbx+4]
    bswap eax
    cmp eax,512
    mov eax,MSC_E_BLOCK
    jne .out
    mov eax,[rbx]                       ; last LBA; 0xffffffff = 2 TiB or more
    bswap eax
    inc rax                             ; 64-bit: 0xffffffff becomes 2^32
    mov [msc_blocks],rax
    mov byte [msc_ready],1
    xor eax,eax
    jmp .out
.not_ready:
    mov eax,MSC_E_NOTREADY
    jmp .out
.is_dead:
    mov eax,MSC_E_DEAD
.out:
    add rsp,24
    pop r12
    pop rbx
    ret
; copy the ecx-byte INQUIRY field at rsi to rdi without its trailing spaces;
; anything that is not printable ASCII becomes '?'
.field:
    test ecx,ecx
    jz .f_ret
    mov al,[rsi+rcx-1]
    cmp al,' '
    je .f_trim
    test al,al
    jnz .f_copy
.f_trim:
    dec ecx
    jmp .field
.f_copy:
    lodsb
    cmp al,0x20
    jb .f_bad
    cmp al,0x7e
    jbe .f_put
.f_bad:
    mov al,'?'
.f_put:
    stosb
    dec ecx
    jnz .f_copy
.f_ret:
    ret

; ----------------------------------------------------------------------------
; msc_read(rdi = LBA, esi = blocks, rdx = to) -> eax
; msc_write(rdi = LBA, esi = blocks, rdx = from) -> eax
; ----------------------------------------------------------------------------
msc_read:
    mov ecx,1
    jmp msc_rw
msc_write:
    xor ecx,ecx
msc_rw:                                 ; ecx = 1 read
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,16
    mov ebp,ecx
    mov eax,MSC_E_DEAD
    cmp byte [msc_dead],0
    jne .out
    mov eax,MSC_E_NODISK
    cmp byte [msc_ready],0
    je .out
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov eax,MSC_E_RANGE
    mov rcx,r12
    add rcx,r13
    jc .out
    cmp rcx,[msc_blocks]
    ja .out
.next:
    xor eax,eax
    test r13d,r13d
    jz .out
    mov ebx,r13d
    cmp ebx,MSC_CHUNK
    jbe .chunk
    mov ebx,MSC_CHUNK
.chunk:
    test ebp,ebp
    jnz .cdb
    mov rsi,r14                         ; write: the data goes out from [msc_buf]
    mov rdi,[msc_buf]
    mov ecx,ebx
    shl ecx,9
    rep movsb
.cdb:
    mov qword [rsp],0
    mov qword [rsp+8],0
    mov eax,0x28                        ; READ(10)
    test ebp,ebp
    jnz .op
    mov eax,0x2a                        ; WRITE(10)
.op:
    mov [rsp],al
    mov eax,r12d
    bswap eax
    mov [rsp+2],eax
    mov [rsp+8],bl
    mov rsi,rsp
    mov edx,10
    mov ecx,ebx
    shl ecx,9
    mov edi,ebp
    mov r8,[msc_buf]
    call msc_do
    test eax,eax
    jnz .out
    mov ecx,ebx
    shl ecx,9
    test ebp,ebp
    jz .moved
    mov rsi,[msc_buf]
    mov rdi,r14
    rep movsb
    mov ecx,ebx
    shl ecx,9
.moved:
    add r14,rcx
    add r12,rbx
    sub r13d,ebx
    jmp .next
.out:
    add rsp,16
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; msc_flush() -> eax = MSC_OK or MSC_E_*: the disk has written out what it held.
; A disk that does not know the command holds nothing back: that is MSC_OK,
; and it is not asked again.
msc_flush:
    mov eax,MSC_E_DEAD
    cmp byte [msc_dead],0
    jne .ret
    mov eax,MSC_E_NODISK
    cmp byte [msc_ready],0
    je .ret
    xor eax,eax
    cmp byte [msc_nosync],0
    jne .ret
    sub rsp,24
    mov qword [rsp],0
    mov qword [rsp+8],0
    mov byte [rsp],0x35                 ; SYNCHRONIZE CACHE(10)
    mov rsi,rsp
    mov edx,10
    xor ecx,ecx
    xor edi,edi
    xor r8d,r8d
    call msc_do
    add rsp,24
    cmp eax,MSC_E_CHECK
    jne .ret
    cmp byte [msc_sense],5              ; ILLEGAL REQUEST
    jne .ret
    cmp byte [msc_sense+1],0x20         ; INVALID COMMAND OPERATION CODE (05/20/00)
    jne .ret
    cmp byte [msc_sense+2],0x00
    jne .ret
    mov byte [msc_nosync],1
    xor eax,eax
.ret:
    ret

; ----------------------------------------------------------------------------
; msc_find_part() -> eax = 0 found (msc_part_lba, msc_part_secs, msc_part_is_data), 1 not
; On a GPT boot drive, prefers a valid partition named LLM_ASM_DATA (disjoint from
; the boot partition) so saved files never touch the EFI boot partition; falls back
; to the boot partition when no LLM_ASM_DATA partition is present.
; ----------------------------------------------------------------------------
msc_find_part:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,48                          ; locals: +0 boot_lba, +8 boot_secs, +16 data_lba,
                                        ;         +24 data_secs, +32 data_seen
    mov qword [msc_part_lba],0
    mov qword [msc_part_secs],0
    mov byte [msc_part_is_data],0
    xor edi,edi
    call .sector
    jnz .none
    cmp word [msc_sec+510],0xaa55
    jne .none
    ; MBR facts, before the sector is reused
    mov r12d,[msc_sec+440]              ; disk signature
    xor ebp,ebp                         ; rbp = the MBR partition found: start
    xor r13d,r13d                       ; r13 = its length
    cmp byte [boot_part_sigtype],2
    je .gpt
    lea rsi,[msc_sec+446]
    mov ecx,4
.mbr_lp:
    mov eax,[rsi+8]                     ; first block
    mov edx,[rsi+12]                    ; blocks
    test edx,edx
    jz .mbr_next
    cmp byte [boot_part_sigtype],1
    jne .mbr_any
    cmp rax,[boot_part_start]
    jne .mbr_next
    cmp r12d,[boot_part_sig]
    jne .mbr_next
    jmp .mbr_take
.mbr_any:                               ; not booted from a partition: a FAT one
    mov bl,[rsi+4]
    cmp bl,0x01
    je .mbr_take
    cmp bl,0x04
    je .mbr_take
    cmp bl,0x06
    je .mbr_take
    cmp bl,0x0b
    je .mbr_take
    cmp bl,0x0c
    je .mbr_take
    cmp bl,0x0e
    je .mbr_take
    cmp bl,0xef
    jne .mbr_next
.mbr_take:
    test r13,r13
    jnz .mbr_next                       ; the first match stands
    mov ebp,eax
    mov r13d,edx
.mbr_next:
    add rsi,16
    dec ecx
    jnz .mbr_lp
    cmp byte [boot_part_sigtype],1
    je .mbr_done
    ; Not booted from a partition. A FAT boot sector in block 0 means there is
    ; no partition table: those bytes are boot code.
    mov al,[msc_sec]
    cmp al,0xeb
    je .bpb
    cmp al,0xe9
    jne .gpt
.bpb:
    cmp word [msc_sec+11],512
    jne .gpt
    movzx eax,byte [msc_sec+13]         ; blocks per cluster: a power of two
    test eax,eax
    jz .gpt
    lea edx,[eax-1]
    test eax,edx
    jnz .gpt
    cmp word [msc_sec+14],0             ; reserved blocks
    je .gpt
    mov al,[msc_sec+16]                 ; FATs
    dec al
    cmp al,1
    ja .gpt
    xor ebp,ebp
    mov r13,[msc_blocks]
    jmp .take
.gpt:
    mov edi,1
    call .sector
    jnz .mbr_done
    mov rax,'EFI PART'
    cmp [msc_sec],rax
    jne .mbr_done
    mov r12,[msc_sec+72]                ; first block of the entries
    mov r14d,[msc_sec+80]               ; entries
    mov ebx,[msc_sec+84]                ; bytes per entry: 128, 256 or 512
    cmp ebx,128
    je .gpt_sz
    cmp ebx,256
    je .gpt_sz
    cmp ebx,512
    jne .none
.gpt_sz:
    cmp r14d,MSC_GPT_MAX
    jbe .gpt_scan
    mov r14d,MSC_GPT_MAX
.gpt_scan:
    xor eax,eax
    mov [rsp+0],rax                     ; boot_lba
    mov [rsp+8],rax                     ; boot_secs
    mov [rsp+16],rax                    ; data_lba
    mov [rsp+24],rax                    ; data_secs
    mov [rsp+32],rax                    ; data_seen
    xor r13d,r13d                       ; offset in the sector; 0 = read the next one
.gpt_lp:
    test r14d,r14d
    jz .gpt_done
    test r13d,r13d
    jnz .gpt_have
    mov rdi,r12
    call .sector
    jnz .none
    inc r12
.gpt_have:
    lea rsi,[msc_sec]
    add rsi,r13
    mov rax,[rsi]                       ; unused GPT entry: all-zero type GUID
    or rax,[rsi+8]
    jz .gpt_next

    ; 1. Verify the boot partition (if not yet matched)
    cmp qword [rsp+8],0
    jne .gpt_chk_data
    cmp byte [boot_part_sigtype],2
    jne .gpt_esp
    mov rax,[rsi+32]
    cmp rax,[boot_part_start]
    jne .gpt_chk_data
    mov rax,[rsi+16]                    ; the partition's own GUID
    cmp rax,[boot_part_sig]
    jne .gpt_chk_data
    mov rax,[rsi+24]
    cmp rax,[boot_part_sig+8]
    jne .gpt_chk_data
    jmp .gpt_boot_hit
.gpt_esp:
    mov rax,0x11d2f81fc12a7328          ; EFI System Partition type
    cmp [rsi],rax
    jne .gpt_chk_data
    mov rax,0x3bc93ec9a0004bba
    cmp [rsi+8],rax
    jne .gpt_chk_data
.gpt_boot_hit:
    mov rbp,[rsi+32]                    ; first block
    mov rax,[rsi+40]                    ; last block
    cmp rax,rbp
    jb .none
    sub rax,rbp
    inc rax
    jz .none
    mov rdx,rbp
    add rdx,rax
    jc .none
    cmp rdx,[msc_blocks]
    ja .none
    mov [rsp+0],rbp
    mov [rsp+8],rax

.gpt_chk_data:
    ; 2. Look for a partition named LLM_ASM_DATA (first match stands)
    cmp qword [rsp+32],0
    jne .gpt_chk_done
    push rsi
    lea rdi,[rsi+56]
    lea rsi,[k_msc_data_name]
    mov ecx,K_MSC_DATA_NAME_LEN
    repe cmpsb
    pop rsi
    jne .gpt_chk_done
    mov qword [rsp+32],1                ; data_seen = 1
    mov rbp,[rsi+32]                    ; first block
    test rbp,rbp
    jz .gpt_chk_done                    ; LBA 0 is protective MBR
    mov rax,[rsi+40]                    ; last block
    cmp rax,rbp
    jb .gpt_chk_done
    sub rax,rbp
    inc rax
    jz .gpt_chk_done
    mov rdx,rbp
    add rdx,rax
    jc .gpt_chk_done
    cmp rdx,[msc_blocks]
    ja .gpt_chk_done
    mov [rsp+16],rbp
    mov [rsp+24],rax

.gpt_chk_done:
    cmp qword [rsp+8],0
    je .gpt_next
    cmp qword [rsp+32],0
    jne .gpt_done
.gpt_next:
    dec r14d
    add r13d,ebx
    and r13d,511
    jmp .gpt_lp
.gpt_done:
    cmp qword [rsp+8],0                 ; must have found the boot partition on this drive
    je .none
    cmp qword [rsp+32],0                ; no LLM_ASM_DATA on this drive -> fall back to boot partition
    je .gpt_use_boot
    mov rbp,[rsp+16]
    mov r13,[rsp+24]
    test r13,r13                        ; malformed LLM_ASM_DATA -> refuse rather than writing ESP
    jz .none
    mov rax,rbp                         ; must be disjoint from the boot partition
    add rax,r13
    cmp rax,[rsp+0]
    jbe .gpt_use_data
    mov rax,[rsp+0]
    add rax,[rsp+8]
    cmp rax,rbp
    ja .none
.gpt_use_data:
    mov byte [msc_part_is_data],1
    jmp .take
.gpt_use_boot:
    mov rbp,[rsp+0]
    mov r13,[rsp+8]
    jmp .take
.mbr_done:                              ; r13 = 0 unless the MBR loop took one
    test r13,r13
    jz .none
.take:                                  ; rbp = first block, r13 = blocks
    mov rax,rbp
    add rax,r13
    jc .none
    cmp rax,[msc_blocks]
    ja .none
    mov [msc_part_lba],rbp
    mov [msc_part_secs],r13
    xor eax,eax
    jmp .out
.none:
    mov eax,1
.out:
    add rsp,48
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
; read block rdi into msc_sec; ZF = read
.sector:
    mov esi,1
    lea rdx,[msc_sec]
    call msc_read
    test eax,eax
    ret

; ----------------------------------------------------------------------------
; msc_err_text(eax = MSC_E_*) -> rsi
; ----------------------------------------------------------------------------
msc_err_text:
    lea rsi,[k_msc_e_nodisk]
    cmp eax,MSC_E_NODISK
    je .ret
    lea rsi,[k_msc_e_check]
    cmp eax,MSC_E_CHECK
    je .ret
    lea rsi,[k_msc_e_range]
    cmp eax,MSC_E_RANGE
    je .ret
    lea rsi,[k_msc_e_wp]
    cmp eax,MSC_E_WP
    je .ret
    lea rsi,[k_msc_e_dead]
    cmp eax,MSC_E_DEAD
    je .ret
    lea rsi,[k_msc_e_block]
    cmp eax,MSC_E_BLOCK
    je .ret
    lea rsi,[k_msc_e_notready]
    cmp eax,MSC_E_NOTREADY
    je .ret
    lea rsi,[k_msc_e_type]
    cmp eax,MSC_E_TYPE
    je .ret
    lea rsi,[k_msc_e_io]
.ret:
    ret

k_msc_data_name:  dw __utf16__('LLM_ASM_DATA'),0
K_MSC_DATA_NAME_LEN equ $-k_msc_data_name

k_msc_e_nodisk:   db 'No USB drive found',0
k_msc_e_io:       db 'The USB drive did not complete the transfer',0
k_msc_e_check:    db 'The USB drive reported an error',0
k_msc_e_range:    db 'Past the end of the USB drive',0
k_msc_e_wp:       db 'The USB drive is write-protected',0
k_msc_e_dead:     db 'The USB drive stopped answering',0
k_msc_e_block:    db 'The USB drive does not have 512-byte blocks',0
k_msc_e_notready: db 'The USB drive is not ready (no medium?)',0
k_msc_e_type:     db 'The USB device is not a disk',0
