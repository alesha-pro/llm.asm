; Host test of drivers/usb_storage/usb_msc.inc: the USB mass-storage (Bulk-Only
; Transport, SCSI) driver and its partition finder, against a simulated USB
; disk. The simulated device checks every CBW, plays the data and status
; stages, and can be told to stall, fail, time out or answer wrongly. Exits 0
; on success. On a failure it exits 1 and names the check on stderr: check N
; is the Nth `require` from the top of this file.
bits 64
default rel
global _start

%define DISK_SECS 4096                  ; the simulated disk: 2 MiB

section .text
%include "drivers/usb_storage/usb_msc.inc"

%assign CHECKS 0
%macro require 1
%assign CHECKS CHECKS+1
    %1 %%ok
    mov eax,CHECKS
    jmp failed
%%ok:
%endmacro

; fresh: a healthy device, nothing attached
%macro fresh 0
    call dev_reset
%endmacro
; attached: a healthy device, attached
%macro attached 0
    call dev_reset
    call msc_attach
    test eax,eax
    require jz
    call counters_clear
%endmacro
; is var, value
%macro is 2
    cmp dword [%1],%2
    require je
%endmacro

_start:
    cld
    lea rax,[io_area]
    mov [msc_io],rax
    lea rax,[data_area]
    mov [msc_buf],rax
    ; a disk full of noise
    lea rdi,[disk]
    mov ecx,DISK_SECS*512/8
    mov rax,0x9e3779b97f4a7c15
.fill:
    mov rdx,rax
    shl rdx,13
    xor rax,rdx
    mov rdx,rax
    shr rdx,7
    xor rax,rdx
    mov rdx,rax
    shl rdx,17
    xor rax,rdx
    stosq
    dec ecx
    jnz .fill
    call ref_sync

    ; ---- not attached: no I/O -------------------------------------------
    fresh
    xor edi,edi
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_NODISK
    require je
    is n_bulk,0

    ; ---- attach ---------------------------------------------------------
    fresh
    call msc_attach
    test eax,eax
    require jz
    cmp byte [msc_ready],1
    require je
    cmp qword [msc_blocks],DISK_SECS
    require je
    lea rsi,[msc_name]
    lea rdi,[s_name]
    mov ecx,s_name_len
    repe cmpsb
    require je
    is proto_bad,0
    is n_reset,0

    ; the unit needs a moment: attach waits for it
    fresh
    mov dword [k_notready],3
    call msc_attach
    test eax,eax
    require jz
    cmp dword [n_delay_ms],300
    require jae
    is proto_bad,0

    ; it never becomes ready (a card reader with no card)
    fresh
    mov dword [k_notready],1000000
    call msc_attach
    cmp eax,MSC_E_NOTREADY
    require je
    cmp byte [msc_ready],0
    require je
    cmp dword [n_delay_ms],MSC_READY_TRIES*MSC_READY_MS
    require jbe

    ; not a disk (a CD drive)
    fresh
    mov dword [k_devtype],5
    call msc_attach
    cmp eax,MSC_E_TYPE
    require je
    cmp byte [msc_ready],0
    require je

    ; 4 KiB blocks are not supported
    fresh
    mov dword [k_blocklen],4096
    call msc_attach
    cmp eax,MSC_E_BLOCK
    require je
    cmp byte [msc_ready],0
    require je

    ; a disk of 2 TiB or more: the size is capped, not wrapped to zero
    fresh
    mov dword [k_lastlba],0xffffffff
    call msc_attach
    test eax,eax
    require jz
    mov rax,0x100000000
    cmp [msc_blocks],rax
    require je

    ; the name has only printable characters
    fresh
    mov byte [k_name_junk],1
    call msc_attach
    test eax,eax
    require jz
    lea rsi,[msc_name]
.name_chk:
    lodsb
    test al,al
    jz .name_ok
    cmp al,0x20
    require jae
    cmp al,0x7e
    require jbe
    jmp .name_chk
.name_ok:
    lea rax,[msc_name+28]
    cmp rsi,rax
    require jbe

    ; ---- read -----------------------------------------------------------
    attached
    lea rdi,[io_area]                   ; whatever was in the CBW's memory before
    mov al,0xff
    mov ecx,128
    rep stosb
    mov edi,5
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    lea rsi,[disk+5*512]
    lea rdi,[dst]
    mov ecx,512
    repe cmpsb
    require je
    is n_cmd,1
    is proto_bad,0
    ; the CBW, byte for byte
    cmp dword [last_cbw],0x43425355     ; "USBC"
    require je
    cmp dword [last_cbw+8],512          ; data length
    require je
    cmp byte [last_cbw+12],0x80         ; device to host
    require je
    cmp byte [last_cbw+13],0            ; LUN
    require je
    cmp byte [last_cbw+14],10           ; CDB length
    require je
    mov rax,0x0000050000000028          ; READ(10), LBA 5 big-endian
    cmp [last_cbw+15],rax
    require je
    cmp word [last_cbw+23],0x0001       ; 1 block, then control 0
    require je
    cmp dword [last_cbw+25],0
    require je
    cmp word [last_cbw+29],0
    require je

    ; each command has a new tag
    mov ebx,[last_cbw+4]
    mov edi,6
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    mov eax,[last_cbw+4]
    cmp eax,ebx
    require jne

    ; 20 blocks from a high LBA: three commands, and nothing past the 20 blocks
    attached
    mov qword [dst+20*512],0x5a5a5a5a
    mov edi,0x0abc
    mov esi,20
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    lea rsi,[disk+0xabc*512]
    lea rdi,[dst]
    mov ecx,20*512
    repe cmpsb
    require je
    cmp qword [dst+20*512],0x5a5a5a5a
    require je
    is n_cmd,3
    cmp byte [last_cbw+15+8],4          ; the last one moves the 4 left over
    require je
    is proto_bad,0

    ; the last block of the disk can be read, the one after cannot
    attached
    mov edi,DISK_SECS-1
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    mov edi,DISK_SECS-1
    mov esi,2
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_RANGE
    require je
    mov rdi,-1
    mov esi,2
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_RANGE
    require je
    is n_cmd,1
    ; zero blocks: nothing to do
    xor edi,edi
    xor esi,esi
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_cmd,1

    ; ---- write ----------------------------------------------------------
    attached
    lea rdi,[src]
    mov ecx,20*512
    mov al,0xc3
.src_fill:
    mov [rdi],al
    add al,7
    inc rdi
    dec ecx
    jnz .src_fill
    mov edi,300
    mov esi,20
    lea rdx,[src]
    call msc_write
    test eax,eax
    require jz
    is n_cmd,3
    is proto_bad,0
    cmp byte [last_cbw+12],0            ; host to device
    require je
    cmp byte [last_cbw+15],0x2a         ; WRITE(10)
    require je
    ; the disk changed in those 20 blocks and nowhere else
    lea rsi,[src]
    lea rdi,[ref+300*512]
    mov ecx,20*512
    rep movsb
    call ref_same
    require je
    mov edi,DISK_SECS-1
    mov esi,2
    lea rdx,[src]
    call msc_write
    cmp eax,MSC_E_RANGE
    require je
    call ref_same
    require je

    ; a write-protected disk says so, and nothing is retried forever
    attached
    mov dword [k_wp],1
    mov edi,10
    mov esi,1
    lea rdx,[src]
    call msc_write
    cmp eax,MSC_E_WP
    require je
    call ref_same
    require je
    cmp byte [msc_sense],7
    require je

    ; flush sends SYNCHRONIZE CACHE
    attached
    call msc_flush
    test eax,eax
    require jz
    is n_sync,1
    is proto_bad,0

    ; a disk without that command holds nothing back: no error, and it is
    ; not asked again until it is attached again
    attached
    mov dword [k_sync_fails],1000000
    mov dword [k_sync_sense],0x2005     ; illegal request, invalid command (05/20/00)
    call msc_flush
    test eax,eax
    require jz
    mov eax,[n_sync]
    test eax,eax
    require jnz
    mov [n_sync_was],eax
    call msc_flush
    test eax,eax
    require jz
    mov eax,[n_sync_was]
    cmp [n_sync],eax
    require je
    mov edi,40                          ; and the disk goes on working
    mov esi,2
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is proto_bad,0
    attached
    call msc_flush
    is n_sync,1

    ; other ILLEGAL REQUEST errors (e.g. 05/24/00 invalid field in CDB, or
    ; 05/20/01 non-zero ASCQ) are NOT "command unsupported": propagate the
    ; failure and do NOT permanently disable future flushes
    attached
    mov dword [k_sync_fails],1000000
    mov dword [k_sync_sense],0x002405   ; 05/24/00 invalid field in CDB
    call msc_flush
    cmp eax,MSC_E_CHECK
    require je
    is n_sync,MSC_TRIES
    cmp byte [msc_nosync],0
    require je
    mov dword [k_sync_fails],0          ; next flush must still be sent and succeed
    call msc_flush
    test eax,eax
    require jz
    is n_sync,MSC_TRIES+1

    attached
    mov dword [k_sync_fails],1000000
    mov dword [k_sync_sense],0x012005   ; 05/20/01 non-zero ASCQ
    call msc_flush
    cmp eax,MSC_E_CHECK
    require je
    cmp byte [msc_nosync],0
    require je

    ; a flush that fails once is tried again
    attached
    mov dword [k_sync_fails],1
    mov dword [k_sync_sense],0x0c03     ; medium error, write error
    call msc_flush
    test eax,eax
    require jz
    is n_sync,2

    ; one that keeps failing is an error: what was written may not be safe
    attached
    mov dword [k_sync_fails],1000000
    mov dword [k_sync_sense],0x0c03
    call msc_flush
    cmp eax,MSC_E_CHECK
    require je
    is n_sync,MSC_TRIES
    cmp byte [msc_sense],3
    require je
    call msc_flush                      ; and is asked again the next time
    cmp eax,MSC_E_CHECK
    require je
    is n_sync,2*MSC_TRIES

    ; no disk: an error
    fresh
    mov byte [msc_ready],0
    mov byte [msc_dead],0
    call msc_flush
    cmp eax,MSC_E_NODISK
    require je

    ; ---- faults ---------------------------------------------------------
    ; the data stage stalls once (the command failed): the halt is cleared,
    ; the status read, the command sent again
    attached
    mov dword [k_read_fail],1
    mov edi,40
    mov esi,3
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    lea rsi,[disk+40*512]
    lea rdi,[dst]
    mov ecx,3*512
    repe cmpsb
    require je
    is n_clr_in,1
    is n_reset,0
    is proto_bad,0

    ; the status stage stalls once: read again, the command is not resent
    attached
    mov dword [k_csw_stall],1
    mov edi,41
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_clr_in,1
    is n_cmd,1
    is proto_bad,0

    ; a status with the wrong tag: reset recovery, then the command again
    attached
    mov dword [k_bad_tag],0x100
    mov edi,42
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    is n_cmd,2
    lea rsi,[disk+42*512]
    lea rdi,[dst]
    mov ecx,512
    repe cmpsb
    require je

    ; phase error: reset recovery, then the command again
    attached
    mov dword [k_phase_err],1
    mov edi,43
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    is n_cmd,2

    ; the device stalls the CBW: reset recovery, then again
    attached
    mov dword [k_cbw_stall],1
    mov edi,44
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    is proto_bad,0

    ; a transfer error in the data stage of a write: reset recovery, then again
    attached
    mov dword [k_err_at],2
    mov edi,500
    mov esi,1
    lea rdx,[src]
    call msc_write
    test eax,eax
    require jz
    is n_reset,1
    lea rsi,[src]
    lea rdi,[ref+500*512]
    mov ecx,512
    rep movsb
    call ref_same
    require je

    ; fewer bytes than asked for, with a good status: not taken as a read
    attached
    mov dword [k_short],1000000
    mov edi,45
    mov esi,2
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_IO
    require je
    is n_cmd,MSC_TRIES

    ; a block that cannot be read: a bounded number of tries, then the error
    attached
    mov dword [k_read_fail],1000000
    mov edi,46
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_CHECK
    require je
    cmp byte [msc_sense],3              ; medium error
    require je
    cmp byte [msc_sense+1],0x11
    require je
    is proto_bad,0
    ; and the next command works
    mov dword [k_read_fail],0
    mov edi,46
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz

    ; the status says some of the data did not count (dCSWDataResidue): a
    ; write is not taken as written, a read not as read
    attached
    mov dword [k_residue],512
    mov dword [k_residue_n],1
    mov edi,600
    mov esi,2
    lea rdx,[src]
    call msc_write
    test eax,eax
    require jz
    is n_cmd,2                          ; sent again
    attached
    mov dword [k_residue],1
    mov dword [k_residue_n],1000000
    mov edi,600
    mov esi,2
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_IO
    require je
    is n_cmd,MSC_TRIES
    ; a residue larger than the transfer is nonsense some drives send: ignored
    attached
    mov dword [k_residue],0x10000
    mov dword [k_residue_n],1000000
    mov edi,601
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_cmd,1
    lea rsi,[src]                       ; the disk as the test expects it again
    lea rdi,[ref+600*512]
    mov ecx,2*512
    rep movsb
    call ref_same
    require je

    ; a status that is not a status
    attached
    mov dword [k_bad_sig],1
    mov edi,49
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    is n_cmd,2

    ; a disk that stays "not ready" for a read: a bounded number of tries
    attached
    mov dword [k_rw_notready],1000000
    mov edi,50
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_CHECK
    require je
    cmp byte [msc_sense],2
    require je
    cmp dword [n_cmd],2*MSC_TRIES       ; each try is the command and a REQUEST SENSE
    require je

    ; no answer to the command itself, or to the status: the same recovery
    attached
    mov dword [k_timeout_at],1
    mov edi,51
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    attached
    mov dword [k_timeout_at],3
    mov edi,51
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1

    ; reset recovery itself fails: the device is given up
    attached
    mov dword [k_phase_err],1
    mov dword [k_reset_fail],1
    mov edi,47
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_DEAD
    require je

    ; no answer once, in the data stage: reset recovery, then the command again
    attached
    mov dword [k_timeout_at],2
    mov edi,48
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    is n_cmd,2
    lea rsi,[disk+48*512]
    lea rdi,[dst]
    mov ecx,512
    repe cmpsb
    require je

    ; a drive that takes no command until it is reset (seen on a real stick
    ; after a command it did not understand)
    attached
    mov dword [k_hung],1
    mov edi,52
    mov esi,3
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    is n_reset,1
    lea rsi,[disk+52*512]
    lea rdi,[dst]
    mov ecx,3*512
    repe cmpsb
    require je

    ; a timeout now and then, with good commands in between, is not the end
    attached
    mov ebx,6
.flaky:
    mov eax,[n_bulk]
    add eax,2
    mov [k_timeout_at],eax
    mov edi,53
    mov esi,1
    lea rdx,[dst]
    call msc_read
    test eax,eax
    require jz
    dec ebx
    jnz .flaky

    ; no answer and the reset fails: given up at once
    attached
    mov dword [k_timeout_at],1
    mov dword [k_reset_fail],1
    mov edi,48
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_DEAD
    require je
    is n_bulk,1

    ; the status never comes: given up after two tries
    attached
    mov dword [k_csw_silent],1
    mov edi,48
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_DEAD
    require je
    is n_cmd,2

    ; no answer ever again: the device is given up for good, after two timeouts
    attached
    mov dword [k_timeout_from],2
    mov edi,48
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_DEAD
    require je
    cmp byte [msc_dead],1
    require je
    is n_bulk,3                         ; command, data (nothing), command (nothing)
    is n_reset,1
    call counters_clear
    mov edi,48
    mov esi,1
    lea rdx,[dst]
    call msc_read
    cmp eax,MSC_E_DEAD
    require je
    mov edi,48
    mov esi,1
    lea rdx,[src]
    call msc_write
    cmp eax,MSC_E_DEAD
    require je
    call msc_flush
    cmp eax,MSC_E_DEAD
    require je
    lea rsi,[cdb_tur]                   ; and a bare command
    mov edx,6
    xor ecx,ecx
    xor edi,edi
    xor r8d,r8d
    call msc_cmd
    cmp eax,MSC_E_DEAD
    require je
    is n_bulk,0
    ; attaching again starts over
    call dev_reset
    call msc_attach
    test eax,eax
    require jz
    cmp byte [msc_dead],0
    require je
    call ref_same
    require je

    ; ---- every error has a sentence -------------------------------------
    mov ebx,1
.texts:
    mov eax,ebx
    call msc_err_text
    cmp byte [rsi],0
    require jne
    inc ebx
    cmp ebx,MSC_E_LAST
    jbe .texts

    ; ---- the partition finder -------------------------------------------
    ; a GPT disk: ESP at 64, 1000 blocks; a second partition after it
    call make_gpt
    attached
    ; booted from the second partition, named by its GUID and start
    mov byte [boot_part_sigtype],2
    lea rsi,[g_part2]
    lea rdi,[boot_part_sig]
    mov ecx,16
    rep movsb
    mov qword [boot_part_start],1100
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    ; the GUID is right but the start is not: not this disk
    mov qword [boot_part_start],1101
    call msc_find_part
    test eax,eax
    require jnz
    ; another disk's GUID
    mov qword [boot_part_start],1100
    xor byte [boot_part_sig+9],1
    call msc_find_part
    test eax,eax
    require jnz
    ; an MBR signature cannot match a GPT disk
    mov byte [boot_part_sigtype],1
    call msc_find_part
    test eax,eax
    require jnz
    ; not booted from a partition: the first EFI System Partition
    mov byte [boot_part_sigtype],0
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp qword [msc_part_secs],1000
    require je
    ; a type that only starts like the ESP's is not one
    xor byte [disk+2*512+12],1
    call msc_find_part
    test eax,eax
    require jnz
    ; 256-byte entries are read at the right places
    call make_gpt
    mov dword [disk+512+84],256
    lea rsi,[disk+2*512+128]            ; move entry 1 to where 256-byte entries put it
    lea rdi,[disk+2*512+256]
    mov ecx,128
    rep movsb
    mov qword [disk+2*512+128+40],1500  ; what was entry 1 is now padding of entry 0: not an entry
    mov byte [boot_part_sigtype],2
    lea rsi,[g_part2]
    lea rdi,[boot_part_sig]
    mov ecx,16
    rep movsb
    mov qword [boot_part_start],1100
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    ; a partition that runs past the end of the disk is refused
    call make_gpt
    mov qword [disk+2*512+128+40],DISK_SECS
    call msc_find_part
    test eax,eax
    require jnz
    ; one that ends before it starts
    call make_gpt
    mov qword [disk+2*512+128+40],1099
    call msc_find_part
    test eax,eax
    require jnz
    mov qword [disk+2*512+128+40],1000
    call msc_find_part
    test eax,eax
    require jnz
    ; a header that points its entries outside the disk, or has a senseless
    ; entry size: refused without a read past the disk
    call make_gpt
    mov qword [disk+512+72],DISK_SECS
    call msc_find_part
    test eax,eax
    require jnz
    mov rax,0x7fffffffffffffff
    mov [disk+512+72],rax
    call msc_find_part
    test eax,eax
    require jnz
    call make_gpt
    mov dword [disk+512+84],0
    call msc_find_part
    test eax,eax
    require jnz
    mov dword [disk+512+84],100
    call msc_find_part
    test eax,eax
    require jnz
    mov dword [disk+512+84],0x80000080
    call msc_find_part
    test eax,eax
    require jnz
    ; an entry count of 4 billion: the scan still ends
    call make_gpt
    mov dword [disk+512+80],0xffffffff
    xor byte [boot_part_sig+3],1
    mov dword [n_cmd],0
    call msc_find_part
    test eax,eax
    require jnz
    cmp dword [n_cmd],200
    require jb
    is proto_bad,0

    ; an MBR disk: signature 0x1234abcd, a FAT32 partition at 63
    call make_mbr
    mov byte [boot_part_sigtype],1
    mov dword [boot_part_sig],0x1234abcd
    mov qword [boot_part_start],63
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],63
    require je
    cmp qword [msc_part_secs],2000
    require je
    mov dword [boot_part_sig],0x1234abce
    call msc_find_part
    test eax,eax
    require jnz
    mov dword [boot_part_sig],0x1234abcd
    mov qword [boot_part_start],64
    call msc_find_part
    test eax,eax
    require jnz
    mov byte [boot_part_sigtype],2      ; a GUID cannot match an MBR disk
    mov qword [boot_part_start],63
    call msc_find_part
    test eax,eax
    require jnz
    mov byte [boot_part_sigtype],0      ; not booted from a partition: the first FAT one
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],63
    require je
    ; past the end of the disk
    mov dword [disk+446+12],DISK_SECS
    call msc_find_part
    test eax,eax
    require jnz
    ; no FAT partition at all
    call make_mbr
    mov byte [disk+446+4],0x83
    call msc_find_part
    test eax,eax
    require jnz

    ; no partition table: the whole disk is one FAT volume
    call make_floppy
    mov byte [boot_part_sigtype],0
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],0
    require je
    cmp qword [msc_part_secs],DISK_SECS
    require je
    ; block 0 only looks a little like a boot sector: not a volume
    mov word [disk+11],1024
    call msc_find_part
    test eax,eax
    require jnz
    mov word [disk+11],512
    mov byte [disk+13],6                ; blocks per cluster must be a power of two
    call msc_find_part
    test eax,eax
    require jnz
    mov byte [disk+13],8
    mov byte [disk+16],3                ; one or two FATs
    call msc_find_part
    test eax,eax
    require jnz
    mov byte [disk+16],2
    mov word [disk+14],0                ; at least the boot sector is reserved
    call msc_find_part
    test eax,eax
    require jnz
    mov word [disk+14],32
    mov byte [disk],0x33                ; no jump at the start
    call msc_find_part
    test eax,eax
    require jnz
    mov byte [disk],0xeb
    call msc_find_part
    test eax,eax
    require jz
    ; no 0x55AA: nothing
    mov word [disk+510],0
    call msc_find_part
    test eax,eax
    require jnz
    ; ---- LLM_ASM_DATA partition selection -------------------------------
    ; Standard GPT: ESP at entry 0 (64..1063), LLM_ASM_DATA at entry 1 (1100..2000)
    call make_gpt_data
    mov byte [boot_part_sigtype],2
    lea rsi,[g_part1]
    lea rdi,[boot_part_sig]
    mov ecx,16
    rep movsb
    mov qword [boot_part_start],64
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    cmp byte [msc_part_is_data],1
    require je

    ; Reordered GPT: LLM_ASM_DATA at entry 0 (1100..2000), ESP at entry 1 (64..1063)
    call make_gpt_data
    lea rsi,[disk+2*512]                ; swap entry 0 and entry 1 via dst
    lea rdi,[dst]
    mov ecx,128
    rep movsb
    lea rsi,[disk+2*512+128]
    lea rdi,[disk+2*512]
    mov ecx,128
    rep movsb
    lea rsi,[dst]
    lea rdi,[disk+2*512+128]
    mov ecx,128
    rep movsb
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    cmp byte [msc_part_is_data],1
    require je

    ; Unrelated stick with LLM_ASM_DATA but wrong boot GUID: MUST be refused
    call make_gpt_data
    xor byte [boot_part_sig+5],1
    call msc_find_part
    test eax,eax
    require jnz
    cmp qword [msc_part_lba],0
    require je
    cmp qword [msc_part_secs],0
    require je
    cmp byte [msc_part_is_data],0
    require je
    xor byte [boot_part_sig+5],1        ; restore g_part1

    ; Booted from CD/network (sigtype 0) with ESP + LLM_ASM_DATA: selects LLM_ASM_DATA
    call make_gpt_data
    mov byte [boot_part_sigtype],0
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    cmp byte [msc_part_is_data],1
    require je

    ; Fallback when LLM_ASM_DATA is absent: boot partition, msc_part_is_data == 0
    call make_gpt
    mov byte [boot_part_sigtype],2
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp qword [msc_part_secs],1000
    require je
    cmp byte [msc_part_is_data],0
    require je

    ; Name must match LLM_ASM_DATA exactly (no suffix, prefix, or wrong case)
    call make_gpt_data
    mov word [disk+2*512+128+56+24],'2' ; "LLM_ASM_DATA2"
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp byte [msc_part_is_data],0
    require je

    call make_gpt_data
    mov word [disk+2*512+128+56+22],0   ; "LLM_ASM_DAT"
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp byte [msc_part_is_data],0
    require je

    call make_gpt_data
    mov word [disk+2*512+128+56],'l'    ; "lLM_ASM_DATA"
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp byte [msc_part_is_data],0
    require je

    ; Unused GPT slot (type GUID = 0) with leftover LLM_ASM_DATA name: ignored
    call make_gpt_data
    mov qword [disk+2*512+128],0
    mov qword [disk+2*512+128+8],0
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],64
    require je
    cmp byte [msc_part_is_data],0
    require je

    ; Malformed LLM_ASM_DATA: refused (must NOT silently fall back to writing ESP)
    call make_gpt_data
    mov qword [disk+2*512+128+40],DISK_SECS ; past end of disk
    call msc_find_part
    test eax,eax
    require jnz

    call make_gpt_data
    mov qword [disk+2*512+128+40],1099  ; ends before start
    call msc_find_part
    test eax,eax
    require jnz

    call make_gpt_data
    mov qword [disk+2*512+128+32],0     ; starts at LBA 0
    mov qword [disk+2*512+128+40],10
    call msc_find_part
    test eax,eax
    require jnz

    call make_gpt_data
    mov qword [disk+2*512+128+32],1000  ; overlaps ESP (64..1063)
    mov qword [disk+2*512+128+40],1500
    call msc_find_part
    test eax,eax
    require jnz

    call make_gpt_data
    mov qword [disk+2*512+128+32],64    ; identical to ESP (64..1063)
    mov qword [disk+2*512+128+40],1063
    call msc_find_part
    test eax,eax
    require jnz

    ; 256-byte GPT entries with LLM_ASM_DATA at entry 1 (offset 256)
    call make_gpt_data
    mov dword [disk+512+84],256
    lea rsi,[disk+2*512+128]
    lea rdi,[disk+2*512+256]
    mov ecx,128
    rep movsb
    lea rdi,[disk+2*512+128]            ; clear padding of entry 0
    xor eax,eax
    mov ecx,128
    rep stosb
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    cmp byte [msc_part_is_data],1
    require je

    ; LLM_ASM_DATA in a later GPT sector (entry 5, in LBA 3)
    call make_gpt_data
    lea rsi,[disk+2*512+128]
    lea rdi,[disk+3*512+128]
    mov ecx,128
    rep movsb
    lea rdi,[disk+2*512+128]
    xor eax,eax
    mov ecx,128
    rep stosb
    call msc_find_part
    test eax,eax
    require jz
    cmp qword [msc_part_lba],1100
    require je
    cmp qword [msc_part_secs],901
    require je
    cmp byte [msc_part_is_data],1
    require je

    ; a read error while looking: nothing, and no crash
    call make_gpt
    mov dword [k_read_fail],1000000
    call msc_find_part
    test eax,eax
    require jnz
    is proto_bad,0

    xor edi,edi
    mov eax,60
    syscall

failed:
    ; "test_usb_msc: check NNNN failed\n"
    lea rdi,[fail_num+3]
    mov ecx,10
.dig:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [rdi],dl
    dec rdi
    test eax,eax
    jnz .dig
    mov eax,1
    mov edi,2
    lea rsi,[fail_msg]
    mov edx,fail_len
    syscall
    mov edi,1
    mov eax,60
    syscall

; ---- disk images -----------------------------------------------------------
zero_head:                              ; the first 64 blocks
    lea rdi,[disk]
    xor eax,eax
    mov ecx,64*512
    rep stosb
    ret

make_gpt:
    call zero_head
    mov word [disk+510],0xaa55
    mov byte [disk+446+4],0xee          ; protective MBR
    mov dword [disk+446+8],1
    mov rax,'EFI PART'
    mov [disk+512],rax
    mov qword [disk+512+72],2           ; entries at LBA 2
    mov dword [disk+512+80],128
    mov dword [disk+512+84],128
    lea rsi,[g_esp_type]                ; entry 0: the ESP
    lea rdi,[disk+2*512]
    mov ecx,16
    rep movsb
    lea rsi,[g_part1]
    mov ecx,16
    rep movsb
    mov qword [disk+2*512+32],64
    mov qword [disk+2*512+40],1063
    lea rsi,[g_linux_type]              ; entry 1
    lea rdi,[disk+2*512+128]
    mov ecx,16
    rep movsb
    lea rsi,[g_part2]
    mov ecx,16
    rep movsb
    mov qword [disk+2*512+128+32],1100
    mov qword [disk+2*512+128+40],2000
    ret

make_gpt_data:
    call make_gpt
    lea rsi,[g_data_type]               ; entry 1: Basic Data named LLM_ASM_DATA
    lea rdi,[disk+2*512+128]
    mov ecx,16
    rep movsb
    lea rsi,[s_data_name]
    lea rdi,[disk+2*512+128+56]
    mov ecx,s_data_name_len
    rep movsb
    ret

make_mbr:
    call zero_head
    mov word [disk+510],0xaa55
    mov dword [disk+440],0x1234abcd
    mov byte [disk+446+4],0x0c          ; FAT32 LBA
    mov dword [disk+446+8],63
    mov dword [disk+446+12],2000
    ret

make_floppy:                            ; a FAT boot sector in block 0
    call zero_head
    mov word [disk+510],0xaa55
    mov byte [disk],0xeb
    mov byte [disk+1],0x58
    mov byte [disk+2],0x90
    mov word [disk+11],512
    mov byte [disk+13],8
    mov word [disk+14],32
    mov byte [disk+16],2
    ret

ref_sync:
    lea rsi,[disk]
    lea rdi,[ref]
    mov ecx,DISK_SECS*512
    rep movsb
    ret
ref_same:                               ; ZF = the disk is what the test expects
    lea rsi,[disk]
    lea rdi,[ref]
    mov ecx,DISK_SECS*512
    repe cmpsb
    ret

; ---- the simulated device ---------------------------------------------------
counters_clear:
    lea rdi,[counters]
    xor eax,eax
    mov ecx,counters_len
    rep stosb
    ret
dev_reset:
    lea rdi,[knobs]
    xor eax,eax
    mov ecx,knobs_len
    rep stosb
    call counters_clear
    mov dword [dev_phase],0
    mov dword [dev_sense],0
    ret

msc_x_delay:
    add [n_delay_ms],ecx
    ret
msc_x_clear_halt:
    test edi,edi
    jz .out
    inc dword [n_clr_in]
    xor eax,eax
    ret
.out:
    inc dword [n_clr_out]
    xor eax,eax
    ret
msc_x_reset:
    inc dword [n_reset]
    mov dword [dev_phase],0
    mov dword [k_hung],0
    mov eax,[k_reset_fail]
    ret

; msc_x_bulk(edi = 1 IN, rsi = buffer, edx = bytes, ecx = timeout) -> eax, edx
msc_x_bulk:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edx
    mov ebx,edi
    test ecx,ecx                        ; a transfer with no time limit is a bug
    jz .viol
    inc dword [n_bulk]
    mov eax,[n_bulk]
    cmp dword [k_hung],0
    jne .to
    cmp dword [k_timeout_from],0
    je .to_at
    cmp eax,[k_timeout_from]
    jae .to
.to_at:
    cmp eax,[k_timeout_at]
    jne .no_to
.to:
    mov eax,MSC_X_TIMEOUT
    xor edx,edx
    jmp .ret
.no_to:
    cmp eax,[k_err_at]
    jne .no_err
    mov eax,MSC_X_ERR
    xor edx,edx
    jmp .ret
.no_err:
    mov eax,[dev_phase]
    cmp eax,1
    je .data
    cmp eax,2
    je .csw
    ; ---- command stage
    test ebx,ebx
    jnz .viol
    cmp r13d,31
    jne .viol
    cmp dword [r12],0x43425355
    jne .viol
    cmp byte [r12+13],0
    jne .viol
    movzx eax,byte [r12+14]
    test eax,eax
    jz .viol
    cmp eax,16
    ja .viol
    test byte [r12+12],0x7f
    jnz .viol
    cmp dword [k_cbw_stall],0
    je .accept
    dec dword [k_cbw_stall]
    jmp .stall
.accept:
    mov rsi,r12
    lea rdi,[last_cbw]
    mov ecx,31
    rep movsb
    inc dword [n_cmd]
    mov eax,[r12+4]
    mov [dev_tag],eax
    mov eax,[r12+8]
    mov [dev_dlen],eax
    movzx eax,byte [r12+12]
    shr eax,7
    mov [dev_in],eax
    mov dword [dev_status],0
    mov dword [dev_resp_len],0
    mov qword [dev_resp],0
    mov qword [dev_wr],0
    mov dword [dev_stall_data],0
    call dev_exec
    mov eax,2
    cmp dword [dev_dlen],0
    je .phase
    mov eax,1
.phase:
    mov [dev_phase],eax
    xor eax,eax
    mov edx,31
    jmp .ret
    ; ---- data stage
.data:
    cmp ebx,[dev_in]
    jne .viol
    cmp r13d,[dev_dlen]
    jne .viol
    mov dword [dev_phase],2
    cmp dword [dev_stall_data],0
    jne .stall
    test ebx,ebx
    jz .d_out
    mov ecx,[dev_resp_len]
    cmp ecx,r13d
    cmova ecx,r13d
    cmp dword [k_short],0
    je .d_in
    dec dword [k_short]
    shr ecx,1
.d_in:
    mov edx,ecx
    mov rsi,[dev_resp]
    mov rdi,r12
    rep movsb
    xor eax,eax
    jmp .ret
.d_out:
    mov rdi,[dev_wr]
    test rdi,rdi
    jz .d_sink
    mov rsi,r12
    mov ecx,r13d
    rep movsb
.d_sink:
    mov edx,r13d
    xor eax,eax
    jmp .ret
    ; ---- status stage
.csw:
    cmp ebx,1
    jne .viol
    cmp r13d,13
    jne .viol
    cmp dword [k_csw_silent],0
    jne .to
    cmp dword [k_csw_stall],0
    je .csw_send
    dec dword [k_csw_stall]
    jmp .stall
.csw_send:
    mov eax,0x53425355
    xor eax,[k_bad_sig]
    mov dword [k_bad_sig],0
    mov [r12],eax
    mov eax,[dev_tag]
    xor eax,[k_bad_tag]
    mov dword [k_bad_tag],0
    mov [r12+4],eax
    mov dword [r12+8],0
    cmp dword [k_residue_n],0
    je .csw_res
    cmp dword [dev_dlen],0
    je .csw_res
    dec dword [k_residue_n]
    mov eax,[k_residue]
    mov [r12+8],eax
.csw_res:
    mov eax,[dev_status]
    cmp dword [k_phase_err],0
    je .csw_st
    dec dword [k_phase_err]
    mov eax,2
.csw_st:
    mov [r12+12],al
    mov dword [dev_phase],0
    xor eax,eax
    mov edx,13
    jmp .ret
.stall:
    mov eax,MSC_X_STALL
    xor edx,edx
    jmp .ret
.viol:
    inc dword [proto_bad]
    mov eax,MSC_X_ERR
    xor edx,edx
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; run the SCSI command in last_cbw
dev_exec:
    lea rsi,[last_cbw+15]
    movzx eax,byte [rsi]
    cmp al,0x12
    je .inquiry
    cmp al,0x00
    je .tur
    cmp al,0x03
    je .sense
    cmp al,0x25
    je .capacity
    cmp al,0x28
    je .read
    cmp al,0x2a
    je .write
    cmp al,0x35
    je .sync
    mov eax,0x2005                      ; illegal request, invalid command
.fail:                                  ; byte 0 = sense key, byte 1 = ASC, byte 2 = ASCQ
    mov [dev_sense],eax
    mov dword [dev_status],1
    mov dword [dev_stall_data],1
    ret
.inquiry:
    cmp byte [rsi+4],36
    jne .bad
    lea rdi,[resp_buf]
    push rsi
    lea rsi,[inq_data]
    mov ecx,36
    rep movsb
    pop rsi
    mov eax,[k_devtype]
    mov [resp_buf],al
    cmp byte [k_name_junk],0
    je .inq_out
    mov byte [resp_buf+9],0x01
    mov byte [resp_buf+17],0xff
    mov byte [resp_buf+31],0x7f
.inq_out:
    lea rax,[resp_buf]
    mov [dev_resp],rax
    mov dword [dev_resp_len],36
    ret
.tur:
    cmp dword [k_notready],0
    je .ok
    dec dword [k_notready]
    mov eax,0x0402                      ; not ready, becoming ready
    jmp .fail
.sense:
    cmp byte [rsi+4],18
    jne .bad
    lea rdi,[resp_buf]
    xor eax,eax
    mov ecx,18
    rep stosb
    mov byte [resp_buf],0x70
    mov byte [resp_buf+7],10
    mov al,[dev_sense]
    mov [resp_buf+2],al
    mov al,[dev_sense+1]
    mov [resp_buf+12],al
    mov al,[dev_sense+2]
    mov [resp_buf+13],al
    mov dword [dev_sense],0
    lea rax,[resp_buf]
    mov [dev_resp],rax
    mov dword [dev_resp_len],18
    ret
.capacity:
    mov eax,[k_lastlba]
    test eax,eax
    jnz .cap_lba
    mov eax,DISK_SECS-1
.cap_lba:
    bswap eax
    mov [resp_buf],eax
    mov eax,[k_blocklen]
    test eax,eax
    jnz .cap_len
    mov eax,512
.cap_len:
    bswap eax
    mov [resp_buf+4],eax
    lea rax,[resp_buf]
    mov [dev_resp],rax
    mov dword [dev_resp_len],8
    ret
.read:
    call .lba_n
    jc .range
    cmp dword [dev_in],1
    jne .bad
    cmp dword [k_read_fail],0
    je .read_ok
    dec dword [k_read_fail]
    mov eax,0x1103                      ; medium error, unrecovered read error
    jmp .fail
.read_ok:
    cmp dword [k_rw_notready],0
    je .read_go
    dec dword [k_rw_notready]
    mov eax,0x0402
    jmp .fail
.read_go:
    lea rdx,[disk]
    add rax,rdx
    mov [dev_resp],rax
    mov [dev_resp_len],ecx
    ret
.write:
    call .lba_n
    jc .range
    cmp dword [dev_in],0
    jne .bad
    cmp dword [k_wp],0
    je .write_ok
    mov eax,0x2707                      ; data protect, write protected
    jmp .fail
.write_ok:
    lea rdx,[disk]
    add rax,rdx
    mov [dev_wr],rax
    ret
.sync:
    inc dword [n_sync]
    cmp dword [k_sync_fails],0
    je .ok
    dec dword [k_sync_fails]
    mov eax,[k_sync_sense]
    jmp .fail
.ok:
    ret
.range:
    mov eax,0x2105                      ; illegal request, LBA out of range
    jmp .fail
.bad:
    inc dword [proto_bad]
    ret
; READ/WRITE(10) at rsi -> rax = byte offset in the disk, ecx = bytes; CF = out
; of range. The CBW's data length must be the blocks asked for.
.lba_n:
    mov eax,[rsi+2]
    bswap eax
    movzx ecx,word [rsi+7]
    xchg cl,ch
    lea rdx,[rax+rcx]
    cmp rdx,DISK_SECS
    ja .lba_out
    shl rax,9
    shl ecx,9
    cmp ecx,[dev_dlen]
    je .lba_ok
    inc dword [proto_bad]
.lba_ok:
    clc
    ret
.lba_out:
    stc
    ret

section .data
inq_data:   db 0,0x80,4,2,31,0,0,0
            db 'VendorX '
            db 'Product Name    '
            db '1.00'
cdb_tur:    times 16 db 0
s_name:     db 'VendorX Product Name',0
s_name_len  equ $-s_name
g_esp_type: db 0x28,0x73,0x2a,0xc1,0x1f,0xf8,0xd2,0x11,0xba,0x4b,0x00,0xa0,0xc9,0x3e,0xc9,0x3b
g_data_type: db 0xa2,0xa0,0xd0,0xeb,0xe5,0xb9,0x33,0x44,0x87,0xc0,0x68,0xb6,0xb7,0x26,0x99,0xc7
g_linux_type: db 0xaf,0x3d,0xc6,0x0f,0x83,0x84,0x72,0x47,0x8e,0x79,0x3d,0x69,0xd8,0x47,0x7d,0xe4
s_data_name: dw __utf16__('LLM_ASM_DATA'),0
s_data_name_len equ $-s_data_name
g_part1:    db 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
g_part2:    db 0xa1,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,0xab,0xac,0xad,0xae,0xaf,0xb0
fail_msg:   db 'test_usb_msc: check '
fail_num:   db '    '
            db ' failed',10
fail_len    equ $-fail_msg

section .bss
alignb 16
%include "drivers/usb_storage/usb_msc_state.inc"
alignb 16
knobs:
k_notready:   resd 1
k_devtype:    resd 1
k_blocklen:   resd 1
k_lastlba:    resd 1
k_csw_stall:  resd 1
k_cbw_stall:  resd 1
k_bad_tag:    resd 1
k_phase_err:  resd 1
k_wp:         resd 1
k_timeout_at: resd 1
k_err_at:     resd 1
k_read_fail:  resd 1
k_short:      resd 1
k_reset_fail: resd 1
k_name_junk:  resd 1
k_bad_sig:    resd 1
k_rw_notready: resd 1
k_timeout_from: resd 1
k_hung:       resd 1
k_csw_silent: resd 1
k_residue:    resd 1
k_residue_n:  resd 1
k_sync_fails: resd 1
k_sync_sense: resd 1
n_sync_was:   resd 1
knobs_len     equ $-knobs
counters:
n_bulk:       resd 1
n_cmd:        resd 1
n_clr_in:     resd 1
n_clr_out:    resd 1
n_reset:      resd 1
n_delay_ms:   resd 1
n_sync:       resd 1
proto_bad:    resd 1
counters_len  equ $-counters
dev_phase:    resd 1
dev_tag:      resd 1
dev_dlen:     resd 1
dev_in:       resd 1
dev_status:   resd 1
dev_resp_len: resd 1
dev_stall_data: resd 1
dev_sense:    resd 1
dev_resp:     resq 1
dev_wr:       resq 1
last_cbw:     resb 32
resp_buf:     resb 64
alignb 64
io_area:      resb 128
alignb 4096
data_area:    resb 4096
dst:          resb 32*512
src:          resb 32*512
alignb 4096
disk:         resb DISK_SECS*512
ref:          resb DISK_SECS*512
