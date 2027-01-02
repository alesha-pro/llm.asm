; tests/native_fat.asm - drivers/usb_storage/fat.inc as a Linux shared library,
; over a disk that is a block of the caller's memory. tests/test_fat.py loads
; it. A shared library takes no absolute address, like the EFI image above
; 4 GiB: a label with an index register does not link.
;
; The disk checks every transfer against the partition and counts the ones
; outside it; it can lose power after a number of blocks written, fail one
; read or one write, or be write-protected.

default rel
bits 64

%define MSC_E_WP 5

%define S_DISK    0                     ; t_get / t_set index: the memory
%define S_BLOCKS  1                     ; its length in blocks
%define S_BUDGET  2                     ; blocks that can still be written (-1: no limit)
%define S_RFAIL   3                     ; the read call that fails, counted down (0: none)
%define S_WFAIL   4                     ; the write call that fails, counted down
%define S_VIOL    5                     ; transfers outside the partition
%define S_READS   6                     ; read calls
%define S_WBLOCKS 7                     ; blocks written
%define S_FLUSHES 8
%define S_WP      9
%define S_WCALLS  10                    ; write calls
%define S_WLAND   11                    ; the write that fails is on the disk all the same
%define S_FFAIL   12                    ; msc_flush always fails
%define S_FFAIL_AT 13                   ; msc_flush fails on Nth call (countdown; 0: none)
%define S_LOG_PTR 14                    ; optional trace buffer of 520B records {u64 lba; u8 data[512]}
%define S_LOG_CAP 15                    ; capacity in records
%define S_LOG_LEN 16                    ; records written
%define S_N       17

section .text

global t_setup, t_get, t_set, t_stamp
global t_mount, t_cd, t_write, t_read, t_delete, t_list, t_text, t_rd, t_wr

%include "drivers/usb_storage/fat.inc"

; ---- the disk ---------------------------------------------------------------
; -> CF = 1 and eax = 4 when [rdi, rdi+esi) is not inside the partition
sim_range:
    mov esi,esi
    mov rax,[msc_part_lba]
    cmp rdi,rax
    jb .viol
    add rax,[msc_part_secs]
    lea rcx,[rdi+rsi]
    cmp rcx,rax
    ja .viol
    cmp rcx,[sim+S_BLOCKS*8]
    ja .viol
    clc
    ret
.viol:
    inc qword [sim+S_VIOL*8]
    mov eax,4
    stc
    ret

msc_read:
    call sim_range
    jc .ret
    inc qword [sim+S_READS*8]
    cmp qword [sim+S_RFAIL*8],0
    je .go
    dec qword [sim+S_RFAIL*8]
    jnz .go
    mov rcx,rsi                         ; a read that fails leaves anything in the buffer
    shl rcx,9
    mov rdi,rdx
    mov al,0xCC
    rep stosb
    mov eax,2
    ret
.go:
    mov rcx,rsi
    shl rcx,9
    mov rsi,rdi
    shl rsi,9
    add rsi,[sim+S_DISK*8]
    mov rdi,rdx
    rep movsb
    xor eax,eax
.ret:
    ret

msc_write:
    call sim_range
    jc .ret
    inc qword [sim+S_WCALLS*8]
    xor r9d,r9d                         ; what it answers
    cmp qword [sim+S_WP*8],0
    jne .wp
    cmp qword [sim+S_WFAIL*8],0
    je .go
    dec qword [sim+S_WFAIL*8]
    jnz .go
    mov r9d,2
    cmp qword [sim+S_WLAND*8],0
    jne .go
    mov eax,2
    ret
.go:
    mov r10,rdi                         ; current LBA for trace log
    mov r8,rsi                          ; blocks
    shl rdi,9
    add rdi,[sim+S_DISK*8]
    mov rsi,rdx
.block:
    test r8,r8
    jz .ok
    cmp qword [sim+S_BUDGET*8],0
    je .cut                             ; the power is gone, and stays gone
    jl .copy
    dec qword [sim+S_BUDGET*8]
.copy:
    mov rax,[sim+S_LOG_PTR*8]
    test rax,rax
    jz .no_log
    mov rcx,[sim+S_LOG_LEN*8]
    cmp rcx,[sim+S_LOG_CAP*8]
    jae .no_log
    inc qword [sim+S_LOG_LEN*8]
    imul rcx,rcx,520
    add rax,rcx
    mov [rax],r10
    push rdi
    push rsi
    lea rdi,[rax+8]
    mov ecx,512
    rep movsb
    pop rsi
    pop rdi
.no_log:
    mov ecx,512
    rep movsb
    inc qword [sim+S_WBLOCKS*8]
    inc r10
    dec r8
    jmp .block
.ok:
    mov eax,r9d
.ret:
    ret
.cut:
    mov eax,2
    ret
.wp:
    mov eax,MSC_E_WP
    ret

msc_flush:
    inc qword [sim+S_FLUSHES*8]
    cmp qword [sim+S_FFAIL*8],0
    jne .ffail
    cmp qword [sim+S_FFAIL_AT*8],0
    je .fok
    dec qword [sim+S_FFAIL_AT*8]
    jz .ffail
.fok:
    mov rax,[sim+S_LOG_PTR*8]
    test rax,rax
    jz .fret
    mov rcx,[sim+S_LOG_LEN*8]
    cmp rcx,[sim+S_LOG_CAP*8]
    jae .fret
    inc qword [sim+S_LOG_LEN*8]
    imul rcx,rcx,520
    add rax,rcx
    mov qword [rax],-1                  ; flush barrier marker
.fret:
    xor eax,eax
    ret
.ffail:
    mov eax,2
    ret

; ---- for Python (System V calls) ---------------------------------------------
; t_setup(disk, blocks, partition first block, partition blocks)
t_setup:
    push rdi
    push rcx
    lea rdi,[sim]
    mov ecx,S_N
    xor eax,eax
    rep stosq
    pop rcx
    pop rdi
    mov [sim+S_DISK*8],rdi
    mov [sim+S_BLOCKS*8],rsi
    mov qword [sim+S_BUDGET*8],-1
    mov [msc_part_lba],rdx
    mov [msc_part_secs],rcx
    mov byte [fat_ok],0
    mov dword [fat_stamp],0
    ret

t_get:
    lea rax,[sim]
    mov rax,[rax+rdi*8]
    ret

t_set:
    lea rax,[sim]
    mov [rax+rdi*8],rsi
    ret

; t_stamp(DOS date << 16 | DOS time)
t_stamp:
    mov [fat_stamp],edi
    ret

t_mount:
    jmp fat_mount

; t_cd(name or NULL, create)
t_cd:
    mov rax,rdi
    mov edi,esi
    mov rsi,rax
    jmp fat_cd

; t_write(name, data, length)
t_write:
    xchg rdi,rsi
    jmp fat_write

; t_read(name, buffer, capacity, &size)
t_read:
    push rcx
    xchg rdi,rsi
    call fat_read
    pop rcx
    mov [rcx],edx
    ret

; t_delete(name)
t_delete:
    mov rsi,rdi
    jmp fat_delete

; t_list(buffer, max, &count, files to pass over)
t_list:
    push rdx
    mov eax,ecx
    mov ecx,esi
    mov esi,eax
    call fat_list
    pop rcx
    mov [rcx],edx
    ret

; t_rd(sector, sectors, to), t_wr(sector, sectors, from): the driver's one way to the disk
t_rd:
    mov eax,edi
    mov ecx,esi
    mov rdi,rdx
    jmp fat_rd
t_wr:
    mov eax,edi
    mov ecx,esi
    mov rdi,rdx
    jmp fat_wr

; t_text(code) -> sentence
t_text:
    mov eax,edi
    call fat_err_text
    mov rax,rsi
    ret

section .bss
sim:            resq S_N
msc_part_lba:   resq 1
msc_part_secs:  resq 1
%include "drivers/usb_storage/fat_state.inc"
