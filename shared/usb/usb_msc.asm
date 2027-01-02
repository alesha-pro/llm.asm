; ============================================================================
; usb_msc.asm - USB mass storage (a memory stick) as a small block device
;
; The class driver for interface 08/06/50 (SCSI commands over Bulk-Only Transport)
; on top of xhci.asm. It offers 512-byte sector reads and writes and nothing else:
; no partitions, no filesystem. Nothing is read or written until a caller asks.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved; main context only, it
; waits for the hardware and calls xhci_poll meanwhile)
;   int      msc_count(void)         drives claimed at boot (0..MSC_MAX)
;   int      msc_open(int idx)       wait until the drive is ready and read its size;
;                                    0 = usable, -1 = not (or not 512-byte sectors)
;   uint64   msc_sectors(int idx)    size in sectors, 0 before a successful msc_open
;   int      msc_read (uint64 idx, uint64 lba, uint32 count, void *buf)   0 / -1
;   int      msc_write(uint64 idx, uint64 lba, uint32 count, const void *buf)  0 / -1
;   int      msc_flush(int idx)      SYNCHRONIZE CACHE; 0 also if the drive has none
;   int      msc_probe(dev)          class driver entry, see xhci.inc (no start function)
;
; A drive that stops answering, or breaks the protocol, is not used again until the
; next boot: a transfer may still be queued on it.
; ============================================================================

bits 64
default rel

%include "xhci.inc"

global msc_probe
global msc_count
global msc_open
global msc_sectors
global msc_read
global msc_write
global msc_flush
extern xhci_cfgdesc
extern xhci_ctrl
extern xhci_configure
extern xhci_submit
extern xhci_poll
extern xhci_udelay

%define MSC_MAX         4
%define MSC_BLOCKS      8               ; sectors per command: the 4 KiB bounce buffer

%define EP_I            0               ; endpoint indexes, in the order configured
%define EP_O            1

; driver state inside the device's private area
%define M_ADDR_IN       (D_PRIV + 0x00) ; endpoint addresses
%define M_ADDR_OUT      (D_PRIV + 0x04)
%define M_DONE          (D_PRIV + 0x08) ; set by msc_cb
%define M_CC            (D_PRIV + 0x0C)
%define M_BYTES         (D_PRIV + 0x10)
%define M_TAG           (D_PRIV + 0x14)
%define M_STATE         (D_PRIV + 0x18) ; 0 not opened, 1 ready, -1 dead
%define M_SECTORS       (D_PRIV + 0x20) ; qword

; small DMA buffers, inside DV_RPT
%define DV_CBW          (DV_RPT + 0x00) ; 31 bytes
%define DV_CSW          (DV_RPT + 0x40) ; 13 bytes
%define DV_SMALL        (DV_RPT + 0x80) ; sense data, capacity

%define CBW_SIG         0x43425355
%define CSW_SIG         0x53425355
%define CC_STALL        6

section .text

; ---------------------------------------------------------------------------
; msc_probe: rdi = dev -> 0 claimed, 1 not a mass storage drive, -1 setup failed
; ---------------------------------------------------------------------------
msc_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x20                   ; [rsp] endpoint table: IN, OUT
    mov     rbx, rdi
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    xor     r12d, r12d                  ; configuration value
    xor     r13d, r13d                  ; inside a Bulk-Only interface
    call    xhci_cfgdesc                ; rax = descriptors, edx = length
    mov     rsi, rax
    mov     ecx, edx
    lea     r9, [rsi + rcx]
.pl:
    lea     rax, [rsi + 2]
    cmp     rax, r9
    ja      .pd
    movzx   eax, byte [rsi]             ; bLength: the whole descriptor must be inside
    cmp     eax, 2
    jb      .pd
    lea     rdx, [rsi + rax]
    cmp     rdx, r9
    ja      .pd
    movzx   edx, byte [rsi + 1]
    cmp     edx, 2                      ; configuration
    jne     .n2
    cmp     eax, 9
    jb      .pn
    movzx   r12d, byte [rsi + 5]
    jmp     .pn
.n2:
    cmp     edx, 4                      ; interface
    jne     .n4
    cmp     word [rsp + 2], 0           ; both endpoints found already: stop at the next one
    je      .if
    cmp     word [rsp + 10], 0
    jne     .pd
.if:
    xor     r13d, r13d
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 0
    cmp     eax, 9
    jb      .pn
    cmp     byte [rsi + 3], 0           ; alternate setting 0 (UAS drives offer it too)
    jne     .pn
    cmp     byte [rsi + 5], 8           ; mass storage
    jne     .pn
    cmp     byte [rsi + 6], 6           ; SCSI
    jne     .pn
    cmp     byte [rsi + 7], 0x50        ; Bulk-Only
    jne     .pn
    mov     r13d, 1
    jmp     .pn
.n4:
    cmp     edx, 5                      ; endpoint
    jne     .pn
    test    r13d, r13d
    jz      .pn
    cmp     eax, 7
    jb      .pn
    mov     al, [rsi + 3]
    and     al, 3
    cmp     al, 2                       ; bulk
    jne     .pn
    mov     al, [rsi + 2]
    xor     ecx, ecx                    ; table slot: IN 0, OUT 8
    test    al, 0x80
    jnz     .in
    mov     ecx, 8
.in:
    mov     [rsp + rcx + EPT_ADDR], al
    mov     byte [rsp + rcx + EPT_TYPE], 2
    mov     ax, [rsi + 4]
    mov     [rsp + rcx + EPT_MPS], ax
.pn:
    movzx   eax, byte [rsi]
    add     rsi, rax
    jmp     .pl
.pd:
    cmp     word [rsp + 2], 0           ; EPT_MPS of both
    je      .no
    cmp     word [rsp + 10], 0
    je      .no
    cmp     dword [rel g_count], MSC_MAX
    jae     .no
    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, 2
    mov     ecx, r12d
    call    xhci_configure
    test    eax, eax
    jnz     .fail
    movzx   eax, byte [rsp + EPT_ADDR]
    mov     [rbx + M_ADDR_IN], eax
    movzx   eax, byte [rsp + 8 + EPT_ADDR]
    mov     [rbx + M_ADDR_OUT], eax
    lea     rax, [rel msc_cb]
    mov     [rbx + D_CB], rax
    mov     eax, [rel g_count]
    lea     rcx, [rel g_devs]
    mov     [rcx + rax*8], rbx
    inc     dword [rel g_count]
    xor     eax, eax
    jmp     .ret
.no:
    mov     eax, 1
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    add     rsp, 0x20
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; msc_cb: rdi = dev, esi = endpoint index, edx = completion code, ecx = bytes
msc_cb:
    mov     [rdi + M_CC], edx
    mov     [rdi + M_BYTES], ecx
    mov     dword [rdi + M_DONE], 1
    ret

; ---------------------------------------------------------------------------
; transfers. rbx = dev throughout
; ---------------------------------------------------------------------------
; msc_xfer: esi = endpoint index, rdx = buf, ecx = len -> eax = completion code,
; 0xFF = no answer in about 5 s (the drive is then dead)
msc_xfer:
    push    r12
    mov     dword [rbx + M_DONE], 0
    mov     rdi, rbx
    call    xhci_submit
    mov     r12d, 500000                ; x 10 us
.w:
    call    xhci_poll
    cmp     dword [rbx + M_DONE], 0
    jne     .done
    mov     edi, 10
    call    xhci_udelay
    dec     r12d
    jnz     .w
    mov     dword [rbx + M_STATE], -1
    mov     eax, 0xFF
    jmp     .ret
.done:
    mov     eax, [rbx + M_CC]
.ret:
    pop     r12
    ret

; cc_ok: eax = completion code -> ZF set if the transfer worked (1, or 13 short)
cc_ok:
    cmp     eax, 1
    je      .r
    cmp     eax, 13
.r: ret

; clear_halt: esi = endpoint address. The device's side of a STALL (xhci_poll has
; already reset the host's side) -> eax 0 ok
clear_halt:
    sub     rsp, 8
    mov     rdi, rbx
    mov     eax, esi
    shl     rax, 32                     ; wIndex
    mov     rsi, 0x0102                 ; CLEAR_FEATURE(ENDPOINT_HALT)
    or      rsi, rax
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl
    add     rsp, 8
    ret

; msc_cmd: one SCSI command. rsi = CDB (16 bytes), rdx = data buffer, ecx = data
; length (0 = none), r8d = 1 if the data comes from the drive
;   -> eax 0 ok (all data moved), 1 the drive failed the command, -1 transport error
msc_cmd:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cmp     dword [rbx + M_STATE], -1
    je      .dead
    mov     r12, rdx                    ; buffer
    mov     r13d, ecx                   ; length
    mov     r14d, r8d                   ; direction
    xor     r15d, r15d                  ; 1 = the data came up short
    ; ---- command block wrapper ----
    mov     rdi, [rbx + D_DMA]
    add     rdi, DV_CBW
    mov     dword [rdi], CBW_SIG
    inc     dword [rbx + M_TAG]
    mov     eax, [rbx + M_TAG]
    mov     [rdi + 4], eax
    mov     [rdi + 8], r13d
    mov     eax, r14d
    shl     eax, 7
    mov     [rdi + 12], al              ; flags
    mov     byte [rdi + 13], 0          ; LUN 0
    mov     byte [rdi + 14], 10         ; CDB length: 6 for opcodes below 0x20
    cmp     byte [rsi], 0x20
    jae     .len
    mov     byte [rdi + 14], 6
.len:
    mov     rax, [rsi]
    mov     [rdi + 15], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 23], rax
    mov     rdx, rdi
    mov     esi, EP_O
    mov     ecx, 31
    call    msc_xfer
    call    cc_ok
    jne     .dead
    ; ---- data ----
    test    r13d, r13d
    jz      .status
    mov     esi, EP_O
    test    r14d, r14d
    jz      .data
    mov     esi, EP_I
.data:
    mov     rdx, r12
    mov     ecx, r13d
    call    msc_xfer
    cmp     eax, CC_STALL
    je      .stall
    call    cc_ok
    jne     .dead
    cmp     [rbx + M_BYTES], r13d
    je      .status
    mov     r15d, 1
    jmp     .status
.stall:
    mov     r15d, 1
    mov     esi, [rbx + M_ADDR_IN]
    test    r14d, r14d
    jnz     .clr
    mov     esi, [rbx + M_ADDR_OUT]
.clr:
    call    clear_halt
    test    eax, eax
    jnz     .dead
    ; ---- status wrapper (one retry after a stall) ----
.status:
    mov     r12d, 2
.csw:
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_CSW
    mov     qword [rdx], 0
    mov     esi, EP_I
    mov     ecx, 13
    call    msc_xfer
    cmp     eax, CC_STALL
    jne     .got
    dec     r12d
    jz      .dead
    mov     esi, [rbx + M_ADDR_IN]
    call    clear_halt
    test    eax, eax
    jnz     .dead
    jmp     .csw
.got:
    call    cc_ok
    jne     .dead
    cmp     dword [rbx + M_BYTES], 13
    jne     .dead
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_CSW
    cmp     dword [rdx], CSW_SIG
    jne     .dead
    mov     eax, [rbx + M_TAG]
    cmp     [rdx + 4], eax
    jne     .dead
    cmp     byte [rdx + 12], 1
    ja      .dead                       ; phase error
    je      .failed
    cmp     dword [rdx + 8], 0          ; residue
    jne     .failed
    test    r15d, r15d
    jnz     .failed
    xor     eax, eax
    jmp     .ret
.failed:
    mov     eax, 1
    jmp     .ret
.dead:
    mov     dword [rbx + M_STATE], -1
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; sense: REQUEST SENSE, which also clears the condition -> eax = sense key, -1 none
sense:
    sub     rsp, 8
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_SMALL
    mov     qword [rdx], 0
    mov     qword [rdx + 8], 0
    lea     rsi, [rel cdb_sense]
    mov     ecx, 18
    mov     r8d, 1
    call    msc_cmd
    cmp     eax, -1
    je      .r
    mov     rdx, [rbx + D_DMA]
    movzx   eax, byte [rdx + DV_SMALL + 2]
    and     eax, 15
.r: add     rsp, 8
    ret

; ---------------------------------------------------------------------------
; the API
; ---------------------------------------------------------------------------
msc_count:
    mov     eax, [rel g_count]
    ret

; dev_of: edi = idx -> rax = dev or 0
dev_of:
    xor     eax, eax
    cmp     edi, [rel g_count]
    jae     .r
    mov     edi, edi
    lea     rax, [rel g_devs]
    mov     rax, [rax + rdi*8]
.r: ret

msc_sectors:
    call    dev_of
    test    rax, rax
    jz      .r
    mov     rax, [rax + M_SECTORS]
.r: ret

msc_open:
    push    rbx
    push    r12
    sub     rsp, 8
    call    dev_of
    test    rax, rax
    jz      .fail
    mov     rbx, rax
    cmp     dword [rbx + M_STATE], 1
    je      .ok
    mov     r12d, 30                    ; a fresh drive answers "unit attention" or "not ready" first
.tur:
    lea     rsi, [rel cdb_ready]
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    msc_cmd
    test    eax, eax
    jz      .cap
    js      .fail
    call    sense
    cmp     eax, -1
    je      .fail
    mov     edi, 100000
    call    xhci_udelay
    dec     r12d
    jnz     .tur
    jmp     .fail
.cap:
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_SMALL
    lea     rsi, [rel cdb_capacity]
    mov     ecx, 8
    mov     r8d, 1
    call    msc_cmd
    test    eax, eax
    jnz     .fail
    mov     rdx, [rbx + D_DMA]
    mov     eax, [rdx + DV_SMALL + 4]   ; block size, big endian
    bswap   eax
    cmp     eax, 512
    jne     .fail
    mov     eax, [rdx + DV_SMALL]       ; last LBA
    bswap   eax
    inc     rax
    mov     [rbx + M_SECTORS], rax
    mov     dword [rbx + M_STATE], 1
.ok:
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; msc_read / msc_write: rdi = idx, rsi = lba, edx = count, rcx = buf -> eax 0 / -1
msc_read:
    mov     r8d, 1
    jmp     msc_rw
msc_write:
    xor     r8d, r8d
msc_rw:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x18                   ; [rsp] CDB, [rsp + 0x10] the drive's bounce buffer
    mov     r12, rsi                    ; lba
    mov     r13d, edx                   ; sectors left
    mov     r14, rcx                    ; caller's buffer
    mov     r15d, r8d                   ; 1 = read
    call    dev_of
    test    rax, rax
    jz      .fail
    mov     rbx, rax
    cmp     dword [rbx + M_STATE], 1
    jne     .fail
    mov     eax, edi                    ; idx
    imul    eax, MSC_BLOCKS * 512
    lea     rcx, [rel g_bounce]
    add     rax, rcx
    mov     [rsp + 0x10], rax
    mov     rax, r12                    ; lba + count must be on the drive (and fit READ(10))
    add     rax, r13
    jc      .fail
    cmp     rax, [rbx + M_SECTORS]
    ja      .fail
.loop:
    test    r13d, r13d
    jz      .ok
    mov     ebp, r13d
    cmp     ebp, MSC_BLOCKS
    jbe     .n
    mov     ebp, MSC_BLOCKS
.n:
    test    r15d, r15d
    jnz     .cdb
    mov     rsi, r14
    mov     rdi, [rsp + 0x10]
    mov     ecx, ebp
    shl     ecx, 9 - 3
    cld
    rep     movsq
.cdb:
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 0
    mov     byte [rsp], 0x2A            ; WRITE(10)
    test    r15d, r15d
    jz      .op
    mov     byte [rsp], 0x28            ; READ(10)
.op:
    mov     eax, r12d
    bswap   eax
    mov     [rsp + 2], eax
    mov     [rsp + 8], bpl              ; transfer length, big endian at bytes 7..8
    mov     rsi, rsp
    mov     rdx, [rsp + 0x10]
    mov     ecx, ebp
    shl     ecx, 9
    mov     r8d, r15d
    call    msc_cmd
    test    eax, eax
    jz      .moved
    js      .fail
    call    sense
    jmp     .fail
.moved:
    test    r15d, r15d
    jz      .next
    mov     rsi, [rsp + 0x10]
    mov     rdi, r14
    mov     ecx, ebp
    shl     ecx, 9 - 3
    cld
    rep     movsq
.next:
    add     r12, rbp
    sub     r13d, ebp
    mov     eax, ebp
    shl     eax, 9
    add     r14, rax
    jmp     .loop
.ok:
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    add     rsp, 0x18
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

msc_flush:
    push    rbx
    call    dev_of
    test    rax, rax
    jz      .fail
    mov     rbx, rax
    cmp     dword [rbx + M_STATE], 1
    jne     .fail
    lea     rsi, [rel cdb_sync]
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    msc_cmd
    test    eax, eax
    jz      .ret
    js      .fail
    call    sense
    cmp     eax, 5                      ; illegal request: no cache to synchronize
    jne     .fail
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, -1
.ret:
    pop     rbx
    ret

section .rodata
cdb_ready:      db 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
cdb_sense:      db 0x03, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
cdb_capacity:   db 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
cdb_sync:       db 0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0

section .bss
alignb 4096
; one per drive: a transfer that timed out stays queued and may still complete later
g_bounce:       resb MSC_MAX * MSC_BLOCKS * 512
alignb 8
g_devs:         resq MSC_MAX
g_count:        resd 1
