; ============================================================================
; rtl8139.asm - Realtek RTL8139 (and register-compatible clones) Fast Ethernet
;               driver, polled, raw frames, I/O-port registers
;
; Same API shape as e1000.asm / r8169.asm. 10/100 only, which is plenty for
; kilobyte-sized transfers. Matches the RTL8139 family and the clone cards that
; copy its register set (see rtl8139_ids; the list is from memory of Linux's
; 8139too PCI table). The newer Realtek parts (RTL8100/8101, RTL8168/8111) are
; different chips: see r8169.asm.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int rtl8139_init(uint32 tsc_mhz /*edi, 0 = unknown*/)  eax = 0 ok, -1 none
;   int rtl8139_link(void)          eax = 1 if the link is up
;   int rtl8139_send(void *frame /*rdi*/, uint32 len /*esi*/)
;                                   eax = 0 queued, -1 all 4 slots busy / bad length
;   int rtl8139_recv(void *buf /*rdi*/, uint32 max /*esi*/)
;                                   eax = frame length copied (FCS stripped), 0 = none
;   rtl8139_mac                     6 bytes
;
; Uses port I/O only: no MMIO mapping, no pml4_table needed. The image must sit
; below 4 GiB (the receive ring and transmit buffers in .bss are used for DMA).
; Only QEMU's rtl8139 model has run this code; no real RTL8139 yet.
; ============================================================================

global rtl8139_init
global rtl8139_link
global rtl8139_send
global rtl8139_recv
global rtl8139_mac
extern pci_scan_start, pci_scan_next, pci_enable, pci_bar_io, nic_udelay

; registers (offsets from the I/O base)
%define R_IDR0      0x00
%define R_MAR0      0x08
%define R_TSD0      0x10                ; + 4 * slot
%define R_TSAD0     0x20                ; + 4 * slot
%define R_RBSTART   0x30
%define R_CR        0x37
%define R_CAPR      0x38
%define R_IMR       0x3C
%define R_ISR       0x3E
%define R_TCR       0x40
%define R_RCR       0x44
%define R_CFG9346   0x50
%define R_CONFIG1   0x52
%define R_MSR       0x58

%define RXBUF_LEN   8192
%define RXBUF_ALLOC (RXBUF_LEN + 16 + 1536)     ; WRAP mode: room for a packet running past the end
%define TXBUF       2048

section .text

; register access: port = g_io + offset. Value in al / ax / eax, clobbers dx.
%macro OUT8 1
    mov     dx, [rel g_io]
    add     dx, %1
    out     dx, al
%endmacro
%macro OUT16 1
    mov     dx, [rel g_io]
    add     dx, %1
    out     dx, ax
%endmacro
%macro OUT32 1
    mov     dx, [rel g_io]
    add     dx, %1
    out     dx, eax
%endmacro
%macro IN8 1
    mov     dx, [rel g_io]
    add     dx, %1
    in      al, dx
%endmacro
%macro IN32 1
    mov     dx, [rel g_io]
    add     dx, %1
    in      eax, dx
%endmacro

; ---------------------------------------------------------------------------
; rtl8139_init
; ---------------------------------------------------------------------------
rtl8139_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     word [rel g_io], 0
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .fail
    mov     r15d, eax                   ; cfg address
    lea     rax, [rel rtl8139_ids]
.id:
    mov     ecx, [rax]
    test    ecx, ecx
    jz      .scan
    cmp     ecx, edx                    ; device << 16 | vendor
    je      .found
    add     rax, 4
    jmp     .id

.found:
    mov     edi, r15d                   ; I/O space + memory space + bus master
    mov     esi, 0x07
    call    pci_enable
    mov     edi, r15d                   ; BAR0 = I/O ports
    xor     esi, esi
    call    pci_bar_io
    test    eax, eax
    jz      .fail
    mov     [rel g_io], ax

    ; power on, then software reset
    mov     al, 0xC0                    ; unlock config registers
    OUT8    R_CFG9346
    xor     eax, eax
    OUT8    R_CONFIG1                   ; LWAKE / LWPTN: power on
    xor     eax, eax
    OUT8    R_CFG9346                   ; lock
    mov     al, 0x10
    OUT8    R_CR                        ; RST
    mov     r12d, 100
.rst:
    IN8     R_CR
    test    al, 0x10
    jz      .rst_ok
    mov     ecx, 1000
    call    nic_udelay
    dec     r12d
    jnz     .rst
    jmp     .fail
.rst_ok:
    ; MAC address
    lea     rdi, [rel rtl8139_mac]
    xor     ebx, ebx
.mac:
    mov     dx, [rel g_io]
    add     dx, bx
    in      al, dx
    mov     [rdi + rbx], al
    inc     ebx
    cmp     ebx, 6
    jb      .mac

    ; receive ring, multicast filter off, no interrupts
    lea     rax, [rel rx_buf]
    OUT32   R_RBSTART
    xor     eax, eax
    OUT32   R_MAR0
    xor     eax, eax
    OUT32   R_MAR0 + 4
    xor     eax, eax
    OUT16   R_IMR
    mov     al, 0x0C                    ; RE | TE
    OUT8    R_CR
    call    rx_config
    mov     eax, (3 << 24) | (7 << 8)   ; TCR: inter-frame gap 3, unlimited DMA burst
    OUT32   R_TCR
    mov     ax, 0xFFFF
    OUT16   R_ISR
    mov     dword [rel g_rx_off], 0
    mov     dword [rel g_tx_slot], 0
    mov     dword [rel g_tx_used], 0
    xor     eax, eax
    jmp     .ret
.fail:
    mov     word [rel g_io], 0
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

rx_config:                              ; RCR: AB | APM | WRAP | max DMA burst | no FIFO threshold, 8K ring
    mov     eax, 0x0A | 0x80 | (7 << 8) | (7 << 13)
    OUT32   R_RCR
    ret

; ---------------------------------------------------------------------------
rtl8139_link:
    cmp     word [rel g_io], 0
    je      .no
    IN8     R_MSR
    test    al, 0x04                    ; LINKB: 1 = no link
    jnz     .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; rtl8139_send: rdi = frame, esi = length (1..1514) -> eax 0 / -1
; ---------------------------------------------------------------------------
rtl8139_send:
    lea     eax, [rsi - 1]
    cmp     eax, 1514
    jae     .bad
    cmp     word [rel g_io], 0
    je      .bad
    push    rbx
    mov     r10d, esi
    mov     r11d, [rel g_tx_slot]
    bt      dword [rel g_tx_used], r11d
    jnc     .free                       ; never used: free
    mov     dx, [rel g_io]
    lea     eax, [r11*4 + R_TSD0]
    add     dx, ax
    in      eax, dx
    test    eax, 0x8000 | 0x4000 | 0x40000000   ; TOK | TUN | TABT: the previous frame is done
    jz      .busy
.free:
    mov     edx, r11d
    imul    edx, TXBUF
    lea     r9, [rel tx_buf]
    add     r9, rdx
    mov     rsi, rdi
    mov     rdi, r9
    mov     ecx, r10d
    cld
    rep     movsb
    cmp     r10d, 60                    ; pad to the minimum frame
    jae     .padded
    mov     ecx, 60
    sub     ecx, r10d
    xor     eax, eax
    rep     stosb
    mov     r10d, 60
.padded:
    mov     eax, r9d                    ; buffer address (below 4 GiB)
    mov     dx, [rel g_io]
    lea     ebx, [r11*4 + R_TSAD0]
    add     dx, bx
    out     dx, eax
    mov     eax, r10d                   ; writing the length (OWN clear) starts the transfer
    mov     dx, [rel g_io]
    lea     ebx, [r11*4 + R_TSD0]
    add     dx, bx
    out     dx, eax
    bts     dword [rel g_tx_used], r11d
    inc     r11d
    and     r11d, 3
    mov     [rel g_tx_slot], r11d
    pop     rbx
    xor     eax, eax
    ret
.busy:
    pop     rbx
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; rtl8139_recv: rdi = buffer, esi = size -> eax = length copied, 0 = none
; ---------------------------------------------------------------------------
rtl8139_recv:
    cmp     word [rel g_io], 0
    je      .none
    IN8     R_CR
    test    al, 0x01                    ; BUFE: receive buffer empty
    jnz     .none
    mov     r11d, esi
    mov     r8d, [rel g_rx_off]
    lea     r9, [rel rx_buf]
    mov     eax, [r9 + r8]              ; header: status (low 16) | length (high 16, includes FCS)
    mov     r10d, eax
    shr     r10d, 16
    test    al, 0x01                    ; ROK
    jz      .err
    cmp     r10d, 8
    jb      .err
    cmp     r10d, 1536 + 4
    ja      .err
    lea     rsi, [r9 + r8 + 4]
    sub     r10d, 4                     ; strip FCS
    mov     ecx, r10d
    cmp     ecx, r11d
    cmova   ecx, r11d
    mov     r11d, ecx                   ; length to return
    cld
    rep     movsb
    lea     eax, [r8 + r10 + 4 + 4 + 3] ; header + data + FCS, dword aligned
    and     eax, ~3
    cmp     eax, RXBUF_LEN
    jb      .noroll
    sub     eax, RXBUF_LEN
.noroll:
    mov     [rel g_rx_off], eax
    sub     eax, 16
    OUT16   R_CAPR
    mov     ax, 0xFFFF
    OUT16   R_ISR
    mov     eax, r11d
    ret
.err:                                   ; out of step with the ring: restart the receiver
    xor     eax, eax
    OUT8    R_CR
    mov     al, 0x0C
    OUT8    R_CR
    call    rx_config
    lea     rax, [rel rx_buf]
    OUT32   R_RBSTART
    mov     ax, 0xFFF0
    OUT16   R_CAPR
    mov     dword [rel g_rx_off], 0
.none:
    xor     eax, eax
    ret

section .rodata
align 4
; PCI (device << 16 | vendor): RTL8139 and register-compatible clones (0 ends the list)
rtl8139_ids:
    dd 0x813910EC                       ; Realtek RTL8139 / 8139A / B / C / D
    dd 0x813810EC                       ; RT8139 (B/C) CardBus
    dd 0x12111113                       ; Accton EN1207
    dd 0x13601500                       ; Delta 8139
    dd 0x13604033                       ; Addtron
    dd 0x13001186                       ; D-Link DFE-538TX
    dd 0x13401186                       ; D-Link DFE-690TXD
    dd 0xAB0613D1                       ; AboCom FE2000VX
    dd 0x25001259                       ; Allied Telesyn AT-2500TX
    dd 0x25031259                       ; Allied Telesyn AT-2500TX V3
    dd 0x813911F6                       ; Compex RL100-ATX
    dd 0x91301432                       ; Edimax EP-4103DL
    dd 0x101202AC                       ; SEEC / Siemens
    dd 0x0106018A                       ; LevelOne FPC-0106Tx
    dd 0x1211126C                       ; Nortel
    dd 0x81391743                       ; Peppercon
    dd 0x8139021B                       ; Compaq HNE-300
    dd 0xAB0616EC                       ; U.S. Robotics
    dd 0

section .bss
alignb 16
rx_buf:         resb RXBUF_ALLOC
alignb 16
tx_buf:         resb 4 * TXBUF
rtl8139_mac:    resb 8
g_io:           resw 1
g_rx_off:       resd 1
g_tx_slot:      resd 1
g_tx_used:      resd 1
