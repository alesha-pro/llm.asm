; ============================================================================
; usb_ecm.asm - USB Ethernet adapter, CDC-ECM class driver (polled, raw frames)
;
; A USB class driver on top of shared/usb/xhci.asm (Linux keeps these next to the
; other NICs in drivers/net/usb/). Claims a device that has a CDC Ethernet
; (ECM) function: a communications interface (class 2, subclass 6) with an Ethernet
; Networking functional descriptor, and a CDC Data interface whose alternate
; setting has a bulk-IN and a bulk-OUT endpoint. Every configuration the device
; lists is looked at, because docks and dongles often offer ECM as a second
; configuration next to a vendor one. Frames cross the bus as plain Ethernet
; frames, one per transfer, ended by a short packet (a zero-length packet when
; the frame is an exact multiple of the endpoint size).
;
; Same API shape as the other NIC drivers; link it with xhci.asm and an
; xhci_drivers table that lists ecm_probe / ecm_start (xhci_drivers_net.asm).
;   int usbnic_init(uint32 tsc_mhz /*edi*/)  eax = 0 ok, -1 no adapter claimed
;                       (runs xhci_start, a no-op if a keyboard driver already did)
;   int usbnic_link(void)                    1 while the adapter is up (always, once found)
;   int usbnic_send(void *frame, uint32 len) 0 queued, -1 busy / bad length
;   int usbnic_recv(void *buf, uint32 max)   frame length, 0 = none
;   usbnic_mac                               6 bytes
;
; Limits: one adapter; no hubs, no hotplug (it must be plugged in at boot); no notification endpoint
; (link is assumed up); no multicast; frames up to 1514 bytes.
; ============================================================================

bits 64
default rel

%include "xhci.inc"

global ecm_probe
global ecm_start
global usbnic_init
global usbnic_link
global usbnic_send
global usbnic_recv
global usbnic_mac
global usbnic_stat
extern xhci_start
extern xhci_poll
extern xhci_ctrl
extern xhci_configure
extern xhci_submit
extern xhci_kick
extern nic_type
extern nic_mac

%define NRX         4                   ; bulk-IN transfers kept queued
%define NTX         4                   ; transmit buffers
%define BUFSZ       2048
%define NQ          16                  ; received frames waiting for usbnic_recv
%define QSZ         1536
%define DESCSZ      1024

section .text

; ---------------------------------------------------------------------------
; scan_cfg: rsi = configuration descriptor, ecx = its length. Looks for an ECM
; function. -> eax 1 and fills c_* (cfgval, iface numbers, alt, endpoints,
; MAC string index), 0 if this configuration has none.
; ---------------------------------------------------------------------------
scan_cfg:
    lea     r9, [rsi + rcx]
    xor     eax, eax
    mov     dword [rel c_have_comm], 0
    mov     dword [rel c_in], 0
    mov     dword [rel c_out], 0
    mov     dword [rel c_mac], 0
    xor     r10d, r10d                  ; 1 while inside a CDC Data interface setting
.l: lea     rax, [rsi + 2]
    cmp     rax, r9
    ja      .end
    movzx   eax, byte [rsi]             ; bLength: the whole descriptor must be inside
    cmp     eax, 2
    jb      .end
    lea     rdx, [rsi + rax]
    cmp     rdx, r9
    ja      .end
    movzx   edx, byte [rsi + 1]
    cmp     edx, 2                      ; configuration
    jne     .t4
    cmp     eax, 9
    jb      .next
    movzx   ecx, byte [rsi + 5]
    mov     [rel c_cfgval], ecx
    jmp     .next
.t4:
    cmp     edx, 4                      ; interface
    jne     .t24
    xor     r10d, r10d
    cmp     eax, 9
    jb      .next
    movzx   ecx, byte [rsi + 5]         ; class
    movzx   r8d, byte [rsi + 6]         ; subclass
    cmp     ecx, 2
    jne     .data
    cmp     r8d, 6                      ; ECM
    jne     .next
    mov     dword [rel c_have_comm], 1
    movzx   ecx, byte [rsi + 2]
    mov     [rel c_comm_if], ecx
    jmp     .next
.data:
    cmp     ecx, 0x0A                   ; CDC Data
    jne     .next
    cmp     byte [rsi + 4], 2           ; a setting with endpoints
    jb      .next
    cmp     dword [rel c_in], 0         ; keep the first one that has both
    jne     .next
    mov     r10d, 1
    movzx   ecx, byte [rsi + 2]
    mov     [rel c_data_if], ecx
    movzx   ecx, byte [rsi + 3]
    mov     [rel c_alt], ecx
    mov     dword [rel c_out], 0
    jmp     .next
.t24:
    cmp     edx, 0x24                   ; class-specific interface descriptor
    jne     .t5
    cmp     eax, 4
    jb      .next
    cmp     byte [rsi + 2], 0x0F        ; Ethernet Networking functional descriptor
    jne     .next
    movzx   ecx, byte [rsi + 3]         ; iMACAddress
    mov     [rel c_mac], ecx
    jmp     .next
.t5:
    cmp     edx, 5                      ; endpoint
    jne     .next
    test    r10d, r10d
    jz      .next
    cmp     eax, 7
    jb      .next
    movzx   ecx, byte [rsi + 3]
    and     ecx, 3
    cmp     ecx, 2                      ; bulk
    jne     .next
    movzx   ecx, byte [rsi + 2]
    test    ecx, 15                     ; 0 is the control endpoint
    jz      .next
    movzx   edx, word [rsi + 4]
    and     edx, 0x7FF
    jz      .next                       ; usbnic_send divides by it
    test    cl, 0x80
    jz      .bo
    mov     [rel c_in], ecx
    mov     [rel c_in_mps], edx
    jmp     .next
.bo:
    mov     [rel c_out], ecx
    mov     [rel c_out_mps], edx
.next:
    movzx   eax, byte [rsi]
    add     rsi, rax
    jmp     .l
.end:
    xor     eax, eax
    cmp     dword [rel c_have_comm], 0
    je      .r
    cmp     dword [rel c_in], 0
    je      .r
    cmp     dword [rel c_out], 0
    je      .r
    mov     eax, 1
.r: ret

; ---------------------------------------------------------------------------
; ecm_probe: rdi = dev -> 0 claimed, 1 not ECM, -1 set-up failed
; ---------------------------------------------------------------------------
ecm_probe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     qword [rel g_dev], 0
    jne     .no                         ; one adapter only
    mov     r14, rdi
    mov     rax, [r14 + D_DMA]
    movzx   r12d, byte [rax + DV_DEVD + 17]     ; bNumConfigurations
    test    r12d, r12d
    jnz     .nc
    mov     r12d, 1
.nc:
    cmp     r12d, 4
    jbe     .nc2
    mov     r12d, 4
.nc2:
    xor     r13d, r13d                  ; configuration index
.cl:
    ; GET_DESCRIPTOR(configuration, index): header first, then all of it
    mov     rdi, r14
    mov     rsi, 0x80
    or      rsi, 0x0600
    mov     eax, r13d
    or      eax, 0x0200
    shl     rax, 16
    or      rsi, rax
    mov     rax, 9
    shl     rax, 48
    or      rsi, rax
    lea     rdx, [rel desc_buf]
    mov     ecx, 9
    mov     r8d, 1
    call    xhci_ctrl
    test    eax, eax
    jnz     .nextcfg
    movzx   ebp, word [rel desc_buf + 2]
    cmp     ebp, 9
    jb      .nextcfg
    cmp     ebp, DESCSZ
    jbe     .tl
    mov     ebp, DESCSZ
.tl:
    mov     rdi, r14
    mov     rsi, 0x80
    or      rsi, 0x0600
    mov     eax, r13d
    or      eax, 0x0200
    shl     rax, 16
    or      rsi, rax
    mov     rax, rbp
    shl     rax, 48
    or      rsi, rax
    lea     rdx, [rel desc_buf]
    mov     ecx, ebp
    mov     r8d, 1
    call    xhci_ctrl
    test    eax, eax
    jnz     .nextcfg
    lea     rsi, [rel desc_buf]
    mov     ecx, ebp
    call    scan_cfg
    test    eax, eax
    jnz     .found
.nextcfg:
    inc     r13d
    cmp     r13d, r12d
    jb      .cl
.no:
    mov     eax, 1
    jmp     .out

.found:
    ; endpoint table: bulk IN (index 0), bulk OUT (index 1)
    lea     rbx, [rel eptab]
    mov     eax, [rel c_in]
    mov     [rbx + EPT_ADDR], al
    mov     byte [rbx + EPT_TYPE], 2
    mov     eax, [rel c_in_mps]
    mov     [rbx + EPT_MPS], ax
    mov     byte [rbx + EPT_INTV], 0
    mov     eax, [rel c_out]
    mov     [rbx + EPT_SIZE + EPT_ADDR], al
    mov     byte [rbx + EPT_SIZE + EPT_TYPE], 2
    mov     eax, [rel c_out_mps]
    mov     [rbx + EPT_SIZE + EPT_MPS], ax
    mov     byte [rbx + EPT_SIZE + EPT_INTV], 0
    mov     rdi, r14
    mov     rsi, rbx
    mov     edx, 2
    mov     ecx, [rel c_cfgval]
    call    xhci_configure
    test    eax, eax
    jnz     .fail
    ; SET_INTERFACE(data interface, alternate setting with the endpoints)
    mov     rdi, r14
    mov     rsi, 0x01 | (0x0B << 8)
    mov     eax, [rel c_alt]
    shl     rax, 16
    or      rsi, rax
    mov     rax, [rel c_data_if]
    shl     rax, 32
    or      rsi, rax
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl
    ; SET_ETHERNET_PACKET_FILTER: directed | broadcast | all multicast (failure tolerated)
    mov     rdi, r14
    mov     rsi, 0x21 | (0x43 << 8) | (0x0E << 16)
    mov     rax, [rel c_comm_if]
    shl     rax, 32
    or      rsi, rax
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl
    call    read_mac
    mov     [rel g_dev], r14
    lea     rax, [rel ecm_cb]
    mov     [r14 + D_CB], rax
    xor     eax, eax
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; read_mac: r14 = dev. The MAC address is a string descriptor of 12 hex digits
; (UTF-16); on any failure a made-up locally administered address is used.
read_mac:
    lea     rdi, [rel usbnic_mac]
    mov     dword [rdi], 0x00000002     ; 02:00:..: locally administered
    mov     word [rdi + 4], 0x0100
    mov     eax, [rel c_mac]
    test    eax, eax
    jz      .r
    mov     rsi, 0x80 | (0x06 << 8)
    or      eax, 0x0300
    shl     rax, 16
    or      rsi, rax
    mov     rax, 0x0409                 ; US English
    shl     rax, 32
    or      rsi, rax
    mov     rax, 64
    shl     rax, 48
    or      rsi, rax
    mov     rdi, r14
    lea     rdx, [rel desc_buf]
    mov     ecx, 64
    mov     r8d, 1
    call    xhci_ctrl
    test    eax, eax
    jnz     .r
    lea     rsi, [rel desc_buf]
    cmp     byte [rsi], 26              ; 2 + 12 UTF-16 characters
    jb      .r
    lea     rdi, [rel usbnic_mac]
    lea     rsi, [rsi + 2]
    xor     ecx, ecx
.b: movzx   eax, word [rsi + rcx*4]     ; high digit
    call    hexval
    js      .r
    mov     edx, eax
    shl     edx, 4
    movzx   eax, word [rsi + rcx*4 + 2] ; low digit
    call    hexval
    js      .r
    or      eax, edx
    mov     [rdi + rcx], al
    inc     ecx
    cmp     ecx, 6
    jb      .b
.r: ret

hexval:                                 ; eax = ASCII hex digit -> eax value, sign flag set if invalid
    cmp     eax, '0'
    jb      .bad
    cmp     eax, '9'
    jbe     .d
    or      eax, 0x20
    cmp     eax, 'a'
    jb      .bad
    cmp     eax, 'f'
    ja      .bad
    sub     eax, 'a' - 10
    test    eax, eax
    ret
.d: sub     eax, '0'
    test    eax, eax
    ret
.bad:
    mov     eax, -1
    test    eax, eax
    ret

; ---------------------------------------------------------------------------
; ecm_start: rdi = dev. Queue the bulk-IN transfers.
; ---------------------------------------------------------------------------
ecm_start:
    push    rbx
    mov     rbx, rdi
    cmp     rbx, [rel g_dev]
    jne     .r
    mov     dword [rel g_tx_pending], 0
    mov     dword [rel q_head], 0
    mov     dword [rel q_tail], 0
    call    arm_rx_all
    mov     byte [rel g_ready], 1
.r: pop     rbx
    ret

arm_rx_all:                             ; rbx = dev
    mov     dword [rel g_rx_comp], 0
    xor     ecx, ecx
.l: push    rcx
    imul    edx, ecx, BUFSZ
    lea     rax, [rel rx_buf]
    add     rdx, rax
    mov     rdi, rbx
    xor     esi, esi                    ; endpoint index 0 = bulk IN
    mov     ecx, BUFSZ
    call    xhci_submit
    pop     rcx
    inc     ecx
    cmp     ecx, NRX
    jb      .l
    ret

; ---------------------------------------------------------------------------
; ecm_cb: rdi = dev, esi = endpoint index (0 IN, 1 OUT), edx = completion code, ecx = bytes
; ---------------------------------------------------------------------------
ecm_cb:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    cmp     esi, 1                      ; statistics: usbnic_stat = in ok, in err, out ok, out err,
    je      .so                         ; last in cc, last out cc, last in length
    mov     [rel usbnic_stat + 16], edx
    cmp     edx, 1
    je      .ri
    cmp     edx, 13
    je      .ri
    inc     dword [rel usbnic_stat + 4]
    jmp     .sd
.ri:inc     dword [rel usbnic_stat]
    mov     [rel usbnic_stat + 24], ecx
    jmp     .sd
.so:mov     [rel usbnic_stat + 20], edx
    cmp     edx, 1
    je      .oo
    inc     dword [rel usbnic_stat + 12]
    jmp     .sd
.oo:inc     dword [rel usbnic_stat + 8]
.sd:
    cmp     esi, 1
    je      .out
    ; ---- bulk IN ----
    cmp     edx, 1
    je      .ok
    cmp     edx, 13
    je      .ok
    call    arm_rx_all                  ; error: the endpoint was reset, queue everything again
    jmp     .done
.ok:
    mov     r12d, ecx                   ; frame length
    mov     eax, [rel g_rx_comp]
    lea     ecx, [rax + 1]
    and     ecx, NRX - 1
    mov     [rel g_rx_comp], ecx
    imul    r13d, eax, BUFSZ
    lea     rax, [rel rx_buf]
    add     r13, rax                    ; the buffer that just completed
    cmp     r12d, 14                    ; shorter than an Ethernet header: nothing to keep
    jb      .rearm
    cmp     r12d, QSZ
    ja      .rearm
    mov     ecx, [rel q_head]
    lea     eax, [rcx + 1]
    and     eax, NQ - 1
    cmp     eax, [rel q_tail]
    je      .rearm                      ; queue full: drop the frame
    imul    edx, ecx, QSZ + 4
    lea     rdi, [rel q_data]
    add     rdi, rdx
    mov     [rdi], r12d
    lea     rdi, [rdi + 4]
    mov     rsi, r13
    mov     ecx, r12d
    cld
    rep     movsb
    mfence
    mov     ecx, [rel q_head]
    inc     ecx
    and     ecx, NQ - 1
    mov     [rel q_head], ecx
.rearm:
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, r13
    mov     ecx, BUFSZ
    call    xhci_submit
    jmp     .done
.out:
    mov     eax, [rel g_tx_pending]
    test    eax, eax
    jz      .done
    dec     dword [rel g_tx_pending]
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
usbnic_init:
    push    rbx
    call    xhci_start
    xor     eax, eax
    cmp     byte [rel g_ready], 0
    jne     .r
    mov     eax, -1
.r: pop     rbx
    ret

usbnic_link:
    movzx   eax, byte [rel g_ready]
    ret

; usbnic_send: rdi = frame, esi = length (1..1514) -> eax 0 / -1
usbnic_send:
    lea     eax, [rsi - 1]
    cmp     eax, 1514
    jae     .bad
    cmp     byte [rel g_ready], 0
    je      .bad
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    call    xhci_poll                   ; reap finished transfers
    cmp     dword [rel g_tx_pending], 2
    jae     .busy
    mov     eax, [rel g_tx_seq]
    lea     ecx, [rax + 1]
    and     ecx, NTX - 1
    mov     [rel g_tx_seq], ecx
    imul    edx, eax, BUFSZ
    lea     rbx, [rel tx_buf]
    add     rbx, rdx                    ; buffer
    mov     rdi, rbx
    mov     rsi, r12
    mov     ecx, r13d
    cld
    rep     movsb
    mov     rdi, [rel g_dev]
    mov     esi, 1                      ; endpoint index 1 = bulk OUT
    mov     rdx, rbx
    mov     ecx, r13d
    inc     dword [rel g_tx_pending]
    call    xhci_submit
    mov     eax, r13d                   ; an exact multiple of the packet size needs a zero-length packet
    xor     edx, edx
    div     dword [rel c_out_mps]
    test    edx, edx
    jnz     .sent
    mov     rdi, [rel g_dev]
    mov     esi, 1
    mov     rdx, rbx
    xor     ecx, ecx
    inc     dword [rel g_tx_pending]
    call    xhci_submit
.sent:
    pop     r13
    pop     r12
    pop     rbx
    xor     eax, eax
    ret
.busy:
    pop     r13
    pop     r12
    pop     rbx
.bad:
    mov     eax, -1
    ret

; usbnic_recv: rdi = buffer, esi = size -> eax = frame length, 0 = none
usbnic_recv:
    cmp     byte [rel g_ready], 0
    je      .none
    push    rdi
    push    rsi
    call    xhci_poll
    pop     rsi
    pop     rdi
    mov     ecx, [rel q_tail]
    cmp     ecx, [rel q_head]
    jne     .have
    inc     dword [rel g_kick]          ; nothing yet: now and then nudge the bulk-IN endpoint
    test    dword [rel g_kick], 0xFF
    jnz     .none
    mov     rdi, [rel g_dev]
    xor     esi, esi
    call    xhci_kick
    jmp     .none
.have:
    imul    edx, ecx, QSZ + 4
    lea     r8, [rel q_data]
    add     r8, rdx
    mov     eax, [r8]                   ; frame length
    cmp     eax, esi
    cmova   eax, esi
    push    rax
    lea     rsi, [r8 + 4]
    mov     ecx, eax
    cld
    rep     movsb
    pop     rax
    mfence
    mov     ecx, [rel q_tail]
    inc     ecx
    and     ecx, NQ - 1
    mov     [rel q_tail], ecx
    ret
.none:
    xor     eax, eax
    ret

section .bss
alignb 16
desc_buf:       resb DESCSZ
eptab:          resb 2 * EPT_SIZE
rx_buf:         resb NRX * BUFSZ
tx_buf:         resb NTX * BUFSZ
q_data:         resb NQ * (QSZ + 4)
usbnic_mac:     resb 8
usbnic_stat:    resd 8
g_dev:          resq 1
c_cfgval:       resd 1
c_comm_if:      resd 1
c_data_if:      resd 1
c_alt:          resd 1
c_in:           resd 1
c_out:          resd 1
c_in_mps:       resd 1
c_out_mps:      resd 1
c_mac:          resd 1
c_have_comm:    resd 1
g_rx_comp:      resd 1
g_tx_seq:       resd 1
g_tx_pending:   resd 1
q_head:         resd 1
q_tail:         resd 1
g_kick:         resd 1
g_ready:        resb 1
