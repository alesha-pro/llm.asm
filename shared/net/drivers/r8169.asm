; ============================================================================
; r8169.asm - Realtek RTL8168g / RTL8111g Ethernet driver, polled, raw frames
;
; Same API shape as e1000.asm, for the Realtek PCIe gigabit chip that is in
; most PCs (Linux calls the driver "r8169"). Accepted revisions (XID, Linux RTL_GIGA_MAC_VER_*):
;   0x4c0  RTL8168g/8111g    VER_40   (tested on hardware)
;   0x509  RTL8168gu/8111gu  VER_42   (same sequence, other PCIe-PHY table; untested)
;   0x541, 0x6c0  RTL8168h/8111h, RTL8168M  VER_46   (own sequence; untested)
; The start-up sequences are the ones Linux's r8169_main.c uses for those
; revisions, minus everything that deals with interrupts, power management,
; offloads, jumbo frames, WoL, ASPM and the PHY firmware / tuning patches.
; Other 8168/8111 revisions (E, F, EP, the 8411 variants, 8125) need their own
; sequences and are refused (r8169_init returns -2).
;
; Run on one RTL8168g board (DHCP, token log over UDP); the other revisions above are not
; tested. QEMU has no RTL8168 model, so this driver cannot be tested there.
; r8169_info (below) records how far init got and some counters so a failure can
; be read off the screen.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int r8169_init(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                       eax = 0 ok, -1 no 8168 found / BAR unusable,
;                       -2 found but an unsupported XID, -3 hardware step timed out
;   int r8169_link(void)            eax = 1 if the PHY reports link up
;   int r8169_send(void *frame /*rdi*/, uint32 len /*esi*/)
;                       eax = 0 queued, -1 ring full / bad length (1..1514)
;   int r8169_recv(void *buf /*rdi*/, uint32 max /*esi*/)
;                       eax = frame length copied (FCS stripped), 0 = none
;   r8169_mac           6 bytes
;   r8169_info          dwords: 0 init step reached (see ST_*), 1 xid,
;                       2 frames sent, 3 frames received, 4 rx errors dropped,
;                       5 PHY BMSR (0xA402) after init, 6 PHYstatus register, 7 (GBCR << 16) | ANAR advertised
;
; PCI access, the register window and delays come from shared/pci/pci.asm and nicutil.asm (see their headers).
; Image must sit below 4 GiB (DMA rings and buffers are in .bss).
; ============================================================================

global r8169_init
global r8169_link
global r8169_send
global r8169_recv
global r8169_mac
global r8169_info
extern pci_scan_start, pci_scan_next, pci_enable, pci_bar, nic_map, nic_udelay

; registers
%define R_MAC0      0x00
%define R_MAR0      0x08
%define R_TNPDS_LO  0x20
%define R_TNPDS_HI  0x24
%define R_CMD       0x37
%define R_TXPOLL    0x38
%define R_IMR       0x3C
%define R_ISR       0x3E
%define R_TXCFG     0x40
%define R_RXCFG     0x44
%define R_CFG9346   0x50
%define R_CONFIG2   0x53
%define R_CONFIG3   0x54
%define R_CONFIG5   0x56
%define R_CSIDR     0x64
%define R_CSIAR     0x68
%define R_PHYSTAT   0x6C
%define R_ERIDR     0x70
%define R_ERIAR     0x74
%define R_EPHYAR    0x80
%define R_OCPDR     0xB0
%define R_GPHY_OCP  0xB8
%define R_MCU       0xD3
%define R_RXMAXSIZE 0xDA
%define R_CPLUSCMD  0xE0
%define R_INTRMIT   0xE2
%define R_RDSAR_LO  0xE4
%define R_RDSAR_HI  0xE8
%define R_MAXTXPKT  0xEC
%define R_MISC      0xF0
%define R_MISC1     0xF2
%define R_DLLPR     0xD0

%define DESC_OWN    (1 << 31)
%define DESC_EOR    (1 << 30)
%define DESC_FIRST  (1 << 29)
%define DESC_LAST   (1 << 28)

%define NRX         16                  ; power of two
%define NTX         16
%define BUFSZ       2048

; r8169_info[0] steps
%define ST_PCI      1
%define ST_BAR      2
%define ST_XID      3
%define ST_HWINIT   4
%define ST_RESET    5
%define ST_MAC      6
%define ST_START    7
%define ST_PHY      8
%define ST_DONE     9

section .text

; ---------------------------------------------------------------------------
; millisecond delay on top of nic_udelay (nicutil.asm)
; ---------------------------------------------------------------------------
r8_mdelay:                              ; ecx = ms (>0)
    push    rdx
    mov     edx, ecx
.m: mov     ecx, 1000
    call    nic_udelay
    dec     edx
    jnz     .m
    pop     rdx
    ret

; poll a dword register: esi = offset, edx = mask, r8d = wanted (value & mask),
; r9d = tries, r10d = us between tries. -> eax 0 ok / 1 timeout. rbx = base
rwait32:
.l: mov     eax, [rbx + rsi]
    and     eax, edx
    cmp     eax, r8d
    je      .ok
    mov     ecx, r10d
    call    nic_udelay
    dec     r9d
    jnz     .l
    mov     eax, 1
    ret
.ok:
    xor     eax, eax
    ret

rwait8:                                 ; same, byte register
.l: movzx   eax, byte [rbx + rsi]
    and     eax, edx
    cmp     eax, r8d
    je      .ok
    mov     ecx, r10d
    call    nic_udelay
    dec     r9d
    jnz     .l
    mov     eax, 1
    ret
.ok:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; indirect register spaces (all use rbx = register base)
; ---------------------------------------------------------------------------
; MAC OCP: edi = reg ; -> eax (16 bit)
mac_ocp_read:
    mov     eax, edi
    shl     eax, 15
    mov     [rbx + R_OCPDR], eax
    mov     eax, [rbx + R_OCPDR]
    movzx   eax, ax
    ret

mac_ocp_write:                          ; edi = reg, esi = data
    mov     eax, edi
    shl     eax, 15
    or      eax, esi
    or      eax, 0x80000000
    mov     [rbx + R_OCPDR], eax
    ret

mac_ocp_modify:                         ; edi = reg, esi = clear mask, edx = set bits
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    call    mac_ocp_read
    not     r13d
    and     eax, r13d
    or      eax, r14d
    mov     edi, r12d
    movzx   esi, ax
    call    mac_ocp_write
    pop     r14
    pop     r13
    pop     r12
    ret

; ERI: edi = addr (4-aligned)
eri_read:                               ; -> eax
    mov     eax, edi
    or      eax, 0xF000                 ; read, EXGMAC, all bytes
    mov     [rbx + R_ERIAR], eax
    mov     esi, R_ERIAR
    mov     edx, 0x80000000
    mov     r8d, 0x80000000
    mov     r9d, 100
    mov     r10d, 100
    call    rwait32
    mov     eax, [rbx + R_ERIDR]
    ret

eri_write:                              ; edi = addr, esi = byte mask (<<12 already), edx = value
    mov     [rbx + R_ERIDR], edx
    mov     eax, edi
    or      eax, esi
    or      eax, 0x80000000
    mov     [rbx + R_ERIAR], eax
    mov     esi, R_ERIAR
    mov     edx, 0x80000000
    xor     r8d, r8d
    mov     r9d, 100
    mov     r10d, 100
    jmp     rwait32

eri_w0w1:                               ; edi = addr, esi = bits to set, edx = bits to clear
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    call    eri_read
    not     r14d
    and     eax, r14d
    or      eax, r13d
    mov     edx, eax
    mov     edi, r12d
    mov     esi, 0xF000
    call    eri_write
    pop     r14
    pop     r13
    pop     r12
    ret

; CSI (PCI extended config through the chip): edi = addr, esi = clear mask, edx = set
csi_mod:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    and     r12d, 0xFFF
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, [rel g_func]
    shl     r15d, 16
    or      r15d, r12d
    or      r15d, 0xF000                ; byte enable
    mov     eax, r15d
    mov     [rbx + R_CSIAR], eax        ; read
    mov     esi, R_CSIAR
    mov     edx, 0x80000000
    mov     r8d, 0x80000000
    mov     r9d, 100
    mov     r10d, 10
    call    rwait32
    mov     eax, [rbx + R_CSIDR]
    not     r13d
    and     eax, r13d
    or      eax, r14d
    mov     [rbx + R_CSIDR], eax
    mov     eax, r15d
    or      eax, 0x80000000
    mov     [rbx + R_CSIAR], eax        ; write
    mov     esi, R_CSIAR
    mov     edx, 0x80000000
    xor     r8d, r8d
    mov     r9d, 100
    mov     r10d, 10
    call    rwait32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; EPHY (PCIe PHY): edi = reg
ephy_read:                              ; -> eax (16 bit)
    shl     edi, 16
    mov     [rbx + R_EPHYAR], edi
    mov     esi, R_EPHYAR
    mov     edx, 0x80000000
    mov     r8d, 0x80000000
    mov     r9d, 100
    mov     r10d, 10
    call    rwait32
    mov     eax, [rbx + R_EPHYAR]
    movzx   eax, ax
    ret

ephy_write:                             ; edi = reg, esi = value
    shl     edi, 16
    movzx   esi, si
    or      edi, esi
    or      edi, 0x80000000
    mov     [rbx + R_EPHYAR], edi
    mov     esi, R_EPHYAR
    mov     edx, 0x80000000
    xor     r8d, r8d
    mov     r9d, 100
    mov     r10d, 10
    call    rwait32
    mov     ecx, 10
    jmp     nic_udelay

; GPHY OCP (copper PHY registers): edi = ocp address (0xA400 + 2 * MII reg)
phy_read:                               ; -> eax (16 bit)
    shl     edi, 15
    mov     [rbx + R_GPHY_OCP], edi
    mov     esi, R_GPHY_OCP
    mov     edx, 0x80000000
    mov     r8d, 0x80000000
    mov     r9d, 10
    mov     r10d, 25
    call    rwait32
    mov     eax, [rbx + R_GPHY_OCP]
    movzx   eax, ax
    ret

phy_write:                              ; edi = ocp address, esi = value
    shl     edi, 15
    movzx   esi, si
    or      edi, esi
    or      edi, 0x80000000
    mov     [rbx + R_GPHY_OCP], edi
    mov     esi, R_GPHY_OCP
    mov     edx, 0x80000000
    xor     r8d, r8d
    mov     r9d, 10
    mov     r10d, 25
    jmp     rwait32

; ---------------------------------------------------------------------------
; rxdvgate: gate the receive path and wait for the FIFOs to drain (VER_40..52)
; ---------------------------------------------------------------------------
rxdv_enable:
    mov     eax, [rbx + R_MISC]
    or      eax, 1 << 19
    mov     [rbx + R_MISC], eax
    mov     ecx, 2000
    call    nic_udelay
    mov     esi, R_TXCFG
    mov     edx, 1 << 11                ; TXCFG_EMPTY
    mov     r8d, 1 << 11
    mov     r9d, 42
    mov     r10d, 100
    call    rwait32
    mov     esi, R_MCU
    mov     edx, 0x30                   ; RX_EMPTY | TX_EMPTY
    mov     r8d, 0x30
    mov     r9d, 42
    mov     r10d, 100
    jmp     rwait8

rxdv_disable:
    mov     eax, [rbx + R_MISC]
    and     eax, ~(1 << 19)
    mov     [rbx + R_MISC], eax
    ret

wait_ll_ready:                          ; MCU & LINK_LIST_RDY
    mov     esi, R_MCU
    mov     edx, 0x02
    mov     r8d, 0x02
    mov     r9d, 42
    mov     r10d, 100
    jmp     rwait8

; ---------------------------------------------------------------------------
; r8169_init
; ---------------------------------------------------------------------------
r8169_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     qword [rel g_base], 0
    lea     rdi, [rel r8169_info]
    xor     eax, eax
    mov     ecx, 8
    rep     stosd
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .nodev
    cmp     edx, 0x816810EC             ; Realtek 8168 / 8111 family
    jne     .scan
    mov     r15d, eax                   ; cfg address
    shr     eax, 8
    and     eax, 7
    mov     [rel g_func], eax
    mov     dword [rel r8169_info], ST_PCI
    mov     edi, r15d                   ; memory space + bus master
    mov     esi, 0x06
    call    pci_enable
    ; first memory BAR (BAR2 on this chip; BAR0 is I/O)
    xor     r12d, r12d
.bar:
    mov     edi, r15d
    mov     esi, r12d
    call    pci_bar
    test    rax, rax
    jnz     .mapbar
    inc     r12d
    cmp     r12d, 6
    jb      .bar
.nodev:
    mov     eax, -1
    jmp     .ret
.mapbar:
    mov     rdi, rax
    call    nic_map
    test    rax, rax
    jz      .nodev
    mov     rbx, rax                    ; rbx = register base from here on
    mov     [rel g_base], rbx
    mov     dword [rel r8169_info], ST_BAR

    ; chip revision: XID = (TxConfig >> 20) & 0xfcf, accept 0x4c0 under mask 0x7cf
    mov     eax, [rbx + R_TXCFG]
    shr     eax, 20
    and     eax, 0xFCF
    mov     [rel r8169_info + 4], eax
    and     eax, 0x7CF
    xor     ecx, ecx                    ; model 0: 8168g
    cmp     eax, 0x4C0
    je      .xid_ok
    inc     ecx                         ; model 1: 8168gu
    cmp     eax, 0x509
    je      .xid_ok
    inc     ecx                         ; model 2: 8168h / 8168M
    cmp     eax, 0x541
    je      .xid_ok
    cmp     eax, 0x6C0
    je      .xid_ok
    mov     qword [rel g_base], 0
    mov     eax, -2
    jmp     .ret
.xid_ok:
    mov     [rel g_model], ecx
    mov     dword [rel r8169_info], ST_XID

    ; rtl_hw_init_8168g
    call    rxdv_enable
    and     byte [rbx + R_CMD], ~0x0C   ; stop TX / RX
    mov     ecx, 1
    call    r8_mdelay
    and     byte [rbx + R_MCU], ~0x80   ; NOW_IS_OOB off
    mov     edi, 0xE8DE
    mov     esi, 1 << 14
    xor     edx, edx
    call    mac_ocp_modify
    call    wait_ll_ready
    mov     edi, 0xE8DE
    xor     esi, esi
    mov     edx, 1 << 15
    call    mac_ocp_modify
    call    wait_ll_ready
    mov     dword [rel r8169_info], ST_HWINIT

    ; software reset
    call    rxdv_enable
    mov     byte [rbx + R_CMD], 0x10
    mov     esi, R_CMD
    mov     edx, 0x10
    xor     r8d, r8d
    mov     r9d, 100
    mov     r10d, 100
    call    rwait8
    test    eax, eax
    jz      .reset_ok
    mov     eax, -3
    jmp     .ret
.reset_ok:
    mov     dword [rel r8169_info], ST_RESET

    ; MAC address: ERI 0xe0 / 0xe4 (what Linux reads on 8168g), else the MAC0 registers
    mov     edi, 0xE0
    call    eri_read
    mov     [rel r8169_mac], eax
    mov     edi, 0xE4
    call    eri_read
    mov     [rel r8169_mac + 4], ax
    call    mac_valid
    test    eax, eax
    jnz     .mac_ok
    mov     eax, [rbx + R_MAC0]
    mov     [rel r8169_mac], eax
    movzx   eax, word [rbx + R_MAC0 + 4]
    mov     [rel r8169_mac + 4], ax
    call    mac_valid
    test    eax, eax
    jnz     .mac_ok
    mov     eax, -3
    jmp     .ret
.mac_ok:
    mov     byte [rbx + R_CFG9346], 0xC0
    movzx   eax, word [rel r8169_mac + 4]
    mov     [rbx + R_MAC0 + 4], eax
    movzx   eax, byte [rbx + R_CMD]     ; commit
    mov     eax, [rel r8169_mac]
    mov     [rbx + R_MAC0], eax
    movzx   eax, byte [rbx + R_CMD]
    mov     byte [rbx + R_CFG9346], 0
    mov     dword [rel r8169_info], ST_MAC

    ; descriptor rings
    lea     rsi, [rel rx_desc]
    lea     rdi, [rel rx_buf]
    xor     ecx, ecx
.rx:
    mov     [rsi + 8], rdi
    mov     dword [rsi + 4], 0
    mov     eax, DESC_OWN | BUFSZ
    cmp     ecx, NRX - 1
    jne     .rx1
    or      eax, DESC_EOR
.rx1:
    mov     [rsi], eax
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NRX
    jb      .rx
    lea     rsi, [rel tx_desc]
    lea     rdi, [rel tx_buf]
    xor     ecx, ecx
.tx:
    mov     [rsi + 8], rdi
    mov     dword [rsi + 4], 0
    xor     eax, eax
    cmp     ecx, NTX - 1
    jne     .tx1
    mov     eax, DESC_EOR
.tx1:
    mov     [rsi], eax
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NTX
    jb      .tx
    mov     dword [rel g_rx_next], 0
    mov     dword [rel g_tx_next], 0

    cmp     dword [rel g_model], 2
    jne     .hwstart
    cmp     byte [rel g_nophy], 0
    jne     .hwstart
    call    r8_phy_start                    ; the 8168h start-up reads a PHY counter
.hwstart:
    ; rtl_hw_start
    mov     byte [rbx + R_CFG9346], 0xC0
    and     byte [rbx + R_CONFIG2], ~0x80   ; ClkReqEn off
    and     byte [rbx + R_CONFIG5], ~0x01   ; ASPM_en off
    movzx   eax, word [rbx + R_CPLUSCMD]
    and     eax, 0x2000                     ; keep Normal_mode only: no VLAN strip, no checksum offload
    mov     [rbx + R_CPLUSCMD], ax
    mov     byte [rbx + R_MAXTXPKT], 0x27   ; EarlySize (8168evl and later)
    cmp     dword [rel g_model], 2
    je      .cfg_h
    ; rtl_hw_start_8168g
    mov     edi, 0xC8                       ; rtl_set_fifo_size(0x08, 0x10, 0x02, 0x06)
    mov     esi, 0xF000
    mov     edx, (0x08 << 16) | 0x02
    call    eri_write
    mov     edi, 0xE8
    mov     esi, 0xF000
    mov     edx, (0x10 << 16) | 0x06
    call    eri_write
    mov     edi, 0xCC                       ; pause thresholds 0x38 / 0x48
    mov     esi, 0x1000
    mov     edx, 0x38
    call    eri_write
    mov     edi, 0xD0
    mov     esi, 0x1000
    mov     edx, 0x48
    call    eri_write
    mov     edi, 0x70C                      ; ASPM entry latency: L0 7us, L1 16us (config 0x70f = 0x27)
    mov     esi, 0xFF000000
    mov     edx, 0x27 << 24
    call    csi_mod
    mov     edi, 0xDC                       ; rtl_reset_packet_filter
    xor     esi, esi
    mov     edx, 1
    call    eri_w0w1
    mov     edi, 0xDC
    mov     esi, 1
    xor     edx, edx
    call    eri_w0w1
    mov     edi, 0x2F8
    mov     esi, 0x3000
    mov     edx, 0x1D8F
    call    eri_write
    call    rxdv_disable
    mov     edi, 0xC0
    mov     esi, 0x3000
    xor     edx, edx
    call    eri_write
    mov     edi, 0xB8
    mov     esi, 0x3000
    xor     edx, edx
    call    eri_write
    mov     edi, 0x2FC
    mov     esi, 0x01
    mov     edx, 0x06
    call    eri_w0w1
    mov     edi, 0x1B0
    xor     esi, esi
    mov     edx, 1 << 12
    call    eri_w0w1
    and     byte [rbx + R_CONFIG3], ~0x02   ; rtl_pcie_state_l2l3_disable
    ; rtl_hw_start_8168g_1 / _2: EPHY tweaks
    lea     r12, [rel ephy_tbl_g1]
    mov     r13d, 4
    cmp     dword [rel g_model], 1
    jne     .ephy_go
    lea     r12, [rel ephy_tbl_g2]
    mov     r13d, 9
.ephy_go:
    call    ephy_apply
    jmp     .cfg_done
.cfg_h:
    call    hw_cfg_h
.cfg_done:
    mov     word [rbx + R_INTRMIT], 0       ; no interrupt coalescing
    ; rtl_enable_exit_l1
    mov     edi, 0xC0AC
    xor     esi, esi
    mov     edx, 0x1F80
    call    mac_ocp_modify
    ; rtl_set_rx_max_size, descriptor base addresses
    mov     word [rbx + R_RXMAXSIZE], 1600
    lea     rax, [rel tx_desc]
    mov     rcx, rax
    shr     rcx, 32
    mov     [rbx + R_TNPDS_HI], ecx
    mov     [rbx + R_TNPDS_LO], eax
    lea     rax, [rel rx_desc]
    mov     rcx, rax
    shr     rcx, 32
    mov     [rbx + R_RDSAR_HI], ecx
    mov     [rbx + R_RDSAR_LO], eax
    mov     byte [rbx + R_CFG9346], 0
    mov     al, [rbx + R_CMD]               ; commit
    mov     byte [rbx + R_CMD], 0x0C        ; TX + RX enable
    ; RxConfig: RX128_INT_EN | RX_MULTI_EN | RX_DMA_BURST | RX_EARLY_OFF
    mov     dword [rbx + R_RXCFG], (1 << 15) | (1 << 14) | (7 << 8) | (1 << 11)
    ; TxConfig: unlimited DMA burst, shortest inter-frame gap, auto FIFO (8168evl and later)
    mov     dword [rbx + R_TXCFG], (7 << 8) | (3 << 24) | (1 << 7)
    ; accept broadcast + frames to our MAC; no multicast
    mov     dword [rbx + R_MAR0], 0
    mov     dword [rbx + R_MAR0 + 4], 0
    mov     eax, [rbx + R_RXCFG]
    and     eax, ~0x0F
    or      eax, 0x0A                       ; AcceptBroadcast | AcceptMyPhys
    mov     [rbx + R_RXCFG], eax
    mov     word [rbx + R_IMR], 0           ; polled: no interrupt sources
    mov     word [rbx + R_ISR], 0xFFFF
    mov     dword [rel r8169_info], ST_START

    cmp     dword [rel g_model], 2
    je      .phydone                        ; already started before hw_start
    cmp     byte [rel g_nophy], 0
    jne     .phydone                        ; recovery: the PHY keeps running
    call    r8_phy_start
.phydone:
    mov     dword [rel r8169_info], ST_DONE
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; PHY: power up, reset, advertise gigabit, restart autonegotiation (no tuning
; patches). Fills r8169_info[5] (BMSR) and [7] ((GBCR << 16) | ANAR).
; ---------------------------------------------------------------------------
r8_phy_start:
    push    r12
    mov     edi, 0xA400                     ; BMCR
    call    phy_read
    and     eax, ~0x0800                    ; clear power-down
    mov     edi, 0xA400
    mov     esi, eax
    or      esi, 0x8000                     ; reset
    call    phy_write
    mov     r12d, 600
.phyrst:
    mov     ecx, 1
    call    r8_mdelay
    mov     edi, 0xA400
    call    phy_read
    test    eax, 0x8000
    jz      .phyrst_done
    dec     r12d
    jnz     .phyrst
.phyrst_done:
    mov     edi, 0xA412                     ; GBCR: the PHY resets to advertising no gigabit
    call    phy_read
    or      eax, 0x0200                     ; advertise 1000BASE-T full duplex
    mov     edi, 0xA412
    mov     esi, eax
    call    phy_write
    mov     edi, 0xA400
    call    phy_read
    or      eax, 0x1200                     ; autoneg enable + restart
    mov     edi, 0xA400
    mov     esi, eax
    call    phy_write
    mov     edi, 0xA402                     ; BMSR
    call    phy_read
    mov     [rel r8169_info + 20], eax
    mov     edi, 0xA412                     ; GBCR (1000BASE-T advertisement)
    call    phy_read
    shl     eax, 16
    mov     r12d, eax
    mov     edi, 0xA408                     ; ANAR (10/100 advertisement)
    call    phy_read
    or      eax, r12d
    mov     [rel r8169_info + 28], eax
    pop     r12
    ret

; apply an EPHY table: r12 = table of { reg, clear mask, bits } words, r13d = entries
ephy_apply:
.l: movzx   edi, word [r12]
    call    ephy_read
    movzx   ecx, word [r12 + 2]
    not     ecx
    and     eax, ecx
    movzx   ecx, word [r12 + 4]
    or      eax, ecx
    movzx   edi, word [r12]
    mov     esi, eax
    call    ephy_write
    add     r12, 6
    dec     r13d
    jnz     .l
    ret

; rtl_hw_start_8168h_1 (XID 0x541 / 0x6c0)
hw_cfg_h:
    push    r12
    push    r13
    lea     r12, [rel ephy_tbl_h]
    mov     r13d, 6
    call    ephy_apply
    mov     edi, 0xC8                       ; rtl_set_fifo_size(0x08, 0x10, 0x02, 0x06)
    mov     esi, 0xF000
    mov     edx, (0x08 << 16) | 0x02
    call    eri_write
    mov     edi, 0xE8
    mov     esi, 0xF000
    mov     edx, (0x10 << 16) | 0x06
    call    eri_write
    mov     edi, 0xCC                       ; pause thresholds 0x38 / 0x48
    mov     esi, 0x1000
    mov     edx, 0x38
    call    eri_write
    mov     edi, 0xD0
    mov     esi, 0x1000
    mov     edx, 0x48
    call    eri_write
    mov     edi, 0x70C                      ; ASPM entry latency
    mov     esi, 0xFF000000
    mov     edx, 0x27 << 24
    call    csi_mod
    mov     edi, 0xDC                       ; rtl_reset_packet_filter
    xor     esi, esi
    mov     edx, 1
    call    eri_w0w1
    mov     edi, 0xDC
    mov     esi, 1
    xor     edx, edx
    call    eri_w0w1
    mov     edi, 0xDC                       ; rtl_eri_set_bits(0xdc, 0x001c)
    mov     esi, 0x1C
    xor     edx, edx
    call    eri_w0w1
    mov     edi, 0x5F0
    mov     esi, 0x3000
    mov     edx, 0x4F87
    call    eri_write
    call    rxdv_disable
    mov     edi, 0xC0
    mov     esi, 0x3000
    xor     edx, edx
    call    eri_write
    mov     edi, 0xB8
    mov     esi, 0x3000
    xor     edx, edx
    call    eri_write
    and     byte [rbx + R_DLLPR], ~0x40     ; PFM_EN off
    and     byte [rbx + R_MISC1], ~0x40     ; PFM_D3COLD_EN off
    and     byte [rbx + R_DLLPR], ~0x80     ; TX_10M_PS_EN off
    mov     edi, 0x1B0
    xor     esi, esi
    mov     edx, 1 << 12
    call    eri_w0w1
    and     byte [rbx + R_CONFIG3], ~0x02   ; rtl_pcie_state_l2l3_disable
    ; PHY counter (page 0x0c42, reg 0x13) sets a 1 ms timer value in a MAC OCP register
    mov     edi, 0xC426
    call    phy_read
    and     eax, 0x3FFF
    jz      .nosaw
    mov     ecx, eax
    mov     eax, 16000000
    xor     edx, edx
    div     ecx
    and     eax, 0x0FFF
    mov     edx, eax
    mov     edi, 0xD412
    mov     esi, 0x0FFF
    call    mac_ocp_modify
.nosaw:
    mov     edi, 0xE056
    mov     esi, 0x00F0
    xor     edx, edx
    call    mac_ocp_modify
    mov     edi, 0xE052
    mov     esi, 0x6000
    mov     edx, 0x8008
    call    mac_ocp_modify
    mov     edi, 0xE0D6
    mov     esi, 0x01FF
    mov     edx, 0x017F
    call    mac_ocp_modify
    mov     edi, 0xD420
    mov     esi, 0x0FFF
    mov     edx, 0x047F
    call    mac_ocp_modify
    mov     edi, 0xE63E
    mov     esi, 1
    call    mac_ocp_write
    mov     edi, 0xE63E
    xor     esi, esi
    call    mac_ocp_write
    mov     edi, 0xC094
    xor     esi, esi
    call    mac_ocp_write
    mov     edi, 0xC09E
    xor     esi, esi
    call    mac_ocp_write
    pop     r13
    pop     r12
    ret

mac_valid:                              ; r8169_mac -> eax 1 if unicast and not all zero / all ones
    mov     eax, [rel r8169_mac]
    movzx   ecx, word [rel r8169_mac + 4]
    test    al, 1                       ; multicast bit
    jnz     .no
    mov     edx, eax
    or      edx, ecx
    jz      .no
    cmp     eax, -1
    jne     .yes
    cmp     ecx, 0xFFFF
    je      .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
r8169_link:
    mov     rax, [rel g_base]
    test    rax, rax
    jz      .no
    movzx   eax, byte [rax + R_PHYSTAT]
    mov     [rel r8169_info + 24], eax
    shr     eax, 1
    and     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; r8_check: called first by send and recv (keeps rdi and rsi). While nothing reads the card
; (a kernel at its prompt) a busy LAN fills the 16 receive slots; "receive descriptor
; unavailable" and "receive FIFO overflow" then show in the status register, and on this
; chip the transmit engine can hang for good (descriptors stay owned by the NIC; seen on an
; RTL8168 on a busy LAN). The remedy is to start the chip again, without the PHY (the link
; stays up), which also clears the status bits.
; ---------------------------------------------------------------------------
r8_check:
    mov     rax, [rel g_base]
    test    rax, rax
    jz      .r
    test    word [rax + R_ISR], 0x50    ; RxDescUnavail | RxFIFOOver
    jz      .r
    push    rdi
    push    rsi
    sub     rsp, 8                      ; keep the stack 16-byte aligned at the call
    mov     byte [rel g_nophy], 1
    xor     edi, edi
    call    r8169_init
    mov     byte [rel g_nophy], 0
    add     rsp, 8
    pop     rsi
    pop     rdi
.r: ret

; ---------------------------------------------------------------------------
; r8169_send: rdi = frame, esi = length (1..1514) -> eax 0 / -1
; ---------------------------------------------------------------------------
r8169_send:
    call    r8_check
    lea     eax, [rsi - 1]
    cmp     eax, 1514
    jae     .bad
    cmp     qword [rel g_base], 0
    je      .bad
    mov     r11d, [rel g_tx_next]
    mov     edx, r11d
    shl     edx, 4
    lea     r8, [rel tx_desc]
    add     r8, rdx
    test    dword [r8], DESC_OWN        ; still owned by the NIC
    jnz     .bad
    mov     edx, r11d
    imul    edx, BUFSZ
    lea     r9, [rel tx_buf]
    add     r9, rdx
    mov     r10d, esi
    mov     rsi, rdi
    mov     rdi, r9
    mov     ecx, r10d
    cld
    rep     movsb
    cmp     r10d, 60
    jae     .padded
    mov     ecx, 60
    sub     ecx, r10d
    xor     eax, eax
    rep     stosb
    mov     r10d, 60
.padded:
    mov     dword [r8 + 4], 0           ; opts2
    mfence
    mov     eax, r10d
    or      eax, DESC_OWN | DESC_FIRST | DESC_LAST
    cmp     r11d, NTX - 1
    jne     .nolast
    or      eax, DESC_EOR
.nolast:
    mov     [r8], eax                   ; hand over to the NIC last
    inc     r11d
    and     r11d, NTX - 1
    mov     [rel g_tx_next], r11d
    mfence
    mov     rax, [rel g_base]
    mov     byte [rax + R_TXPOLL], 0x40 ; NPQ: poll the normal-priority queue
    inc     dword [rel r8169_info + 8]
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; r8169_recv: rdi = buffer, esi = size -> eax = length copied, 0 = none
; ---------------------------------------------------------------------------
r8169_recv:
    call    r8_check
    cmp     qword [rel g_base], 0
    je      .none
    mov     r11d, esi
    cld
.again:
    mov     r9d, [rel g_rx_next]
    mov     edx, r9d
    shl     edx, 4
    lea     r8, [rel rx_desc]
    add     r8, rdx
    mov     eax, [r8]
    test    eax, DESC_OWN               ; NIC still owns it: nothing received
    jnz     .none
    mov     r10d, eax
    and     r10d, 0x3FFF                ; frame length incl. FCS
    sub     r10d, 4
    jbe     .drop
    test    eax, (1 << 21) | (1 << 20) | (1 << 19)  ; RES | RUNT | CRC
    jnz     .drop
    cmp     r10d, r11d
    cmova   r10d, r11d
    mov     edx, r9d
    imul    edx, BUFSZ
    lea     rsi, [rel rx_buf]
    add     rsi, rdx
    mov     ecx, r10d
    rep     movsb
    call    .rearm
    inc     dword [rel r8169_info + 12]
    mov     eax, r10d
    ret
.drop:
    inc     dword [rel r8169_info + 16]
    call    .rearm
    jmp     .again
.rearm:                                 ; give slot r9d back to the NIC
    mov     dword [r8 + 4], 0
    mfence
    mov     eax, DESC_OWN | BUFSZ
    cmp     r9d, NRX - 1
    jne     .r1
    or      eax, DESC_EOR
.r1:
    mov     [r8], eax
    inc     r9d
    and     r9d, NRX - 1
    mov     [rel g_rx_next], r9d
    ret
.none:
    xor     eax, eax
    ret

section .rodata
align 2
; EPHY tables from Linux: { reg, clear mask, bits }
ephy_tbl_g1:                            ; rtl_hw_start_8168g_1
    dw 0x00, 0x0008, 0x0000
    dw 0x0C, 0x3FF0, 0x0820
    dw 0x1E, 0x0000, 0x0001
    dw 0x19, 0x8000, 0x0000
ephy_tbl_g2:                            ; rtl_hw_start_8168g_2
    dw 0x00, 0x0008, 0x0000
    dw 0x0C, 0x3FF0, 0x0820
    dw 0x19, 0xFFFF, 0x7C00
    dw 0x1E, 0xFFFF, 0x20EB
    dw 0x0D, 0xFFFF, 0x1666
    dw 0x00, 0xFFFF, 0x10A3
    dw 0x06, 0xFFFF, 0xF050
    dw 0x04, 0x0000, 0x0010
    dw 0x1D, 0x4000, 0x0000
ephy_tbl_h:                             ; rtl_hw_start_8168h_1
    dw 0x1E, 0x0800, 0x0001
    dw 0x1D, 0x0000, 0x0800
    dw 0x05, 0xFFFF, 0x2089
    dw 0x06, 0xFFFF, 0x5881
    dw 0x04, 0xFFFF, 0x854A
    dw 0x01, 0xFFFF, 0x068B

section .bss
alignb 4096
alignb 256
rx_desc:        resb NRX * 16
alignb 256
tx_desc:        resb NTX * 16
alignb 16
rx_buf:         resb NRX * BUFSZ
tx_buf:         resb NTX * BUFSZ
r8169_mac:      resb 8
r8169_info:     resd 8
g_base:         resq 1
g_rx_next:      resd 1
g_tx_next:      resd 1
g_func:         resd 1
g_nophy:        resb 1
g_model:        resd 1
