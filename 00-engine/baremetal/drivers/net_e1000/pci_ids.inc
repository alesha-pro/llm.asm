; ============================================================================
; drivers/net_e1000/pci_ids.inc - Supported Intel e1000 / e1000e NIC Table
; ============================================================================

; NET_SKU vendor, device, name[, flags]   flags: NET_F_PCH = PCH-integrated
; LAN (I219/I218: ich8lan family, no EERD, PHY may sit in ULP after reboot)
NET_F_PCH equ 1
%macro NET_SKU 3-4 0
    dd ((%2 << 16) | %1)
    dd %4
    dd (%3 - net_pci_id_table)
    dd 0
%endmacro

align 8, db 0
net_pci_id_table:
    NET_SKU 0x8086, 0x100e, k_nic_82540em
    NET_SKU 0x8086, 0x10d3, k_nic_82574l
    NET_SKU 0x8086, 0x100f, k_nic_82545em
    NET_SKU 0x8086, 0x1004, k_nic_82543gc
    ; Intel I219 (SPT .. RPL PCH LAN), IDs from Linux e1000e hw.h
    NET_SKU 0x8086, 0x156f, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x1570, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15b7, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15b8, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15b9, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15d7, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15d8, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15e3, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15d6, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15bd, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15be, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15bb, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15bc, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15df, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15e0, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15e1, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15e2, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d4e, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d4f, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d4c, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d4d, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d53, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0d55, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15fb, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15fc, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15f9, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15fa, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15f4, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x15f5, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x1a1e, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x1a1f, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x1a1c, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x1a1d, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0dc7, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0dc8, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0dc5, k_nic_i219, NET_F_PCH
    NET_SKU 0x8086, 0x0dc6, k_nic_i219, NET_F_PCH
    dd 0, 0, 0, 0

k_nic_82540em: db `e1000`,0
k_nic_82574l:  db `e1000e`,0
k_nic_82545em: db `e1000`,0
k_nic_82543gc: db `e1000`,0
k_nic_i219:    db `I219 (e1000e PCH)`,0
