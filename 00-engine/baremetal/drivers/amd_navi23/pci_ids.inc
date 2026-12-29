; ============================================================================
; drivers/amd_navi23/pci_ids.inc - Supported AMD Navi 23 (RDNA2 / gfx1032)
;
; Dimgrey Cavefish SKUs share the same IP Discovery layout and firmware set
; (dimgrey_cavefish_*.bin). PIC-safe 24-byte GPU_SKU rows matching
; hal/gpu_ops.inc. Flags: bit 0 = requires PSP signed firmware load.
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_gfx1032 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    ; --- Navi 23 (Dimgrey Cavefish): RX 6600 / 6600 XT / 6650 XT / W6600 ---
    GPU_SKU 0x1002, 0x73ff, 1, k_sku_rx6600,   k_tdp_132w
    GPU_SKU 0x1002, 0x73ef, 1, k_sku_rx6650xt, k_tdp_180w
    GPU_SKU 0x1002, 0x73e3, 1, k_sku_w6600,    k_tdp_130w
    GPU_SKU 0x1002, 0x73e0, 1, k_sku_n23pro,   k_tdp_130w
    GPU_SKU 0x1002, 0x73e1, 1, k_sku_n23pro,   k_tdp_100w
    dd 0, 0, 0, 0, 0, 0

k_sku_rx6600:   db 'Radeon RX 6600/6600 XT/6600M (Navi 23)',0
k_sku_rx6650xt: db 'Radeon RX 6650 XT/6600S (Navi 23)',0
k_sku_w6600:    db 'Radeon PRO W6600 (Navi 23)',0
k_sku_n23pro:   db 'Radeon PRO Navi 23',0

k_arch_gfx1032: db 'ARCH : RDNA2 gfx1032 | IP_DISCOVERY',0
k_tdp_132w:     db '(132W)',0
k_tdp_180w:     db '(180W)',0
k_tdp_130w:     db '(130W)',0
k_tdp_100w:     db '(100W)',0
