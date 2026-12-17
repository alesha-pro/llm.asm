; ============================================================================
; drivers/amd_rdna3/pci_ids.inc - Supported AMD RDNA 3 (gfx1100 family) GPU Table
;
; Every SKU below shares the gfx1100/gfx1101/gfx1103/gfx1102/gfx1106 ISA family
; and the PSP 13.0.0 + SMU 13.0.0 + GC 11.0.0 IMU firmware path. Add a new
; RDNA3 PCI ID by appending one GPU_SKU row.
;
; PCI IDs verified against the Linux hwdata pci.ids vendor 1002 list. The
; 1002:ab30 HD Audio function and 1002:7446 "Navi 31 USB" are deliberately
; absent: they are not compute functions and must never match.
; ============================================================================

%macro GPU_SKU 5
    dd ((%2 << 16) | %1)
    dd %3
    dd (%4 - gpu_pci_id_table)
    dd (k_arch_gfx1100 - gpu_pci_id_table)
    dd (%5 - gpu_pci_id_table)
    dd 0
%endmacro

align 8, db 0
gpu_pci_id_table:
    ; --- Navi 31 (gfx1100): RX 7900 XTX/XT/GRE, W7900, W7800 (24/32/48 GB) ---
    GPU_SKU 0x1002, 0x744c, 1, k_sku_7900xtx,  k_tdp_355w
    GPU_SKU 0x1002, 0x7448, 1, k_sku_w7900,    k_tdp_295w
    GPU_SKU 0x1002, 0x744a, 1, k_sku_w7900ds,  k_tdp_295w
    GPU_SKU 0x1002, 0x744b, 1, k_sku_w7900d,   k_tdp_295w
    GPU_SKU 0x1002, 0x7449, 1, k_sku_w7800_48, k_tdp_260w
    GPU_SKU 0x1002, 0x745e, 1, k_sku_w7800,    k_tdp_260w
    ; --- Navi 32 (gfx1101): RX 7800/7700 XT, W7700, PRO V710 (12/16/32 GB) ---
    GPU_SKU 0x1002, 0x747e, 1, k_sku_7800xt,   k_tdp_245w
    GPU_SKU 0x1002, 0x7470, 1, k_sku_w7700,    k_tdp_87w
    GPU_SKU 0x1002, 0x7461, 1, k_sku_v710,     k_tdp_87w
    GPU_SKU 0x1002, 0x7460, 1, k_sku_v710xl,   k_tdp_87w
    ; --- Navi 33 (gfx1102/1103/1106): RX 7600 family, W7500, Steam Deck (8 GB) ---
    GPU_SKU 0x1002, 0x7480, 1, k_sku_7600,     k_tdp_165w
    GPU_SKU 0x1002, 0x7481, 1, k_sku_steamos,  k_tdp_165w
    GPU_SKU 0x1002, 0x7483, 1, k_sku_7600m,    k_tdp_120w
    GPU_SKU 0x1002, 0x73f0, 1, k_sku_7600mxt,  k_tdp_120w
    GPU_SKU 0x1002, 0x7489, 1, k_sku_w7500,    k_tdp_70w
    GPU_SKU 0x1002, 0x749f, 1, k_sku_7500,     k_tdp_70w
    GPU_SKU 0x1002, 0x7499, 1, k_sku_7400,     k_tdp_70w
    GPU_SKU 0x1002, 0x7487, 1, k_sku_navi33,   k_tdp_165w
    GPU_SKU 0x1002, 0x748b, 1, k_sku_navi33,   k_tdp_165w
    dd 0, 0, 0, 0, 0, 0

k_sku_7900xtx:  db ` GPU 0 :: RX 7900 XTX NAVI31 `,0
k_sku_w7900:    db ` GPU 0 :: Radeon PRO W7900 NAVI31 `,0
k_sku_w7900ds:  db ` GPU 0 :: Radeon PRO W7900 DS NAVI31 `,0
k_sku_w7900d:   db ` GPU 0 :: Radeon PRO W7900D NAVI31 `,0
k_sku_w7800_48: db ` GPU 0 :: Radeon PRO W7800 48G NAVI31 `,0
k_sku_w7800:    db ` GPU 0 :: Radeon PRO W7800 NAVI31 `,0
k_sku_7800xt:   db ` GPU 0 :: RX 7800 XT NAVI32 `,0
k_sku_w7700:    db ` GPU 0 :: Radeon PRO W7700 NAVI32 `,0
k_sku_v710:     db ` GPU 0 :: Radeon PRO V710 NAVI32 `,0
k_sku_v710xl:   db ` GPU 0 :: Radeon PRO V710 GL-XL NAVI32 `,0
k_sku_7600:     db ` GPU 0 :: RX 7600 NAVI33 `,0
k_sku_steamos:  db ` GPU 0 :: Steam Machine NAVI33 `,0
k_sku_7600m:    db ` GPU 0 :: RX 7600M NAVI33 `,0
k_sku_7600mxt:  db ` GPU 0 :: RX 7600M XT NAVI33 `,0
k_sku_w7500:    db ` GPU 0 :: Radeon PRO W7500 NAVI33 `,0
k_sku_7500:     db ` GPU 0 :: Radeon RX 7500 NAVI33 `,0
k_sku_7400:     db ` GPU 0 :: Radeon RX 7400 NAVI33 `,0
k_sku_navi33:   db ` GPU 0 :: Radeon Graphics NAVI33 `,0
k_sku_generic:  db ` GPU 0 :: AMD RDNA 3 `,0

k_arch_gfx1100: db `ARCH : RDNA3 GFX1100 | PSP 13.0.0`,0
k_tdp_355w:     db `(BOOST 2X | 355W)`,0
k_tdp_295w:     db `(BOOST 2X | 295W)`,0
k_tdp_260w:     db `(BOOST 2X | 260W)`,0
k_tdp_245w:     db `(BOOST 2X | 245W)`,0
k_tdp_165w:     db `(BOOST 2X | 165W)`,0
k_tdp_120w:     db `(BOOST 2X | 120W)`,0
k_tdp_87w:      db `(BOOST 2X | 87W)`,0
k_tdp_70w:      db `(BOOST 2X | 70W)`,0
