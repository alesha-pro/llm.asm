; ============================================================================
; drivers/amd_navi23/navi23_m2_regs.inc - Navi 23 M2 PSP v11.0 + GPUVM defs
;
; Verified verbatim against Linux torvalds/linux headers:
;   - drivers/gpu/drm/amd/amdgpu/amdgpu_ucode.h
;   - drivers/gpu/drm/amd/amdgpu/psp_gfx_if.h
;   - drivers/gpu/drm/amd/amdgpu/amdgpu_psp.h
;   - drivers/gpu/drm/amd/amdgpu/psp_v11_0.c
;   - drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h
;   - drivers/gpu/drm/amd/include/asic_reg/mp/mp_11_0_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_{offset,sh_mask}.h
;   - drivers/gpu/drm/amd/include/asic_reg/mmhub/mmhub_2_0_0_{offset,sh_mask}.h
;
; Copyright notice for the adapted AMD header definitions above:
;
; Copyright (C) 2012-2024 Advanced Micro Devices, Inc. All rights reserved.
;
; Permission is hereby granted, free of charge, to any person obtaining a
; copy of this software and associated documentation files (the "Software"),
; to deal in the Software without restriction, including without limitation
; the rights to use, copy, modify, merge, publish, distribute, sublicense,
; and/or sell copies of the Software, and to permit persons to whom the
; Software is furnished to do so, subject to the following conditions:
;
; The above copyright notice and this permission notice shall be included in
; all copies or substantial portions of the Software.
;
; THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
; IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
; FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
; THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
; OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
; ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
; OTHER DEALINGS IN THE SOFTWARE.
; ============================================================================

; --- MP0 / PSP v11.0.12 mailbox registers (MP0 base[0] = 0x16000) -----------
%define regMP0_SMN_C2PMSG_36            0x0064      ; BASE_IDX 0 (BL addr >> 20)
%define regMP0_SMN_C2PMSG_67            0x0083      ; BASE_IDX 0 (KM ring wptr dw)
%define regMP0_SMN_C2PMSG_69            0x0085      ; BASE_IDX 0 (ring addr lo)
%define regMP0_SMN_C2PMSG_70            0x0086      ; BASE_IDX 0 (ring addr hi)
%define regMP0_SMN_C2PMSG_71            0x0087      ; BASE_IDX 0 (ring size bytes)

; PSP bootloader commands (amdgpu_psp.h enum psp_bootloader_cmd)
%define PSP_BL_LOAD_SYSDRV              0x00010000
%define PSP_BL_LOAD_SOSDRV              0x00020000
%define PSP_BL_LOAD_KEY_DATABASE        0x00080000
%define PSP_BL_LOAD_TOS_SPL_TABLE       0x10000000

; PSP mailbox response/ready flags (psp_gfx_if.h & amdgpu_psp.h)
%define PSP_MBOX_RESP_FLAG              0x80000000
%define PSP_MBOX_RESP_MASK              0x8000ffff
%define PSP_RING_TYPE_KM                2           ; GPCOM kernel-mode ring
%define PSP_CTRL_INIT_KM_RING           (PSP_RING_TYPE_KM << 16)
%define PSP_CTRL_DESTROY_RINGS          0x00030000

; PSP GFX ring command IDs (psp_gfx_if.h enum psp_gfx_cmd_id)
%define PSP_CMD_LOAD_ASD                0x00000004
%define PSP_CMD_SETUP_TMR               0x00000005
%define PSP_CMD_LOAD_IP_FW              0x00000006
%define PSP_CMD_DESTROY_TMR             0x00000007
%define PSP_CMD_LOAD_TOC                0x00000020
%define PSP_CMD_AUTOLOAD_RLC            0x00000021

; PSP GFX FW types (psp_gfx_if.h enum psp_gfx_fw_type)
%define PSP_FW_CP_MEC                   4
%define PSP_FW_CP_MEC_ME1               5
%define PSP_FW_RLC_V                    7
%define PSP_FW_RLC_G                    8
%define PSP_FW_SDMA0                    9
%define PSP_FW_SMU                      18
%define PSP_FW_RLC_RESTORE_GPM          20
%define PSP_FW_RLC_RESTORE_SRM          21
%define PSP_FW_RLC_RESTORE_CNTL         22
%define PSP_FW_RLC_P                    25
%define PSP_FW_RLC_IRAM                 26
%define PSP_FW_GLOBAL_TAP_DELAYS        27
%define PSP_FW_SE0_TAP_DELAYS           28
%define PSP_FW_SE1_TAP_DELAYS           29
%define PSP_FW_SDMA0_JT                 31
%define PSP_FW_RLC_DRAM_BOOT            48
%define PSP_FW_SE2_TAP_DELAYS           65
%define PSP_FW_SE3_TAP_DELAYS           66

; struct psp_gfx_cmd_resp (1024 bytes, psp_gfx_if.h)
%define PSP_GFX_CMD_BUF_VERSION         1
%define PSP_CMD_RESP_SIZE               1024
%define PSP_CMD_BUF_SIZE_OFF            0           ; u32
%define PSP_CMD_BUF_VER_OFF             4           ; u32
%define PSP_CMD_ID_OFF                  8           ; u32
%define PSP_CMD_PAYLOAD_OFF             28          ; union psp_gfx_commands
%define PSP_CMD_RESP_OFF                864         ; struct psp_gfx_resp
%define PSP_RESP_STATUS_OFF             (PSP_CMD_RESP_OFF + 0)   ; u32
%define PSP_RESP_SESSION_ID_OFF         (PSP_CMD_RESP_OFF + 4)   ; u32
%define PSP_RESP_TMR_SIZE_OFF           (PSP_CMD_RESP_OFF + 16)  ; u32

; Payload offsets relative to PSP_CMD_PAYLOAD_OFF (28)
; psp_gfx_cmd_load_toc: lo(+0), hi(+4), size(+8)
%define PSP_TOC_ADDR_LO                 (PSP_CMD_PAYLOAD_OFF + 0)
%define PSP_TOC_ADDR_HI                 (PSP_CMD_PAYLOAD_OFF + 4)
%define PSP_TOC_SIZE                    (PSP_CMD_PAYLOAD_OFF + 8)

; psp_gfx_cmd_setup_tmr: lo(+0), hi(+4), size(+8), flags(+12), sys_lo(+16), sys_hi(+20)
%define PSP_TMR_ADDR_LO                 (PSP_CMD_PAYLOAD_OFF + 0)
%define PSP_TMR_ADDR_HI                 (PSP_CMD_PAYLOAD_OFF + 4)
%define PSP_TMR_SIZE                    (PSP_CMD_PAYLOAD_OFF + 8)
%define PSP_TMR_FLAGS                   (PSP_CMD_PAYLOAD_OFF + 12)
%define PSP_TMR_SYS_LO                  (PSP_CMD_PAYLOAD_OFF + 16)
%define PSP_TMR_SYS_HI                  (PSP_CMD_PAYLOAD_OFF + 20)
%define PSP_TMR_FLAG_VIRT_PHY_ADDR      (1 << 1)

; psp_gfx_cmd_load_ta / load_asd: app_lo(+0), app_hi(+4), app_len(+8), cmd_lo(+12), cmd_hi(+16), cmd_len(+20)
%define PSP_TA_APP_LO                   (PSP_CMD_PAYLOAD_OFF + 0)
%define PSP_TA_APP_HI                   (PSP_CMD_PAYLOAD_OFF + 4)
%define PSP_TA_APP_LEN                  (PSP_CMD_PAYLOAD_OFF + 8)

; psp_gfx_cmd_load_ip_fw: lo(+0), hi(+4), size(+8), fw_type(+12)
%define PSP_IPFW_ADDR_LO                (PSP_CMD_PAYLOAD_OFF + 0)
%define PSP_IPFW_ADDR_HI                (PSP_CMD_PAYLOAD_OFF + 4)
%define PSP_IPFW_SIZE                   (PSP_CMD_PAYLOAD_OFF + 8)
%define PSP_IPFW_TYPE                   (PSP_CMD_PAYLOAD_OFF + 12)

; struct psp_gfx_rb_frame (64 bytes, 16 dwords, psp_gfx_if.h)
%define PSP_RB_FRAME_SIZE               64
%define PSP_RB_FRAME_DW                 16
%define PSP_RING_SIZE_BYTES             4096        ; 64 frames = 1024 dwords
%define PSP_RING_SIZE_DW                1024
%define PSP_RBF_CMD_LO                  0
%define PSP_RBF_CMD_HI                  4
%define PSP_RBF_CMD_SIZE                8
%define PSP_RBF_FENCE_LO                12
%define PSP_RBF_FENCE_HI                16
%define PSP_RBF_FENCE_VAL               20

; --- amdgpu_ucode.h container headers ----------------------------------------
%define UCODE_SIZE_BYTES                0           ; u32
%define UCODE_HDR_SIZE_BYTES            4           ; u32
%define UCODE_HDR_VER_MAJ               8           ; u16
%define UCODE_HDR_VER_MIN               10          ; u16
%define UCODE_VERSION                   16          ; u32
%define UCODE_DATA_SIZE                 20          ; u32
%define UCODE_ARRAY_OFFSET              24          ; u32

; psp_firmware_header_v1_3 (116 bytes = 32 + 7*12)
%define PSP_HDR_V1_3_SIZE               116
%define PSP_DESC_VER                    0           ; u32
%define PSP_DESC_OFF                    4           ; u32
%define PSP_DESC_SIZE                   8           ; u32
%define PSP_V13_SOS_DESC                32
%define PSP_V13_TOC_DESC                44
%define PSP_V13_KDB_DESC                56
%define PSP_V13_SPL_DESC                68

; ta_firmware_header_v2_0 (36 + count*16 bytes)
%define TA_V20_COUNT                    32          ; u32
%define TA_V20_BINS                     36          ; psp_fw_bin_desc[]
%define TA_BIN_FW_TYPE                  0           ; u32
%define TA_BIN_FW_VER                   4           ; u32
%define TA_BIN_OFFSET                   8           ; u32
%define TA_BIN_SIZE                     12          ; u32
%define TA_FW_TYPE_PSP_ASD              1

; gfx_firmware_header_v1_0 (44 bytes)
%define GFX_V10_HDR_SIZE                44
%define GFX_V10_JT_OFFSET               36          ; u32 (dwords)
%define GFX_V10_JT_SIZE                 40          ; u32 (dwords)

; sdma_firmware_header_v1_0 (48 bytes)
%define SDMA_V10_HDR_SIZE               48
%define SDMA_V10_JT_OFFSET              40          ; u32 (dwords)
%define SDMA_V10_JT_SIZE                44          ; u32 (dwords)

; smc_firmware_header_v1_0 (36 bytes) / v2_0 (44 bytes)
%define SMC_V10_HDR_SIZE                36
%define SMC_V20_HDR_SIZE                44

; rlc_firmware_header_v2_4 (244 bytes)
%define RLC_V24_HDR_SIZE                244
%define RLC_V21_CNTL_SIZE               116
%define RLC_V21_CNTL_OFF                120
%define RLC_V21_GPM_SIZE                132
%define RLC_V21_GPM_OFF                 136
%define RLC_V21_SRM_SIZE                148
%define RLC_V21_SRM_OFF                 152
%define RLC_V22_IRAM_SIZE               156
%define RLC_V22_IRAM_OFF                160
%define RLC_V22_DRAM_SIZE               164
%define RLC_V22_DRAM_OFF                168
%define RLC_V23_RLCP_SIZE               180
%define RLC_V23_RLCP_OFF                184
%define RLC_V23_RLCV_SIZE               196
%define RLC_V23_RLCV_OFF                200
%define RLC_V24_GTAP_SIZE               204
%define RLC_V24_GTAP_OFF                208
%define RLC_V24_SE0_SIZE                212
%define RLC_V24_SE0_OFF                 216
%define RLC_V24_SE1_SIZE                220
%define RLC_V24_SE1_OFF                 224
%define RLC_V24_SE2_SIZE                228
%define RLC_V24_SE2_OFF                 232
%define RLC_V24_SE3_SIZE                236
%define RLC_V24_SE3_OFF                 240

; Parsed SOS info (nv23_sos_info, 80 bytes: 5 x 16-byte {u32 off, u32 sz, u32 ver, u32 rsv})
%define NV23_BIN_OFF                    0
%define NV23_BIN_SIZE                   4
%define NV23_BIN_VER                    8
%define NV23_BIN_TYPE                   12          ; PSP_FW_* or TA_*
%define NV23_BIN_ITEM_SIZE              16

%define NV23_SOS_KDB                    0
%define NV23_SOS_SPL                    16
%define NV23_SOS_SYSDRV                 32
%define NV23_SOS_SOS                    48
%define NV23_SOS_TOC                    64
%define NV23_SOS_INFO_SIZE              80

; --- HDP v5.0 (HDP base[0] = 0x0F20) registers (hdp_5_0_0_offset.h) ----------
%define regHDP_READ_CACHE_INVALIDATE    0x00d1
%define regHDP_MISC_CNTL                0x00d3
%define HDP_MISC_FLUSH_INVAL_MASK       0x00000001

; --- GFXHUB v2.1 (GC base[0] = 0x1260, base[1] = 0xA000) registers -----------
%define regCP_STAT                      0x0f40      ; BASE_IDX 0 (0 = CP idle)
%define regRLC_RLCS_BOOTLOAD_STATUS     0x4e8d      ; BASE_IDX 1 (bit 31 = done)
%define regRLC_RLCS_BOOTLOAD_STATUS_IDX 1
%define RLC_BOOTLOAD_COMPLETE_MASK      0x80000000

%define regGCVM_L2_CNTL                 0x15bc
%define regGCVM_L2_CNTL2                0x15bd
%define regGCVM_L2_CNTL3                0x15be
%define regGCVM_L2_FAULT_CNTL2          0x15c5
%define regGCVM_L2_FAULT_DEF_LO         0x15cb
%define regGCVM_L2_FAULT_DEF_HI         0x15cc
%define regGCVM_L2_ID_APER_LOW_LO       0x15ce
%define regGCVM_L2_ID_APER_LOW_HI       0x15cf
%define regGCVM_L2_ID_APER_HIGH_LO      0x15d0
%define regGCVM_L2_ID_APER_HIGH_HI      0x15d1
%define regGCVM_L2_ID_PHYS_OFF_LO       0x15d2
%define regGCVM_L2_ID_PHYS_OFF_HI       0x15d3
%define regGCVM_L2_CNTL4                0x15d4
%define regGCVM_L2_CNTL5                0x15dc
%define regGCVM_CONTEXT0_CNTL           0x15fc
%define regGCVM_CONTEXT1_CNTL           0x15fd
%define regGCVM_INVALIDATE_ENG0_REQ     0x161f
%define regGCVM_INVALIDATE_ENG0_ACK     0x1631
%define regGCVM_INVALIDATE_ENG0_RANGE_LO 0x1643
%define regGCVM_INVALIDATE_ENG0_RANGE_HI 0x1644
%define regGCVM_CTX0_PT_BASE_LO         0x1667
%define regGCVM_CTX0_PT_BASE_HI         0x1668
%define regGCVM_CTX1_PT_BASE_LO         0x1669
%define regGCVM_CTX1_PT_BASE_HI         0x166a
%define regGCVM_CTX0_PT_START_LO        0x1687
%define regGCVM_CTX0_PT_START_HI        0x1688
%define regGCVM_CTX1_PT_START_LO        0x1689
%define regGCVM_CTX1_PT_START_HI        0x168a
%define regGCVM_CTX0_PT_END_LO          0x16a7
%define regGCVM_CTX0_PT_END_HI          0x16a8
%define regGCVM_CTX1_PT_END_LO          0x16a9
%define regGCVM_CTX1_PT_END_HI          0x16aa
%define regGCMC_VM_SYS_APER_DEF_LSB     0x16e8
%define regGCMC_VM_SYS_APER_DEF_MSB     0x16e9
%define regGCMC_VM_AGP_TOP              0x16fe
%define regGCMC_VM_AGP_BOT              0x16ff
%define regGCMC_VM_AGP_BASE             0x1700
%define regGCMC_VM_SYS_APER_LOW         0x1701
%define regGCMC_VM_SYS_APER_HIGH        0x1702
%define regGCMC_VM_MX_L1_TLB_CNTL       0x1703

; --- MMHUB v2.0 (MMHUB base[0] = 0x1A000) registers (mmhub_2_0_0_offset.h) ---
%define regMMVM_L2_CNTL                 0x0680
%define regMMVM_L2_CNTL2                0x0681
%define regMMVM_L2_CNTL3                0x0682
%define regMMVM_L2_FAULT_CNTL2          0x0689
%define regMMVM_L2_FAULT_DEF_LO         0x068f
%define regMMVM_L2_FAULT_DEF_HI         0x0690
%define regMMVM_L2_ID_APER_LOW_LO       0x0692
%define regMMVM_L2_ID_APER_LOW_HI       0x0693
%define regMMVM_L2_ID_APER_HIGH_LO      0x0694
%define regMMVM_L2_ID_APER_HIGH_HI      0x0695
%define regMMVM_L2_ID_PHYS_OFF_LO       0x0696
%define regMMVM_L2_ID_PHYS_OFF_HI       0x0697
%define regMMVM_L2_CNTL4                0x0698
%define regMMVM_L2_CNTL5                0x06a1
%define regMMVM_CONTEXT0_CNTL           0x06c0
%define regMMVM_CONTEXT1_CNTL           0x06c1
%define regMMVM_INVALIDATE_ENG0_REQ     0x06e3
%define regMMVM_INVALIDATE_ENG0_ACK     0x06f5
%define regMMVM_INVALIDATE_ENG0_RANGE_LO 0x0707
%define regMMVM_INVALIDATE_ENG0_RANGE_HI 0x0708
%define regMMVM_CTX0_PT_BASE_LO         0x072b
%define regMMVM_CTX0_PT_BASE_HI         0x072c
%define regMMVM_CTX1_PT_BASE_LO         0x072d
%define regMMVM_CTX1_PT_BASE_HI         0x072e
%define regMMVM_CTX0_PT_START_LO        0x074b
%define regMMVM_CTX0_PT_START_HI        0x074c
%define regMMVM_CTX1_PT_START_LO        0x074d
%define regMMVM_CTX1_PT_START_HI        0x074e
%define regMMVM_CTX0_PT_END_LO          0x076b
%define regMMVM_CTX0_PT_END_HI          0x076c
%define regMMVM_CTX1_PT_END_LO          0x076d
%define regMMVM_CTX1_PT_END_HI          0x076e
%define regMMMC_VM_SYS_APER_DEF_LSB     0x0858
%define regMMMC_VM_SYS_APER_DEF_MSB     0x0859
%define regMMMC_VM_AGP_TOP              0x086e
%define regMMMC_VM_AGP_BOT              0x086f
%define regMMMC_VM_AGP_BASE             0x0870
%define regMMMC_VM_SYS_APER_LOW         0x0871
%define regMMMC_VM_SYS_APER_HIGH        0x0872
%define regMMMC_VM_MX_L1_TLB_CNTL       0x0873

; GFXHUB v2.1 / MMHUB v2.0 RMW bitmasks (gc_10_3_0_sh_mask.h, mmhub_2_0_0_sh_mask.h)
; MX_L1_TLB_CNTL: ENABLE_L1(0x1)|SYS_ACCESS(0x18)|UNMAPPED(0x20)|ADV_DRV(0x40)|MTYPE(0x3800)
%define VM_L1_TLB_CLR                   0x00003879
%define VM_L1_TLB_SET                   0x00001859  ; EN=1, SYS=3, ADV=1, UNMAP=0, MTYPE=UC(3)
; L2_CNTL: EN_L2(0x1)|FRAG(0x2)|PDE0_TAG(0x100)|DEF_SYSMEM(0x800)|PDE_FLT(0x40000)|ID_MODE(0x180000)|ID_FRAG(0x3e00000)
%define VM_L2_CNTL_CLR                  0x03fc0903
%define VM_L2_CNTL_SET                  0x00080801  ; EN_L2=1, DEF_SYSMEM=1, ID_MODE=1
; L2_CNTL2: INVALIDATE_ALL_L1_TLBS(0x1) | INVALIDATE_L2_CACHE(0x2)
%define VM_L2_CNTL2_SET                 0x00000003
; L2_CNTL3: BANK_SELECT[5:0](9) | L2_CACHE_BIGK_FRAGMENT_SIZE[19:15](6)
%define VM_L2_CNTL3_CLR                 0x000f803f
%define VM_L2_CNTL3_SET                 0x00030009
; L2_CNTL4: clear VMC_TAP_PDE_REQUEST_PHYSICAL(0x40) | VMC_TAP_PTE_REQUEST_PHYSICAL(0x80)
%define VM_L2_CNTL4_CLR                 0x000000c0
; L2_CNTL5: clear L2_CACHE_SMALLK_FRAGMENT_SIZE[4:0]
%define VM_L2_CNTL5_CLR                 0x0000001f
; L2_PROTECTION_FAULT_CNTL2: ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY(1<<18) | ENABLE_RETRY_FAULT_INT(1<<19)
%define GCVM_FAULT_CNTL2_SET            0x000c0000
%define MMVM_FAULT_CNTL2_SET            0x00040000

; --- GFX10 GPUVM PTE / PDE bitfields (amdgpu_vm.h) ---------------------------
%define AMDGPU_PTE_VALID                (1 << 0)
%define AMDGPU_PTE_SYSTEM               (1 << 1)
%define AMDGPU_PTE_SNOOPED              (1 << 2)
%define AMDGPU_PTE_EXECUTABLE           (1 << 4)
%define AMDGPU_PTE_READABLE             (1 << 5)
%define AMDGPU_PTE_WRITEABLE            (1 << 6)
%define AMDGPU_PTE_MTYPE_NV10_SHIFT     48
%define AMDGPU_MTYPE_UC                 3
%define AMDGPU_PDE_PTE_BIT              54          ; 1ULL << 54 (2 MiB leaf in PDB0)
%define AMDGPU_ADDR_MASK                0x0000fffffffff000 ; 48-bit 4K-aligned phys addr

; Standard GFX10 PTE flag combinations (64-bit)
%define NV23_PTE_VRAM_RWX               (AMDGPU_PTE_VALID | AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE)
%define NV23_PTE_SYSMEM_RWX             (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | (AMDGPU_MTYPE_UC << AMDGPU_PTE_MTYPE_NV10_SHIFT))
%define NV23_PDE_VRAM                   (AMDGPU_PTE_VALID)
%define NV23_PDE_SYSMEM                 (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED)

; VM_CONTEXT0_CNTL (depth 0 = flat GART) and VM_CONTEXT1_CNTL (depth 3 = 4-level 48-bit)
%define VM_CTX0_CNTL_ENABLE             0x00000001  ; ENABLE_CONTEXT=1, DEPTH=0
%define VM_CTX1_CNTL_4LVL               0x00555407  ; ENABLE=1, DEPTH=3(<<1), BLK=0, FAULT_DEF bits
; VM_INVALIDATE_ENG0_REQ: PER_VMID_INVALIDATE_REQ (bits 15:0) | FLUSH_TYPE=0 (all) | INVALIDATE_L2_PTES(1<<19) | L2_PDE0..2(7<<20) | INVALIDATE_L1_PTES(1<<23)
%define VM_INV_REQ_VMID0_1              0x00f80003  ; invalidate VMID 0 & 1 (L1 + L2 PTE/PDE0-2)

; GPUVM context struct (nv23_vm_ctx, 48 bytes)
%define VM_CTX_ARENA_CPU                0           ; qword
%define VM_CTX_ARENA_GPU                8           ; qword
%define VM_CTX_MAX_PAGES                16          ; dword
%define VM_CTX_USED_PAGES               20          ; dword
%define VM_CTX_PDE_FLAGS                24          ; qword (NV23_PDE_VRAM or NV23_PDE_SYSMEM)
%define VM_CTX_ROOT_GPU                 32          ; qword (arena_gpu, PDB2 base)
%define VM_CTX_RESERVED                 40          ; qword
%define NV23_VM_CTX_SIZE                48
