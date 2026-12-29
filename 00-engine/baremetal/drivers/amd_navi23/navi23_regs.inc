; ============================================================================
; drivers/amd_navi23/navi23_regs.inc - AMD Navi 23 (RDNA2 / gfx1032) constants
;
; Every register offset, BASE_IDX, HW_ID, and IP_DISCOVERY struct layout below
; was verified verbatim against Linux torvalds/linux headers:
;   - drivers/gpu/drm/amd/include/discovery.h
;   - drivers/gpu/drm/amd/include/soc15_hw_ip.h
;   - drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.{h,c}
;   - drivers/gpu/drm/amd/include/asic_reg/nbio/nbio_2_3_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/mmhub/mmhub_2_0_0_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/mp/mp_11_0_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/thm/thm_11_0_2_offset.h
;   - drivers/gpu/drm/amd/include/asic_reg/hdp/hdp_5_0_0_offset.h
;
; Register values are DWORD indices into BAR5 (1 MiB MMIO aperture on Navi 23).
; Byte offset in BAR5 = (segment_base_dword + reg_offset_dword) * 4.
;
; Copyright notice for the adapted AMD header definitions above:
;
; Copyright (C) 2018-2024 Advanced Micro Devices, Inc. All rights reserved.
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

%define AMD_VENDOR_ID                   0x1002
%define NV23_MMIO_MIN_LEN               0x100000    ; 1 MiB BAR5 on Navi 23

; --- Fixed SOC15/NBIF registers (consistent across SOCs, amdgpu_discovery.c) -
%define mmMM_INDEX                      0x0000      ; byte +0x0000
%define mmMM_DATA                       0x0001      ; byte +0x0004
%define mmMM_INDEX_HI                   0x0006      ; byte +0x0018
%define MM_INDEX_VRAM_APERTURE          0x80000000  ; bit 31 selects FB/VRAM
%define mmRCC_CONFIG_MEMSIZE            0x0de3      ; NBIF base[2](0xd20)+0xc3, MiB
%define mmMP0_SMN_C2PMSG_33_ABS         0x16061     ; MP0 base[0](0x16000)+0x61

; --- IP-relative register offsets (add IP_DISCOVERY base[BASE_IDX] dword) ----
; NBIF (nbio_2_3_offset.h)
%define regRCC_CONFIG_MEMSIZE           0x00c3      ; BASE_IDX 2
%define regRCC_CONFIG_MEMSIZE_BASE_IDX  2
%define regBIF_FB_EN                    0x00ff      ; BASE_IDX 2
%define regBIF_FB_EN_BASE_IDX           2

; GC / GFXHUB (gc_10_3_0_offset.h)
%define regGRBM_STATUS2                 0x0da2      ; BASE_IDX 0
%define regGRBM_STATUS2_BASE_IDX        0
%define regGRBM_STATUS                  0x0da4      ; BASE_IDX 0
%define regGRBM_STATUS_BASE_IDX         0
%define regGCMC_VM_FB_LOCATION_BASE     0x16fc      ; BASE_IDX 0
%define regGCMC_VM_FB_LOCATION_BASE_IDX 0
%define regGCMC_VM_FB_LOCATION_TOP      0x16fd      ; BASE_IDX 0
%define regGCMC_VM_FB_LOCATION_TOP_IDX  0
%define regRLC_CNTL                     0x4c00      ; BASE_IDX 1
%define regRLC_CNTL_BASE_IDX            1

; MMHUB (mmhub_2_0_0_offset.h, selected for MMHUB v2.1.1 in gmc_v10_0.c)
%define regMMMC_VM_FB_LOCATION_BASE     0x086c      ; BASE_IDX 0
%define regMMMC_VM_FB_LOCATION_BASE_IDX 0
%define regMMMC_VM_FB_LOCATION_TOP      0x086d      ; BASE_IDX 0
%define regMMMC_VM_FB_LOCATION_TOP_IDX  0

; MP0 / PSP (mp_11_0_offset.h)
%define regMP0_SMN_C2PMSG_33            0x0061      ; BASE_IDX 0 (IFWI ready bit 31)
%define regMP0_SMN_C2PMSG_35            0x0063      ; BASE_IDX 0 (PSP BL status)
%define regMP0_SMN_C2PMSG_37            0x0065      ; BASE_IDX 0 (PSP SOS/boot status)
%define regMP0_SMN_C2PMSG_64            0x0080      ; BASE_IDX 0 (PSP cmd ready)
%define regMP0_SMN_C2PMSG_81            0x0091      ; BASE_IDX 0
%define regMP0_SMN_C2PMSG_BASE_IDX      0

; HDP (hdp_5_0_0_offset.h)
%define regHDP_NONSURFACE_BASE          0x0040      ; BASE_IDX 0
%define regHDP_NONSURFACE_BASE_HI       0x0042      ; BASE_IDX 0
%define regHDP_NONSURFACE_BASE_IDX      0

; THM (thm_11_0_2_offset.h)
%define regCG_MULT_THERMAL_STATUS       0x005f      ; BASE_IDX 0
%define regCG_MULT_THERMAL_STATUS_IDX   0

; --- IP_DISCOVERY binary constants (discovery.h, amdgpu_discovery.h) ---------
%define DISCOVERY_TMR_OFFSET            0x10000     ; 64 KiB below top of VRAM
%define DISCOVERY_TMR_SIZE              0x2800      ; 10 KiB binary size
%define BINARY_SIGNATURE                0x28211407
%define DISCOVERY_TABLE_SIGNATURE       0x53445049  ; "IPDS"
%define DISCOVERY_TABLE_IP_IDX          0
%define DISCOVERY_TOTAL_TABLES          8
%define DISCOVERY_MAX_DIES              16

; struct binary_header (packed, v0/v1 = 76 bytes; v2 header prefix = 16 bytes)
%define BHDR_SIGNATURE                  0           ; u32
%define BHDR_VER_MAJOR                  4           ; u16
%define BHDR_VER_MINOR                  6           ; u16
%define BHDR_CHECKSUM                   8           ; u16 (sum of bytes from +10)
%define BHDR_BINARY_SIZE                10          ; u16
%define BHDR_TABLE_LIST_V1              12          ; table_info[8] (64 bytes)
%define BHDR_V1_MIN_SIZE                76
%define BHDR_V2_NUM_TABLES              12          ; u16
%define BHDR_TABLE_LIST_V2              16          ; table_info[num_tables]
%define BHDR_V2_PREFIX_SIZE             16
%define BHDR_CSUM_START                 10          ; offsetof(binary_checksum)+2

; struct table_info (8 bytes)
%define TINFO_OFFSET                    0           ; u16
%define TINFO_CHECKSUM                  2           ; u16
%define TINFO_SIZE                      4           ; u16
%define TINFO_TABLE_ID                  6           ; u16
%define TINFO_ENTRY_SIZE                8

; struct ip_discovery_header (80 bytes)
%define IHDR_SIGNATURE                  0           ; u32 ("IPDS")
%define IHDR_VERSION                    4           ; u16
%define IHDR_SIZE                       6           ; u16
%define IHDR_ID                         8           ; u32
%define IHDR_NUM_DIES                   12          ; u16
%define IHDR_DIE_INFO                   14          ; die_info[16], 4 B each
%define IHDR_FLAGS                      78          ; u16 (v4 bit 0 = base_addr_64_bit)
%define IHDR_STRUCT_SIZE                80

; struct die_info (4 bytes)
%define DINFO_DIE_ID                    0           ; u16
%define DINFO_DIE_OFFSET                2           ; u16
%define DINFO_ENTRY_SIZE                4

; struct die_header (4 bytes)
%define DHDR_DIE_ID                     0           ; u16
%define DHDR_NUM_IPS                    2           ; u16
%define DHDR_STRUCT_SIZE                4

; struct ip / ip_v3 / ip_v4 fixed prefix (8 bytes + variable base_address[])
%define IP_HW_ID                        0           ; u16
%define IP_INSTANCE                     2           ; u8
%define IP_NUM_BASES                    3           ; u8
%define IP_MAJOR                        4           ; u8
%define IP_MINOR                        5           ; u8
%define IP_REVISION                     6           ; u8
%define IP_HARVEST                      7           ; u8
%define IP_BASE_ADDRS                   8           ; u32[] or u64[]

; Hardware IP IDs (soc15_hw_ip.h)
%define HWID_MP1                        1
%define HWID_THM                        3
%define HWID_SMUIO                      4
%define HWID_FUSE                       5
%define HWID_GC                         11
%define HWID_MMHUB                      34
%define HWID_ATHUB                      35
%define HWID_OSSSYS                     40
%define HWID_HDP                        41
%define HWID_SDMA0                      42
%define HWID_SDMA1                      43
%define HWID_NBIF                       108
%define HWID_UMC                        150
%define HWID_MP0                        255

; --- Parsed discovery output layout (nv23_disc_info, 416 bytes) --------------
%define NV23_MAX_BASES                  6
%define NV23_IP_SLOT_SIZE               32
%define NV23_SLOT_PRESENT               0           ; u8
%define NV23_SLOT_MAJOR                 1           ; u8
%define NV23_SLOT_MINOR                 2           ; u8
%define NV23_SLOT_REV                   3           ; u8
%define NV23_SLOT_NUM_BASES             4           ; u8 (stored, <= 6)
%define NV23_SLOT_ORIG_BASES            5           ; u8 (raw count in table)
%define NV23_SLOT_HW_ID                 6           ; u16
%define NV23_SLOT_BASES                 8           ; u32[6] (24 bytes)

%define NV23_SLOT_GC                    0
%define NV23_SLOT_SDMA0                 1
%define NV23_SLOT_SDMA1                 2
%define NV23_SLOT_MP0                   3
%define NV23_SLOT_MP1                   4
%define NV23_SLOT_MMHUB                 5
%define NV23_SLOT_ATHUB                 6
%define NV23_SLOT_OSSSYS                7
%define NV23_SLOT_HDP                   8
%define NV23_SLOT_NBIF                  9
%define NV23_SLOT_SMUIO                 10
%define NV23_SLOT_THM                   11
%define NV23_SLOT_COUNT                 12

%define NV23_DISC_BIN_MAJ               0           ; u16
%define NV23_DISC_BIN_MIN               2           ; u16
%define NV23_DISC_BIN_SIZE              4           ; u16
%define NV23_DISC_IPD_VER               6           ; u16
%define NV23_DISC_NUM_DIES              8           ; u16
%define NV23_DISC_TOTAL_IPS             10          ; u16
%define NV23_DISC_TRACKED_MASK          12          ; u16
%define NV23_DISC_UMC_COUNT             14          ; u16
%define NV23_DISC_IPD_OFF               16          ; u32
%define NV23_DISC_IPD_SIZE              20          ; u32
%define NV23_DISC_IPD_ID                24          ; u32
%define NV23_DISC_FLAGS                 28          ; u32 (bit 0 = 64-bit bases)
%define NV23_DISC_SLOTS                 32          ; NV23_SLOT_COUNT * 32 B
%define NV23_DISC_INFO_SIZE             (32 + NV23_SLOT_COUNT * NV23_IP_SLOT_SIZE)

; Required minimum bitmask for Navi 23 compute bring-up: GC | SDMA0 | MP0 | MMHUB | NBIF
%define NV23_REQUIRED_MASK              ((1 << NV23_SLOT_GC) | (1 << NV23_SLOT_SDMA0) | (1 << NV23_SLOT_MP0) | (1 << NV23_SLOT_MMHUB) | (1 << NV23_SLOT_NBIF))

; Parser return codes (0 = OK)
%define NV23_DISC_OK                    0
%define NV23_DISC_ERR_NULL              1
%define NV23_DISC_ERR_TOO_SMALL         2
%define NV23_DISC_ERR_BIN_SIG           3
%define NV23_DISC_ERR_BIN_VER           4
%define NV23_DISC_ERR_BIN_SIZE          5
%define NV23_DISC_ERR_BIN_CSUM          6
%define NV23_DISC_ERR_TBL_BOUNDS        7
%define NV23_DISC_ERR_IPD_SIG           8
%define NV23_DISC_ERR_IPD_CSUM          9
%define NV23_DISC_ERR_NUM_DIES          10
%define NV23_DISC_ERR_DIE_BOUNDS        11
%define NV23_DISC_ERR_DIE_ID            12
%define NV23_DISC_ERR_IP_BOUNDS         13
%define NV23_DISC_ERR_MISSING_IP        14
