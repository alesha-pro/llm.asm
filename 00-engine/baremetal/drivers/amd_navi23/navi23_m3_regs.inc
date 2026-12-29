; ============================================================================
; drivers/amd_navi23/navi23_m3_regs.inc - Navi 23 (GFX10.3 / SDMA v5.2)
; Register offsets, doorbell indices, MQD ordinals, and PM4 packet encodings.
;
; Sources (torvalds/linux drivers/gpu/drm/amd/):
;   include/asic_reg/nbio/nbio_2_3_{offset,sh_mask}.h
;   include/asic_reg/gc/gc_10_3_0_{offset,sh_mask}.h
;   amdgpu/amdgpu_doorbell.h, amdgpu/v10_structs.h, amdgpu/nvd.h
;   amdgpu/sdma_v5_2.c, amdgpu/gfx_v10_0.c, amdgpu/nbio_v2_3.c
;
; Offset convention (matching navi23_regs.inc and navi23_m2_regs.inc):
;   All *_OFF constants are dword offsets relative to IP_DISCOVERY base[seg],
;   so BAR5 byte offset = (ip_base[seg] + *_OFF) * 4.
;
; Copyright notice for the adapted AMD header definitions above:
;
; Copyright (C) 2018-2019 Advanced Micro Devices, Inc.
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

%ifndef NAVI23_M3_REGS_INC
%define NAVI23_M3_REGS_INC

; ----------------------------------------------------------------------------
; NBIO v2.3 Doorbell aperture and SDMA range (NBIF base[2] = 0x0D20)
; ----------------------------------------------------------------------------
%define NBIO_RCC_DOORBELL_APER_EN_OFF   0x00c0  ; base[2]
%define NBIO_DOORBELL_APER_EN_BIT       0x00000001
%define NBIO_BIF_SDMA0_DB_RANGE_OFF     0x01d0  ; base[2]
%define NBIO_SDMA_DB_OFFSET_SHIFT       2       ; bits [11:2]
%define NBIO_SDMA_DB_SIZE_SHIFT         16      ; bits [20:16]
%define NBIO_SDMA_DB_RANGE_CLR          0x001f0ffc ; OFFSET[11:2] | SIZE[20:16]

; ----------------------------------------------------------------------------
; Navi 23 BAR2 64-bit doorbell indices (dword units; BAR2 byte = idx * 4)
; Matches AMDGPU_NAVI10_DOORBELL_ASSIGNMENT * 2 (64-bit QWORD slots)
; ----------------------------------------------------------------------------
%define NV23_DB_KIQ_IDX                 0x000   ; qword 0x000, byte 0x000
%define NV23_DB_MEC_RING0_IDX           0x006   ; qword 0x003, byte 0x018
%define NV23_DB_USERQ_END_IDX           0x114   ; qword 0x08a, byte 0x450
%define NV23_DB_SDMA0_IDX               0x200   ; qword 0x100, byte 0x800
%define NV23_DB_SDMA_RANGE_SZ           20      ; 10 qwords = 20 dwords

; ----------------------------------------------------------------------------
; SDMA v5.2 engine 0 registers (GC/SDMA0 base[0] = 0x1260)
; ----------------------------------------------------------------------------
%define GC_SDMA0_CNTL_OFF               0x001c
%define SDMA0_CNTL_UTC_L1_EN            (1 << 1)
%define SDMA0_CNTL_MIDCMD_PREEMPT_EN    (1 << 5)
%define GC_SDMA0_SEM_WAIT_TIMER_OFF     0x0021
%define GC_SDMA0_F32_CNTL_OFF           0x002a
%define SDMA0_F32_CNTL_HALT             (1 << 0)
%define GC_SDMA0_UTCL1_CNTL_OFF         0x003c
%define SDMA0_UTCL1_REDO_DELAY_SHIFT    1
%define SDMA0_UTCL1_RESP_MODE_SHIFT     9
%define SDMA0_UTCL1_CNTL_CLR            0x00000e3e ; RESP_MODE[11:9] | REDO_DELAY[5:1]
%define SDMA0_UTCL1_CNTL_SET            ((3 << SDMA0_UTCL1_RESP_MODE_SHIFT) | (9 << SDMA0_UTCL1_REDO_DELAY_SHIFT))
%define GC_SDMA0_UTCL1_PAGE_OFF         0x0048
%define SDMA0_UTCL1_PAGE_LLC_NOALLOC    (1 << 24)
%define SDMA0_UTCL1_PAGE_CLR            0xff00f000 ; RD/WR_L2_POLICY[15:12] | [31:24] (Linux &= 0xff0fff)
%define GC_SDMA0_GFX_RB_CNTL_OFF        0x0080
%define SDMA0_RB_ENABLE                 (1 << 0)
%define SDMA0_RB_SIZE_SHIFT             1
%define SDMA0_RB_RPTR_WB_ENABLE         (1 << 12)
%define SDMA0_RB_CNTL_CLR               0x0000103f ; RB_ENABLE[0] | RB_SIZE[5:1] | RPTR_WB_EN[12]
%define GC_SDMA0_GFX_RB_BASE_OFF        0x0081
%define GC_SDMA0_GFX_RB_BASE_HI_OFF     0x0082
%define GC_SDMA0_GFX_RB_RPTR_OFF        0x0083
%define GC_SDMA0_GFX_RB_RPTR_HI_OFF     0x0084
%define GC_SDMA0_GFX_RB_WPTR_OFF        0x0085
%define GC_SDMA0_GFX_RB_WPTR_HI_OFF     0x0086
%define GC_SDMA0_GFX_WPTR_POLL_CNTL_OFF 0x0087
%define SDMA0_WPTR_POLL_F32_EN          (1 << 2)
%define GC_SDMA0_GFX_RPTR_ADDR_HI_OFF   0x0088
%define GC_SDMA0_GFX_RPTR_ADDR_LO_OFF   0x0089
%define GC_SDMA0_GFX_IB_CNTL_OFF        0x008a
%define SDMA0_IB_ENABLE                 (1 << 0)
%define GC_SDMA0_GFX_DOORBELL_OFF       0x0092
%define SDMA0_DOORBELL_ENABLE           (1 << 28)
%define GC_SDMA0_GFX_DB_OFFSET_OFF      0x00ab
%define SDMA0_DB_OFFSET_SHIFT           2
%define SDMA0_DB_OFFSET_CLR             0x003ffffc ; OFFSET[21:2]
%define GC_SDMA0_GFX_WPTR_POLL_HI_OFF   0x00b2
%define GC_SDMA0_GFX_WPTR_POLL_LO_OFF   0x00b3
%define GC_SDMA0_GFX_MINOR_PTR_UPD_OFF  0x00b5

; SDMA v5.2 packet headers
%define SDMA_OP_NOP                     0
%define SDMA_OP_COPY                    1
%define SDMA_OP_FENCE                   5
%define SDMA_SUBOP_COPY_LINEAR          0
%define SDMA_PKT_COPY_LINEAR_HDR        0x00000001
%define SDMA_PKT_FENCE_UC_HDR           0x00030005  ; OP=5 | MTYPE(3=UC)<<16
%define SDMA_COPY_LINEAR_MAX_BYTES      0x003fffff  ; 22-bit count = bytes-1

; ----------------------------------------------------------------------------
; GFX10.3 MEC / HQD registers (GC base[0] = 0x1260)
; ----------------------------------------------------------------------------
%define GC_GRBM_GFX_CNTL_OFF            0x0dc2
%define GRBM_GFX_CNTL_ME_SHIFT          2
%define GRBM_GFX_CNTL_VMID_SHIFT        4

%define GC_CP_MEC_CNTL_OFF              0x0f55
%define CP_MEC_CNTL_ME2_HALT            (1 << 28)
%define CP_MEC_CNTL_ME1_HALT            (1 << 30)

; Compute VMID 0 SH_MEM configuration (gfx_v10_0_init_compute_vmid, gc_10_3_0_offset.h)
%define GC_SH_MEM_BASES_OFF             0x10aa  ; BASE_IDX 0
%define GC_SH_MEM_CONFIG_OFF            0x10ad  ; BASE_IDX 0
%define DEFAULT_SH_MEM_BASES            0x60006000 ; PRIVATE_BASE(0x6000) | SHARED_BASE(0x6000<<16)
%define DEFAULT_SH_MEM_CONFIG           0x0000c00c ; ADDR_MODE_64(0) | ALIGN_UNALIGNED(3<<2) | INST_PREFETCH(3<<14)

%define GC_CP_MEC_DB_RANGE_LO_OFF       0x1dfc
%define GC_CP_MEC_DB_RANGE_HI_OFF       0x1dfd
%define GC_CP_PQ_WPTR_POLL_CNTL_OFF     0x1e23
%define GC_CP_PQ_STATUS_OFF             0x1e58
%define CP_PQ_STATUS_DB_ENABLE          (1 << 1)

%define GC_CP_MQD_BASE_ADDR_OFF         0x1fa9
%define GC_CP_MQD_BASE_ADDR_HI_OFF      0x1faa
%define GC_CP_HQD_ACTIVE_OFF            0x1fab
%define GC_CP_HQD_VMID_OFF              0x1fac
%define GC_CP_HQD_PERSISTENT_STATE_OFF  0x1fad
%define CP_HQD_PRELOAD_SIZE_VAL         (0x53 << 8)
%define GC_CP_HQD_PQ_BASE_OFF           0x1fb1
%define GC_CP_HQD_PQ_BASE_HI_OFF        0x1fb2
%define GC_CP_HQD_PQ_RPTR_OFF           0x1fb3
%define GC_CP_HQD_PQ_RPTR_ADDR_OFF      0x1fb4
%define GC_CP_HQD_PQ_RPTR_ADDR_HI_OFF   0x1fb5
%define GC_CP_HQD_PQ_WPTR_POLL_OFF      0x1fb6
%define GC_CP_HQD_PQ_WPTR_POLL_HI_OFF   0x1fb7
%define GC_CP_HQD_PQ_DB_CTRL_OFF        0x1fb8
%define CP_HQD_DB_OFFSET_SHIFT          2
%define CP_HQD_DB_ENABLE                (1 << 30)
%define GC_CP_HQD_PQ_CONTROL_OFF        0x1fba
%define CP_HQD_PQ_RPTR_BLK_SHIFT        8
%define CP_HQD_PQ_UNORD_DISPATCH        (1 << 28)
%define CP_HQD_PQ_PRIV_STATE            (1 << 30)
%define CP_HQD_PQ_KMD_QUEUE             (1 << 31)
%define GC_CP_HQD_DEQUEUE_REQ_OFF       0x1fc1
%define GC_CP_MQD_CONTROL_OFF           0x1fcb
%define GC_CP_HQD_EOP_BASE_OFF          0x1fce
%define GC_CP_HQD_EOP_BASE_HI_OFF       0x1fcf
%define GC_CP_HQD_EOP_CONTROL_OFF       0x1fd0
%define GC_CP_HQD_PQ_WPTR_LO_OFF        0x1fdf
%define GC_CP_HQD_PQ_WPTR_HI_OFF        0x1fe0

; ----------------------------------------------------------------------------
; GFX10.3 Compute SH registers (GC base[0] = 0x1260; SET_SH_REG base = 0x2c00)
; ----------------------------------------------------------------------------
%define GC_DEFAULT_BASE0                0x1260
%define PM4_SH_REG_BASE                 0x2c00
%define GC_COMPUTE_START_X_OFF          0x1ba4
%define GC_COMPUTE_PGM_LO_OFF           0x1bac
%define GC_COMPUTE_PGM_RSRC1_OFF        0x1bb2
%define GC_COMPUTE_RESOURCE_LIMITS_OFF  0x1bb5
%define GC_COMPUTE_PGM_RSRC3_OFF        0x1bc8
%define GC_COMPUTE_USER_DATA_0_OFF      0x1be0

; Wave32 dispatch initiator: CS_W32_EN(1<<15) | FORCE_START_AT_000(1<<2) | EN(1)
%define COMPUTE_INITIATOR_WAVE32        0x00008005
%define COMPUTE_RSRC2_LDS_SHIFT         15

; ----------------------------------------------------------------------------
; PM4 Type-3 Compute Packets (nvd.h, SHADER_TYPE = 1 compute at bit 1)
; ----------------------------------------------------------------------------
%define PM4_OP_DISPATCH_DIRECT          0x15
%define PM4_OP_INDIRECT_BUFFER          0x3f
%define PM4_OP_RELEASE_MEM              0x49
%define PM4_OP_ACQUIRE_MEM              0x58
%define PM4_OP_SET_SH_REG               0x76

%define PM4_PKT3(op, cnt)               (0xC0000000 | (((cnt) & 0x3fff) << 16) | (((op) & 0xff) << 8))
%define PM4_PKT3_COMPUTE(op, cnt)       (0xC0000002 | (((cnt) & 0x3fff) << 16) | (((op) & 0xff) << 8))
%define PM4_IB_VALID                    (1 << 23)
%define PM4_IB_VMID_SHIFT               24

; GFX10.3 ACQUIRE_MEM GCR_CNTL: GL2_INV|GL2_WB|GLM_INV|GLM_WB|GL1_INV|GLV_INV|GLK_INV|GLI_INV
%define PM4_GCR_CNTL_FULL_FLUSH         ((1<<15)|(1<<14)|(1<<9)|(1<<8)|(1<<7)|(1<<5)|(1<<4)|(1<<0))

; GFX10.3 RELEASE_MEM DW1: CACHE_POLICY(3)|GCR_SEQ|GCR_GL2_WB|GCR_GLM_INV|GCR_GLM_WB|EVENT_INDEX(5)|CS_FLUSH_TS(0x14)
%define PM4_RELMEM_DW1_CS_FLUSH         ((3<<25)|(1<<22)|(1<<21)|(1<<13)|(1<<12)|(5<<8)|0x14)
; GFX10.3 RELEASE_MEM DW2: DATA_SEL(2 = 64-bit immediate) | INT_SEL(0)
%define PM4_RELMEM_DW2_DATA64           (2 << 29)

; ----------------------------------------------------------------------------
; struct v10_compute_mqd byte offsets (512 dwords = 2048 bytes, v10_structs.h)
; ----------------------------------------------------------------------------
%define MQD_SIZE_BYTES                  2048
%define MQD_HEADER_MAGIC                0xc0310800
%define MQD_OFF_HEADER                  0x000
%define MQD_OFF_PIPELINESTAT_EN         0x02c
%define MQD_OFF_STATIC_SE0              0x05c
%define MQD_OFF_STATIC_SE1              0x060
%define MQD_OFF_STATIC_SE2              0x068
%define MQD_OFF_STATIC_SE3              0x06c
%define MQD_OFF_MISC_RESERVED           0x080
%define MQD_OFF_CP_MQD_BASE_LO          0x200
%define MQD_OFF_CP_MQD_BASE_HI          0x204
%define MQD_OFF_CP_HQD_ACTIVE           0x208
%define MQD_OFF_CP_HQD_VMID             0x20c
%define MQD_OFF_CP_HQD_PERSISTENT       0x210
%define MQD_OFF_CP_HQD_PQ_BASE_LO       0x220
%define MQD_OFF_CP_HQD_PQ_BASE_HI       0x224
%define MQD_OFF_CP_HQD_PQ_RPTR          0x228
%define MQD_OFF_CP_HQD_RPTR_ADDR_LO     0x22c
%define MQD_OFF_CP_HQD_RPTR_ADDR_HI     0x230
%define MQD_OFF_CP_HQD_WPTR_POLL_LO     0x234
%define MQD_OFF_CP_HQD_WPTR_POLL_HI     0x238
%define MQD_OFF_CP_HQD_DB_CTRL          0x23c
%define MQD_OFF_CP_HQD_PQ_CTRL          0x244
%define MQD_OFF_CP_MQD_CTRL             0x288
%define MQD_OFF_CP_HQD_EOP_BASE_LO      0x294
%define MQD_OFF_CP_HQD_EOP_BASE_HI      0x298
%define MQD_OFF_CP_HQD_EOP_CTRL         0x29c
%define MQD_OFF_CP_HQD_PQ_WPTR_LO       0x2d8
%define MQD_OFF_CP_HQD_PQ_WPTR_HI       0x2dc

%endif
