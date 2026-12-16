; ============================================================================
; drivers/amd_rdna3/rdna3_regs.inc - gfx1100 register layer
;
; HOW A gfx1100 REGISTER IS ADDRESSED
; -----------------------------------
; Linux addresses every SOC15 register with SOC15_REG_OFFSET(ip, inst, reg):
;
;     dword_offset = ip_base[ip][reg_BASE_IDX] + reg_index        (dwords)
;     byte_offset  = dword_offset * 4
;
; (drivers/gpu/drm/amd/amdgpu/soc15_common.h:34).  reg_index and reg_BASE_IDX
; both come straight out of the asic_reg header; ip_base[] comes from the IP
; discovery table and is what selects *which* address block a BASE_IDX means.
;
; The "base address:" comment that sits under each "// addressBlock:" line in
; those headers is a BYTE address used only by AMD's own tooling.  Adding it to
; reg_index and then multiplying by 4 double-counts the block base and inflates
; every offset, which is exactly what the first revision of this file did.  The
; constants below therefore store the *pair* (index, BASE_IDX) plus the IP slot
; and let rdna3_access.inc resolve the byte address at run time, so the driver
; stays correct even when a SKU reports different ip_base values.
;
; ip_base values used as the fallback (validated against navi10_ip_offset.h and
; against amdgpu_discovery.c's hardcoded "consistent across all the SOCs" early
; register constants, which are already full SOC15 dword offsets):
;
;   GC     SEG0 0x1260  SEG1 0xA000     gc_11_0_0_offset.h
;   MMHUB  SEG0 0x1A000                 mmhub_3_0_0_offset.h  (mmhub_v3_0)
;   NBIO   SEG0 0x0     SEG1 0x14  SEG2 0xD20
;                                        nbio_7_7_0_offset.h  (Navi 31 reports
;                                        IP_VERSION(7,7,0); nbio_v4_3 is Navi 21)
;
; Cross-checks: GCVM_CONTEXT0_CNTL (0x1688, SEG0) -> (0x1260+0x1688)*4 = 0xA3A0,
; CP_MEC_CNTL (0x802, SEG1) -> (0xA000+0x802)*4 = 0x2A008, and
; RCC_CONFIG_MEMSIZE (0xC3, SEG2) -> (0xD20+0xC3)*4 = 0x378C, whose dword index
; 0xDE3 is exactly amdgpu_discovery.c's hardcoded mmRCC_CONFIG_MEMSIZE.
;
; ACCESS PATH
; -----------
; amdgpu_device_rreg()/wreg() use the resolved byte offset directly when
; "byte < rmmio_size" (rmmio = PCI BAR5), and otherwise go through the RSMU
; style PCIE_INDEX2 / PCIE_DATA2 pair, writing the BYTE address to
; BAR5+0x38 and reading the value at BAR5+0x3C (amdgpu_reg_access.c:365-390,
; :590-606; nbio_v7_7_get_pcie_index/data_offset).  See rdna3_access.inc.
;
; Nothing in this file is guessed.  Every index, BASE_IDX, field shift and PTE
; bit below was read out of the shipped gfx1100 headers or the amdgpu code that
; programs it.
; ============================================================================

; --- IP slots used by this driver (index into the ip_base table) ------------
IP_GC                           equ 0
IP_MMHUB                        equ 1
IP_NBIO                         equ 2
IP_SEG_COUNT                    equ 8       ; ip_base table stride per IP slot

; --- Fallback ip_base values, in DWORDS (rdna3_probe seeds rd_ip_base with
;     these and then overwrites them from the IP discovery table if present) --
IPBASE_GC_SEG0                  equ 0x1260
IPBASE_GC_SEG1                  equ 0xA000
IPBASE_MMHUB_SEG0               equ 0x1A000
IPBASE_NBIO_SEG0                equ 0x0
IPBASE_NBIO_SEG1                equ 0x14
IPBASE_NBIO_SEG2                equ 0xD20

; --- Indirect access window inside BAR5 (nbio_v7_7 PCIE_INDEX2 / PCIE_DATA2) -
RSMU_PCIE_INDEX_BYTE            equ 0x38    ; (0 + 0x0000e) * 4
RSMU_PCIE_DATA_BYTE             equ 0x3C    ; (0 + 0x0000f) * 4

; ----------------------------------------------------------------------------
; Register table.  For each register:
;   R_<name>_I  dword index within its address block   (reg<name>)
;   R_<name>_B  BASE_IDX, the ip_base[] slot selector  (reg<name>_BASE_IDX)
;   R_<name>_P  IP slot
; ----------------------------------------------------------------------------
; ---- IP_GC   (gc_11_0_0_offset.h) ----
R_GRBM_STATUS_I equ 0x00da4 ; BASE_IDX 0
R_GRBM_STATUS_B equ 0
R_GRBM_STATUS_P equ IP_GC
R_GRBM_GFX_CNTL_I equ 0x00900 ; BASE_IDX 1
R_GRBM_GFX_CNTL_B equ 1
R_GRBM_GFX_CNTL_P equ IP_GC
R_CP_MEC_CNTL_I equ 0x00802 ; BASE_IDX 1
R_CP_MEC_CNTL_B equ 1
R_CP_MEC_CNTL_P equ IP_GC
R_CP_MEC_RS64_CNTL_I equ 0x02904 ; BASE_IDX 1
R_CP_MEC_RS64_CNTL_B equ 1
R_CP_MEC_RS64_CNTL_P equ IP_GC
R_CP_MEC_DOORBELL_RANGE_LOWER_I equ 0x01dfc ; BASE_IDX 0
R_CP_MEC_DOORBELL_RANGE_LOWER_B equ 0
R_CP_MEC_DOORBELL_RANGE_LOWER_P equ IP_GC
R_CP_MEC_DOORBELL_RANGE_UPPER_I equ 0x01dfd ; BASE_IDX 0
R_CP_MEC_DOORBELL_RANGE_UPPER_B equ 0
R_CP_MEC_DOORBELL_RANGE_UPPER_P equ IP_GC
R_CP_PQ_STATUS_I equ 0x01e58 ; BASE_IDX 0
R_CP_PQ_STATUS_B equ 0
R_CP_PQ_STATUS_P equ IP_GC
R_CP_PQ_WPTR_POLL_CNTL_I equ 0x01e23 ; BASE_IDX 0
R_CP_PQ_WPTR_POLL_CNTL_B equ 0
R_CP_PQ_WPTR_POLL_CNTL_P equ IP_GC
R_CP_PQ_WPTR_POLL_CNTL1_I equ 0x01e24 ; BASE_IDX 0
R_CP_PQ_WPTR_POLL_CNTL1_B equ 0
R_CP_PQ_WPTR_POLL_CNTL1_P equ IP_GC
R_CP_HQD_ACTIVE_I equ 0x01fab ; BASE_IDX 0
R_CP_HQD_ACTIVE_B equ 0
R_CP_HQD_ACTIVE_P equ IP_GC
R_CP_HQD_VMID_I equ 0x01fac ; BASE_IDX 0
R_CP_HQD_VMID_B equ 0
R_CP_HQD_VMID_P equ IP_GC
R_CP_HQD_PIPE_PRIORITY_I equ 0x01fae ; BASE_IDX 0
R_CP_HQD_PIPE_PRIORITY_B equ 0
R_CP_HQD_PIPE_PRIORITY_P equ IP_GC
R_CP_HQD_QUEUE_PRIORITY_I equ 0x01faf ; BASE_IDX 0
R_CP_HQD_QUEUE_PRIORITY_B equ 0
R_CP_HQD_QUEUE_PRIORITY_P equ IP_GC
R_CP_HQD_QUANTUM_I equ 0x01fb0 ; BASE_IDX 0
R_CP_HQD_QUANTUM_B equ 0
R_CP_HQD_QUANTUM_P equ IP_GC
R_CP_HQD_PQ_BASE_I equ 0x01fb1 ; BASE_IDX 0
R_CP_HQD_PQ_BASE_B equ 0
R_CP_HQD_PQ_BASE_P equ IP_GC
R_CP_HQD_PQ_BASE_HI_I equ 0x01fb2 ; BASE_IDX 0
R_CP_HQD_PQ_BASE_HI_B equ 0
R_CP_HQD_PQ_BASE_HI_P equ IP_GC
R_CP_HQD_PQ_RPTR_I equ 0x01fb3 ; BASE_IDX 0
R_CP_HQD_PQ_RPTR_B equ 0
R_CP_HQD_PQ_RPTR_P equ IP_GC
R_CP_HQD_PQ_RPTR_REPORT_ADDR_I equ 0x01fb4 ; BASE_IDX 0
R_CP_HQD_PQ_RPTR_REPORT_ADDR_B equ 0
R_CP_HQD_PQ_RPTR_REPORT_ADDR_P equ IP_GC
R_CP_HQD_PQ_RPTR_REPORT_ADDR_HI_I equ 0x01fb5 ; BASE_IDX 0
R_CP_HQD_PQ_RPTR_REPORT_ADDR_HI_B equ 0
R_CP_HQD_PQ_RPTR_REPORT_ADDR_HI_P equ IP_GC
R_CP_HQD_PQ_WPTR_POLL_ADDR_I equ 0x01fb6 ; BASE_IDX 0
R_CP_HQD_PQ_WPTR_POLL_ADDR_B equ 0
R_CP_HQD_PQ_WPTR_POLL_ADDR_P equ IP_GC
R_CP_HQD_PQ_WPTR_POLL_ADDR_HI_I equ 0x01fb7 ; BASE_IDX 0
R_CP_HQD_PQ_WPTR_POLL_ADDR_HI_B equ 0
R_CP_HQD_PQ_WPTR_POLL_ADDR_HI_P equ IP_GC
R_CP_HQD_PQ_DOORBELL_CONTROL_I equ 0x01fb8 ; BASE_IDX 0
R_CP_HQD_PQ_DOORBELL_CONTROL_B equ 0
R_CP_HQD_PQ_DOORBELL_CONTROL_P equ IP_GC
R_CP_HQD_PQ_CONTROL_I equ 0x01fba ; BASE_IDX 0
R_CP_HQD_PQ_CONTROL_B equ 0
R_CP_HQD_PQ_CONTROL_P equ IP_GC
R_CP_HQD_IB_CONTROL_I equ 0x01fbe ; BASE_IDX 0
R_CP_HQD_IB_CONTROL_B equ 0
R_CP_HQD_IB_CONTROL_P equ IP_GC
R_CP_HQD_PERSISTENT_STATE_I equ 0x01fad ; BASE_IDX 0
R_CP_HQD_PERSISTENT_STATE_B equ 0
R_CP_HQD_PERSISTENT_STATE_P equ IP_GC
R_CP_HQD_DEQUEUE_REQUEST_I equ 0x01fc1 ; BASE_IDX 0
R_CP_HQD_DEQUEUE_REQUEST_B equ 0
R_CP_HQD_DEQUEUE_REQUEST_P equ IP_GC
R_CP_HQD_EOP_BASE_ADDR_I equ 0x01fce ; BASE_IDX 0
R_CP_HQD_EOP_BASE_ADDR_B equ 0
R_CP_HQD_EOP_BASE_ADDR_P equ IP_GC
R_CP_HQD_EOP_BASE_ADDR_HI_I equ 0x01fcf ; BASE_IDX 0
R_CP_HQD_EOP_BASE_ADDR_HI_B equ 0
R_CP_HQD_EOP_BASE_ADDR_HI_P equ IP_GC
R_CP_HQD_EOP_CONTROL_I equ 0x01fd0 ; BASE_IDX 0
R_CP_HQD_EOP_CONTROL_B equ 0
R_CP_HQD_EOP_CONTROL_P equ IP_GC
R_CP_HQD_EOP_RPTR_I equ 0x01fd1 ; BASE_IDX 0
R_CP_HQD_EOP_RPTR_B equ 0
R_CP_HQD_EOP_RPTR_P equ IP_GC
R_CP_HQD_EOP_WPTR_I equ 0x01fd2 ; BASE_IDX 0
R_CP_HQD_EOP_WPTR_B equ 0
R_CP_HQD_EOP_WPTR_P equ IP_GC
R_CP_HQD_PQ_WPTR_LO_I equ 0x01fdf ; BASE_IDX 0
R_CP_HQD_PQ_WPTR_LO_B equ 0
R_CP_HQD_PQ_WPTR_LO_P equ IP_GC
R_CP_HQD_PQ_WPTR_HI_I equ 0x01fe0 ; BASE_IDX 0
R_CP_HQD_PQ_WPTR_HI_B equ 0
R_CP_HQD_PQ_WPTR_HI_P equ IP_GC
R_CP_HQD_HQ_STATUS0_I equ 0x01fc9 ; BASE_IDX 0
R_CP_HQD_HQ_STATUS0_B equ 0
R_CP_HQD_HQ_STATUS0_P equ IP_GC
R_CP_HQD_HQ_STATUS1_I equ 0x01fcc ; BASE_IDX 0
R_CP_HQD_HQ_STATUS1_B equ 0
R_CP_HQD_HQ_STATUS1_P equ IP_GC
R_CP_HQD_AQL_CONTROL_I equ 0x01fde ; BASE_IDX 0
R_CP_HQD_AQL_CONTROL_B equ 0
R_CP_HQD_AQL_CONTROL_P equ IP_GC
R_CP_MQD_BASE_ADDR_I equ 0x01fa9 ; BASE_IDX 0
R_CP_MQD_BASE_ADDR_B equ 0
R_CP_MQD_BASE_ADDR_P equ IP_GC
R_CP_MQD_BASE_ADDR_HI_I equ 0x01faa ; BASE_IDX 0
R_CP_MQD_BASE_ADDR_HI_B equ 0
R_CP_MQD_BASE_ADDR_HI_P equ IP_GC
R_CP_MQD_CONTROL_I equ 0x01fcb ; BASE_IDX 0
R_CP_MQD_CONTROL_B equ 0
R_CP_MQD_CONTROL_P equ IP_GC
R_RLC_CP_SCHEDULERS_I equ 0x0098a ; BASE_IDX 1
R_RLC_CP_SCHEDULERS_B equ 1
R_RLC_CP_SCHEDULERS_P equ IP_GC
R_SH_MEM_BASES_I equ 0x009e3 ; BASE_IDX 1
R_SH_MEM_BASES_B equ 1
R_SH_MEM_BASES_P equ IP_GC
R_SH_MEM_CONFIG_I equ 0x009e4 ; BASE_IDX 1
R_SH_MEM_CONFIG_B equ 1
R_SH_MEM_CONFIG_P equ IP_GC
R_COMPUTE_STATIC_THREAD_MGMT_SE0_I equ 0x01bb6 ; BASE_IDX 0
R_COMPUTE_STATIC_THREAD_MGMT_SE0_B equ 0
R_COMPUTE_STATIC_THREAD_MGMT_SE0_P equ IP_GC
R_COMPUTE_STATIC_THREAD_MGMT_SE1_I equ 0x01bb7 ; BASE_IDX 0
R_COMPUTE_STATIC_THREAD_MGMT_SE1_B equ 0
R_COMPUTE_STATIC_THREAD_MGMT_SE1_P equ IP_GC
R_COMPUTE_STATIC_THREAD_MGMT_SE2_I equ 0x01bb9 ; BASE_IDX 0
R_COMPUTE_STATIC_THREAD_MGMT_SE2_B equ 0
R_COMPUTE_STATIC_THREAD_MGMT_SE2_P equ IP_GC
R_COMPUTE_STATIC_THREAD_MGMT_SE3_I equ 0x01bba ; BASE_IDX 0
R_COMPUTE_STATIC_THREAD_MGMT_SE3_B equ 0
R_COMPUTE_STATIC_THREAD_MGMT_SE3_P equ IP_GC
R_COMPUTE_TMPRING_SIZE_I equ 0x01bb8 ; BASE_IDX 0
R_COMPUTE_TMPRING_SIZE_B equ 0
R_COMPUTE_TMPRING_SIZE_P equ IP_GC
R_GFX_IMU_C2PMSG_35_I equ 0x04023 ; BASE_IDX 1
R_GFX_IMU_C2PMSG_35_B equ 1
R_GFX_IMU_C2PMSG_35_P equ IP_GC
R_GFX_IMU_C2PMSG_36_I equ 0x04024 ; BASE_IDX 1
R_GFX_IMU_C2PMSG_36_B equ 1
R_GFX_IMU_C2PMSG_36_P equ IP_GC
R_GFX_IMU_C2PMSG_37_I equ 0x04025 ; BASE_IDX 1
R_GFX_IMU_C2PMSG_37_B equ 1
R_GFX_IMU_C2PMSG_37_P equ IP_GC
R_GFX_IMU_C2PMSG_38_I equ 0x04026 ; BASE_IDX 1
R_GFX_IMU_C2PMSG_38_B equ 1
R_GFX_IMU_C2PMSG_38_P equ IP_GC
R_GFX_IMU_C2PMSG_39_I equ 0x04027 ; BASE_IDX 1
R_GFX_IMU_C2PMSG_39_B equ 1
R_GFX_IMU_C2PMSG_39_P equ IP_GC
R_GFX_IMU_TELEMETRY_TEMPERATURE_I equ 0x04062 ; BASE_IDX 1
R_GFX_IMU_TELEMETRY_TEMPERATURE_B equ 1
R_GFX_IMU_TELEMETRY_TEMPERATURE_P equ IP_GC
R_GCVM_CONTEXT0_CNTL_I equ 0x01688 ; BASE_IDX 0
R_GCVM_CONTEXT0_CNTL_B equ 0
R_GCVM_CONTEXT0_CNTL_P equ IP_GC
R_GCVM_CONTEXT1_CNTL_I equ 0x01689 ; BASE_IDX 0
R_GCVM_CONTEXT1_CNTL_B equ 0
R_GCVM_CONTEXT1_CNTL_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_I equ 0x016f3 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_I equ 0x016f4 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32_I equ 0x01713 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32_I equ 0x01714 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32_I equ 0x01733 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32_I equ 0x01734 ; BASE_IDX 0
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32_B equ 0
R_GCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_I equ 0x016f5 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_I equ 0x016f6 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_I equ 0x01715 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_I equ 0x01716 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_I equ 0x01735 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_P equ IP_GC
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_I equ 0x01736 ; BASE_IDX 0
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_B equ 0
R_GCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_P equ IP_GC
R_GCVM_L2_CNTL_I equ 0x015bc ; BASE_IDX 0
R_GCVM_L2_CNTL_B equ 0
R_GCVM_L2_CNTL_P equ IP_GC
R_GCVM_L2_CNTL2_I equ 0x015bd ; BASE_IDX 0
R_GCVM_L2_CNTL2_B equ 0
R_GCVM_L2_CNTL2_P equ IP_GC
R_GCVM_L2_CNTL3_I equ 0x015be ; BASE_IDX 0
R_GCVM_L2_CNTL3_B equ 0
R_GCVM_L2_CNTL3_P equ IP_GC
R_GCVM_L2_CNTL4_I equ 0x015d4 ; BASE_IDX 0
R_GCVM_L2_CNTL4_B equ 0
R_GCVM_L2_CNTL4_P equ IP_GC
R_GCVM_L2_CNTL5_I equ 0x015da ; BASE_IDX 0
R_GCVM_L2_CNTL5_B equ 0
R_GCVM_L2_CNTL5_P equ IP_GC
R_GCVM_L2_PROTECTION_FAULT_CNTL_I equ 0x015c4 ; BASE_IDX 0
R_GCVM_L2_PROTECTION_FAULT_CNTL_B equ 0
R_GCVM_L2_PROTECTION_FAULT_CNTL_P equ IP_GC
R_GCVM_L2_PROTECTION_FAULT_CNTL2_I equ 0x015c5 ; BASE_IDX 0
R_GCVM_L2_PROTECTION_FAULT_CNTL2_B equ 0
R_GCVM_L2_PROTECTION_FAULT_CNTL2_P equ IP_GC
R_GCVM_L2_PROTECTION_FAULT_STATUS_I equ 0x015c8 ; BASE_IDX 0
R_GCVM_L2_PROTECTION_FAULT_STATUS_B equ 0
R_GCVM_L2_PROTECTION_FAULT_STATUS_P equ IP_GC
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_I equ 0x015cb ; BASE_IDX 0
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_B equ 0
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_P equ IP_GC
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_I equ 0x015cc ; BASE_IDX 0
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_B equ 0
R_GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_P equ IP_GC
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32_I equ 0x015ce ; BASE_IDX 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32_B equ 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32_P equ IP_GC
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32_I equ 0x015cf ; BASE_IDX 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32_B equ 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32_P equ IP_GC
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32_I equ 0x015d0 ; BASE_IDX 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32_B equ 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32_P equ IP_GC
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32_I equ 0x015d1 ; BASE_IDX 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32_B equ 0
R_GCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32_P equ IP_GC
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32_I equ 0x015d2 ; BASE_IDX 0
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32_B equ 0
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32_P equ IP_GC
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32_I equ 0x015d3 ; BASE_IDX 0
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32_B equ 0
R_GCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32_P equ IP_GC
R_GCVM_INVALIDATE_ENG0_SEM_I equ 0x01699 ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG0_SEM_B equ 0
R_GCVM_INVALIDATE_ENG0_SEM_P equ IP_GC
R_GCVM_INVALIDATE_ENG0_REQ_I equ 0x016ab ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG0_REQ_B equ 0
R_GCVM_INVALIDATE_ENG0_REQ_P equ IP_GC
R_GCVM_INVALIDATE_ENG0_ACK_I equ 0x016bd ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG0_ACK_B equ 0
R_GCVM_INVALIDATE_ENG0_ACK_P equ IP_GC
R_GCVM_INVALIDATE_ENG1_REQ_I equ 0x016ac ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG1_REQ_B equ 0
R_GCVM_INVALIDATE_ENG1_REQ_P equ IP_GC
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_I equ 0x016cf ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_B equ 0
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_P equ IP_GC
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_I equ 0x016d0 ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_B equ 0
R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32_P equ IP_GC
R_GCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32_I equ 0x016d1 ; BASE_IDX 0
R_GCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32_B equ 0
R_GCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32_P equ IP_GC
R_GCMC_VM_AGP_TOP_I equ 0x0167a ; BASE_IDX 0
R_GCMC_VM_AGP_TOP_B equ 0
R_GCMC_VM_AGP_TOP_P equ IP_GC
R_GCMC_VM_AGP_BOT_I equ 0x0167b ; BASE_IDX 0
R_GCMC_VM_AGP_BOT_B equ 0
R_GCMC_VM_AGP_BOT_P equ IP_GC
R_GCMC_VM_AGP_BASE_I equ 0x0167c ; BASE_IDX 0
R_GCMC_VM_AGP_BASE_B equ 0
R_GCMC_VM_AGP_BASE_P equ IP_GC
R_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR_I equ 0x0167d ; BASE_IDX 0
R_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR_B equ 0
R_GCMC_VM_SYSTEM_APERTURE_LOW_ADDR_P equ IP_GC
R_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR_I equ 0x0167e ; BASE_IDX 0
R_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR_B equ 0
R_GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR_P equ IP_GC
R_GCMC_VM_MX_L1_TLB_CNTL_I equ 0x0167f ; BASE_IDX 0
R_GCMC_VM_MX_L1_TLB_CNTL_B equ 0
R_GCMC_VM_MX_L1_TLB_CNTL_P equ IP_GC
R_GCMC_VM_FB_LOCATION_BASE_I equ 0x01678 ; BASE_IDX 0
R_GCMC_VM_FB_LOCATION_BASE_B equ 0
R_GCMC_VM_FB_LOCATION_BASE_P equ IP_GC
R_GCMC_VM_FB_OFFSET_I equ 0x015a7 ; BASE_IDX 0
R_GCMC_VM_FB_OFFSET_B equ 0
R_GCMC_VM_FB_OFFSET_P equ IP_GC
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_I equ 0x015a8 ; BASE_IDX 0
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_B equ 0
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_P equ IP_GC
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_I equ 0x015a9 ; BASE_IDX 0
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_B equ 0
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_P equ IP_GC
R_SDMA0_GB_ADDR_CONFIG_I equ 0x0001e ; BASE_IDX 0
R_SDMA0_GB_ADDR_CONFIG_B equ 0
R_SDMA0_GB_ADDR_CONFIG_P equ IP_GC

; ---- IP_MMHUB   (mmhub_3_0_0_offset.h) ----
R_MMVM_L2_CNTL_I equ 0x00700 ; BASE_IDX 0
R_MMVM_L2_CNTL_B equ 0
R_MMVM_L2_CNTL_P equ IP_MMHUB
R_MMVM_L2_CNTL2_I equ 0x00701 ; BASE_IDX 0
R_MMVM_L2_CNTL2_B equ 0
R_MMVM_L2_CNTL2_P equ IP_MMHUB
R_MMVM_L2_CNTL3_I equ 0x00702 ; BASE_IDX 0
R_MMVM_L2_CNTL3_B equ 0
R_MMVM_L2_CNTL3_P equ IP_MMHUB
R_MMVM_L2_CNTL4_I equ 0x00718 ; BASE_IDX 0
R_MMVM_L2_CNTL4_B equ 0
R_MMVM_L2_CNTL4_P equ IP_MMHUB
R_MMVM_L2_PROTECTION_FAULT_CNTL2_I equ 0x00709 ; BASE_IDX 0
R_MMVM_L2_PROTECTION_FAULT_CNTL2_B equ 0
R_MMVM_L2_PROTECTION_FAULT_CNTL2_P equ IP_MMHUB
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_I equ 0x0070f ; BASE_IDX 0
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_B equ 0
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32_P equ IP_MMHUB
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_I equ 0x00710 ; BASE_IDX 0
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_B equ 0
R_MMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32_P equ IP_MMHUB
R_MMVM_CONTEXT0_CNTL_I equ 0x00740 ; BASE_IDX 0
R_MMVM_CONTEXT0_CNTL_B equ 0
R_MMVM_CONTEXT0_CNTL_P equ IP_MMHUB
R_MMVM_CONTEXT1_CNTL_I equ 0x00741 ; BASE_IDX 0
R_MMVM_CONTEXT1_CNTL_B equ 0
R_MMVM_CONTEXT1_CNTL_P equ IP_MMHUB
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_I equ 0x007ab ; BASE_IDX 0
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_B equ 0
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_P equ IP_MMHUB
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_I equ 0x007ac ; BASE_IDX 0
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_B equ 0
R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_I equ 0x007ad ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_I equ 0x007ae ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_HI32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_I equ 0x007cd ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_I equ 0x007ce ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_I equ 0x007ed ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32_P equ IP_MMHUB
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_I equ 0x007ee ; BASE_IDX 0
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_B equ 0
R_MMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32_P equ IP_MMHUB
R_MMVM_INVALIDATE_ENG17_REQ_I equ 0x00774 ; BASE_IDX 0
R_MMVM_INVALIDATE_ENG17_REQ_B equ 0
R_MMVM_INVALIDATE_ENG17_REQ_P equ IP_MMHUB
R_MMVM_INVALIDATE_ENG17_ACK_I equ 0x00786 ; BASE_IDX 0
R_MMVM_INVALIDATE_ENG17_ACK_B equ 0
R_MMVM_INVALIDATE_ENG17_ACK_P equ IP_MMHUB
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_LO32_I equ 0x007a9 ; BASE_IDX 0
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_LO32_B equ 0
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_LO32_P equ IP_MMHUB
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_HI32_I equ 0x007aa ; BASE_IDX 0
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_HI32_B equ 0
R_MMVM_INVALIDATE_ENG17_ADDR_RANGE_HI32_P equ IP_MMHUB
R_MMMC_VM_FB_LOCATION_BASE_I equ 0x008ec ; BASE_IDX 0
R_MMMC_VM_FB_LOCATION_BASE_B equ 0
R_MMMC_VM_FB_LOCATION_BASE_P equ IP_MMHUB
R_MMMC_VM_FB_OFFSET_I equ 0x008d7 ; BASE_IDX 0
R_MMMC_VM_FB_OFFSET_B equ 0
R_MMMC_VM_FB_OFFSET_P equ IP_MMHUB
R_MMMC_VM_AGP_TOP_I equ 0x008ee ; BASE_IDX 0
R_MMMC_VM_AGP_TOP_B equ 0
R_MMMC_VM_AGP_TOP_P equ IP_MMHUB
R_MMMC_VM_AGP_BOT_I equ 0x008ef ; BASE_IDX 0
R_MMMC_VM_AGP_BOT_B equ 0
R_MMMC_VM_AGP_BOT_P equ IP_MMHUB
R_MMMC_VM_AGP_BASE_I equ 0x008f0 ; BASE_IDX 0
R_MMMC_VM_AGP_BASE_B equ 0
R_MMMC_VM_AGP_BASE_P equ IP_MMHUB
R_MMMC_VM_SYSTEM_APERTURE_LOW_ADDR_I equ 0x008f1 ; BASE_IDX 0
R_MMMC_VM_SYSTEM_APERTURE_LOW_ADDR_B equ 0
R_MMMC_VM_SYSTEM_APERTURE_LOW_ADDR_P equ IP_MMHUB
R_MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR_I equ 0x008f2 ; BASE_IDX 0
R_MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR_B equ 0
R_MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR_P equ IP_MMHUB
R_MMMC_VM_MX_L1_TLB_CNTL_I equ 0x008f3 ; BASE_IDX 0
R_MMMC_VM_MX_L1_TLB_CNTL_B equ 0
R_MMMC_VM_MX_L1_TLB_CNTL_P equ IP_MMHUB
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_I equ 0x008d8 ; BASE_IDX 0
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_B equ 0
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB_P equ IP_MMHUB
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_I equ 0x008d9 ; BASE_IDX 0
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_B equ 0
R_MMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB_P equ IP_MMHUB

; ---- IP_NBIO   (nbio_7_7_0_offset.h) ----
R_BIF_BX_PF0_MM_INDEX_I equ 0x00000 ; BASE_IDX 0
R_BIF_BX_PF0_MM_INDEX_B equ 0
R_BIF_BX_PF0_MM_INDEX_P equ IP_NBIO
R_BIF_BX_PF0_MM_DATA_I equ 0x00001 ; BASE_IDX 0
R_BIF_BX_PF0_MM_DATA_B equ 0
R_BIF_BX_PF0_MM_DATA_P equ IP_NBIO
R_BIF_BX_PF0_MM_INDEX_HI_I equ 0x00006 ; BASE_IDX 0
R_BIF_BX_PF0_MM_INDEX_HI_B equ 0
R_BIF_BX_PF0_MM_INDEX_HI_P equ IP_NBIO
R_BIF_BX0_PCIE_INDEX2_I equ 0x0000e ; BASE_IDX 0
R_BIF_BX0_PCIE_INDEX2_B equ 0
R_BIF_BX0_PCIE_INDEX2_P equ IP_NBIO
R_BIF_BX0_PCIE_DATA2_I equ 0x0000f ; BASE_IDX 0
R_BIF_BX0_PCIE_DATA2_B equ 0
R_BIF_BX0_PCIE_DATA2_P equ IP_NBIO
R_BIF_BX_PF0_RSMU_INDEX_I equ 0x00000 ; BASE_IDX 1
R_BIF_BX_PF0_RSMU_INDEX_B equ 1
R_BIF_BX_PF0_RSMU_INDEX_P equ IP_NBIO
R_BIF_BX_PF0_RSMU_DATA_I equ 0x00001 ; BASE_IDX 1
R_BIF_BX_PF0_RSMU_DATA_B equ 1
R_BIF_BX_PF0_RSMU_DATA_P equ IP_NBIO
R_BIF_BX_PF0_GPU_HDP_FLUSH_REQ_I equ 0x00106 ; BASE_IDX 2
R_BIF_BX_PF0_GPU_HDP_FLUSH_REQ_B equ 2
R_BIF_BX_PF0_GPU_HDP_FLUSH_REQ_P equ IP_NBIO
R_BIF_BX_PF0_GPU_HDP_FLUSH_DONE_I equ 0x00107 ; BASE_IDX 2
R_BIF_BX_PF0_GPU_HDP_FLUSH_DONE_B equ 2
R_BIF_BX_PF0_GPU_HDP_FLUSH_DONE_P equ IP_NBIO
R_BIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL_I equ 0x000f7 ; BASE_IDX 2
R_BIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL_B equ 2
R_BIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL_P equ IP_NBIO
R_BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL_I equ 0x0012d ; BASE_IDX 2
R_BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL_B equ 2
R_BIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL_P equ IP_NBIO
R_BIF_BX0_REMAP_HDP_REG_FLUSH_CNTL_I equ 0x0012e ; BASE_IDX 2
R_BIF_BX0_REMAP_HDP_REG_FLUSH_CNTL_B equ 2
R_BIF_BX0_REMAP_HDP_REG_FLUSH_CNTL_P equ IP_NBIO
R_BIF_BX0_BIF_FB_EN_I equ 0x00100 ; BASE_IDX 2
R_BIF_BX0_BIF_FB_EN_B equ 2
R_BIF_BX0_BIF_FB_EN_P equ IP_NBIO
R_RCC_DEV0_EPF0_0_RCC_DOORBELL_APER_EN_I equ 0x000c0 ; BASE_IDX 2
R_RCC_DEV0_EPF0_0_RCC_DOORBELL_APER_EN_B equ 2
R_RCC_DEV0_EPF0_0_RCC_DOORBELL_APER_EN_P equ IP_NBIO
R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_I equ 0x000c3 ; BASE_IDX 2
R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_B equ 2
R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE_P equ IP_NBIO

; ----------------------------------------------------------------------------
; Register-block distances, expressed the way amdgpu derives them so a header
; change moves them automatically (gfxhub_v3_0.c:489-495, mmhub_v3_0.c).
; ----------------------------------------------------------------------------
GFX_CTX_DISTANCE        equ R_GCVM_CONTEXT1_CNTL_I - R_GCVM_CONTEXT0_CNTL_I
GFX_CTX_ADDR_DISTANCE   equ R_GCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_I - \
                          R_GCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_I
GFX_ENG_ADDR_DISTANCE   equ R_GCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32_I - \
                          R_GCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32_I
MM_CTX_DISTANCE         equ R_MMVM_CONTEXT1_CNTL_I - R_MMVM_CONTEXT0_CNTL_I
MM_CTX_ADDR_DISTANCE    equ R_MMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32_I - \
                          R_MMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_I
VM_NUM_CONTEXTS         equ 16                ; CONTEXT0..15 == VMID0..15
VM_NUM_INVALIDATE_ENG   equ 18                ; gfxhub_v3_0_program_invalidation

; ----------------------------------------------------------------------------
; Field shifts from gc_11_0_0_sh_mask.h / mmhub_3_0_0_sh_mask.h /
; nbio_7_7_0_sh_mask.h.  Those headers publish __SHIFT for essentially every
; field but __MASK for only a handful, so masks are given only where the header
; actually defines one; elsewhere the value is built by shifting a known
; constant, exactly as REG_SET_FIELD() does.
; ----------------------------------------------------------------------------
; GRBM
F_GRBM_STATUS_ANY_ACTIVE        equ 0x1b      ; amdgpu_device.c GRBM polling
F_GRBM_STATUS_CP_BUSY           equ 0x1d
F_GRBM_GFX_CNTL_PIPEID          equ 0x0       ; soc21_grbm_select()
F_GRBM_GFX_CNTL_MEID            equ 0x2
F_GRBM_GFX_CNTL_VMID            equ 0x4
F_GRBM_GFX_CNTL_QUEUEID         equ 0x8

; CP / MEC
F_CP_MEC_CNTL_MEC_INVALIDATE_ICACHE equ 0x1b
F_CP_MEC_CNTL_MEC_ME2_HALT          equ 0x1c
F_CP_MEC_CNTL_MEC_ME1_HALT          equ 0x1e
F_CP_MEC_DOORBELL_RANGE_SHIFT       equ 0x2   ; mask 0x00000FFCL
F_CP_PQ_STATUS_DOORBELL_ENABLE      equ 0x1
F_CP_PQ_WPTR_POLL_CNTL_EN           equ 0x1f

; CP HQD (gfx_v11_0_compute_mqd_init / gfx_v11_0_kiq_init_register)
F_HQD_PQ_CONTROL_QUEUE_SIZE       equ 0x0     ; 2^(n+1) dwords
F_HQD_PQ_CONTROL_RPTR_CARRY       equ 0x7
F_HQD_PQ_CONTROL_RPTR_BLOCK_SIZE  equ 0x8
F_HQD_PQ_CONTROL_QUEUE_FULL_EN    equ 0xe
F_HQD_PQ_CONTROL_MIN_AVAIL_SIZE   equ 0x14
F_HQD_PQ_CONTROL_TMZ              equ 0x16
F_HQD_PQ_CONTROL_EXE_DISABLE      equ 0x17
F_HQD_PQ_CONTROL_CACHE_POLICY     equ 0x18
F_HQD_PQ_CONTROL_NO_UPDATE_RPTR   equ 0x1b
F_HQD_PQ_CONTROL_UNORD_DISPATCH   equ 0x1c
F_HQD_PQ_CONTROL_TUNNEL_DISPATCH  equ 0x1d
F_HQD_PQ_CONTROL_PRIV_STATE       equ 0x1e
F_HQD_PQ_CONTROL_KMD_QUEUE        equ 0x1f
F_HQD_PQ_CONTROL_SLOT_BASED_WPTR  equ 0x12
F_HQD_DOORBELL_MODE               equ 0x0
F_HQD_DOORBELL_BIF_DROP           equ 0x1
F_HQD_DOORBELL_OFFSET             equ 0x2     ; mask 0x0FFFFFFC
F_HQD_DOORBELL_SOURCE             equ 0x1c
F_HQD_DOORBELL_EN                 equ 0x1e
F_HQD_DOORBELL_HIT                equ 0x1f
F_HQD_EOP_CONTROL_EOP_SIZE        equ 0x0
F_HQD_PERSISTENT_STATE_PRELOAD_REQ equ 0x0
F_HQD_PERSISTENT_STATE_PRELOAD_SIZE equ 0x8
F_HQD_IB_CONTROL_MIN_IB_AVAIL     equ 0x14
F_HQD_QUANTUM_EN                  equ 0x0
F_HQD_QUANTUM_SCALE               equ 0x4
F_HQD_QUANTUM_DURATION            equ 0x8
F_MQD_CONTROL_VMID                equ 0x0
F_MQD_CONTROL_PRIV_STATE          equ 0x8

; GMC / GCVM
F_GCVM_CONTEXT_CNTL_ENABLE        equ 0x0
F_GCVM_CONTEXT_CNTL_PT_DEPTH      equ 0x1
F_GCVM_CONTEXT_CNTL_BLOCK_SIZE    equ 0x3
F_GCVM_CONTEXT_CNTL_RETRY_FAULT   equ 0x7
F_GCVM_CONTEXT1_RANGE_FAULT_EN    equ 0xa
F_GCVM_CONTEXT1_DUMMY_FAULT_EN    equ 0xc
F_GCVM_CONTEXT1_PDE0_FAULT_EN     equ 0xe
F_GCVM_CONTEXT1_VALID_FAULT_EN    equ 0x10
F_GCVM_CONTEXT1_READ_FAULT_EN     equ 0x12
F_GCVM_CONTEXT1_WRITE_FAULT_EN    equ 0x14
F_GCVM_CONTEXT1_EXEC_FAULT_EN     equ 0x16
F_GCVM_L2_CNTL_ENABLE_L2          equ 0x0
F_GCVM_L2_CNTL_L2_FRAGMENT        equ 0x1
F_GCVM_L2_CNTL_PDE0_TAG_GEN_MODE  equ 0x8
F_GCVM_L2_CNTL_DEFAULT_PAGE_OUT   equ 0xb
F_GCVM_L2_CNTL_PDE_FAULT_CLASS    equ 0x12
F_GCVM_L2_CNTL_CTX1_IDENTITY_MODE equ 0x13
F_GCVM_L2_CNTL_IDENTITY_FRAG_SIZE equ 0x15
F_GCVM_L2_CNTL2_INVAL_ALL_L1      equ 0x0
F_GCVM_L2_CNTL2_INVAL_L2          equ 0x1
F_GCVM_L2_CNTL3_BANK_SELECT       equ 0x0
F_GCVM_L2_CNTL3_BIGK_FRAG_SIZE    equ 0xf
F_GCVM_L2_CNTL4_TAP_PDE_PHYS      equ 0x6
F_GCVM_L2_CNTL4_TAP_PTE_PHYS      equ 0x7
F_GCVM_L2_CNTL5_SMALLK_FRAG_SIZE  equ 0x0
F_GCVM_FAULT_CNTL2_PTE_READ_RETRY equ 0x12
F_GCVM_FAULT_CNTL2_RETRY_INT_EN   equ 0x13
F_GCMC_L1_TLB_ENABLE              equ 0x0
F_GCMC_L1_TLB_SYS_ACCESS_MODE     equ 0x3
F_GCMC_L1_TLB_SYS_UNMAPPED        equ 0x5
F_GCMC_L1_TLB_ECO_BITS            equ 0x7
F_GCMC_L1_TLB_ADV_DRIVER_MODEL    equ 0x6
F_GCMC_L1_TLB_MTYPE               equ 0xb
F_GCMC_FB_LOCATION_BASE_SHIFT     equ 0x0     ; value is in 16 MiB units
F_GCMC_FB_OFFSET_SHIFT            equ 0x0     ; value is in 16 MiB units
F_GCVM_INVALIDATE_REQ_PER_VMID    equ 0x0     ; mask 0x0000FFFF
F_GCVM_INVALIDATE_REQ_FLUSH_TYPE  equ 0x10
F_GCVM_INVALIDATE_REQ_INVAL_L2_PTES equ 0x13
F_GCVM_INVALIDATE_REQ_INVAL_L2_PDE0 equ 0x14
F_GCVM_INVALIDATE_REQ_INVAL_L1_PTES equ 0x17
F_GCVM_INVALIDATE_REQ_CLR_FAULT_STATUS equ 0x18
F_GCVM_INVALIDATE_ACK_PER_VMID    equ 0x0
F_MMVM_INVALIDATE_REQ_PER_VMID    equ 0x0
F_MMVM_INVALIDATE_ACK_PER_VMID    equ 0x0

; Shader apertures (gfx_v11_0.c:352 DEFAULT_SH_MEM_CONFIG, :2168 BASES)
F_SH_MEM_CONFIG_ADDRESS_MODE      equ 0x0
F_SH_MEM_CONFIG_ALIGNMENT_MODE    equ 0x2
F_SH_MEM_CONFIG_INITIAL_INST_PREFETCH equ 0xe
F_SH_MEM_BASES_PRIVATE_BASE       equ 0x0
F_SH_MEM_BASES_SHARED_BASE        equ 0x10
SH_MEM_ADDRESS_MODE_64            equ 0
SH_MEM_ALIGNMENT_MODE_UNALIGNED   equ 3
MTYPE_UC                          equ 3       ; navi10_enum.h
DEFAULT_SH_MEM_CONFIG             equ (SH_MEM_ADDRESS_MODE_64 << F_SH_MEM_CONFIG_ADDRESS_MODE) | (SH_MEM_ALIGNMENT_MODE_UNALIGNED << F_SH_MEM_CONFIG_ALIGNMENT_MODE) | (3 << F_SH_MEM_CONFIG_INITIAL_INST_PREFETCH)
DEFAULT_SH_MEM_BASES              equ 0x6000  ; LDS app base 1, scratch app base 2

; NBIO
F_RCC_DOORBELL_APER_EN            equ 0x0
F_BIF_FB_EN_FB_READ               equ 0x0
F_BIF_FB_EN_FB_WRITE              equ 0x1
BIF_FB_EN_RW                      equ ((1 << F_BIF_FB_EN_FB_WRITE) | (1 << F_BIF_FB_EN_FB_READ))

; IMU telemetry
F_IMU_TELEMETRY_TEMPERATURE       equ 0x0
M_IMU_TELEMETRY_TEMPERATURE       equ 0x0000FFFF

; ----------------------------------------------------------------------------
; GPUVM page table entry bits (amdgpu_vm.h:57-98, gmc_v11_0_get_vm_pde/pte).
; ----------------------------------------------------------------------------
VM_PTE_VALID                      equ (1 << 0)
VM_PTE_SYSTEM                     equ (1 << 1)
VM_PTE_SNOOPED                    equ (1 << 2)
VM_PTE_TMZ                        equ (1 << 3)
VM_PTE_EXECUTABLE                 equ (1 << 4)
VM_PTE_READABLE                   equ (1 << 5)
VM_PTE_WRITEABLE                  equ (1 << 6)
VM_PTE_FRAG                       equ 7       ; FRAGMENT field shift, log2(pages)
VM_PTE_PRT                        equ (1 << 51)
VM_PTE_PDE_PTE                    equ (1 << 54) ; terminal 2 MiB entry
VM_PTE_TF                         equ (1 << 56)
VM_PTE_MTYPE_SHIFT                equ 57
VM_PTE_NOALLOC                    equ (1 << 58)
VM_FRAG_2MB                       equ 9       ; log2(2 MiB / 4 KiB)
MTYPE_NC                          equ 0

; 2 MiB VRAM huge page: local VRAM (SYSTEM=0), coherent, X/R/W, FRAG=9, PDE_PTE.
VM_VRAM_2MB_FLAGS                 equ (VM_PTE_PDE_PTE | (VM_FRAG_2MB << VM_PTE_FRAG) | \
                                       VM_PTE_WRITEABLE | VM_PTE_READABLE | \
                                       VM_PTE_EXECUTABLE | VM_PTE_SNOOPED | VM_PTE_VALID)
;                                    == 0x00400000000004F5
; Same thing for host RAM over PCIe (SYSTEM=1); used if a system mapping is ever
; added.  gmc_v11_0_get_vm_pde() applies mc2pa() to a non-PDE_PTE entry, so the
; PDE_PTE bit is also what keeps the raw physical address in the entry.
VM_SYS_2MB_FLAGS                  equ (VM_VRAM_2MB_FLAGS | VM_PTE_SYSTEM)

; amdgpu_gmc_vram_mc2pa(): mc_addr - gmc.vram_start + vm_manager.vram_base_offset
; Both terms are read from MMHUB at run time (MMMC_VM_FB_LOCATION_BASE and
; MMMC_VM_FB_OFFSET), each counted in 16 MiB units.
GPU_FB_UNIT_SHIFT                 equ 24      ; 16 MiB, NOT 256 MiB

; Page table geometry from amdgpu_vm_adjust_size(adev, 256*1024, 9, 3, 48):
; max_pfn = 2^33, num_level = 3, block_size = 9.  This driver builds a
; single-level PDE0 table of 2 MiB huge pages instead, so it programs
; PAGE_TABLE_DEPTH = 1 and PAGE_TABLE_BLOCK_SIZE = 9 - 9 = 0.
VM_PT_DEPTH_HUGE                  equ 1
VM_PT_BLOCK_SIZE                  equ 0
VM_PT_ENTRIES_PER_PAGE            equ 512     ; 4 KiB / 8 bytes
VM_PT_VA_PER_PAGE                 equ 0x40000000 ; 512 * 2 MiB == 1 GiB

; ----------------------------------------------------------------------------
; Queue constants (gfx_v11_0.c)
; ----------------------------------------------------------------------------
GFX11_MEC_HPD_SIZE                equ 2048    ; EOP depth per queue
AQL_PACKET_BYTES                  equ 64
AQL_PACKET_DWORDS                 equ 16
RING_BYTES                        equ 4096    ; 1 KiB of AQL packets
RING_DWORDS                       equ RING_BYTES / 4
F_HQD_PQ_CONTROL_QUEUE_SIZE_ENC   equ 9       ; order_base_2(RING_DWORDS) - 1
F_HQD_PQ_CONTROL_RPTR_BLOCK_ENC   equ 5       ; order_base_2(4096/4) - 1
F_HQD_EOP_CONTROL_SIZE_ENC        equ 8       ; order_base_2(2048/4) - 1
; AMDGPU_NAVI10_DOORBELL_MEC_RING0 == 0x003 and ring->doorbell_index ==
; (mec_ring0 + ring_id) << 1, so compute ring 0 has doorbell_index 6.
;
; That index is a DWORD index, not a byte offset: struct amdgpu_doorbell
; declares "uint32_t *cpu_addr" (amdgpu_doorbell.h:42) and
; amdgpu_mm_wdoorbell64() does atomic64_set((atomic64_t *)(cpu_addr + index)),
; so the byte address is index * 4.  That is the same number the DOORBELL_OFFSET
; field produces, because that field's shift is 2: 6 << 2 == 24.  Both paths
; agree on BAR2 + 0x18, which is the check that settles it.
MEC_RING0_DOORBELL_INDEX          equ 0x003
QUEUE0_DOORBELL_INDEX             equ (MEC_RING0_DOORBELL_INDEX << 1) ; == 6
QUEUE0_DOORBELL_BYTE              equ (QUEUE0_DOORBELL_INDEX * 4)     ; == 24
QUEUE0_DOORBELL_OFFSET_FIELD      equ (QUEUE0_DOORBELL_INDEX << F_HQD_DOORBELL_OFFSET)
QUEUE0_DOORBELL_BYTE_CHECK        equ QUEUE0_DOORBELL_OFFSET_FIELD    ; both 24
; gfx_v11_0_cp_set_doorbell_range() / gfx_v11_0_kiq_init_register():
;   LOWER = (doorbell_index.kiq * 2) << 2      UPPER = (userqueue_end * 2) << 2
; with AMDGPU_NAVI10_DOORBELL_KIQ = 0x000 and
; AMDGPU_NAVI10_DOORBELL_USERQUEUE_END = 0x08A (amdgpu_doorbell.h:188-204,
; nv.c:530-540 - gfx11 uses the navi10 layout).  Compute ring 0 byte offset 24
; sits inside [0 .. 0x228], which is what makes the range check pass.
DOORBELL_INDEX_KIQ                equ 0x000
DOORBELL_INDEX_USERQUEUE_END      equ 0x08A
DOORBELL_RANGE_LOWER_VAL          equ (DOORBELL_INDEX_KIQ * 2) << F_CP_MEC_DOORBELL_RANGE_SHIFT
DOORBELL_RANGE_UPPER_VAL          equ (DOORBELL_INDEX_USERQUEUE_END * 2) << F_CP_MEC_DOORBELL_RANGE_SHIFT

; ----------------------------------------------------------------------------
; Early registers amdgpu reads before the IP discovery table is parsed.
; amdgpu_discovery.c:147-158 states these are "consistent across all the SOCs"
; and reads them with the plain RREG32()/WREG32() form, i.e. as raw *dword*
; offsets from the start of BAR5, not through SOC15_REG_OFFSET.  So the byte
; address is simply the constant shifted left by 2.
;
;   mmRCC_CONFIG_MEMSIZE 0xde3  -> 0x378C  == (0xD20+0xC3)*4, exactly the value
;       the table above derives for R_RCC_DEV0_EPF0_0_RCC_CONFIG_MEMSIZE, which
;       is what cross-checks the ip_base table.
; ----------------------------------------------------------------------------
R_EARLY_IP_DISCOVERY_VERSION_BYTE   equ 0x16A00 * 4   ; 0x5A800
R_EARLY_RCC_HW_DEBUG_BYTE           equ 0x10C01 * 4   ; 0x43004
R_EARLY_MP0_SMN_C2PMSG_33_BYTE      equ 0x16061 * 4   ; 0x58184
R_EARLY_DRIVER_SCRATCH_0_BYTE       equ 0x00094 * 4   ; 0x00250  TMR offset lo
R_EARLY_DRIVER_SCRATCH_1_BYTE       equ 0x00095 * 4   ; 0x00254  TMR offset hi
R_EARLY_DRIVER_SCRATCH_2_BYTE       equ 0x00096 * 4   ; 0x00258  TMR size

; --- HDP (nbio_v7_7_set_reg_remap + amdgpu_hdp_generic_flush) --------------
; nbio_v7_7 remaps the HDP flush into the BAR5 MMIO hole and hdp_v6_0 (the
; gfx11 HDP) has no invalidate_hdp, and nv_asic_funcs has none either, so
; amdgpu_hdp_invalidate() is a no-op on RDNA3: only the flush exists.
MMIO_REG_HOLE_OFFSET                equ 0x80000 - 4096    ; 0x1FC00
KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL   equ 0
KFD_MMIO_REMAP_HDP_REG_FLUSH_CNTL   equ 4
HDP_MEM_FLUSH_BYTE                  equ MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL
HDP_REG_FLUSH_BYTE                  equ MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_REG_FLUSH_CNTL

; --- VRAM access through the NBIO MM window (amdgpu_device_mm_access) ------
; mmMM_INDEX / mmMM_INDEX_HI / mmMM_DATA are the same early constants above:
; dword 0x0, 0x6, 0x1 from BAR5.  Bit 31 of MM_INDEX selects the VRAM window.
MM_INDEX_BYTE                       equ 0x0 * 4
MM_INDEX_HI_BYTE                    equ 0x6 * 4
MM_DATA_BYTE                        equ 0x1 * 4
MM_INDEX_VRAM_SEL                   equ 0x80000000

; --- IP discovery table (include/discovery.h, amdgpu_discovery.c) ----------
DISCOVERY_BINARY_SIGNATURE          equ 0x28211407
DISCOVERY_TABLE_SIGNATURE           equ 0x53445049
DISCOVERY_TMR_SIZE                  equ 10 * 1024
DISCOVERY_TMR_OFFSET                equ 64 * 1024
DISCOVERY_TABLE_ID_IP_DISCOVERY     equ 0       ; enum table
HWID_GC                             equ 11
HWID_MMHUB                          equ 34
HWID_NBIF                           equ 108
HWID_MP0                            equ 255
IP_BASE_ADDR_MASK                   equ 0x3FFFFFFF  ; 64-bit bases drop bits >29

; binary_header (v0/v1) layout, include/discovery.h.  Every offset below is
; offsetof() over the packed structs as gcc computes them, not a guess:
;   binary_header        = 68 bytes, table_list at 12
;   binary_header_v2     = 16 bytes, num_tables at 12, table_list at 16
;   ip_discovery_header  = 80 bytes, die_info[16] at 14, base_addr_64_bit at 78
;   die_header           = 4 bytes;  ip_v3 / ip_v4 header = 8 bytes
BH_BINARY_SIGNATURE                 equ 0x00
BH_VERSION_MAJOR                    equ 0x04
BH_BINARY_CHECKSUM                  equ 0x08
BH_BINARY_SIZE                      equ 0x0A
BH_TABLE_LIST                       equ 0x0C
BH2_NUM_TABLES                      equ 0x0C
BH2_TABLE_LIST                      equ 0x10
TABLE_INFO_SIZE                     equ 8       ; struct table_info
TI_OFFSET                           equ 0x00    ; uint16
TI_CHECKSUM                         equ 0x02
TI_SIZE                             equ 0x04
; ip_discovery_header
IDH_SIGNATURE                       equ 0x00
IDH_VERSION                         equ 0x04
IDH_SIZE                            equ 0x06
IDH_ID                              equ 0x08
IDH_NUM_DIES                        equ 0x0C
IDH_DIE_INFO                        equ 0x0E    ; die_info[16] {u16 die_id,u16 off}
IDH_BASE_ADDR_64_BIT                equ 0x4E    ; version 4 only, low bit of byte
DIE_HEADER_SIZE                     equ 4       ; {u16 die_id, u16 num_ips}
IPH_HEADER_SIZE                     equ 8       ; ip_v3 and ip_v4 share this
IPH_HW_ID                           equ 0x00
IPH_INSTANCE                        equ 0x02
IPH_NUM_BASE_ADDR                   equ 0x03
IPH_MAJOR                           equ 0x04
IPH_MINOR                           equ 0x05
IPH_REVISION                        equ 0x06
IPH_BASE_ADDR                       equ 0x08
; amdgpu_discovery_reg_base_init() advances ip_offset by
; struct_size(ip, base_address[, _64], num_base_address), i.e.
;   32-bit bases: 8 + 4*n      64-bit bases: 8 + 8*n

; --- VRAM sizing (gmc_v11_0_mc_init + amdgpu_gmc_vram_location) ------------
; nbio_v7_7_get_memsize() returns RCC_CONFIG_MEMSIZE in MiB, and that is the
; whole story: mc_vram_size = memsize * 1024 * 1024, clamped against the BAR0
; aperture length.  GCMC_VM_FB_LOCATION_TOP is not read by amdgpu at all, and
; FB_LOCATION_BASE is counted in 16 MiB units, so the earlier (TOP-BASE)
; heuristic in this driver was wrong on both counts and is gone.
GMC_FB_LOCATION_BASE_MASK           equ 0x00FFFFFF

; ----------------------------------------------------------------------------
; HQD address fields.  These three take a *pre-shifted* address, so the value
; written is not the plain GPU VA: CP_MQD_BASE_ADDR and RPTR_REPORT_ADDR drop
; the low 2 bits, WPTR_POLL_ADDR drops the low 3 (gc_11_0_0_sh_mask.h).
; ----------------------------------------------------------------------------
F_MQD_BASE_ADDR_BASE              equ 0x2     ; mask 0xFFFFFFFCL
F_HQD_PQ_RPTR_REPORT_ADDR         equ 0x2     ; mask 0xFFFFFFFCL
F_HQD_PQ_WPTR_POLL_ADDR           equ 0x3     ; mask 0xFFFFFFF8L
F_HQD_PQ_BASE_ADDR                equ 0x0     ; value is already hqd_va >> 8
F_HQD_EOP_BASE_ADDR_ADDR          equ 0x0     ; value is already eop_va  >> 8
F_HQD_AQL_CONTROL_CONTROL0        equ 0x0
F_HQD_EOP_RPTR_INIT_FETCHER       equ 0x1f
F_HQD_ACTIVE_ACTIVE               equ 0x0
F_HQD_VMID_VMID                   equ 0x0
F_CP_HQD_DEQUEUE_REQ              equ 0x0     ; mask 0x0000000FL
M_CP_HQD_DEQUEUE_REQ              equ 0x0000000F

; Reset values from gc_11_0_0_default.h.  gfx_v11_0_compute_mqd_init() starts
; from these and overwrites only the fields it cares about, so a directly
; programmed HQD has to match them or it silently differs from amdgpu.
D_CP_HQD_PQ_CONTROL               equ 0x00308509
D_CP_HQD_EOP_CONTROL              equ 0x00000006
D_CP_MQD_CONTROL                  equ 0x00000100
D_CP_HQD_IB_CONTROL               equ 0x00300000
D_CP_HQD_PQ_DOORBELL_CONTROL      equ 0x00000000
D_CP_HQD_PERSISTENT_STATE         equ 0x0be05501
D_CP_HQD_PQ_RPTR                  equ 0x00000000


; ----------------------------------------------------------------------------
; AQL (Architected Queueing Language) kernel-dispatch packet.
;
; Layout derived by compiling the real HSA header (hsa_kernel_dispatch_packet_t)
; with -DHSA_LARGE_MODEL, which is what every AMDGPU producer defines; with it
; there is no reserved1 hole and sizeof is exactly 64.  The same offsets are
; what this project already uses on gfx10.3 in kernels/gfx1032/kfd_consts.inc,
; which is the in-repo reference for a working AQL producer.
; ----------------------------------------------------------------------------
AQL_OFF_HEADER                    equ 0x00
AQL_OFF_SETUP                     equ 0x02
AQL_OFF_WG_X                      equ 0x04
AQL_OFF_WG_Y                      equ 0x06
AQL_OFF_WG_Z                      equ 0x08
AQL_OFF_RESV0                     equ 0x0A
AQL_OFF_GRID_X                    equ 0x0C
AQL_OFF_GRID_Y                    equ 0x10
AQL_OFF_GRID_Z                    equ 0x14
AQL_OFF_PRIVATE_SEG               equ 0x18
AQL_OFF_GROUP_SEG                 equ 0x1C
AQL_OFF_KERNEL_OBJECT             equ 0x20
AQL_OFF_KERNARG_ADDRESS           equ 0x28
AQL_OFF_RESV2                     equ 0x30
AQL_OFF_COMPLETION_SIGNAL         equ 0x38

AQL_TYPE_INVALID                  equ 1       ; a zero header is VENDOR_SPECIFIC
AQL_TYPE_DISPATCH                 equ 2
AQL_BARRIER                       equ (1 << 8)
AQL_ACQ_SYSTEM                    equ (2 << 9)
AQL_REL_SYSTEM                    equ (2 << 11)
AQL_ACQ_AGENT                     equ (1 << 9)
AQL_REL_AGENT                     equ (1 << 11)
AQL_DISPATCH_HDR                  equ AQL_TYPE_DISPATCH | AQL_BARRIER | AQL_ACQ_SYSTEM | AQL_REL_SYSTEM
AQL_DISPATCH_HDR_AGENT            equ AQL_TYPE_DISPATCH | AQL_BARRIER | AQL_ACQ_AGENT | AQL_REL_AGENT
AQL_SETUP_1D                      equ (1 << 16)     ; setup dims = 1, bound = 0

; ----------------------------------------------------------------------------
; amd_kernel_code_t (kern.h).  Offsets derived by compiling the real header:
; sizeof is 256, not 232, because control_directives is 128 bytes and the
; struct is AMD_ISA_ALIGN_BYTES = 256 aligned.  The CP reads the header at
; prog_va + 0 and jumps to prog_va + kernel_code_entry_byte_offset.
; ----------------------------------------------------------------------------
KCS_OFF_MAJOR                     equ 0x00    ; dd
KCS_OFF_MINOR                     equ 0x04    ; dd
KCS_OFF_MACHINE_KIND              equ 0x08    ; dw
KCS_OFF_MACHINE_VER_MAJOR         equ 0x0A    ; dw
KCS_OFF_MACHINE_VER_MINOR         equ 0x0C    ; dw
KCS_OFF_MACHINE_VER_STEPPING      equ 0x0E    ; dw
KCS_OFF_ENTRY_BYTE_OFFSET         equ 0x10    ; dq
KCS_OFF_PREFETCH_OFFSET           equ 0x18    ; dq
KCS_OFF_PREFETCH_SIZE             equ 0x20    ; dq
KCS_OFF_MAX_SCRATCH               equ 0x28    ; dq
KCS_OFF_PGM_RSRC1                 equ 0x30    ; dd
KCS_OFF_PGM_RSRC2                 equ 0x34    ; dd
KCS_OFF_CODE_PROPERTIES           equ 0x38    ; dd  (u32, not two u16s)
KCS_OFF_WORKITEM_PRIVATE_SEG      equ 0x3C    ; dd
KCS_OFF_WORKGROUP_GROUP_SEG       equ 0x40    ; dd
KCS_OFF_GDS_SEG                   equ 0x44    ; dd
KCS_OFF_KERNARG_SEG_SIZE          equ 0x48    ; dq
KCS_OFF_FBARRIER                  equ 0x50    ; dd
KCS_OFF_WAVEFRONT_SGPR_COUNT      equ 0x54    ; dw
KCS_OFF_WORKITEM_VGPR_COUNT       equ 0x56    ; dw
KCS_OFF_KERNARG_SEG_ALIGN         equ 0x64    ; db
KCS_OFF_GROUP_SEG_ALIGN           equ 0x65    ; db
KCS_OFF_PRIVATE_SEG_ALIGN         equ 0x66    ; db
KCS_OFF_WAVEFRONT_SIZE            equ 0x67    ; db  (log2)
KCS_OFF_CALL_CONVENTION           equ 0x68    ; db
KCS_OFF_RUNTIME_LOADER_SYMBOL     equ 0x78    ; dq
KCS_OFF_CONTROL_DIRECTIVES        equ 0x80    ; 128 bytes
KCS_SIZE                          equ 256

; AMD_MACHINE_KIND_AMDGPU == 1 (kern.h enum _amd_machine_kind).
KCS_MACHINE_KIND_AMDGPU           equ 1
; compute_pgm_rsrc1: VGPRS shift 0 (blocks of 8 in Wave32), SGPRS shift 6,
; FLOAT_MODE shift 0xc.  RDNA3 always allocates the full SGPR set per wave, so
; SGPRS stays 0 exactly as kfd_mqd_manager_v11 / the ROCm producer does.
F_KCS_RSRC1_VGPRS                 equ 0x0
F_KCS_RSRC1_SGPRS                 equ 0x6
F_KCS_RSRC1_FLOAT_MODE            equ 0xc
KCS_RSRC1_WAVE32_8VGPR            equ (0xC0 << F_KCS_RSRC1_FLOAT_MODE)
; compute_pgm_rsrc2: USER_SGPR_COUNT shift 1 (width 5), ENABLE_SGPR_WORKGROUP_ID_X
; shift 7.  2 SGPRs reserves s[0:1] for the kernarg segment pointer.
F_KCS_RSRC2_USER_SGPR             equ 0x1
F_KCS_RSRC2_EN_WG_ID_X            equ 0x7
KCS_RSRC2_KERNARG_PTR             equ (2 << F_KCS_RSRC2_USER_SGPR) | \
                                      (1 << F_KCS_RSRC2_EN_WG_ID_X)
; kernel_code_properties: ENABLE_SGPR_KERNARG_SEGMENT_PTR bit 3,
; ENABLE_WAVEFRONT_SIZE32 bit 10.
F_KCS_PROP_EN_KERNARG_PTR         equ 0x3
F_KCS_PROP_EN_WAVE32              equ 0xa
KCS_PROP_WAVE32_KERNARG_PTR       equ (1 << F_KCS_PROP_EN_KERNARG_PTR) | \
                                      (1 << F_KCS_PROP_EN_WAVE32)
KCS_WAVEFRONT_SIZE_LOG2           equ 5       ; Wave32
KCS_KERNARG_ALIGN_LOG2            equ 4       ; 16 bytes

; ----------------------------------------------------------------------------
; v11_compute_mqd field offsets, in *dwords* from the head of the MQD image
; (include/v11_structs.h:803-858 - the header annotates each member with its
; dword offset, which is what hqd_load_v11 indexes with).
;
; hqd_load_v11() (amdgpu_amdkfd_gfx_v11.c:204-210) writes the HQD as one
; contiguous block:
;   for (reg = CP_MQD_BASE_ADDR; reg <= CP_HQD_PQ_WPTR_HI; reg++)
;       WREG32(reg, mqd_hqd[reg - hqd_base]);
; and mqd_hqd = &mqd->cp_mqd_base_addr_lo, i.e. dword 128.  The register span
; 0x1fa9..0x1fe0 is 0x38 == 56 dwords and dword 128..183 is 56 dwords, which is
; the check that the two sides agree.  Every gap in that span is written as 0.
; ----------------------------------------------------------------------------
MQD_DW_HEADER                     equ 0
MQD_DW_PIPELINESTAT_ENABLE        equ 1
MQD_DW_SE0                        equ 2       ; se0..se7 == dwords 2..9
MQD_DW_MISC_RESERVED              equ 10
MQD_DW_MQD_BASE_LO                equ 128     ; == HQD block start
MQD_DW_MQD_BASE_HI                equ 129
MQD_DW_HQD_ACTIVE                 equ 130
MQD_DW_VMID                       equ 131
MQD_DW_PERSISTENT_STATE           equ 132
MQD_DW_PIPE_PRIORITY              equ 133
MQD_DW_QUEUE_PRIORITY             equ 134
MQD_DW_QUANTUM                    equ 135
MQD_DW_PQ_BASE_LO                 equ 136
MQD_DW_PQ_BASE_HI                 equ 137
MQD_DW_PQ_RPTR                    equ 138
MQD_DW_RPTR_REPORT_LO             equ 139
MQD_DW_RPTR_REPORT_HI             equ 140
MQD_DW_WPTR_POLL_LO               equ 141
MQD_DW_WPTR_POLL_HI               equ 142
MQD_DW_PQ_DOORBELL_CONTROL        equ 143
MQD_DW_RESERVED_144               equ 144
MQD_DW_PQ_CONTROL                 equ 145
MQD_DW_IB_BASE_LO                 equ 146
MQD_DW_IB_BASE_HI                 equ 147
MQD_DW_IB_RPTR                    equ 148
MQD_DW_IB_CONTROL                 equ 149
MQD_DW_IQ_TIMER                   equ 150
MQD_DW_IQ_RPTR                    equ 151
MQD_DW_DEQUEUE_REQUEST            equ 152
MQD_DW_DMA_OFFLOAD                equ 153
MQD_DW_SEMA_CMD                   equ 154
MQD_DW_MSG_TYPE                   equ 155
MQD_DW_ATOMIC0_LO                 equ 156
MQD_DW_ATOMIC0_HI                 equ 157
MQD_DW_ATOMIC1_LO                 equ 158
MQD_DW_ATOMIC1_HI                 equ 159
MQD_DW_HQ_STATUS0                 equ 160
MQD_DW_HQ_CONTROL0                equ 161
MQD_DW_MQD_CONTROL                equ 162
MQD_DW_HQ_STATUS1                 equ 163
MQD_DW_HQ_CONTROL1                equ 164
MQD_DW_EOP_BASE_LO                equ 165
MQD_DW_EOP_BASE_HI                equ 166
MQD_DW_EOP_CONTROL                equ 167
MQD_DW_EOP_RPTR                   equ 168
MQD_DW_EOP_WPTR                   equ 169
MQD_DW_EOP_DONE_EVENTS            equ 170
MQD_DW_CTX_SAVE_BASE_LO           equ 171
MQD_DW_CTX_SAVE_BASE_HI           equ 172
MQD_DW_CTX_SAVE_CONTROL           equ 173
MQD_DW_CNTL_STACK_OFFSET          equ 174
MQD_DW_CNTL_STACK_SIZE            equ 175
MQD_DW_WG_STATE_OFFSET            equ 176
MQD_DW_CTX_SAVE_SIZE              equ 177
MQD_DW_GDS_RESOURCE_STATE         equ 178
MQD_DW_ERROR                      equ 179
MQD_DW_EOP_WPTR_MEM               equ 180
MQD_DW_AQL_CONTROL                equ 181
MQD_DW_PQ_WPTR_LO                 equ 182
MQD_DW_PQ_WPTR_HI                 equ 183     ; == HQD block end
MQD_HQD_BLOCK_DWORDS              equ MQD_DW_PQ_WPTR_HI - MQD_DW_MQD_BASE_LO + 1

MQD_HEADER_VALUE                  equ 0xC0310800
MQD_SE_ALL                        equ 0xFFFFFFFF
MQD_MISC_RESERVED                 equ 0x00000007
MQD_PIPE_QUEUE_PRIORITY           equ 6       ; AMDGPU_CTX_PRIORITY_NORMAL

; HQD address fields are *alignment* masks, not shifts: gfx_v11_0_compute_
; mqd_init() writes `addr & 0xfffffffc` for both CP_MQD_BASE_ADDR and the two
; writeback pointers even though those fields have __SHIFT 2 (and 3 for
; WPTR_POLL_ADDR).  The shift says the field's LSB is bit 2, so the address is
; written in place with its low bits required to be zero.
MQD_ADDR_ALIGN_4                  equ ~0x3
MQD_ADDR_ALIGN_8                  equ ~0x7

; gfx_v11_0_compute_mqd_init() + kfd_mqd_manager_v11.c update_mqd(), AQL form.
; regCP_HQD_PQ_CONTROL_DEFAULT 0x00308509 already carries QUEUE_SIZE=9 (a
; 4096-byte ring == 1024 dwords, order_base_2(1024)-1) and RPTR_BLOCK_SIZE=5
; (order_base_2(4096/4)-1) and MIN_AVAIL_SIZE=3, so only the AQL bits are OR'd.
HQD_PQ_CONTROL_AQL                equ D_CP_HQD_PQ_CONTROL | \
                                      (1 << F_HQD_PQ_CONTROL_UNORD_DISPATCH) | \
                                      (1 << F_HQD_PQ_CONTROL_NO_UPDATE_RPTR) | \
                                      (2 << F_HQD_PQ_CONTROL_SLOT_BASED_WPTR) | \
                                      (1 << F_HQD_PQ_CONTROL_QUEUE_FULL_EN)
; regCP_HQD_EOP_CONTROL_DEFAULT 0x6 has EOP_SIZE in bits [5:0], so setting
; EOP_SIZE = order_base_2(GFX11_MEC_HPD_SIZE/4) - 1 = 8 replaces the default.
HQD_EOP_CONTROL_AQL               equ (D_CP_HQD_EOP_CONTROL & ~0x3F) | \
                                      F_HQD_EOP_CONTROL_SIZE_ENC
HQD_PERSISTENT_STATE_AQL          equ (D_CP_HQD_PERSISTENT_STATE & \
                                        ~(0x3FF << F_HQD_PERSISTENT_STATE_PRELOAD_SIZE)) | \
                                      (1 << F_HQD_PERSISTENT_STATE_PRELOAD_REQ) | \
                                      (0x55 << F_HQD_PERSISTENT_STATE_PRELOAD_SIZE)
HQD_IB_CONTROL_AQL                equ (D_CP_HQD_IB_CONTROL & ~0x00300000) | \
                                      (3 << F_HQD_IB_CONTROL_MIN_IB_AVAIL)
HQD_MQD_CONTROL_AQL               equ D_CP_MQD_CONTROL      ; VMID field is already 0
HQD_QUANTUM_AQL                   equ (1 << F_HQD_QUANTUM_EN) | \
                                      (1 << F_HQD_QUANTUM_SCALE) | \
                                      (1 << F_HQD_QUANTUM_DURATION)
HQD_HQ_STATUS0_AQL                equ (1 << 14) | (1 << 29)
; init_mqd() sets bit 14 so the CP sets up DISPATCH_PTR (needed by the kfd
; debugger) and bit 29 acknowledges PCIe atomics support, which
; amdgpu_amdkfd_have_atomics_support() reports as true on gfx11 RS64 CPFW
; >= 509.
HQD_DOORBELL_CONTROL_AQL          equ (QUEUE0_DOORBELL_INDEX << F_HQD_DOORBELL_OFFSET) | \
                                      (1 << F_HQD_DOORBELL_BIF_DROP) | \
                                      (1 << F_HQD_DOORBELL_EN)
; get_queue_mask(adev, pipe 0, queue 0) with 8 queues per pipe.
CP_PQ_WPTR_POLL_CNTL1_QUEUE0      equ (1 << 0)

; ----------------------------------------------------------------------------
; Writeback scratch layout inside the queue block.  CP_HQD_PQ_RPTR_REPORT_ADDR
; and CP_HQD_PQ_WPTR_POLL_ADDR must name *mapped* memory: once CP_HQD_ACTIVE is
; set the MEC writes RPTR there, so a zero address is an immediate UTCL2 page
; fault on an unmapped VA and wedges the queue.
; ----------------------------------------------------------------------------
QUEUE_WB_RPTR                     equ 0x00    ; the MEC writes RPTR here
QUEUE_WB_WPTR                     equ 0x08    ; CPU-side write_dispatch_id mirror
QUEUE_WB_SIZE                     equ 0x40

; v11_compute_mqd is 194 dwords (through iqtimer_pkt_dw2, v11_structs.h:858)
; and AMDGPU_MQD_SIZE_ALIGN rounds it up; the image this driver keeps is the
; plain struct, and only dwords 128..183 ever reach the HQD registers.
MQD_IMG_DWORDS                    equ 194
