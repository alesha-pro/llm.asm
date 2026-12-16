; ============================================================================
; drivers/amd_rdna3/rdna3_regs.inc - gfx1100 BAR0 register byte offsets
;
; Derived from amdgpu gc_11_0_0_offset.h. That header gives a register index
; relative to an address block, and each block is preceded by a comment
;
;     // addressBlock: gc_grbmdec
;     // base address: 0x08000
;
; The BAR0 byte offset of a register is (block_base + reg_index) * 4. Every
; constant below was computed with that formula from the shipped header, so a
; future re-derivation must reproduce these exact numbers.
;
; Registers whose headers could not be fetched on this machine (nbif_7_0_0,
; soc15i, mp/smu impl, sdma_v4_0, kern.h AQL layout) are intentionally absent
; rather than guessed; see the TODO list in driver.inc.
; ============================================================================

; --- GC / GRBM (block gc_grbmdec base 0x08000) ---
R_GRBM_STATUS                       equ 0x23690   ; (0x08000+0x0da4)*4
R_GRBM_GFX_INDEX                    equ 0xc8800   ; (0x30000+0x2200)*4  gc_gfxudec

; --- CP / MEC (block gc_pfvf_cpdec base 0x2a000) ---
R_CP_MEC_CNTL                       equ 0xaa008   ; (0x2a000+0x0802)*4

; --- IMU (block gc_gfx_imu_gfx_imudec base 0x38000) ---
R_GFX_IMU_C2PMSG_35                 equ 0xf008c   ; (0x38000+0x4023)*4
R_GFX_IMU_C2PMSG_36                 equ 0xf0090   ; (0x38000+0x4024)*4
R_GFX_IMU_TELEMETRY_TEMPERATURE     equ 0xf0188   ; (0x38000+0x4062)*4

; --- GMC (blocks gc_gcvmsharedvcdec 0x0a360 / gc_gcvmsharedpfdec 0x0a000) ---
R_GCMC_VM_FB_LOCATION_BASE          equ 0x2e760   ; (0x0a360+0x1678)*4
R_GCMC_VM_FB_LOCATION_TOP           equ 0x2e764   ; (0x0a360+0x1679)*4
R_GCMC_VM_MX_L1_TLB_CNTL            equ 0x2e77c   ; (0x0a360+0x167f)*4
R_GCMC_VM_FB_OFFSET                 equ 0x2d69c   ; (0x0a000+0x15a7)*4
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB equ 0x2d6a0
R_GCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB equ 0x2d6a4

; --- CP HQD (block gc_cpphqddec base 0x0c800) ---
R_CP_HQD_ACTIVE                     equ 0x39eac
R_CP_HQD_VMID                       equ 0x39eb0
R_CP_HQD_PQ_BASE                    equ 0x39ec4
R_CP_HQD_PQ_BASE_HI                 equ 0x39ec8
R_CP_HQD_PQ_RPTR                    equ 0x39ecc
R_CP_HQD_PQ_RPTR_REPORT_ADDR        equ 0x39ed0
R_CP_HQD_PQ_WPTR_POLL_ADDR          equ 0x39ed8
R_CP_HQD_PQ_DOORBELL_CONTROL        equ 0x39ee0
R_CP_HQD_PQ_CONTROL                 equ 0x39ee8
R_CP_HQD_IB_CONTROL                 equ 0x39ef8
R_CP_HQD_DEQUEUE_REQUEST            equ 0x39f04
R_CP_HQD_HQ_STATUS0                 equ 0x39f24
R_CP_HQD_HQ_STATUS1                 equ 0x39f30
R_CP_HQD_EOP_BASE_ADDR              equ 0x39f38
R_CP_HQD_PQ_WPTR_LO                 equ 0x39f7c
R_CP_HQD_PQ_WPTR_HI                 equ 0x39f80

; --- SDMA0 (block gc_sdma0_sdma0dec base 0x04980) ---
R_SDMA0_GB_ADDR_CONFIG              equ 0x12678   ; (0x04980+0x001e)*4

; ----------------------------------------------------------------------------
; Field shifts and masks from gc_11_0_0_sh_mask.h.
; ----------------------------------------------------------------------------
F_GRBM_ANY_ACTIVE_SHIFT             equ 0x1b      ; mask 0x08000000
F_GRBM_CP_BUSY_SHIFT                equ 0x1d      ; mask 0x20000000
F_FB_LOCATION_SHIFT                 equ 0x0       ; mask 0x00FFFFFF (units of 256 MiB)
F_IMU_TEMP_SHIFT                    equ 0x0       ; mask 0x0000FFFF
F_HQD_ACTIVE_SHIFT                  equ 0x0       ; mask 0x00000001
F_HQD_VMID_SHIFT                    equ 0x0       ; mask 0x0000000F
F_PQ_QUEUE_SIZE_SHIFT               equ 0x0       ; mask 0x0000003F (2^(n+1) dwords)
F_PQ_RPTR_BLOCK_SHIFT               equ 0x8       ; mask 0x00003F00
F_PQ_SLOT_BASED_WPTR_SHIFT          equ 0x12
F_PQ_EXE_DISABLE_SHIFT              equ 0x17
F_PQ_KMD_QUEUE_SHIFT                equ 0x1f
F_DOORBELL_MODE_SHIFT               equ 0x0       ; mask 0x00000001
F_DOORBELL_OFFSET_SHIFT             equ 0x2       ; mask 0x0FFFFFFC
F_DOORBELL_EN_SHIFT                 equ 0x1e      ; mask 0x40000000

; FB_LOCATION_BASE/TOP are counted in 256 MiB units.
GPU_FB_UNIT_SHIFT                   equ 28
