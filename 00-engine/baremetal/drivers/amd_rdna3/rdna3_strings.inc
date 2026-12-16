; ============================================================================
; drivers/amd_rdna3/rdna3_strings.inc - RDNA3 probe & bring-up strings
;
; Vendor-local labels only. Nothing here is referenced from the base kernel,
; so the NVIDIA build is unaffected by this file existing.
; ============================================================================

k_rd_no_gpu:    db `GPU: no RDNA3 (1002:744c) found\r\n`,0
k_rd_pci_cmd:   db `RDNA3 PCI_CMD=`,0
k_rd_bar0:      db `RDNA3 BAR0=`,0
k_rd_bar1:      db ` BAR1=`,0
k_rd_bar3:      db ` BAR3=`,0

k_rd_grbm:      db `GRBM_STATUS=`,0
k_rd_cp_busy:   db ` CP_BUSY=`,0
k_rd_any_act:   db ` ANY_ACTIVE=`,0
k_rd_gfx_idx:   db `GRBM_GFX_INDEX=`,0
k_rd_mec_cntl:  db `CP_MEC_CNTL=`,0
k_rd_imu35:     db `IMU_C2PMSG_35=`,0
k_rd_imu36:     db ` IMU_C2PMSG_36=`,0
k_rd_imu_temp:  db `IMU_TEMP_C=`,0
k_rd_sdma_cfg:  db `SDMA0_GB_ADDR_CONFIG=`,0
k_rd_nl:        db `\r\n`,0

k_rd_fb_base:   db `GCMC_FB_LOCATION_BASE=`,0
k_rd_fb_top:    db ` GCMC_FB_LOCATION_TOP=`,0
k_rd_fb_off:    db `GCMC_FB_OFFSET=`,0
k_rd_l1_tlb:    db `GCMC_VM_MX_L1_TLB_CNTL=`,0
k_rd_sys_ap:    db `SYS_APERTURE_MSB=`,0
k_rd_sys_ap_lo: db ` SYS_APERTURE_LSB=`,0
k_rd_vram:      db `VRAM (FB_TOP-FB_BASE)*256MB=`,0
k_rd_mib:       db ` MiB\r\n`,0
k_rd_vram_bar:  db `BAR0 aperture=`,0
k_rd_vram_use:  db `usable_fb=`,0

k_rd_hqd_act:   db `CP_HQD_ACTIVE=`,0
k_rd_hqd_vmid:  db ` CP_HQD_VMID=`,0
k_rd_hqd_base:  db `CP_HQD_PQ_BASE=`,0
k_rd_hqd_rptr:  db ` CP_HQD_PQ_RPTR=`,0
k_rd_hqd_wptr:  db `CP_HQD_PQ_WPTR=`,0
k_rd_hqd_dbl:   db `CP_HQD_PQ_DOORBELL=`,0
k_rd_hqd_ctl:   db `CP_HQD_PQ_CONTROL=`,0
k_rd_hqd_st0:   db `CP_HQD_HQ_STATUS0=`,0
k_rd_hqd_st1:   db ` CP_HQD_HQ_STATUS1=`,0

k_rd_fw_sos:    db `PSP SOS img=`,0
k_rd_fw_ta:     db ` PSP TA img=`,0
k_rd_fw_smu:    db `SMU img=`,0
k_rd_fw_imu:    db `GC IMU img=`,0
k_rd_fw_pfp:    db ` PFP img=`,0
k_rd_fw_me:     db ` ME img=`,0
k_rd_fw_mec:    db ` MEC img=`,0
k_rd_fw_rlc:    db ` RLC img=`,0
k_rd_fw_sdma:   db `SDMA img=`,0
k_rd_fw_total:  db `Embedded AMD firmware total=`,0
