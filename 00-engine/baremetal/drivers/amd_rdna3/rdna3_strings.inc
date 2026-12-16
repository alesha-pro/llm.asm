; ============================================================================
; drivers/amd_rdna3/rdna3_strings.inc - RDNA3 probe & bring-up strings
;
; Vendor-local labels only. Nothing here is referenced from the base kernel,
; so the NVIDIA build is unaffected by this file existing.
; ============================================================================

; The SKU list lives in pci_ids.inc; naming one device here would go stale the
; moment another gfx11 SKU is added to that table.
k_rd_no_gpu:    db `GPU: no AMD RDNA3 device in pci_ids.inc found\r\n`,0
k_rd_pci_cmd:   db `RDNA3 PCI_CMD=`,0

k_rd_bar_mmio:  db `BAR5 MMIO=`,0
k_rd_bar_mmio_len: db ` len=`,0
k_rd_bar_vram:  db `BAR0 VRAM=`,0
k_rd_bar_vram_len: db ` len=`,0
k_rd_bar_dbl:   db `BAR2 doorbell=`,0
k_rd_bar_dbl_len: db ` len=`,0

k_rd_disc:      db `IP discovery table=`,0
k_rd_disc_off:  db ` TMR offset=`,0

k_rd_memsize:   db `RCC_CONFIG_MEMSIZE MiB=`,0
k_rd_vram:      db `mc_vram_size=`,0
k_rd_vram_vis:  db ` visible_vram_size=`,0
k_rd_fb_start:  db `MMFB_LOCATION_BASE<<24 = vram_start=`,0
k_rd_fb_end:    db ` vram_end=`,0
k_rd_fb_off:    db `MMFB_OFFSET<<24 = mc2pa bias=`,0
k_rd_vram_use:  db `allocator limit (end addr)=`,0

k_rd_grbm:      db `GRBM_STATUS=`,0
k_rd_any_act:   db ` ANY_ACTIVE=`,0
k_rd_cp_busy:   db ` CP_BUSY=`,0
k_rd_mec_cntl:  db `CP_MEC_CNTL=`,0
k_rd_hqd_act:   db ` CP_HQD_ACTIVE=`,0
k_rd_hqd_dbl:   db `CP_HQD_PQ_DOORBELL=`,0
k_rd_imu35:     db `IMU_C2PMSG_35=`,0
k_rd_imu36:     db ` IMU_C2PMSG_36=`,0
k_rd_imu_temp:  db `IMU_TEMP=`,0

k_rd_init_hw:   db `driver_init_hw=`,0
k_rd_gpuvm_ok:  db `rd_gpuvm_init=`,0
k_rd_gpuvm_lo:  db ` VMID0 aperture lo=`,0
k_rd_gpuvm_hi:  db ` hi=`,0
k_rd_queue_ok:  db `rd_queue_init=`,0
k_rd_queue_ring: db ` AQL ring gpu va=`,0
k_rd_queue_dbl: db ` doorbell byte=`,0
k_rd_smoke_ok:  db `rd_smoke_run=`,0
k_rd_smoke_val: db ` cbuf0[0]=`,0
k_rd_smoke_want: db ` (0xDEADBEEFCAFEBABE expected)\r\n`,0
k_rd_bringup_up: db `bring-up already ran: HQD left as-is, no re-alloc\r\n`,0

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
