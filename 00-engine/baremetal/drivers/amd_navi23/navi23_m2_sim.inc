; ============================================================================
; drivers/amd_navi23/navi23_m2_sim.inc - QEMU/OVMF M2 hardware simulator
;
; Included ONLY under -DNV23_SIM (never in hardware images; rejected by
; nv23_m2_audit.py). Models Navi 23 GFXHUB v2.1, MMHUB v2.0, and PSP v11.0.12
; (bootloader + KM GPCOM ring + DMA command execution + fence writeback)
; behind QEMU's edu PCI device (1234:11e8).
;
; Fault injection (-DNV23_M2_FAULT=N):
;   0  normal cold boot (BL loads KDB->SPL->SysDrv->SOS, KM ring, TOC, TMR,
;      12 IP FWs [SMC + 9 RLC + MEC + SDMA0], AUTOLOAD_RLC + status wait,
;      ASD, teardown) -> PASS
;   1  SOS already alive at boot (C2PMSG_81 != 0, skips BL load) -> PASS
;   2  GFXHUB/MMHUB TLB invalidation ACK timeout -> FAIL step=B5 tlb_timeout
;   3  PSP bootloader never ready (C2PMSG_35 bit 31 = 0) -> FAIL step=B6 psp_bl
;   4  PSP SOS never becomes alive (C2PMSG_81 stays 0) -> FAIL step=B6 psp_sos
;   5  PSP KM ring creation fails (C2PMSG_64 error 0x11) -> FAIL step=B6 psp_ring
;   6  LOAD_TOC returns resp.status = 0x100 -> FAIL step=B6 psp_toc
;   7  SETUP_TMR returns resp.status = 0x200 -> FAIL step=B6 psp_tmr
;   8  LOAD_IP_FW rejects CP_MEC (resp.status = 0x300) -> FAIL step=B6 psp_ipfw
;   9  AUTOLOAD_RLC never writes fence (timeout) -> FAIL step=B6 psp_autoload
;  10  AUTOLOAD_RLC fence ok, RLC_RLCS_BOOTLOAD_STATUS stays 0 -> FAIL step=B6 psp_autoload
; ============================================================================

%ifndef NV23_M2_FAULT
%define NV23_M2_FAULT 0
%endif

%define SIM_VRAM_MIB        8192
%define SIM_VRAM_BYTES      (SIM_VRAM_MIB << 20)
%define SIM_DISC_OFF        (SIM_VRAM_BYTES - DISCOVERY_TMR_OFFSET)
%define SIM_MEC_MAIN_SIZE   (1024 - 32 * 4)  ; ucode_size_bytes - jt_size * 4 = 896 B
%define SIM_TMR_REQ_SIZE    0x00600000  ; 6 MiB returned by LOAD_TOC

; ----------------------------------------------------------------------------
; sim_setup: Build synthetic IP_DISCOVERY and initialize PSP + VMHUB state.
; ----------------------------------------------------------------------------
sim_setup:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0

    ; Clear simulated state
    lea rdi,[sim_vram_disc]
    xor eax,eax
    mov ecx,DISCOVERY_TMR_SIZE/8
    rep stosq
    mov dword [sim_gc_inv_ack],0
    mov dword [sim_mm_inv_ack],0
    mov dword [sim_c2p_36],0
    mov dword [sim_c2p_67],0
    mov dword [sim_c2p_69],0
    mov dword [sim_c2p_70],0
    mov dword [sim_c2p_71],0
    mov dword [sim_bl_mask],0
    mov dword [sim_ring_open],0
    mov dword [sim_cmd_count],0
    mov dword [sim_rlc_boot_stat],0
    mov dword [sim_ipfw_count],0
    mov dword [sim_smc_loaded],0
    mov dword [sim_autoload_done],0
    mov dword [sim_gc_ctx0],0
    mov dword [sim_gc_ctx1],0
    mov dword [sim_mm_ctx0],0
    mov dword [sim_mm_ctx1],0
    mov dword [sim_gc_l1_tlb],0x00000780    ; preserve non-zero ECO_BITS via RMW
    mov dword [sim_gc_l2_cntl],0x00038000   ; preserve non-zero L2 queue size via RMW
    mov dword [sim_mm_l1_tlb],0x00000780
    mov dword [sim_mm_l2_cntl],0x00038000

%if NV23_M2_FAULT == 3
    mov dword [sim_c2p_35],0x00000000   ; bootloader stuck not ready
%else
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
%endif

%if NV23_M2_FAULT == 1
    mov dword [sim_c2p_81],0x00000001   ; SOS already alive
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
%else
    mov dword [sim_c2p_81],0x00000000
    mov dword [sim_c2p_64],0x00000000
%endif

    ; Populate synthetic Dimgrey Cavefish IP_DISCOVERY with valid checksums
    lea rdi,[sim_vram_disc]
    lea rsi,[sim_ipd_template]
    mov ecx,SIM_IPD_TEMPLATE_SIZE
    rep movsb
    lea r12,[sim_vram_disc]
    movzx eax,word [r12+BHDR_TABLE_LIST_V1+TINFO_OFFSET]
    lea rdi,[r12+rax]
    movzx esi,word [rdi+IHDR_SIZE]
    call nv23_checksum16
    mov [r12+BHDR_TABLE_LIST_V1+TINFO_CHECKSUM],ax
    lea rdi,[r12+BHDR_CSUM_START]
    movzx esi,word [r12+BHDR_BINARY_SIZE]
    sub esi,BHDR_CSUM_START
    call nv23_checksum16
    mov [r12+BHDR_CHECKSUM],ax

    pop r13
    pop r12
    pop rbx
    ret

sim_patch_cfg:
    mov word [cfg_cmd],0x0003
    ret

sim_setup_bars:
    mov rax,0x0000002c00000000
    mov [bar_base+0*8],rax
    mov rax,SIM_VRAM_BYTES
    mov [bar_len+0*8],rax
    mov qword [bar_flags+0*8],2
    mov rax,0x0000002e00000000
    mov [bar_base+2*8],rax
    mov qword [bar_len+2*8],0x10000000
    mov qword [bar_flags+2*8],2
    mov eax,0xde100000
    mov [bar_base+5*8],rax
    mov qword [bar_len+5*8],0x00100000
    mov qword [bar_flags+5*8],0
    ret

; ----------------------------------------------------------------------------
; sim_load_firmwares: Synthesize valid SOS v1.3, TA v2.0, RLC v2.4, MEC v1.0,
; and SDMA v1.0 containers in BSS (zero proprietary blobs needed in CI).
; ----------------------------------------------------------------------------
sim_load_firmwares:
    ; 1. SOS v1.3 (uoff=256; SysDrv 512B, SOS 512B, TOC 256B, KDB 256B, SPL 256B -> 2048B)
    lea rdi,[fw_sos_buf]
    xor eax,eax
    mov ecx,2048/8
    rep stosq
    lea rdi,[fw_sos_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],2048
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],PSP_HDR_V1_3_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],3
    mov dword [rdi+UCODE_VERSION],0x00230b09
    mov dword [rdi+UCODE_DATA_SIZE],1792
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    ; sos desc: off=512 (so sysdrv=512), size=512
    mov dword [rdi+PSP_V13_SOS_DESC+PSP_DESC_OFF],512
    mov dword [rdi+PSP_V13_SOS_DESC+PSP_DESC_SIZE],512
    ; toc desc: off=1024, size=256
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_VER],3
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_OFF],1024
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_SIZE],256
    ; kdb desc: off=1280, size=256
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_VER],0x01002300
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_OFF],1280
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_SIZE],256
    ; spl desc: off=1536, size=256
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_VER],0x01002300
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_OFF],1536
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_SIZE],256
    mov dword [fw_sos_len],2048

    ; 2. TA v2.0 (uoff=256, 1 entry: ASD type=1, off=0, size=512 -> 768B)
    lea rdi,[fw_ta_buf]
    xor eax,eax
    mov ecx,768/8
    rep stosq
    lea rdi,[fw_ta_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],768
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],52
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+TA_V20_COUNT],1
    mov dword [rdi+TA_V20_BINS+TA_BIN_FW_TYPE],TA_FW_TYPE_PSP_ASD
    mov dword [rdi+TA_V20_BINS+TA_BIN_FW_VER],0x21000119
    mov dword [rdi+TA_V20_BINS+TA_BIN_OFFSET],0
    mov dword [rdi+TA_V20_BINS+TA_BIN_SIZE],512
    mov dword [fw_ta_len],768

    ; 3. RLC v2.4 (uoff=256, RLC_G 256B + 8 Navi 23 sub-blobs x 128B -> 1536B)
    lea rdi,[fw_rlc_buf]
    xor eax,eax
    mov ecx,1536/8
    rep stosq
    lea rdi,[fw_rlc_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1536
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],RLC_V24_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],4
    mov dword [rdi+UCODE_VERSION],0x00000056
    mov dword [rdi+UCODE_DATA_SIZE],256
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+RLC_V21_CNTL_SIZE],128
    mov dword [rdi+RLC_V21_CNTL_OFF],512
    mov dword [rdi+RLC_V21_GPM_SIZE],128
    mov dword [rdi+RLC_V21_GPM_OFF],640
    mov dword [rdi+RLC_V21_SRM_SIZE],128
    mov dword [rdi+RLC_V21_SRM_OFF],768
    mov dword [rdi+RLC_V22_IRAM_SIZE],128
    mov dword [rdi+RLC_V22_IRAM_OFF],896
    mov dword [rdi+RLC_V22_DRAM_SIZE],128
    mov dword [rdi+RLC_V22_DRAM_OFF],1024
    mov dword [rdi+RLC_V24_GTAP_SIZE],128
    mov dword [rdi+RLC_V24_GTAP_OFF],1152
    mov dword [rdi+RLC_V24_SE0_SIZE],128
    mov dword [rdi+RLC_V24_SE0_OFF],1280
    mov dword [rdi+RLC_V24_SE1_SIZE],128
    mov dword [rdi+RLC_V24_SE1_OFF],1408
    mov dword [fw_rlc_len],1536

    ; 4. MEC v1.0 (uoff=256, 1024B payload, jt_off=224 dw (896B), jt_sz=32 dw (128B))
    lea rdi,[fw_mec_buf]
    xor eax,eax
    mov ecx,1280/8
    rep stosq
    lea rdi,[fw_mec_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1280
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],GFX_V10_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x00000086
    mov dword [rdi+UCODE_DATA_SIZE],1024
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+GFX_V10_JT_OFFSET],224
    mov dword [rdi+GFX_V10_JT_SIZE],32
    mov dword [fw_mec_len],1280

    ; 5. SDMA v1.0 (uoff=256, 1024B payload, jt_off=224 dw, jt_sz=32 dw)
    lea rdi,[fw_sdma_buf]
    xor eax,eax
    mov ecx,1280/8
    rep stosq
    lea rdi,[fw_sdma_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1280
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],SDMA_V10_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x00000050
    mov dword [rdi+UCODE_DATA_SIZE],1024
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+SDMA_V10_JT_OFFSET],224
    mov dword [rdi+SDMA_V10_JT_SIZE],32
    mov dword [fw_sdma_len],1280

    ; 6. SMC v2.0 (uoff=256, 256B payload -> 512B)
    lea rdi,[fw_smc_buf]
    xor eax,eax
    mov ecx,512/8
    rep stosq
    lea rdi,[fw_smc_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],512
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],SMC_V20_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x003b3200
    mov dword [rdi+UCODE_DATA_SIZE],256
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [fw_smc_len],512
    ret

; ----------------------------------------------------------------------------
; Simulated BAR5 reads & writes + live PSP KM ring command processor
; ----------------------------------------------------------------------------
sim_bar5_rd32:
    cmp edi,mmRCC_CONFIG_MEMSIZE*4
    jne .chk_fb
    mov eax,SIM_VRAM_MIB
    xor edx,edx
    ret
.chk_fb:
    cmp edi,(0x1260 + regGCMC_VM_FB_LOCATION_BASE)*4
    je .ret_fb
    cmp edi,(0x1a000 + regMMMC_VM_FB_LOCATION_BASE)*4
    je .ret_fb
    jmp .chk_vm_rmw
.ret_fb:
    mov eax,0x00008000
    xor edx,edx
    ret
.chk_vm_rmw:
    cmp edi,(0x1260 + regGCMC_VM_MX_L1_TLB_CNTL)*4
    jne .chk_gcl2
    mov eax,[sim_gc_l1_tlb]
    xor edx,edx
    ret
.chk_gcl2:
    cmp edi,(0x1260 + regGCVM_L2_CNTL)*4
    jne .chk_mml1
    mov eax,[sim_gc_l2_cntl]
    xor edx,edx
    ret
.chk_mml1:
    cmp edi,(0x1a000 + regMMMC_VM_MX_L1_TLB_CNTL)*4
    jne .chk_mml2
    mov eax,[sim_mm_l1_tlb]
    xor edx,edx
    ret
.chk_mml2:
    cmp edi,(0x1a000 + regMMVM_L2_CNTL)*4
    jne .chk_rlc_boot
    mov eax,[sim_mm_l2_cntl]
    xor edx,edx
    ret
.chk_rlc_boot:
    cmp edi,(0x0a000 + regRLC_RLCS_BOOTLOAD_STATUS)*4
    jne .chk_gc_ack
    mov eax,[sim_rlc_boot_stat]
    xor edx,edx
    ret
.chk_gc_ack:
    cmp edi,(0x1260 + regGCVM_INVALIDATE_ENG0_ACK)*4
    jne .chk_mm_ack
    mov eax,[sim_gc_inv_ack]
    xor edx,edx
    ret
.chk_mm_ack:
    cmp edi,(0x1a000 + regMMVM_INVALIDATE_ENG0_ACK)*4
    jne .chk_c2p35
    mov eax,[sim_mm_inv_ack]
    xor edx,edx
    ret
.chk_c2p35:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_35)*4
    jne .chk_c2p64
    mov eax,[sim_c2p_35]
    xor edx,edx
    ret
.chk_c2p64:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_64)*4
    jne .chk_c2p67
    mov eax,[sim_c2p_64]
    xor edx,edx
    ret
.chk_c2p67:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_67)*4
    jne .chk_c2p81
    mov eax,[sim_c2p_67]
    xor edx,edx
    ret
.chk_c2p81:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_81)*4
    jne .zero
    mov eax,[sim_c2p_81]
    xor edx,edx
    ret
.zero:
    xor eax,eax
    xor edx,edx
    ret

sim_bar5_wr32:
    ; Verify RMW preservation on GFXHUB/MMHUB L1/L2 controls
    cmp edi,(0x1260 + regGCMC_VM_MX_L1_TLB_CNTL)*4
    jne .chk_w_gcl2
    mov [sim_gc_l1_tlb],esi
    mov eax,1
    ret
.chk_w_gcl2:
    cmp edi,(0x1260 + regGCVM_L2_CNTL)*4
    jne .chk_w_mml1
    mov [sim_gc_l2_cntl],esi
    mov eax,1
    ret
.chk_w_mml1:
    cmp edi,(0x1a000 + regMMMC_VM_MX_L1_TLB_CNTL)*4
    jne .chk_w_mml2
    mov [sim_mm_l1_tlb],esi
    mov eax,1
    ret
.chk_w_mml2:
    cmp edi,(0x1a000 + regMMVM_L2_CNTL)*4
    jne .chk_w_gcctx0
    mov [sim_mm_l2_cntl],esi
    mov eax,1
    ret
.chk_w_gcctx0:
    cmp edi,(0x1260 + regGCVM_CONTEXT0_CNTL)*4
    jne .chk_w_gcctx1
    mov [sim_gc_ctx0],esi
    mov eax,1
    ret
.chk_w_gcctx1:
    cmp edi,(0x1260 + regGCVM_CONTEXT1_CNTL)*4
    jne .chk_w_mmctx0
    mov [sim_gc_ctx1],esi
    mov eax,1
    ret
.chk_w_mmctx0:
    cmp edi,(0x1a000 + regMMVM_CONTEXT0_CNTL)*4
    jne .chk_w_mmctx1
    mov [sim_mm_ctx0],esi
    mov eax,1
    ret
.chk_w_mmctx1:
    cmp edi,(0x1a000 + regMMVM_CONTEXT1_CNTL)*4
    jne .chk_gc_req
    mov [sim_mm_ctx1],esi
    mov eax,1
    ret

.chk_gc_req:
    ; GFXHUB TLB invalidate (verify mask = 0x00f80003 and RMW preserved L1/L2 bits)
    cmp edi,(0x1260 + regGCVM_INVALIDATE_ENG0_REQ)*4
    jne .chk_mm_req
%if NV23_M2_FAULT == 2
    mov dword [sim_gc_inv_ack],0
%else
    cmp esi,VM_INV_REQ_VMID0_1
    jne .gc_inv_bad
    cmp dword [sim_gc_l1_tlb],(0x00000780 | VM_L1_TLB_SET)
    jne .gc_inv_bad
    cmp dword [sim_gc_l2_cntl],(0x00038000 | VM_L2_CNTL_SET)
    jne .gc_inv_bad
    mov eax,esi
    and eax,0xffff
    mov [sim_gc_inv_ack],eax
    jmp .gc_inv_done
.gc_inv_bad:
    mov dword [sim_gc_inv_ack],0
.gc_inv_done:
%endif
    mov eax,1
    ret

.chk_mm_req:
    cmp edi,(0x1a000 + regMMVM_INVALIDATE_ENG0_REQ)*4
    jne .chk_w36
    cmp esi,VM_INV_REQ_VMID0_1
    jne .mm_inv_bad
    cmp dword [sim_mm_l1_tlb],(0x00000780 | VM_L1_TLB_SET)
    jne .mm_inv_bad
    cmp dword [sim_mm_l2_cntl],(0x00038000 | VM_L2_CNTL_SET)
    jne .mm_inv_bad
    mov eax,esi
    and eax,0xffff
    mov [sim_mm_inv_ack],eax
    jmp .mm_inv_done
.mm_inv_bad:
    mov dword [sim_mm_inv_ack],0
.mm_inv_done:
    mov eax,1
    ret

.chk_w36:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_36)*4
    jne .chk_w35
    mov [sim_c2p_36],esi
    mov eax,1
    ret

.chk_w35:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_35)*4
    jne .chk_w69
    ; Verify 1 MiB GART staging address was programmed in C2PMSG_36
    cmp dword [sim_c2p_36],(GART_VA_FW_PRI >> 20)
    jne .bl_bad
    cmp esi,PSP_BL_LOAD_KEY_DATABASE
    je .bl_kdb
    cmp esi,PSP_BL_LOAD_TOS_SPL_TABLE
    je .bl_spl
    cmp esi,PSP_BL_LOAD_SYSDRV
    je .bl_sys
    cmp esi,PSP_BL_LOAD_SOSDRV
    je .bl_sos
.bl_bad:
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG | 0x0001
    mov eax,1
    ret
.bl_kdb:
    or dword [sim_bl_mask],1
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.bl_spl:
    or dword [sim_bl_mask],2
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.bl_sys:
    or dword [sim_bl_mask],4
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.bl_sos:
    or dword [sim_bl_mask],8
%if NV23_M2_FAULT == 4
    mov dword [sim_c2p_81],0
%else
    mov dword [sim_c2p_81],0x00000001
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
%endif
    mov eax,1
    ret

.chk_w69:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_69)*4
    jne .chk_w70
    mov [sim_c2p_69],esi
    mov eax,1
    ret
.chk_w70:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_70)*4
    jne .chk_w71
    mov [sim_c2p_70],esi
    mov eax,1
    ret
.chk_w71:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_71)*4
    jne .chk_w64
    mov [sim_c2p_71],esi
    mov eax,1
    ret

.chk_w64:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_64)*4
    jne .chk_w67
    cmp esi,PSP_CTRL_INIT_KM_RING
    je .ring_init
    cmp esi,PSP_CTRL_DESTROY_RINGS
    je .ring_destroy
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG | 0x00ff
    mov eax,1
    ret
.ring_init:
%if NV23_M2_FAULT == 5
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG | 0x0011
    mov eax,1
    ret
%endif
    cmp dword [sim_c2p_71],PSP_RING_SIZE_BYTES
    jne .ring_bad
    mov dword [sim_ring_open],1
    mov dword [sim_c2p_67],0
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.ring_bad:
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG | 0x0022
    mov eax,1
    ret
.ring_destroy:
    mov dword [sim_ring_open],0
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret

.chk_w67:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_67)*4
    jne .ok_wr
    ; Guest rang PSP KM ring wptr (in dwords)! Process the newly written frame.
    push rbx
    push r12
    mov r12d,[sim_c2p_67]               ; old wptr_dw
    mov [sim_c2p_67],esi                ; new wptr_dw
    cmp dword [sim_ring_open],0
    je .w67_done

    ; Frame is at dma_cpu + DMA_OFF_PSP_RING + old_wptr_dw * 4
    mov rbx,[dma_cpu]
    mov eax,r12d
    shl eax,2
    lea r8,[rbx+DMA_OFF_PSP_RING+rax]   ; psp_gfx_rb_frame*
    lea r9,[rbx+DMA_OFF_PSP_CMD]        ; psp_gfx_cmd_resp*
    mov edx,[r8+PSP_RBF_FENCE_VAL]      ; fence_val
    mov eax,[r9+PSP_CMD_ID_OFF]         ; cmd_id
    inc dword [sim_cmd_count]

    cmp eax,PSP_CMD_LOAD_TOC
    je .cmd_toc
    cmp eax,PSP_CMD_SETUP_TMR
    je .cmd_tmr
    cmp eax,PSP_CMD_LOAD_ASD
    je .cmd_asd
    cmp eax,PSP_CMD_LOAD_IP_FW
    je .cmd_ipfw
    cmp eax,PSP_CMD_AUTOLOAD_RLC
    je .cmd_auto
    cmp eax,PSP_CMD_DESTROY_TMR
    je .cmd_dtmr
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0100
    jmp .write_fence
.cmd_dtmr:
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    jmp .write_fence

.cmd_toc:
%if NV23_M2_FAULT == 6
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0100
%else
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    mov dword [r9+PSP_RESP_TMR_SIZE_OFF],SIM_TMR_REQ_SIZE
%endif
    jmp .write_fence

.cmd_tmr:
    ; Enforce MP0 11.0.12 order: SMC must be loaded between LOAD_TOC and SETUP_TMR
    cmp dword [sim_smc_loaded],1
    jne .tmr_order_err
%if NV23_M2_FAULT == 7
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0200
%else
    mov dword [r9+PSP_RESP_STATUS_OFF],0
%endif
    jmp .write_fence
.tmr_order_err:
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0201
    jmp .write_fence

.cmd_asd:
    ; Enforce Linux psp_load_fw order: LOAD_ASD runs AFTER AUTOLOAD_RLC
    cmp dword [sim_autoload_done],1
    jne .asd_order_err
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    mov dword [r9+PSP_RESP_SESSION_ID_OFF],1
    jmp .write_fence
.asd_order_err:
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0400
    jmp .write_fence

.cmd_ipfw:
    ; Enforce SMC loaded first on MP0 11.0.12
    cmp dword [r9+PSP_IPFW_TYPE],PSP_FW_SMU
    jne .ipfw_non_smc
    mov dword [sim_smc_loaded],1
    jmp .ipfw_after_smc
.ipfw_non_smc:
    cmp dword [sim_smc_loaded],1
    jne .ipfw_bad_order
    cmp dword [r9+PSP_IPFW_TYPE],PSP_FW_CP_MEC
    jne .ipfw_after_smc
    cmp dword [r9+PSP_IPFW_SIZE],SIM_MEC_MAIN_SIZE
    jne .ipfw_bad_mec_sz
    jmp .ipfw_after_smc
.ipfw_bad_order:
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0301
    jmp .write_fence
.ipfw_bad_mec_sz:
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0302
    jmp .write_fence
.ipfw_after_smc:
    inc dword [sim_ipfw_count]
%if NV23_M2_FAULT == 8
    cmp dword [r9+PSP_IPFW_TYPE],PSP_FW_CP_MEC
    jne .ipfw_ok
    mov dword [r9+PSP_RESP_STATUS_OFF],0x0300
    jmp .write_fence
.ipfw_ok:
%endif
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    jmp .write_fence

.cmd_auto:
%if NV23_M2_FAULT == 9
    ; Timeout fault: do not write fence
    jmp .w67_done
%elif NV23_M2_FAULT == 10
    ; Fence ok, but RLC_RLCS_BOOTLOAD_STATUS bit 31 never sets
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    mov dword [sim_rlc_boot_stat],0
%else
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    mov dword [sim_rlc_boot_stat],RLC_BOOTLOAD_COMPLETE_MASK
    mov dword [sim_autoload_done],1
%endif

.write_fence:
    mov [rbx+DMA_OFF_PSP_FENCE],edx
.w67_done:
    pop r12
    pop rbx
.ok_wr:
    mov eax,1
    ret

sim_bar0_rd32_buf:
    push rsi
    push rdi
    ; Allow GART VRAM read-back flush window [VRAM_GART_REL_OFF .. +4096]
    mov r8,rdi
    sub r8,VRAM_GART_REL_OFF
    jb .chk_disc
    mov eax,esi
    shl rax,2
    lea r9,[r8+rax]
    cmp r9,4096
    ja .chk_disc
    mov rdi,rdx
    mov ecx,esi
    xor eax,eax
    rep stosd
    mov eax,1
    pop rdi
    pop rsi
    ret
.chk_disc:
    mov r8,SIM_DISC_OFF
    sub rdi,r8
    jb .oob
    mov eax,esi
    shl rax,2
    lea r9,[rdi+rax]
    cmp r9,DISCOVERY_TMR_SIZE
    ja .oob
    lea r8,[sim_vram_disc]
    add r8,rdi
    mov rdi,rdx
    mov rsi,r8
    mov ecx,eax
    shr ecx,2
    rep movsd
    mov eax,1
    pop rdi
    pop rsi
    ret
.oob:
    xor eax,eax
    pop rdi
    pop rsi
    ret

sim_bar0_wr32_buf:
    mov r8,rdi
    sub r8,VRAM_GART_REL_OFF
    jb .bad
    mov eax,esi
    shl rax,2
    lea r9,[r8+rax]
    cmp r9,4096
    ja .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Verify teardown stopped PSP ring and disabled both GFXHUB & MMHUB.
sim_verify_teardown:
    cmp dword [sim_ring_open],0
    jne .bad
    cmp dword [sim_gc_ctx0],0
    jne .bad
    cmp dword [sim_gc_ctx1],0
    jne .bad
    cmp dword [sim_mm_ctx0],0
    jne .bad
    cmp dword [sim_mm_ctx1],0
    jne .bad
    test dword [sim_gc_l1_tlb],1
    jnz .bad
    test dword [sim_mm_l1_tlb],1
    jnz .bad
    test dword [sim_gc_l2_cntl],1
    jnz .bad
    test dword [sim_mm_l2_cntl],1
    jnz .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

%macro SIM_IP 6-*
    dw %1
    db %2, (%0 - 5), %3, %4, %5, 0
%rep (%0 - 5)
    dd %6
%rotate 1
%endrep
%endmacro

%macro NV23_M2_SIM_DATA 0
align 8, db 0
sim_ipd_template:
    dd BINARY_SIGNATURE
    dw 1, 0, 0, SIM_IPD_TEMPLATE_SIZE
    dw sim_ipd_hdr - sim_ipd_template, 0, sim_ipd_end - sim_ipd_hdr, 0
    times 7 * 8 db 0
sim_ipd_hdr:
    dd DISCOVERY_TABLE_SIGNATURE
    dw 2, sim_ipd_end - sim_ipd_hdr
    dd 0x00001032
    dw 1, 0, sim_die0 - sim_ipd_template
    times 15 * 4 db 0
    dw 0
sim_die0:
    dw 0, 12
    SIM_IP HWID_NBIF,   0,  3, 3,  2, 0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000
    SIM_IP HWID_GC,     0, 10, 3,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA0,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA1,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_MP0,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MP1,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MMHUB,  0,  2, 1,  1, 0x0001A000, 0x02408800
    SIM_IP HWID_ATHUB,  0,  2, 1,  1, 0x00000C00, 0x02408C00
    SIM_IP HWID_OSSSYS, 0,  5, 0,  3, 0x000010A0, 0x0240A000
    SIM_IP HWID_HDP,    0,  5, 0,  3, 0x00000F20, 0x0240A400
    SIM_IP HWID_SMUIO,  0, 11, 0, 10, 0x00016800, 0x00016A00, 0x00440000, 0x02401000
    SIM_IP HWID_THM,    0, 11, 0,  8, 0x00016600, 0x02400C00
sim_ipd_end:
SIM_IPD_TEMPLATE_SIZE equ (sim_ipd_end - sim_ipd_template)
%endmacro

%macro NV23_M2_SIM_BSS 0
alignb 16
sim_gc_inv_ack: resd 1
sim_mm_inv_ack: resd 1
sim_c2p_35:     resd 1
sim_c2p_36:     resd 1
sim_c2p_64:     resd 1
sim_c2p_67:     resd 1
sim_c2p_69:     resd 1
sim_c2p_70:     resd 1
sim_c2p_71:     resd 1
sim_c2p_81:     resd 1
sim_bl_mask:    resd 1
sim_ring_open:  resd 1
sim_cmd_count:  resd 1
sim_rlc_boot_stat: resd 1
sim_ipfw_count: resd 1
sim_smc_loaded: resd 1
sim_autoload_done: resd 1
sim_gc_ctx0:    resd 1
sim_gc_ctx1:    resd 1
sim_mm_ctx0:    resd 1
sim_mm_ctx1:    resd 1
sim_gc_l1_tlb:  resd 1
sim_gc_l2_cntl: resd 1
sim_mm_l1_tlb:  resd 1
sim_mm_l2_cntl: resd 1
alignb 16
sim_vram_disc:  resb DISCOVERY_TMR_SIZE
%endmacro
