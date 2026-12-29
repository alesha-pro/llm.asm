; ============================================================================
; drivers/amd_navi23/navi23_b0_b6.inc - Shared Navi 23 bring-up stages B0..B6
;
; Shared across M2, M3, and M4 UEFI applications to avoid code duplication.
; Implements:
;   - B0: PCI display controller discovery + BAR0/BAR5 (+ optional BAR2) check
;   - B1: Pre-discovery MMIO probe (RCC_CONFIG_MEMSIZE)
;   - B2: IP_DISCOVERY read/parse + GFXHUB/MMHUB FB_LOCATION_BASE validation
;   - B3: Read-only ESP firmware load & parse (SOS, TA/ASD, SMC, RLC, MEC, SDMA)
;   - B4: Coherent DMA arena allocation + Bus Master enable
;   - B5: Context0 GART + Context1 4-level GFX10 GPUVM + full GFXHUB v2.1 &
;         MMHUB v2.0 aperture/L1/L2/fault/identity/PT programming + TLB flush
;   - B6: PSP v11.0.12 boot (KDB/SPL/SysDrv/SOS + 20ms BL/ring stalls) ->
;         KM ring -> LOAD_TOC -> SETUP_TMR -> LOAD_IP_FW (SMC first -> RLC ->
;         MEC -> SDMA) -> AUTOLOAD_RLC + wait CP_STAT==0 & RLC_RLCS_BOOTLOAD_STATUS
;         bit 31 == 1 -> LOAD_ASD
;   - NV23_TEARDOWN_BODY macro: PSP ring destroy, Bus Master off, DMA unmap/free
;   - NV23_B0_B6_RODATA / NV23_B0_B6_BSS macros parameterized by NV23_STAGE_STR
;
; Optional caller overrides (define before including):
;   NV23_STAGE_STR       String label (default 'M2')
;   DMA_ARENA_PAGES      Coherent DMA size in 4 KiB pages (default 256 = 1 MiB)
;   NV23_NEED_BAR2       Require BAR2 doorbell aperture >= 4 KiB in B0
;   NV23_EXTRA_GART_HOOK Macro invoked inside B5 right before VMHUB programming
;                        (r12 = dma_cpu, r13 = dma_dev; jumps to .fail_vm on err)
; ============================================================================

%ifndef NV23_STAGE_STR
%define NV23_STAGE_STR 'M2'
%endif
%ifndef DMA_ARENA_PAGES
%define DMA_ARENA_PAGES 256
%endif
%define DMA_ARENA_BYTES                 (DMA_ARENA_PAGES * 4096)

; Core DMA arena offsets (common across M2/M3/M4)
%define DMA_OFF_GART                    0x00000     ; 4 KiB (512 PTEs = 2 MiB GART)
%define DMA_OFF_VM_ARENA                0x01000     ; 64 KiB (16 pages for 4-lvl VMID1)
%define DMA_VM_ARENA_PAGES              16
%define DMA_OFF_PSP_RING                0x11000     ; 4 KiB PSP KM ring
%define DMA_OFF_PSP_CMD                 0x12000     ; 4 KiB PSP cmd_resp (1024 B used)
%define DMA_OFF_PSP_FENCE               0x13000     ; 4 KiB PSP fence dword
%define DMA_OFF_TEST_PAGE               0x14000     ; 4 KiB dummy/sysmem test page
%define DMA_OFF_FW_PRI                  0x20000     ; 512 KiB staging buffer (128 pages)
%define DMA_FW_PRI_MAX                  0x80000     ; 512 KiB max staging size

; Context0 flat GART aperture (2 MiB = 512 x 4 KiB pages at MC VA 0x00000000..0x001FFFFF)
%define GART_NUM_PAGES                  512
%define GART_VA_START                   0x00000000
%define GART_VA_END                     0x001fffff
%define GART_VA_PSP_RING                0x00000000  ; -> DMA_OFF_PSP_RING
%define GART_VA_PSP_CMD                 0x00001000  ; -> DMA_OFF_PSP_CMD
%define GART_VA_PSP_FENCE               0x00002000  ; -> DMA_OFF_PSP_FENCE
%define GART_VA_FW_PRI                  0x00100000  ; 1 MiB aligned! -> DMA_OFF_FW_PRI

; VRAM placements (relative to VRAM PA 0).
; Note: M2 expects the UEFI console scanout framebuffer to stay below 16 MiB
; (e.g. <= 2560x1440x4; a 3440x1440+ framebuffer reaches 16 MiB).
%define VRAM_GART_REL_OFF               0x01000000  ; 16 MiB (4 KiB Context0 GART table in VRAM)
%define VRAM_TMR_REL_OFF                0x02000000  ; 32 MiB (PSP TMR)
%define VRAM_TMR_DEFAULT_SZ             0x00400000  ; 4 MiB fallback if TOC omits size

; Firmware file buffers (max sizes matching real dimgrey_cavefish binaries + margin)
%define FW_MAX_SOS                      262144      ; 256 KiB (real 210 KiB)
%define FW_MAX_TA                       327680      ; 320 KiB (real 259 KiB)
%define FW_MAX_SMC                      327680      ; 320 KiB (real 245 KiB)
%define FW_MAX_RLC                      196608      ; 192 KiB (real 137 KiB)
%define FW_MAX_MEC                      327680      ; 320 KiB (real 268 KiB)
%define FW_MAX_SDMA                     65536       ; 64 KiB  (real 34 KiB)
%define MAX_RLC_ITEMS                   16

; ----------------------------------------------------------------------------
; B0: Locate Navi 23 PCI display controller and validate BAR0/BAR5 (+ BAR2).
; ----------------------------------------------------------------------------
step_b0_pci:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b0_hdr
    mov byte [found_gpu],0
    lea rdi,[bar_base]
    xor eax,eax
    mov ecx,18
    rep stosq

    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    jns .located
    say k_fail_b0_loc
    xor eax,eax
    jmp .out

.located:
    xor ebx,ebx
.scan:
    cmp rbx,[handle_count]
    jae .scan_done
    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .next_handle

    xor edx,edx
    lea r8,[cfg_id]
    call cfg_read32
    js .next_handle
    mov edx,8
    lea r8,[cfg_class]
    call cfg_read32
    js .next_handle

%ifdef NV23_SIM
    cmp dword [cfg_id],NV23_SIM_ID
    jne .next_handle
    mov eax,0x73ff1002
    call gpu_match_pci_id
    mov [sku_entry],rax
    mov byte [found_gpu],1
    jmp .scan_done
%else
    cmp byte [cfg_class+3],3
    jne .next_handle
    mov eax,[cfg_id]
    call gpu_match_pci_id
    test rax,rax
    jz .next_handle
    mov [sku_entry],rax
    mov byte [found_gpu],1
    jmp .scan_done
%endif

.next_handle:
    inc rbx
    jmp .scan

.scan_done:
    mov rdi,[handles]
    test rdi,rdi
    jz .chk_found
    boot_call BS_FREE_POOL
.chk_found:
    cmp byte [found_gpu],0
    jne .inspect
    say k_no_gpu
    xor eax,eax
    jmp .out

.inspect:
%ifdef NV23_SIM
    call sim_setup
%endif
    mov edx,4
    lea r8,[cfg_cmd]
    call cfg_read32
%ifdef NV23_SIM
    call sim_patch_cfg
%endif
    test word [cfg_cmd],2
    jnz .bars
    say k_fail_b0_dec
    xor eax,eax
    jmp .out

.bars:
    xor r12d,r12d
.bar_lp:
    mov rdi,[pci_io]
    mov esi,r12d
    xor edx,edx
    lea rcx,[bar_desc_ptr]
    mov rax,[rdi+PCI_IO_GET_BAR_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .next_bar
    call record_bar
    mov rdi,[bar_desc_ptr]
    boot_call BS_FREE_POOL
.next_bar:
    inc r12d
    cmp r12d,6
    jb .bar_lp

%ifdef NV23_SIM
    call sim_setup_bars
%endif

    ; Dynamically resolve UEFI PciIo BAR indices (EDK2 compresses 64-bit BARs:
    ; VRAM=0, Doorbell=1, IO=2, MMIO=3; raw PCI/SIM uses 0, 2, 5).
    mov dword [vram_bar_idx],-1
    mov dword [db_bar_idx],-1
    mov dword [mmio_bar_idx],-1
    xor r12d,r12d
.resolve_bars:
    lea r13,[bar_len]
    mov rax,[r13+r12*8]
    test rax,rax
    jz .next_rbar
    lea r13,[bar_flags]
    mov r14,[r13+r12*8]
    test r14b,1                         ; skip I/O BARs
    jnz .next_rbar
    test r14b,2                         ; prefetchable vs non-prefetchable MEM
    jnz .rbar_pref
    cmp rax,NV23_MMIO_MIN_LEN
    jb .next_rbar
    cmp dword [mmio_bar_idx],-1
    jne .next_rbar
    mov [mmio_bar_idx],r12d
    jmp .next_rbar
.rbar_pref:
    cmp dword [vram_bar_idx],-1
    jne .rbar_db
    cmp rax,0x10000000
    jb .rbar_db
    mov [vram_bar_idx],r12d
    jmp .next_rbar
.rbar_db:
    cmp dword [db_bar_idx],-1
    jne .next_rbar
    cmp rax,0x1000
    jb .next_rbar
    mov [db_bar_idx],r12d
.next_rbar:
    inc r12d
    cmp r12d,6
    jb .resolve_bars

    cmp dword [mmio_bar_idx],-1
    je .fail_bar
    cmp dword [vram_bar_idx],-1
    je .fail_bar
%ifdef NV23_NEED_BAR2
    cmp dword [db_bar_idx],-1
    je .fail_bar
%endif

    say k_b0_ok
    mov eax,1
    jmp .out
.fail_bar:
    say k_fail_b0_bar
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

record_bar:
    mov r13,[bar_desc_ptr]
    cmp byte [r13],0x8a
    jne .done
    mov rax,[r13+38]
    test rax,rax
    jz .done
    lea rcx,[bar_len]
    mov [rcx+r12*8],rax
    mov rax,[r13+14]
    lea rcx,[bar_base]
    mov [rcx+r12*8],rax
    xor eax,eax
    cmp byte [r13+3],0
    je .mem
    or al,1
    jmp .st_fl
.mem:
    mov dl,[r13+5]                      ; TypeSpecificFlags (bits 2:1 = cache)
    and dl,6
    cmp dl,6
    jne .st_fl
    or al,2                             ; prefetchable
.st_fl:
    lea rcx,[bar_flags]
    mov [rcx+r12*8],rax
.done:
    ret

; ----------------------------------------------------------------------------
; B1: Pre-discovery MMIO check (RCC_CONFIG_MEMSIZE).
; ----------------------------------------------------------------------------
step_b1_mmio_pre:
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 B -> aligned

    mov edi,mmRCC_CONFIG_MEMSIZE*4
    call bar5_rd32
    test edx,edx
    jnz .err
    cmp eax,0xffffffff
    je .err
    test eax,eax
    jz .err
    cmp eax,65536
    ja .err
    mov [vram_mib],eax
    mov ebx,eax
    mov rax,rbx
    shl rax,20
    mov [vram_bytes],rax
    sub rax,DISCOVERY_TMR_OFFSET
    mov [disc_vram_off],rax

    say k_b1_vram
    mov eax,[vram_mib]
    call print_dec
    say k_mib_nl
    mov eax,1
    jmp .out
.err:
    say k_fail_b1
    xor eax,eax
.out:
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B2: Read & parse 10 KiB IP_DISCOVERY and validate GFXHUB/MMHUB FB_LOCATION.
; ----------------------------------------------------------------------------
step_b2_discovery:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    mov eax,[vram_bar_idx]
    lea rcx,[bar_len]
    mov rax,[rcx+rax*8]
    cmp rax,[vram_bytes]
    jb .use_mmidx

    ; Direct BAR0 read
    mov r12,[disc_vram_off]
    lea r13,[disc_buf]
    mov r14d,DISCOVERY_TMR_SIZE/4
.bar0_lp:
    test r14d,r14d
    jz .parse
    mov ebx,r14d
    cmp ebx,BAR0_READ_CHUNK_DW
    jbe .cnt_ok
    mov ebx,BAR0_READ_CHUNK_DW
.cnt_ok:
    mov rdi,r12
    mov esi,ebx
    mov rdx,r13
    call bar0_rd32_buf
    test eax,eax
    jz .fail_rd
    mov eax,ebx
    shl eax,2
    add r12,rax
    add r13,rax
    sub r14d,ebx
    jmp .bar0_lp

.use_mmidx:
    mov r12,[disc_vram_off]
    lea r13,[disc_buf]
    mov r14d,DISCOVERY_TMR_SIZE/4
.mm_lp:
    test r14d,r14d
    jz .parse
    mov edi,mmMM_INDEX_HI*4
    mov rsi,r12
    shr rsi,31
    call bar5_wr32
    test eax,eax
    jz .fail_rd
    mov edi,mmMM_INDEX*4
    mov esi,r12d
    and esi,0x7fffffff
    or esi,MM_INDEX_VRAM_APERTURE
    call bar5_wr32
    test eax,eax
    jz .fail_rd
    mov edi,mmMM_DATA*4
    call bar5_rd32
    test edx,edx
    jnz .fail_rd
    mov [r13],eax
    add r12,4
    add r13,4
    dec r14d
    jmp .mm_lp

.parse:
    lea rdi,[disc_buf]
    mov esi,DISCOVERY_TMR_SIZE
    lea rdx,[disc_info]
    call nv23_parse_discovery
    test eax,eax
    jnz .fail_parse

    ; Read FB_LOCATION_BASE from both GFXHUB and MMHUB (bits [15:0] << 24)
    mov edi,NV23_SLOT_GC
    mov esi,regGCMC_VM_FB_LOCATION_BASE_IDX
    mov edx,regGCMC_VM_FB_LOCATION_BASE
    call ip_rd32
    test edx,edx
    jnz .fail_rd
    and eax,0xffff
    mov r12d,eax                        ; GC fb_base >> 24

    mov edi,NV23_SLOT_MMHUB
    mov esi,regMMMC_VM_FB_LOCATION_BASE_IDX
    mov edx,regMMMC_VM_FB_LOCATION_BASE
    call ip_rd32
    test edx,edx
    jnz .fail_rd
    and eax,0xffff
    cmp eax,r12d
    jne .fail_fb                        ; GFXHUB and MMHUB disagree on FB base

    mov eax,r12d
    shl rax,24
    cmp rax,GART_VA_END + 1
    jb .fail_fb                         ; FB base would overlap GART 0x0..0x1FFFFF
    mov [fb_mc_base],rax
    add rax,[vram_bytes]
    dec rax
    mov [fb_mc_end],rax

    say k_b2_ok
    mov eax,1
    jmp .out

.fail_rd:
    say k_fail_b2_rd
    xor eax,eax
    jmp .out
.fail_fb:
    say k_fail_b2_fb
    xor eax,eax
    jmp .out
.fail_parse:
    mov ebx,eax
    say k_fail_b2_parse
    mov eax,ebx
    call print_dec
    say k_nl
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B3: Load and parse signed firmware containers (SOS, TA/ASD, SMC, RLC, MEC, SDMA).
; ----------------------------------------------------------------------------
step_b3_load_fw:
    push rbx
    push r12
    push r13
    sub rsp,16                          ; 24 + 16 = 40 B -> aligned

    say k_b3_hdr
%ifdef NV23_M2_ESP_TEST
%define NV23_USE_ESP_READ 1
%elifndef NV23_SIM
%define NV23_USE_ESP_READ 1
%endif
%ifndef NV23_USE_ESP_READ
    call sim_load_firmwares
%else
    ; Open ESP root volume via LoadedImage -> SimpleFileSystem
    mov rdi,[image_handle]
    lea rsi,[loaded_img_guid]
    lea rdx,[loaded_img]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail_fs

    mov rdi,[loaded_img]
    mov rdi,[rdi+LOADED_IMAGE_DEVICE]
    lea rsi,[sfs_guid]
    lea rdx,[sfs_proto]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail_fs

    mov rdi,[sfs_proto]
    lea rsi,[esp_root]
    mov rax,[rdi+SFS_OPEN_VOLUME]
    call efi_call
    test rax,rax
    js .fail_fs

    ; Load all 6 firmware blobs read-only
    lea rdi,[u16_fw_sos]
    lea rsi,[fw_sos_buf]
    mov edx,FW_MAX_SOS
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_sos_len],eax

    lea rdi,[u16_fw_ta]
    lea rsi,[fw_ta_buf]
    mov edx,FW_MAX_TA
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_ta_len],eax

    lea rdi,[u16_fw_smc]
    lea rsi,[fw_smc_buf]
    mov edx,FW_MAX_SMC
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_smc_len],eax

    lea rdi,[u16_fw_rlc]
    lea rsi,[fw_rlc_buf]
    mov edx,FW_MAX_RLC
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_rlc_len],eax

    lea rdi,[u16_fw_mec]
    lea rsi,[fw_mec_buf]
    mov edx,FW_MAX_MEC
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_mec_len],eax

    lea rdi,[u16_fw_sdma]
    lea rsi,[fw_sdma_buf]
    mov edx,FW_MAX_SDMA
    call esp_read_file
    test eax,eax
    jz .fail_load_close
    mov [fw_sdma_len],eax

    mov rdi,[esp_root]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
%endif

    ; Parse all 6 containers with navi23_ucode.inc
    lea rdi,[fw_sos_buf]
    mov esi,[fw_sos_len]
    lea rdx,[sos_info]
    call nv23_parse_sos_fw
    test eax,eax
    jnz .fail_parse

    lea rdi,[fw_ta_buf]
    mov esi,[fw_ta_len]
    lea rdx,[asd_item]
    call nv23_parse_ta_fw
    test eax,eax
    jnz .fail_parse

    lea rdi,[fw_smc_buf]
    mov esi,[fw_smc_len]
    lea rdx,[smc_item]
    call nv23_parse_smc_fw
    test eax,eax
    jz .fail_parse

    lea rdi,[fw_rlc_buf]
    mov esi,[fw_rlc_len]
    lea rdx,[rlc_items]
    mov ecx,MAX_RLC_ITEMS
    call nv23_parse_rlc_fw
    test eax,eax
    jle .fail_parse
    mov [rlc_item_cnt],eax

    lea rdi,[fw_mec_buf]
    mov esi,[fw_mec_len]
    lea rdx,[mec_items]
    call nv23_parse_mec_fw
    test eax,eax
    jle .fail_parse
    mov [mec_item_cnt],eax

    lea rdi,[fw_sdma_buf]
    mov esi,[fw_sdma_len]
    lea rdx,[sdma_items]
    call nv23_parse_sdma_fw
    test eax,eax
    jle .fail_parse
    mov [sdma_item_cnt],eax

    say k_b3_parsed
    mov eax,[rlc_item_cnt]
    call print_dec
    say k_b3_mec
    mov eax,[mec_item_cnt]
    call print_dec
    say k_b3_sdma
    mov eax,[sdma_item_cnt]
    call print_dec
    say k_nl
    say k_b3_ok
    mov eax,1
    jmp .out

%ifdef NV23_USE_ESP_READ
.fail_load_close:
    mov rdi,[esp_root]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
.fail_fs:
    say k_fail_b3_io
    xor eax,eax
    jmp .out
%endif
.fail_parse:
    say k_fail_b3_parse
    xor eax,eax
.out:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

%ifndef NV23_USE_ESP_READ
%else
; esp_read_file(rdi = utf16 path, rsi = dst_buf, edx = max_bytes) -> eax = bytes or 0
esp_read_file:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned
    mov r12,rsi                         ; dst
    mov r13d,edx                        ; max

    mov rsi,rdi                         ; path
    mov rdi,[esp_root]
    lea rdx,[cur_file]
    xchg rsi,rdx                        ; rdi=root, rsi=&cur_file, rdx=path
    mov rcx,FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+FILE_OPEN]
    call efi_call
    test rax,rax
    js .fail

    mov qword [finfo_sz],256
    mov rdi,[cur_file]
    lea rsi,[file_info_guid]
    lea rdx,[finfo_sz]
    lea rcx,[finfo_buf]
    mov rax,[rdi+FILE_GET_INFO]
    call efi_call
    test rax,rax
    js .close_fail

    mov r14,[finfo_buf+FILE_INFO_SIZE]
    test r14,r14
    jz .close_fail
    cmp r14,r13
    ja .close_fail

    xor ebx,ebx
.rd_lp:
    cmp rbx,r14
    jae .rd_done
    mov rax,r14
    sub rax,rbx
    cmp rax,65536
    jbe .ch_ok
    mov eax,65536
.ch_ok:
    mov [rd_chunk],rax
    mov rdi,[cur_file]
    lea rsi,[rd_chunk]
    lea rdx,[r12+rbx]
    mov rax,[rdi+FILE_READ]
    call efi_call
    test rax,rax
    js .close_fail
    mov rax,[rd_chunk]
    test rax,rax
    jz .close_fail
    add rbx,rax
    jmp .rd_lp

.rd_done:
    mov rdi,[cur_file]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
    mov eax,r14d
    jmp .out

.close_fail:
    mov rdi,[cur_file]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
.fail:
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; B4: Allocate coherent DMA arena, map for Bus Master, enable Bus Master.
; ----------------------------------------------------------------------------
step_b4_dma_bm:
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 B -> aligned

    say k_b4_hdr
    mov rdi,[pci_io]
    mov esi,ALLOCATE_ANY_PAGES
    mov edx,EFI_BOOT_SERVICES_DATA
    mov ecx,DMA_ARENA_PAGES
    lea r8,[dma_cpu]
    xor r9d,r9d
    mov rax,[rdi+PCI_IO_ALLOCATE_BUFFER]
    call efi_call
    test rax,rax
    js .fail_alloc
    mov byte [dma_alloced],1

    mov rdi,[dma_cpu]
    xor eax,eax
    mov ecx,DMA_ARENA_BYTES/8
    rep stosq

    mov qword [dma_map_len],DMA_ARENA_BYTES
    mov rdi,[pci_io]
    mov esi,OP_BUS_MASTER_COMMON_BUFFER
    mov rdx,[dma_cpu]
    lea rcx,[dma_map_len]
    lea r8,[dma_dev]
    lea r9,[dma_map]
    mov rax,[rdi+PCI_IO_MAP]
    call efi_call
    test rax,rax
    js .fail_map
    mov byte [dma_mapped],1
    cmp qword [dma_map_len],DMA_ARENA_BYTES
    jb .fail_map

    mov rdi,[pci_io]
    mov esi,ATTR_ENABLE
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .fail_bm
    mov byte [bm_enabled],1

    say k_b4_dma
    mov rax,[dma_dev]
    mov ecx,16
    call print_hex
    say k_nl
    say k_b4_ok
    mov eax,1
    jmp .out

.fail_alloc:
    say k_fail_b4_alloc
    xor eax,eax
    jmp .out
.fail_map:
    say k_fail_b4_map
    xor eax,eax
    jmp .out
.fail_bm:
    say k_fail_b4_bm
    xor eax,eax
.out:
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B5: Build Context0 flat GART + Context1 4-level GFX10 GPUVM tables,
; self-verify walk, program full GFXHUB v2.1 + MMHUB v2.0 (AGP, System
; Aperture, Protection Fault, L1 TLB, L2 Cache CNTL..5, Identity disable,
; Context0/1 PT + CNTL), and flush TLBs.
; ----------------------------------------------------------------------------
step_b5_gpuvm:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b5_hdr
    mov r12,[dma_cpu]                   ; GART table CPU ptr at DMA_OFF_GART (0)
    mov r13,[dma_dev]                   ; base device PA

    ; GART_VA_PSP_RING -> dma_dev + DMA_OFF_PSP_RING
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    mov edx,GART_VA_PSP_RING
    lea rcx,[r13+DMA_OFF_PSP_RING]
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm

    ; GART_VA_PSP_CMD -> dma_dev + DMA_OFF_PSP_CMD
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    mov edx,GART_VA_PSP_CMD
    lea rcx,[r13+DMA_OFF_PSP_CMD]
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm

    ; GART_VA_PSP_FENCE -> dma_dev + DMA_OFF_PSP_FENCE
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    mov edx,GART_VA_PSP_FENCE
    lea rcx,[r13+DMA_OFF_PSP_FENCE]
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm

    ; 128 x 4 KiB pages for 512 KiB fw_pri at 1 MiB-aligned GART_VA_FW_PRI
    xor ebx,ebx
.fw_gart_lp:
    cmp ebx,DMA_FW_PRI_MAX/4096
    jae .fw_gart_done
    mov eax,ebx
    shl eax,12
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    lea rdx,[rax+GART_VA_FW_PRI]
    lea rcx,[r13+DMA_OFF_FW_PRI]
    add rcx,rax
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
    inc ebx
    jmp .fw_gart_lp
.fw_gart_done:

%ifmacro NV23_EXTRA_GART_HOOK
    NV23_EXTRA_GART_HOOK
%endif

    ; 2. Build Context1 4-level GFX10 GPUVM tables in DMA_OFF_VM_ARENA
    lea rdi,[vm_ctx]
    lea rsi,[r12+DMA_OFF_VM_ARENA]
    lea rdx,[r13+DMA_OFF_VM_ARENA]
    mov ecx,DMA_VM_ARENA_PAGES
    mov r8,NV23_PDE_SYSMEM
    call nv23_vm_init
    test eax,eax
    jz .fail_vm

    ; Map a 2 MiB VRAM huge page at VA 0x00000001_00000000 -> PA 0x00400000
    lea rdi,[vm_ctx]
    mov rsi,0x0000000100000000
    mov rdx,0x0000000000400000
    mov ecx,21
    mov r8,NV23_PTE_VRAM_RWX
    call nv23_vm_map
    test eax,eax
    jz .fail_vm

    ; Map a 4 KiB coherent sysmem page at VA 0x00000010_00000000 -> dma_dev+DMA_OFF_TEST_PAGE
    lea rdi,[vm_ctx]
    mov rsi,0x0000001000000000
    lea rdx,[r13+DMA_OFF_TEST_PAGE]
    mov ecx,12
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_vm_map
    test eax,eax
    jz .fail_vm

    ; Self-verify both 2 MiB and 4 KiB mappings via nv23_vm_walk
    lea rdi,[vm_ctx]
    mov rsi,0x0000000100123456
    lea rdx,[walk_pa]
    lea rcx,[walk_flags]
    lea r8,[walk_shift]
    call nv23_vm_walk
    test eax,eax
    jz .fail_vm
    cmp dword [walk_shift],21
    jne .fail_vm
    mov rax,0x0000000000523456
    cmp [walk_pa],rax
    jne .fail_vm

    lea rdi,[vm_ctx]
    mov rsi,0x0000001000000789
    lea rdx,[walk_pa]
    lea rcx,[walk_flags]
    lea r8,[walk_shift]
    call nv23_vm_walk
    test eax,eax
    jz .fail_vm
    cmp dword [walk_shift],12
    jne .fail_vm
    lea rax,[r13+DMA_OFF_TEST_PAGE+0x789]
    cmp [walk_pa],rax
    jne .fail_vm

    sfence                              ; commit GART/GPUVM tables before enabling hubs

    ; Copy 4 KiB Context0 GART table to VRAM (matching Linux amdgpu_gart_table_vram_alloc)
%ifdef NV23_NEED_BAR0_WR
    mov rdi,VRAM_GART_REL_OFF
    mov esi,1024                        ; 1024 dwords = 4 KiB (512 PTEs)
    mov rdx,r12                         ; src = dma_cpu + DMA_OFF_GART
    call bar0_wr32_buf
    test eax,eax
    jz .fail_hw
    ; BAR0 read-back from last GART dword to flush PCIe posted writes
    mov rdi,VRAM_GART_REL_OFF + 0xffc
    mov esi,1
    lea rdx,[io_u32]
    call bar0_rd32_buf
    test eax,eax
    jz .fail_hw
%endif

    ; HDP v5.0 init & flush (matching hdp_v5_0_init_registers + invalidate_hdp)
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_MISC_CNTL
    mov ecx,HDP_MISC_FLUSH_INVAL_MASK
    mov r8d,HDP_MISC_FLUSH_INVAL_MASK
    call ip_rmw32
    test eax,eax
    jz .fail_hw
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    mov ecx,1
    call ip_wr32
    test eax,eax
    jz .fail_hw
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    call ip_rd32
    test edx,edx
    jnz .fail_hw

    say k_b5_walk_ok
    mov eax,[vm_ctx+VM_CTX_USED_PAGES]
    call print_dec
    say k_pages_nl

    ; 3. Program full GFXHUB v2.1 and MMHUB v2.0 (matching gfxhub_v2_1.c + mmhub_v2_0.c)
%ifdef NV23_NEED_BAR0_WR
    mov rdi,VRAM_GART_REL_OFF | AMDGPU_PTE_VALID ; VRAM GART root PA | VALID
%else
    mov rdi,r13
    or rdi,NV23_PDE_SYSMEM              ; sysmem GART root
%endif
    mov rsi,[vm_ctx+VM_CTX_ROOT_GPU]
    or rsi,NV23_PDE_SYSMEM              ; rsi = ctx1 4-lvl PDB2 root
    lea rdx,[r13+DMA_OFF_TEST_PAGE]     ; rdx = dummy fault page PA
    mov ecx,NV23_SLOT_GC
    call vmhub_program_all
    test eax,eax
    jz .fail_hw

%ifdef NV23_NEED_BAR0_WR
    mov rdi,VRAM_GART_REL_OFF | AMDGPU_PTE_VALID
%else
    mov rdi,r13
    or rdi,NV23_PDE_SYSMEM
%endif
    mov rsi,[vm_ctx+VM_CTX_ROOT_GPU]
    or rsi,NV23_PDE_SYSMEM
    lea rdx,[r13+DMA_OFF_TEST_PAGE]
    mov ecx,NV23_SLOT_MMHUB
    call vmhub_program_all
    test eax,eax
    jz .fail_hw

    ; 4. Invalidate GFXHUB & MMHUB TLBs for VMID 0 & 1 (bounded poll)
    mov edi,NV23_SLOT_GC
    mov esi,regGCVM_INVALIDATE_ENG0_REQ
    mov edx,regGCVM_INVALIDATE_ENG0_ACK
    call vmhub_flush_tlb
    test eax,eax
    jz .fail_tlb

    mov edi,NV23_SLOT_MMHUB
    mov esi,regMMVM_INVALIDATE_ENG0_REQ
    mov edx,regMMVM_INVALIDATE_ENG0_ACK
    call vmhub_flush_tlb
    test eax,eax
    jz .fail_tlb

    say k_b5_ok
    mov eax,1
    jmp .out

.fail_vm:
    say k_fail_b5_vm
    xor eax,eax
    jmp .out
.fail_hw:
    say k_fail_b5_hw
    xor eax,eax
    jmp .out
.fail_tlb:
    say k_fail_b5_tlb
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; vmhub_program_all(rdi = ctx0_root, rsi = ctx1_root, rdx = dummy_pa, ecx = slot)
; Programs full GFXHUB v2.1 (slot=GC) or MMHUB v2.0 (slot=MMHUB):
;   AGP off, System Aperture, Fault Default + CNTL2, L1 TLB CNTL, L2 CNTL..5,
;   Identity Aperture off, Context0 GART + Context1 4-lvl PT + CNTL.
; Returns eax = 1 ok / 0 err.
; ----------------------------------------------------------------------------
vmhub_program_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                           ; 48 + 8 = 56 B -> 16-byte aligned

    mov r12,rdi                         ; ctx0_root
    mov r13,rsi                         ; ctx1_root
    mov r14,rdx                         ; dummy_pa
    mov r15d,ecx                        ; slot (NV23_SLOT_GC or NV23_SLOT_MMHUB)

    ; Select register table pointer in rbp (GC vs MMHUB)
    mov byte [vm_up],1
    lea rbp,[vmhub_gc_regs]
    cmp r15d,NV23_SLOT_GC
    je .regs_ok
    lea rbp,[vmhub_mm_regs]
.regs_ok:

%macro VH_WR 2
    mov edi,r15d
    xor esi,esi
    movzx edx,word [rbp+%1*2]
    mov ecx,%2
    call ip_wr32
    test eax,eax
    jz .err
%endmacro

%macro VH_RMW 3
    mov edi,r15d
    xor esi,esi
    movzx edx,word [rbp+%1*2]
    mov ecx,%2
    mov r8d,%3
    call ip_rmw32
    test eax,eax
    jz .err
%endmacro

    ; 1. Context0 flat GART (depth 0) - FIRST (matching mmhub_v2_0_gart_enable)
    VH_WR 22, r12d                      ; CTX0_PT_BASE_LO
    mov rax,r12
    shr rax,32
    VH_WR 23, eax                       ; CTX0_PT_BASE_HI
    VH_WR 24, GART_VA_START >> 12       ; CTX0_PT_START_LO
    VH_WR 25, 0                         ; CTX0_PT_START_HI
    VH_WR 26, GART_VA_END >> 12         ; CTX0_PT_END_LO
    VH_WR 27, 0                         ; CTX0_PT_END_HI

    ; 2. Disable AGP aperture (BOT > TOP)
    VH_WR 0, 0                          ; AGP_BASE = 0
    VH_WR 1, 0xffffffff                 ; AGP_BOT = max
    VH_WR 2, 0                          ; AGP_TOP = 0

    ; 3. System aperture (FB range >> 18, default page = VRAM offset 0)
    mov rax,[fb_mc_base]
    shr rax,18
    VH_WR 3, eax                        ; SYS_APER_LOW
    mov rax,[fb_mc_end]
    shr rax,18
    VH_WR 4, eax                        ; SYS_APER_HIGH
    VH_WR 5, 0                          ; SYS_APER_DEF_LSB
    VH_WR 6, 0                          ; SYS_APER_DEF_MSB

    ; 4. Protection fault default address + CNTL2
    mov rax,r14
    shr rax,12
    VH_WR 7, eax                        ; L2_FAULT_DEF_LO
    mov rax,r14
    shr rax,44
    VH_WR 8, eax                        ; L2_FAULT_DEF_HI
    mov r8d,GCVM_FAULT_CNTL2_SET
    cmp r15d,NV23_SLOT_GC
    je .flt_set
    mov r8d,MMVM_FAULT_CNTL2_SET
.flt_set:
    mov edi,r15d
    xor esi,esi
    movzx edx,word [rbp+9*2]            ; L2_FAULT_CNTL2
    mov ecx,r8d
    call ip_rmw32
    test eax,eax
    jz .err

    ; 5. L1 TLB control (ENABLE_L1_TLB=1, SYS_ACCESS=3, ADV_DRV=1, MTYPE=UC)
    VH_RMW 10, VM_L1_TLB_CLR, VM_L1_TLB_SET

    ; 6. L2 cache controls (CNTL..CNTL5, RMW preserving hardware reset defaults)
    VH_RMW 11, VM_L2_CNTL_CLR, VM_L2_CNTL_SET
    VH_RMW 12, VM_L2_CNTL2_SET, VM_L2_CNTL2_SET
    VH_RMW 13, VM_L2_CNTL3_CLR, VM_L2_CNTL3_SET
    VH_RMW 14, VM_L2_CNTL4_CLR, 0
    VH_RMW 15, VM_L2_CNTL5_CLR, 0

    ; 7. Enable Context0 (RMW: ENABLE=1, DEPTH=0, RETRY=0)
    VH_RMW 34, 0x00000087, VM_CTX0_CNTL_ENABLE

    ; 8. Disable Context1 identity aperture (low > high, offset = 0)
    VH_WR 16, 0xffffffff                ; ID_APER_LOW_LO
    VH_WR 17, 0x0000000f                ; ID_APER_LOW_HI
    VH_WR 18, 0                         ; ID_APER_HIGH_LO
    VH_WR 19, 0                         ; ID_APER_HIGH_HI
    VH_WR 20, 0                         ; ID_PHYS_OFF_LO
    VH_WR 21, 0                         ; ID_PHYS_OFF_HI

    ; 9. Context1 4-level GPUVM (depth 3) + invalidation range (full 48-bit)
    VH_WR 28, r13d                      ; CTX1_PT_BASE_LO
    mov rax,r13
    shr rax,32
    VH_WR 29, eax                       ; CTX1_PT_BASE_HI
    VH_WR 30, 0                         ; CTX1_PT_START_LO
    VH_WR 31, 0                         ; CTX1_PT_START_HI
    VH_WR 32, 0xffffffff                ; CTX1_PT_END_LO
    VH_WR 33, 0x0000000f                ; CTX1_PT_END_HI
    VH_WR 35, VM_CTX1_CNTL_4LVL         ; CONTEXT1_CNTL
    VH_WR 36, 0xffffffff                ; INVALIDATE_ENG0_RANGE_LO
    VH_WR 37, 0x0000001f                ; INVALIDATE_ENG0_RANGE_HI

    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; vmhub_disable_all() -> eax = 1 ok / 0 err
; Disables Context0/1, L1 TLB, and L2 cache on GFXHUB v2.1 and MMHUB v2.0
; before Bus Master disable (matching gfxhub_v2_1/mmhub_v2_0_gart_disable).
vmhub_disable_all:
    push rbx
    push rbp
    push r12
    sub rsp,8                           ; 24 + 8 = 32 B -> 16-byte aligned
    mov ebx,1
    mov r12d,NV23_SLOT_GC
    lea rbp,[vmhub_gc_regs]
.hub_lp:
    ; CONTEXT0_CNTL = 0, CONTEXT1_CNTL = 0
    mov edi,r12d
    xor esi,esi
    movzx edx,word [rbp+34*2]
    xor ecx,ecx
    call ip_wr32
    and ebx,eax

    mov edi,r12d
    xor esi,esi
    movzx edx,word [rbp+35*2]
    xor ecx,ecx
    call ip_wr32
    and ebx,eax

    ; MX_L1_TLB_CNTL: clear ENABLE_L1_TLB (bit 0), set SYSTEM_ACCESS_MODE = 3 (0x18)
    mov edi,r12d
    xor esi,esi
    movzx edx,word [rbp+10*2]
    mov ecx,0x00000019
    mov r8d,0x00000018
    call ip_rmw32
    and ebx,eax

    ; L2_CNTL: clear ENABLE_L2_CACHE (bit 0)
    mov edi,r12d
    xor esi,esi
    movzx edx,word [rbp+11*2]
    mov ecx,0x00000001
    xor r8d,r8d
    call ip_rmw32
    and ebx,eax

    cmp r12d,NV23_SLOT_MMHUB
    je .done
    mov r12d,NV23_SLOT_MMHUB
    lea rbp,[vmhub_mm_regs]
    jmp .hub_lp
.done:
    mov eax,ebx
    add rsp,8
    pop r12
    pop rbp
    pop rbx
    ret

; vmhub_flush_tlb(edi = slot, esi = req_reg, edx = ack_reg) -> eax = 1 ok / 0 timeout
vmhub_flush_tlb:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned
    mov r12d,edi                        ; slot
    mov r13d,esi                        ; req_reg
    mov r14d,edx                        ; ack_reg

    mov edi,r12d
    xor esi,esi
    mov edx,r13d
    mov ecx,VM_INV_REQ_VMID0_1
    call ip_wr32
    test eax,eax
    jz .tmo

    mov ebx,200                         ; 200 ms timeout
.poll:
    mov edi,r12d
    xor esi,esi
    mov edx,r14d
    call ip_rd32
    test edx,edx
    jnz .tmo
    and eax,3                           ; ACK bits for VMID 0 & 1
    cmp eax,3
    je .ok
    mov edi,1000
    boot_call BS_STALL
    dec ebx
    jnz .poll
.tmo:
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B6: PSP v11.0.12 boot + KM ring + TMR + IP FWs (SMC/RLC/MEC/SDMA) +
;     AUTOLOAD_RLC (wait CP_STAT==0 & RLC_RLCS_BOOTLOAD_STATUS bit 31) + ASD
; ----------------------------------------------------------------------------
step_b6_psp_boot:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned

    say k_b6_hdr
    mov dword [psp_fence_seq],0
    mov dword [psp_fw_loaded],0
    mov byte [tmr_up],0

    ; 1. Check SOS sign-of-life (C2PMSG_81 != 0 -> SOS already alive)
    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_81
    call ip_rd32
    test edx,edx
    jnz .fail_bl
    test eax,eax
    jnz .sos_already_up

    ; Load KDB -> SPL -> SYSDRV -> SOS via PSP bootloader (C2PMSG_36/35)
    lea r12,[sos_info]
    cmp dword [r12+NV23_SOS_KDB+NV23_BIN_SIZE],0
    je .do_spl
    mov edi,[r12+NV23_SOS_KDB+NV23_BIN_OFF]
    mov esi,[r12+NV23_SOS_KDB+NV23_BIN_SIZE]
    mov edx,PSP_BL_LOAD_KEY_DATABASE
    call psp_bl_load
    test eax,eax
    jz .fail_bl

.do_spl:
    cmp dword [r12+NV23_SOS_SPL+NV23_BIN_SIZE],0
    je .do_sysdrv
    mov edi,[r12+NV23_SOS_SPL+NV23_BIN_OFF]
    mov esi,[r12+NV23_SOS_SPL+NV23_BIN_SIZE]
    mov edx,PSP_BL_LOAD_TOS_SPL_TABLE
    call psp_bl_load
    test eax,eax
    jz .fail_bl

.do_sysdrv:
    mov edi,[r12+NV23_SOS_SYSDRV+NV23_BIN_OFF]
    mov esi,[r12+NV23_SOS_SYSDRV+NV23_BIN_SIZE]
    mov edx,PSP_BL_LOAD_SYSDRV
    call psp_bl_load
    test eax,eax
    jz .fail_bl

    ; Load SOS and wait for C2PMSG_81 sign-of-life to become nonzero
    mov edi,[r12+NV23_SOS_SOS+NV23_BIN_OFF]
    mov esi,[r12+NV23_SOS_SOS+NV23_BIN_SIZE]
    call psp_bl_load_sos
    test eax,eax
    jz .fail_sos
    say k_b6_sos_booted
    jmp .create_ring

.sos_already_up:
    say k_b6_sos_alive

.create_ring:
    ; 2. Create PSP KM (GPCOM) ring via C2PMSG_64/69/70/71
    call psp_ring_create
    test eax,eax
    jz .fail_ring
    mov byte [psp_ring_up],1
    say k_b6_ring_ok

    ; 3. LOAD_TOC -> query required TMR size
    mov dword [tmr_size],VRAM_TMR_DEFAULT_SZ
    lea r12,[sos_info]
    mov esi,[r12+NV23_SOS_TOC+NV23_BIN_SIZE]
    test esi,esi
    jz .setup_tmr
    mov edi,[r12+NV23_SOS_TOC+NV23_BIN_OFF]
    lea rdx,[fw_sos_buf]
    call psp_stage_fw
    test eax,eax
    jz .fail_toc

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    mov esi,GART_VA_FW_PRI
    mov edx,[r12+NV23_SOS_TOC+NV23_BIN_SIZE]
    call nv23_psp_build_load_toc
    call psp_submit_cmd
    test eax,eax
    jz .fail_toc

    mov rdi,[dma_cpu]
    mov eax,[rdi+DMA_OFF_PSP_CMD+PSP_RESP_TMR_SIZE_OFF]
    test eax,eax
    jz .setup_tmr
    mov [tmr_size],eax

.setup_tmr:
    ; 4. LOAD_IP_FW(SMC) between LOAD_TOC and SETUP_TMR (MP0 11.0.12
    ;    pmfw_centralized_cstate_management order in Linux psp_hw_start).
    lea rdi,[smc_item]
    mov esi,1
    lea rdx,[fw_smc_buf]
    call psp_load_item_list
    test eax,eax
    jz .fail_ipfw

    ; Bounds-check VRAM_TMR_REL_OFF + tmr_size <= vram_bytes (no wrap)
    mov eax,[tmr_size]
    test eax,eax
    jz .fail_tmr
    mov ecx,VRAM_TMR_REL_OFF
    add rcx,rax
    jc .fail_tmr
    cmp rcx,[vram_bytes]
    ja .fail_tmr
    ; 5. SETUP_TMR in VRAM (fb_mc_base + VRAM_TMR_REL_OFF, virt_phy_addr=1)
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    mov rsi,[fb_mc_base]
    add rsi,VRAM_TMR_REL_OFF            ; tmr_mc
    mov edx,VRAM_TMR_REL_OFF            ; tmr_pa
    mov ecx,[tmr_size]
    call nv23_psp_build_setup_tmr
    call psp_submit_cmd
    test eax,eax
    jz .fail_tmr
    mov byte [tmr_up],1
    say k_b6_tmr_ok
    mov eax,[tmr_size]
    call print_dec
    say k_bytes_nl

    ; 6. LOAD_IP_FW: RLC, MEC (main code only), SDMA0
    lea rdi,[rlc_items]
    mov esi,[rlc_item_cnt]
    lea rdx,[fw_rlc_buf]
    call psp_load_item_list
    test eax,eax
    jz .fail_ipfw

    ; Skip MEC1_JT when RLC autoload is enabled (matching Linux fw_load_skip_check)
    lea rdi,[mec_items]
    mov esi,1
    lea rdx,[fw_mec_buf]
    call psp_load_item_list
    test eax,eax
    jz .fail_ipfw

    ; Skip SDMA0_JT when RLC autoload is enabled (SDMA v5.2 loads main ucode only)
    lea rdi,[sdma_items]
    mov esi,1
    lea rdx,[fw_sdma_buf]
    call psp_load_item_list
    test eax,eax
    jz .fail_ipfw

    say k_b6_ipfw_ok
    mov eax,[psp_fw_loaded]
    call print_dec
    say k_nl

    ; 7. AUTOLOAD_RLC + wait CP_STAT==0 & RLC_RLCS_BOOTLOAD_STATUS bit 31==1
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    call nv23_psp_build_autoload_rlc
    call psp_submit_cmd
    test eax,eax
    jz .fail_autoload

    call wait_rlc_autoload_complete
    test eax,eax
    jz .fail_autoload

    ; 7. LOAD_ASD (after LOAD_IP_FW + AUTOLOAD_RLC, matching Linux psp_load_fw order)
    mov edi,[asd_item+NV23_BIN_OFF]
    mov esi,[asd_item+NV23_BIN_SIZE]
    lea rdx,[fw_ta_buf]
    call psp_stage_fw
    test eax,eax
    jz .fail_asd
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    mov esi,GART_VA_FW_PRI
    mov edx,[asd_item+NV23_BIN_SIZE]
    call nv23_psp_build_load_asd
    call psp_submit_cmd
    test eax,eax
    jz .fail_asd
    say k_b6_asd_ok

    say k_b6_ok
    mov eax,1
    jmp .out

.fail_bl:
    say k_fail_b6_bl
    xor eax,eax
    jmp .out
.fail_sos:
    say k_fail_b6_sos
    xor eax,eax
    jmp .out
.fail_ring:
    say k_fail_b6_ring
    xor eax,eax
    jmp .out
.fail_toc:
    say k_fail_b6_toc
    xor eax,eax
    jmp .out
.fail_tmr:
    say k_fail_b6_tmr
    xor eax,eax
    jmp .out
.fail_asd:
    say k_fail_b6_asd
    xor eax,eax
    jmp .out
.fail_ipfw:
    say k_fail_b6_ipfw
    xor eax,eax
    jmp .out
.fail_autoload:
    say k_fail_b6_auto
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; wait_rlc_autoload_complete() -> eax = 1 ok / 0 timeout
; Matches gfx_v10_0_wait_for_rlc_autoload_complete: CP_STAT == 0 AND
; RLC_RLCS_BOOTLOAD_STATUS (BASE_IDX 1) bit 31 == 1.
wait_rlc_autoload_complete:
    push rbx                            ; 1 push (8 B) -> rsp % 16 == 0
    mov ebx,500                         ; 500 ms timeout
.poll:
    mov edi,NV23_SLOT_GC
    xor esi,esi
    mov edx,regCP_STAT
    call ip_rd32
    test edx,edx
    jnz .tmo
    test eax,eax
    jnz .wait_next

    mov edi,NV23_SLOT_GC
    mov esi,regRLC_RLCS_BOOTLOAD_STATUS_IDX
    mov edx,regRLC_RLCS_BOOTLOAD_STATUS
    call ip_rd32
    test edx,edx
    jnz .tmo
    test eax,RLC_BOOTLOAD_COMPLETE_MASK
    jnz .ok

.wait_next:
    mov edi,1000
    boot_call BS_STALL
    dec ebx
    jnz .poll
.tmo:
    xor eax,eax
    pop rbx
    ret
.ok:
    mov eax,1
    pop rbx
    ret

; psp_stage_fw(edi = offset_in_src, esi = byte_size, rdx = src_buf) -> eax = 1 ok / 0 err
psp_stage_fw:
    cmp esi,DMA_FW_PRI_MAX
    ja .bad
    test esi,esi
    jz .bad
    push rsi
    push rdi
    mov rax,[dma_cpu]
    lea r8,[rax+DMA_OFF_FW_PRI]
    mov eax,edi
    lea r9,[rdx+rax]
    mov ecx,esi
    mov rdi,r8
    mov rsi,r9
    rep movsb
    sfence
    pop rdi
    pop rsi
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; psp_wait_c2p(edi = reg_dword_off, esi = expected, edx = mask, ecx = ms) -> eax = 1 ok / 0 tmo
psp_wait_c2p:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned
    mov r12d,edi                        ; reg
    mov r13d,esi                        ; expected
    mov r14d,edx                        ; mask
    mov ebx,ecx                         ; ms remaining
.lp:
    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,r12d
    call ip_rd32
    test edx,edx
    jnz .tmo
    and eax,r14d
    cmp eax,r13d
    je .ok
    mov edi,1000
    boot_call BS_STALL
    dec ebx
    jnz .lp
.tmo:
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; psp_bl_load(edi = off in fw_sos_buf, esi = size, edx = PSP_BL_*) -> eax = 1 ok / 0 err
psp_bl_load:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0
    mov r12d,edi
    mov r13d,esi
    mov ebx,edx

    mov edi,regMP0_SMN_C2PMSG_35
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    test eax,eax
    jz .err

    mov edi,r12d
    mov esi,r13d
    lea rdx,[fw_sos_buf]
    call psp_stage_fw
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_36
    mov ecx,GART_VA_FW_PRI >> 20
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_35
    mov ecx,ebx
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,regMP0_SMN_C2PMSG_35
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    jmp .out
.err:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; psp_bl_load_sos(edi = off in fw_sos_buf, esi = size) -> eax = 1 ok / 0 err
psp_bl_load_sos:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0
    mov r12d,edi
    mov r13d,esi

    mov edi,regMP0_SMN_C2PMSG_35
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    test eax,eax
    jz .err

    mov edi,r12d
    mov esi,r13d
    lea rdx,[fw_sos_buf]
    call psp_stage_fw
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_36
    mov ecx,GART_VA_FW_PRI >> 20
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_35
    mov ecx,PSP_BL_LOAD_SOSDRV
    call ip_wr32
    test eax,eax
    jz .err

    ; Hardware settle delay (20 ms, matching psp_v11_0_bootloader_load_sos)
    mov edi,20000
    boot_call BS_STALL

    ; Poll C2PMSG_81 until nonzero (sOS sign of life)
    mov ebx,500
.poll_sol:
    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_81
    call ip_rd32
    test edx,edx
    jnz .err
    test eax,eax
    jnz .ok
    mov edi,1000
    boot_call BS_STALL
    dec ebx
    jnz .poll_sol
.err:
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; psp_ring_create: Program C2PMSG_69/70/71 + C2PMSG_64 = PSP_CTRL_INIT_KM_RING.
psp_ring_create:
    push rbx                            ; 1 push (8 B) -> rsp % 16 == 0
    mov edi,regMP0_SMN_C2PMSG_64
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_69
    mov ecx,GART_VA_PSP_RING
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_70
    xor ecx,ecx
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_71
    mov ecx,PSP_RING_SIZE_BYTES
    call ip_wr32
    test eax,eax
    jz .err

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_64
    mov ecx,PSP_CTRL_INIT_KM_RING
    call ip_wr32
    test eax,eax
    jz .err

    ; Hardware settle delay (20 ms, matching psp_v11_0_ring_create)
    mov edi,20000
    boot_call BS_STALL

    mov edi,regMP0_SMN_C2PMSG_64
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    jmp .out
.err:
    xor eax,eax
.out:
    pop rbx
    ret

; psp_submit_cmd: Submit prepared cmd_resp at DMA_OFF_PSP_CMD via KM ring,
; ring C2PMSG_67 wptr (in dwords), poll DMA_OFF_PSP_FENCE, check resp.status == 0.
psp_submit_cmd:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0

    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_67
    call ip_rd32
    test edx,edx
    jnz .err
    and eax,PSP_RING_SIZE_DW-1
    mov r12d,eax

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_RING
    mov eax,r12d
    shl eax,2
    add rdi,rax

    mov r13d,[psp_fence_seq]
    inc r13d
    mov [psp_fence_seq],r13d

    mov esi,GART_VA_PSP_CMD
    mov edx,GART_VA_PSP_FENCE
    mov ecx,r13d
    call nv23_psp_build_rb_frame
    sfence

    lea ecx,[r12d+PSP_RB_FRAME_DW]
    and ecx,PSP_RING_SIZE_DW-1
    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_67
    call ip_wr32
    test eax,eax
    jz .err

    mov r12,[dma_cpu]
    mov ebx,500
.poll_fence:
    lfence
    mov eax,[r12+DMA_OFF_PSP_FENCE]
    cmp eax,r13d
    je .fence_ok
    mov edi,1000
    boot_call BS_STALL
    dec ebx
    jnz .poll_fence
    jmp .err

.fence_ok:
    lfence
    mov eax,[r12+DMA_OFF_PSP_CMD+PSP_RESP_STATUS_OFF]
    test eax,eax
    jnz .err
    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; psp_load_item_list(rdi = nv23_fw_item[], esi = count, rdx = src_buf) -> eax = 1 ok / 0 err
psp_load_item_list:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> aligned
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    xor ebx,ebx
.lp:
    cmp ebx,r13d
    jae .ok
    mov eax,ebx
    shl eax,4
    mov edi,[r12+rax+NV23_BIN_OFF]
    mov esi,[r12+rax+NV23_BIN_SIZE]
    mov rdx,r14
    call psp_stage_fw
    test eax,eax
    jz .err

    mov eax,ebx
    shl eax,4
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    mov esi,GART_VA_FW_PRI
    mov edx,[r12+rax+NV23_BIN_SIZE]
    mov ecx,[r12+rax+NV23_BIN_TYPE]
    call nv23_psp_build_load_ip_fw
    call psp_submit_cmd
    test eax,eax
    jz .err
    inc dword [psp_fw_loaded]
    inc ebx
    jmp .lp
.ok:
    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; NV23_TEARDOWN_COMMON: DESTROY_TMR (if active), stop PSP ring, disable
; GFXHUB/MMHUB contexts & L1/L2, disable Bus Master, unmap & free DMA.
; Expects rbx = running teardown status (1=ok); clears rbx on any failure.
; ----------------------------------------------------------------------------
%macro NV23_TEARDOWN_COMMON 0
    cmp byte [tmr_up],0
    je %%destroy_ring
    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_PSP_CMD
    call nv23_psp_build_destroy_tmr
    call psp_submit_cmd
    mov byte [tmr_up],0
    test eax,eax
    jnz %%destroy_ring
    xor ebx,ebx

%%destroy_ring:
    cmp byte [psp_ring_up],0
    je %%vm_off
    mov edi,NV23_SLOT_MP0
    xor esi,esi
    mov edx,regMP0_SMN_C2PMSG_64
    mov ecx,PSP_CTRL_DESTROY_RINGS
    call ip_wr32
    test eax,eax
    jnz %%wait_ring_off
    xor ebx,ebx
    jmp %%ring_done
%%wait_ring_off:
    mov edi,regMP0_SMN_C2PMSG_64
    mov esi,PSP_MBOX_RESP_FLAG
    mov edx,PSP_MBOX_RESP_MASK
    mov ecx,200
    call psp_wait_c2p
    test eax,eax
    jnz %%ring_done
    xor ebx,ebx
%%ring_done:
    mov byte [psp_ring_up],0

%%vm_off:
    cmp byte [vm_up],0
    je %%bm_off
    call vmhub_disable_all
    mov byte [vm_up],0
    test eax,eax
    jnz %%bm_off
    xor ebx,ebx

%%bm_off:
    cmp byte [bm_enabled],0
    je %%unmap
    mov rdi,[pci_io]
    mov esi,ATTR_DISABLE
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    mov byte [bm_enabled],0
    test rax,rax
    jns %%unmap
    xor ebx,ebx

%%unmap:
    cmp byte [dma_mapped],0
    je %%free_buf
    mov rdi,[pci_io]
    mov rsi,[dma_map]
    mov rax,[rdi+PCI_IO_UNMAP]
    call efi_call
    mov byte [dma_mapped],0

%%free_buf:
    cmp byte [dma_alloced],0
    je %%done
    mov rdi,[pci_io]
    mov esi,DMA_ARENA_PAGES
    mov rdx,[dma_cpu]
    mov rax,[rdi+PCI_IO_FREE_BUFFER]
    call efi_call
    mov byte [dma_alloced],0
%%done:
%endmacro

; ----------------------------------------------------------------------------
; Shared RODATA for B0..B6 (GUIDs, VMHUB reg tables, UTF-16 FW paths, strings)
; ----------------------------------------------------------------------------
%macro NV23_B0_B6_RODATA 0
align 2, db 0
vmhub_gc_regs:
    dw regGCMC_VM_AGP_BASE, regGCMC_VM_AGP_BOT, regGCMC_VM_AGP_TOP
    dw regGCMC_VM_SYS_APER_LOW, regGCMC_VM_SYS_APER_HIGH
    dw regGCMC_VM_SYS_APER_DEF_LSB, regGCMC_VM_SYS_APER_DEF_MSB
    dw regGCVM_L2_FAULT_DEF_LO, regGCVM_L2_FAULT_DEF_HI, regGCVM_L2_FAULT_CNTL2
    dw regGCMC_VM_MX_L1_TLB_CNTL
    dw regGCVM_L2_CNTL, regGCVM_L2_CNTL2, regGCVM_L2_CNTL3, regGCVM_L2_CNTL4, regGCVM_L2_CNTL5
    dw regGCVM_L2_ID_APER_LOW_LO, regGCVM_L2_ID_APER_LOW_HI
    dw regGCVM_L2_ID_APER_HIGH_LO, regGCVM_L2_ID_APER_HIGH_HI
    dw regGCVM_L2_ID_PHYS_OFF_LO, regGCVM_L2_ID_PHYS_OFF_HI
    dw regGCVM_CTX0_PT_BASE_LO, regGCVM_CTX0_PT_BASE_HI
    dw regGCVM_CTX0_PT_START_LO, regGCVM_CTX0_PT_START_HI
    dw regGCVM_CTX0_PT_END_LO, regGCVM_CTX0_PT_END_HI
    dw regGCVM_CTX1_PT_BASE_LO, regGCVM_CTX1_PT_BASE_HI
    dw regGCVM_CTX1_PT_START_LO, regGCVM_CTX1_PT_START_HI
    dw regGCVM_CTX1_PT_END_LO, regGCVM_CTX1_PT_END_HI
    dw regGCVM_CONTEXT0_CNTL, regGCVM_CONTEXT1_CNTL
    dw regGCVM_INVALIDATE_ENG0_RANGE_LO, regGCVM_INVALIDATE_ENG0_RANGE_HI

vmhub_mm_regs:
    dw regMMMC_VM_AGP_BASE, regMMMC_VM_AGP_BOT, regMMMC_VM_AGP_TOP
    dw regMMMC_VM_SYS_APER_LOW, regMMMC_VM_SYS_APER_HIGH
    dw regMMMC_VM_SYS_APER_DEF_LSB, regMMMC_VM_SYS_APER_DEF_MSB
    dw regMMVM_L2_FAULT_DEF_LO, regMMVM_L2_FAULT_DEF_HI, regMMVM_L2_FAULT_CNTL2
    dw regMMMC_VM_MX_L1_TLB_CNTL
    dw regMMVM_L2_CNTL, regMMVM_L2_CNTL2, regMMVM_L2_CNTL3, regMMVM_L2_CNTL4, regMMVM_L2_CNTL5
    dw regMMVM_L2_ID_APER_LOW_LO, regMMVM_L2_ID_APER_LOW_HI
    dw regMMVM_L2_ID_APER_HIGH_LO, regMMVM_L2_ID_APER_HIGH_HI
    dw regMMVM_L2_ID_PHYS_OFF_LO, regMMVM_L2_ID_PHYS_OFF_HI
    dw regMMVM_CTX0_PT_BASE_LO, regMMVM_CTX0_PT_BASE_HI
    dw regMMVM_CTX0_PT_START_LO, regMMVM_CTX0_PT_START_HI
    dw regMMVM_CTX0_PT_END_LO, regMMVM_CTX0_PT_END_HI
    dw regMMVM_CTX1_PT_BASE_LO, regMMVM_CTX1_PT_BASE_HI
    dw regMMVM_CTX1_PT_START_LO, regMMVM_CTX1_PT_START_HI
    dw regMMVM_CTX1_PT_END_LO, regMMVM_CTX1_PT_END_HI
    dw regMMVM_CONTEXT0_CNTL, regMMVM_CONTEXT1_CNTL
    dw regMMVM_INVALIDATE_ENG0_RANGE_LO, regMMVM_INVALIDATE_ENG0_RANGE_HI

align 4, db 0
pci_io_guid:
    dd 0x4cf5b200
    dw 0x68b8, 0x4ca5
    db 0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a
loaded_img_guid:
    dd 0x5b1b31a1
    dw 0x9562, 0x11d2
    db 0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b
sfs_guid:
    dd 0x0964e5b22
    dw 0x6459, 0x11d2
    db 0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b
file_info_guid:
    dd 0x09576e92
    dw 0x6d3f, 0x11d2
    db 0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b

%macro U16Z 1
    dw __utf16__(%1), 0
%endmacro
align 2, db 0
u16_fw_sos:     U16Z '\NV23\SOS.BIN'
u16_fw_ta:      U16Z '\NV23\TA.BIN'
u16_fw_smc:     U16Z '\NV23\SMC.BIN'
u16_fw_rlc:     U16Z '\NV23\RLC.BIN'
u16_fw_mec:     U16Z '\NV23\MEC.BIN'
u16_fw_sdma:    U16Z '\NV23\SDMA.BIN'

k_reloc_err:    db 'NV23 ',NV23_STAGE_STR,' FAIL step=INIT reason=reloc_mismatch',10,0
k_b0_hdr:       db 'B0-B2 PCI, BAR, and IP_DISCOVERY',10,0
k_no_gpu:       db 'No Navi 23 GPU found.',10,0
k_fail_b0_loc:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B0 reason=locate_pci_io',10,0
k_fail_b0_dec:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B0 reason=mem_decode_off',10,0
k_fail_b0_bar:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B0 reason=bar_invalid',10,0
k_b0_ok:        db 'B0 ok: Navi 23 PCI and BAR0/BAR5 ready.',10,0
k_b1_vram:      db '  VRAM ',0
k_mib_nl:       db ' MiB',10,0
k_fail_b1:      db 'NV23 ',NV23_STAGE_STR,' FAIL step=B1 reason=mmio_memsize',10,0
k_b2_ok:        db 'B2 ok: IP_DISCOVERY parsed.',10,0
k_fail_b2_rd:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B2 reason=disc_read',10,0
k_fail_b2_fb:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B2 reason=fb_location',10,0
k_fail_b2_parse: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B2 reason=disc_parse code=',0

k_b3_hdr:       db 'B3 Firmware container load and parse',10,0
k_b3_parsed:    db '  parsed SMC=1 RLC items=',0
k_b3_mec:       db ' MEC=',0
k_b3_sdma:      db ' SDMA=',0
k_b3_ok:        db 'B3 ok: SOS/TA/SMC/RLC/MEC/SDMA containers valid.',10,0
k_fail_b3_io:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B3 reason=fw_io',10,0
k_fail_b3_parse: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B3 reason=fw_parse',10,0

k_b4_hdr:       db 'B4 DMA arena and Bus Master',10,0
k_b4_dma:       db '  DMA arena dev_addr=',0
k_b4_ok:        db 'B4 ok: DMA arena mapped, Bus Master enabled.',10,0
k_fail_b4_alloc: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B4 reason=dma_alloc',10,0
k_fail_b4_map:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B4 reason=dma_map',10,0
k_fail_b4_bm:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B4 reason=bus_master',10,0

k_b5_hdr:       db 'B5 GFXHUB v2.1 + MMHUB v2.0 GART and 4-level GPUVM',10,0
k_b5_walk_ok:   db '  GPUVM 4-level walk verified (2M VRAM + 4K sysmem), pages=',0
k_pages_nl:     db 10,0
k_b5_ok:        db 'B5 ok: GFXHUB + MMHUB programmed and TLBs flushed.',10,0
k_fail_b5_vm:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B5 reason=vm_build',10,0
k_fail_b5_hw:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B5 reason=vm_mmio',10,0
k_fail_b5_tlb:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B5 reason=tlb_timeout',10,0

k_b6_hdr:       db 'B6 PSP v11.0.12 boot and signed IP firmware load',10,0
k_b6_sos_booted: db '  PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)',10,0
k_b6_sos_alive: db '  PSP SOS already alive (C2PMSG_81 nonzero)',10,0
k_b6_ring_ok:   db '  PSP KM ring created at GART 0x0',10,0
k_b6_tmr_ok:    db '  PSP TMR setup ok, size=',0
k_bytes_nl:     db ' B',10,0
k_b6_asd_ok:    db '  PSP ASD loaded',10,0
k_b6_ipfw_ok:   db '  PSP LOAD_IP_FW complete, count=',0
k_b6_ok:        db 'B6 ok: PSP AUTOLOAD_RLC and ASD complete.',10,0
k_fail_b6_bl:   db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_bl',10,0
k_fail_b6_sos:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_sos',10,0
k_fail_b6_ring: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_ring',10,0
k_fail_b6_toc:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_toc',10,0
k_fail_b6_tmr:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_tmr',10,0
k_fail_b6_asd:  db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_asd',10,0
k_fail_b6_ipfw: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_ipfw',10,0
k_fail_b6_auto: db 'NV23 ',NV23_STAGE_STR,' FAIL step=B6 reason=psp_autoload',10,0

k_hold_msg:     db 'Holding for capture (',0
k_hold_tail:    db ' s or any key)...',10,0
k_exit_x0:      db 'Exit X0: Returning EFI_SUCCESS.',10,0
k_nl:           db 10,0
%endmacro

; ----------------------------------------------------------------------------
; Shared BSS for B0..B6
; ----------------------------------------------------------------------------
%macro NV23_B0_B6_BSS 0
alignb 8
image_handle:   resq 1
con_in:         resq 1
con_out:        resq 1
bs:             resq 1
handles:        resq 1
handle_count:   resq 1
pci_io:         resq 1
sku_entry:      resq 1
bar_desc_ptr:   resq 1
loaded_img:     resq 1
sfs_proto:      resq 1
esp_root:       resq 1
cur_file:       resq 1
finfo_sz:       resq 1
rd_chunk:       resq 1
bar_base:       resq 6
bar_len:        resq 6
bar_flags:      resq 6
vram_bytes:     resq 1
disc_vram_off:  resq 1
fb_mc_base:     resq 1
fb_mc_end:      resq 1
dma_cpu:        resq 1
dma_dev:        resq 1
dma_map:        resq 1
dma_map_len:    resq 1
walk_pa:        resq 1
walk_flags:     resq 1
timer_ev:       resq 1
wait_evs:       resq 2
wait_idx:       resq 1
efi_key:        resq 1
io_u64:         resq 1

cfg_id:         resd 1
cfg_class:      resd 1
cfg_cmd:        resd 1
vram_mib:       resd 1
vram_bar_idx:   resd 1
db_bar_idx:     resd 1
mmio_bar_idx:   resd 1
io_u32:         resd 1
walk_shift:     resd 1
tmr_size:       resd 1
psp_fence_seq:  resd 1
psp_fw_loaded:  resd 1
fw_sos_len:     resd 1
fw_ta_len:      resd 1
fw_smc_len:     resd 1
fw_rlc_len:     resd 1
fw_mec_len:     resd 1
fw_sdma_len:    resd 1
rlc_item_cnt:   resd 1
mec_item_cnt:   resd 1
sdma_item_cnt:  resd 1

found_gpu:      resb 1
bm_enabled:     resb 1
dma_mapped:     resb 1
dma_alloced:    resb 1
psp_ring_up:    resb 1
tmr_up:         resb 1
vm_up:          resb 1

alignb 8
wide_buf:       resw WIDE_CHARS
finfo_buf:      resb 256
disc_info:      resb NV23_DISC_INFO_SIZE
vm_ctx:         resb NV23_VM_CTX_SIZE
sos_info:       resb NV23_SOS_INFO_SIZE
asd_item:       resb NV23_BIN_ITEM_SIZE
smc_item:       resb NV23_BIN_ITEM_SIZE
rlc_items:      resb (MAX_RLC_ITEMS * NV23_BIN_ITEM_SIZE)
mec_items:      resb (2 * NV23_BIN_ITEM_SIZE)
sdma_items:     resb (2 * NV23_BIN_ITEM_SIZE)

alignb 16
disc_buf:       resb DISCOVERY_TMR_SIZE
fw_sos_buf:     resb FW_MAX_SOS
fw_ta_buf:      resb FW_MAX_TA
fw_smc_buf:     resb FW_MAX_SMC
fw_rlc_buf:     resb FW_MAX_RLC
fw_mec_buf:     resb FW_MAX_MEC
fw_sdma_buf:    resb FW_MAX_SDMA
%endmacro
