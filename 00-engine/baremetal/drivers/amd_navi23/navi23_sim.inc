; ============================================================================
; drivers/amd_navi23/navi23_sim.inc - QEMU/OVMF test seam for Navi 23 M1
;
; Included ONLY under -DNV23_SIM (never in hardware images; nv23_audit.py
; rejects any hardware image containing SIM strings or the QEMU edu ID).
;
; Models a Dimgrey Cavefish (RX 6600, 8192 MiB VRAM) behind QEMU's edu PCI
; device (1234:11e8). Live IP versions and BAR5 base addresses match a real
; Radeon RX 6600 (1002:73ff rev c7).
;
; Fault injection (-DNV23_FAULT=N):
;   0  normal ReBAR 8 GiB boot (PASS, read-only)
;   1  PCI CMD MEM_DECODE off (step B0 fail)
;   2  BAR5 MMIO reads return 0xFFFFFFFF (step B1 fail)
;   3  RCC_CONFIG_MEMSIZE returns 0 (step B1 fail)
;   4  corrupted IP_DISCOVERY binary_signature (step B2 parse_err code 3)
;   5  corrupted binary_header checksum (step B2 parse_err code 6)
;   6  corrupted IP_DISCOVERY table checksum (step B2 parse_err code 9)
;   7  truncated binary_size mid-IP entry (step B2 parse_err code 13)
;   8  missing MP0 IP block (step B2 parse_err code 14)
;   9  non-ReBAR 256 MiB BAR0 (fails RO build at B2; PASSES with MM_INDEX build)
; ============================================================================

%ifndef NV23_FAULT
%define NV23_FAULT 0
%endif

%define SIM_VRAM_MIB        8192
%define SIM_VRAM_BYTES      (SIM_VRAM_MIB << 20)
%define SIM_DISC_OFF        (SIM_VRAM_BYTES - DISCOVERY_TMR_OFFSET)
%define SIM_FB_BASE_VAL     0x00008000          ; 0x8000 << 24 = 0x80_0000_0000
%define SIM_FB_TOP_VAL      0x000081ff          ; 8 GiB top

; ----------------------------------------------------------------------------
; sim_setup: Build valid 10 KiB Dimgrey Cavefish IP_DISCOVERY binary in
; sim_vram_disc, compute both 16-bit checksums, and apply NV23_FAULT.
; ----------------------------------------------------------------------------
sim_setup:
    push rbx
    push r12
    push r13                            ; 3 pushes (24 B) -> rsp % 16 == 0

    ; Zero 10 KiB simulated discovery TMR and MM_INDEX state
    lea rdi,[sim_vram_disc]
    xor eax,eax
    mov ecx,DISCOVERY_TMR_SIZE/8
    rep stosq
    mov dword [sim_mm_index],0
    mov dword [sim_mm_index_hi],0

    ; Copy static Dimgrey Cavefish IP_DISCOVERY template
    lea rdi,[sim_vram_disc]
    lea rsi,[sim_ipd_template]
    mov ecx,SIM_IPD_TEMPLATE_SIZE
    rep movsb

    lea r12,[sim_vram_disc]

%if NV23_FAULT == 8
    ; Fault 8: replace MP0 (hw_id=255) with an unrelated HWID (FUSE=5)
    mov word [r12+SIM_MP0_HWID_OFF],HWID_FUSE
%endif

    ; Compute IP_DISCOVERY table checksum -> table_list[0].checksum
    movzx eax,word [r12+BHDR_TABLE_LIST_V1+TINFO_OFFSET]
    lea rdi,[r12+rax]
    movzx esi,word [rdi+IHDR_SIZE]
    call nv23_checksum16
%if NV23_FAULT == 6
    xor eax,1
%endif
    mov [r12+BHDR_TABLE_LIST_V1+TINFO_CHECKSUM],ax

    ; Compute binary_header checksum over [BHDR_CSUM_START .. binary_size)
    lea rdi,[r12+BHDR_CSUM_START]
    movzx esi,word [r12+BHDR_BINARY_SIZE]
    sub esi,BHDR_CSUM_START
    call nv23_checksum16
%if NV23_FAULT == 5
    xor eax,1
%endif
    mov [r12+BHDR_CHECKSUM],ax

%if NV23_FAULT == 4
    mov dword [r12+BHDR_SIGNATURE],0xdeadbeef
%endif

%if NV23_FAULT == 7
    ; Truncate binary_size in the middle of the die IP list and recompute csum
    mov word [r12+BHDR_BINARY_SIZE],SIM_IPD_TRUNC_SIZE
    ; Also shrink ihdr->size so IPD table checksum still passes and hits ip_bounds
    movzx eax,word [r12+BHDR_TABLE_LIST_V1+TINFO_OFFSET]
    mov ecx,SIM_IPD_TRUNC_SIZE
    sub ecx,eax
    mov [r12+rax+IHDR_SIZE],cx
    lea rdi,[r12+rax]
    mov esi,ecx
    call nv23_checksum16
    mov [r12+BHDR_TABLE_LIST_V1+TINFO_CHECKSUM],ax
    lea rdi,[r12+BHDR_CSUM_START]
    mov esi,SIM_IPD_TRUNC_SIZE-BHDR_CSUM_START
    call nv23_checksum16
    mov [r12+BHDR_CHECKSUM],ax
%endif

    pop r13
    pop r12
    pop rbx
    ret

; Patch PCI config snapshot for SIM mode
sim_patch_cfg:
    mov dword [cfg_subsys],0x52171849   ; ASRock RX 6600 subsys
%if NV23_FAULT == 1
    mov word [cfg_cmd],0x0000           ; MEM_DECODE off
%else
    mov word [cfg_cmd],0x0003           ; IO + MEM decode on, BM off
%endif
    ret

; Populate synthetic Navi 23 BAR0/BAR2/BAR5 layout after real GetBarAttributes
sim_setup_bars:
    mov rax,0x0000002c00000000
    mov [bar_base+0*8],rax
%if NV23_FAULT == 9
    mov rax,0x10000000                  ; 256 MiB non-ReBAR BAR0
%else
    mov rax,SIM_VRAM_BYTES              ; 8 GiB ReBAR BAR0
%endif
    mov [bar_len+0*8],rax
    mov qword [bar_flags+0*8],2         ; MEM PREF

    mov rax,0x0000002e00000000
    mov [bar_base+2*8],rax
    mov qword [bar_len+2*8],0x10000000  ; 256 MiB doorbell BAR2
    mov qword [bar_flags+2*8],2         ; MEM PREF

    mov eax,0xde100000
    mov [bar_base+5*8],rax
    mov qword [bar_len+5*8],0x00100000  ; 1 MiB MMIO BAR5
    mov qword [bar_flags+5*8],0         ; MEM non-pref
    ret

; sim_bar5_rd32(edi = byte offset in BAR5) -> eax = value, edx = 0 ok / 1 err
sim_bar5_rd32:
%if NV23_FAULT == 2
    mov eax,0xffffffff
    xor edx,edx
    ret
%endif
    ; MM_DATA indirect VRAM readback
    cmp edi,mmMM_DATA*4
    jne .not_mmdata
    mov eax,[sim_mm_index]
    test eax,MM_INDEX_VRAM_APERTURE
    jz .ret_zero
    and eax,0x7fffffff
    mov edx,[sim_mm_index_hi]
    shl rdx,31
    or rax,rdx                          ; 64-bit VRAM byte address
    mov rcx,SIM_DISC_OFF
    sub rax,rcx
    jb .ret_zero
    cmp rax,DISCOVERY_TMR_SIZE-4
    ja .ret_zero
    lea rcx,[sim_vram_disc]
    mov eax,[rcx+rax]
    xor edx,edx
    ret

.not_mmdata:
    cmp edi,mmRCC_CONFIG_MEMSIZE*4
    jne .chk_bif_fb
%if NV23_FAULT == 3
    xor eax,eax
%else
    mov eax,SIM_VRAM_MIB
%endif
    xor edx,edx
    ret

.chk_bif_fb:
    ; NBIF base[2](0x0d20) + 0x00ff = 0x0e1f -> byte 0x387c
    cmp edi,(0x0d20 + regBIF_FB_EN)*4
    jne .chk_grbm
    mov eax,0x00000003                  ; FB_RD_EN | FB_WR_EN
    xor edx,edx
    ret

.chk_grbm:
    ; GC base[0](0x1260) + 0x0da4 = 0x2004 -> byte 0x8010
    cmp edi,(0x1260 + regGRBM_STATUS)*4
    jne .chk_grbm2
    mov eax,0x00003028                  ; idle GUI, CMDFIFO avail
    xor edx,edx
    ret

.chk_grbm2:
    cmp edi,(0x1260 + regGRBM_STATUS2)*4
    jne .chk_gcfb_base
    mov eax,0x00000008
    xor edx,edx
    ret

.chk_gcfb_base:
    cmp edi,(0x1260 + regGCMC_VM_FB_LOCATION_BASE)*4
    jne .chk_gcfb_top
    mov eax,SIM_FB_BASE_VAL
    xor edx,edx
    ret

.chk_gcfb_top:
    cmp edi,(0x1260 + regGCMC_VM_FB_LOCATION_TOP)*4
    jne .chk_rlc
    mov eax,SIM_FB_TOP_VAL
    xor edx,edx
    ret

.chk_rlc:
    ; GC base[1](0xA000) + 0x4c00 = 0xec00 -> byte 0x3b000
    cmp edi,(0xa000 + regRLC_CNTL)*4
    jne .chk_mmfb_base
    mov eax,0x00000001
    xor edx,edx
    ret

.chk_mmfb_base:
    ; MMHUB base[0](0x1A000) + 0x086c = 0x1a86c
    cmp edi,(0x1a000 + regMMMC_VM_FB_LOCATION_BASE)*4
    jne .chk_mmfb_top
    mov eax,SIM_FB_BASE_VAL
    xor edx,edx
    ret

.chk_mmfb_top:
    cmp edi,(0x1a000 + regMMMC_VM_FB_LOCATION_TOP)*4
    jne .chk_mp0_33
    mov eax,SIM_FB_TOP_VAL
    xor edx,edx
    ret

.chk_mp0_33:
    ; MP0 base[0](0x16000) + 0x0061 = 0x16061
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_33)*4
    jne .chk_mp0_35
    mov eax,0x80000000                  ; IFWI init complete
    xor edx,edx
    ret

.chk_mp0_35:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_35)*4
    jne .chk_mp0_37
    mov eax,0x80000000                  ; PSP BL ready
    xor edx,edx
    ret

.chk_mp0_37:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_37)*4
    jne .chk_mp0_64
    mov eax,0x00230b09                  ; SOS version
    xor edx,edx
    ret

.chk_mp0_64:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_64)*4
    jne .chk_hdp_lo
    mov eax,0x80000000
    xor edx,edx
    ret

.chk_hdp_lo:
    cmp edi,(0x0f20 + regHDP_NONSURFACE_BASE)*4
    jne .chk_thm
    mov eax,0x00000000
    xor edx,edx
    ret

.chk_thm:
    cmp edi,(0x16600 + regCG_MULT_THERMAL_STATUS)*4
    jne .ret_zero
    mov eax,(42 << 9)                   ; 42 C simulated die temp
    xor edx,edx
    ret

.ret_zero:
    xor eax,eax
    xor edx,edx
    ret

; sim_bar0_rd32_buf(rdi = byte offset in BAR0, esi = dword count, rdx = dst)
sim_bar0_rd32_buf:
    push rsi
    push rdi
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

%ifdef NV23_ALLOW_MM_INDEX
sim_bar5_wr32_mm_index:
    cmp edi,mmMM_INDEX*4
    je .wr_lo
    cmp edi,mmMM_INDEX_HI*4
    je .wr_hi
    xor eax,eax
    ret
.wr_lo:
    mov [sim_mm_index],esi
    mov eax,1
    ret
.wr_hi:
    mov [sim_mm_index_hi],esi
    mov eax,1
    ret
%endif

; ----------------------------------------------------------------------------
; Pure-NASM synthetic Dimgrey Cavefish IP_DISCOVERY binary template
; Matches the real RX 6600 (1002:73ff rev c7) versions and BAR5 base offsets.
; ----------------------------------------------------------------------------
%macro SIM_IP 6-*                       ; hwid, inst, maj, min, rev, base0, ...
    dw %1
    db %2, (%0 - 5), %3, %4, %5, 0
%rep (%0 - 5)
    dd %6
%rotate 1
%endrep
%endmacro

%macro NV23_SIM_DATA 0
align 8, db 0
sim_ipd_template:
    ; struct binary_header (v1.0, 76 bytes)
    dd BINARY_SIGNATURE                 ; +0  binary_signature
    dw 1, 0                             ; +4  version_major=1, version_minor=0
    dw 0                                ; +8  binary_checksum (filled at runtime)
    dw SIM_IPD_TEMPLATE_SIZE            ; +10 binary_size
    ; table_list[0] = IP_DISCOVERY
    dw sim_ipd_hdr - sim_ipd_template   ; offset
    dw 0                                ; checksum (filled at runtime)
    dw sim_ipd_end - sim_ipd_hdr        ; size
    dw 0                                ; table_id/pad
    ; table_list[1..7] = empty
    times 7 * 8 db 0

sim_ipd_hdr:
    ; struct ip_discovery_header (80 bytes)
    dd DISCOVERY_TABLE_SIGNATURE        ; "IPDS"
    dw 2                                ; version 2 (32-bit bases)
    dw sim_ipd_end - sim_ipd_hdr        ; size
    dd 0x00001032                       ; table id
    dw 1                                ; num_dies = 1
    ; die_info[0]
    dw 0                                ; die_id = 0
    dw sim_die0 - sim_ipd_template      ; die_offset from binary start
    ; die_info[1..15]
    times 15 * 4 db 0
    dw 0                                ; padding

sim_die0:
    ; struct die_header (4 bytes): die_id=0, num_ips=16
    dw 0
    dw 16

    SIM_IP HWID_NBIF,   0,  3, 3,  2, 0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000
    SIM_IP HWID_GC,     0, 10, 3,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA0,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA1,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
sim_mp0_entry:
    SIM_IP HWID_MP0,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MP1,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MMHUB,  0,  2, 1,  1, 0x0001A000, 0x02408800
    SIM_IP HWID_ATHUB,  0,  2, 1,  1, 0x00000C00, 0x02408C00
    SIM_IP HWID_OSSSYS, 0,  5, 0,  3, 0x000010A0, 0x0240A000
    SIM_IP HWID_HDP,    0,  5, 0,  3, 0x00000F20, 0x0240A400
    SIM_IP HWID_SMUIO,  0, 11, 0, 10, 0x00016800, 0x00016A00, 0x00440000, 0x02401000
    SIM_IP HWID_THM,    0, 11, 0,  8, 0x00016600, 0x02400C00
    SIM_IP HWID_UMC,    0,  8, 8,  0, 0x00014000, 0x02425800
    SIM_IP HWID_UMC,    1,  8, 8,  0, 0x00054000, 0x02425C00
    SIM_IP HWID_UMC,    2,  8, 8,  0, 0x00094000, 0x02426000
    SIM_IP HWID_UMC,    3,  8, 8,  0, 0x000D4000, 0x02426400
sim_ipd_end:
SIM_IPD_TEMPLATE_SIZE equ (sim_ipd_end - sim_ipd_template)
SIM_MP0_HWID_OFF      equ (sim_mp0_entry - sim_ipd_template)
SIM_IPD_TRUNC_SIZE    equ (sim_mp0_entry - sim_ipd_template + 4)
%endmacro

%macro NV23_SIM_BSS 0
alignb 16
sim_mm_index:       resd 1
sim_mm_index_hi:    resd 1
alignb 16
sim_vram_disc:      resb DISCOVERY_TMR_SIZE
%endmacro
