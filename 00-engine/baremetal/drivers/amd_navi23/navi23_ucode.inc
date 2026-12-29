; ============================================================================
; drivers/amd_navi23/navi23_ucode.inc - Pure x86-64 NASM amdgpu firmware parser
;
; Parses and bounds-checks signed Dimgrey Cavefish firmware containers:
;   - dimgrey_cavefish_sos.bin  (psp_firmware_header_v1_3 -> KDB, SPL, SysDrv, SOS, TOC)
;   - dimgrey_cavefish_ta.bin   (ta_firmware_header_v2_0  -> ASD TA payload)
;   - dimgrey_cavefish_rlc.bin  (rlc_firmware_header_v2_4 -> RLC_G + restore/IRAM/DRAM/taps)
;   - dimgrey_cavefish_mec.bin  (gfx_firmware_header_v1_0 -> CP_MEC + CP_MEC_ME1 JT)
;   - dimgrey_cavefish_sdma.bin (sdma_firmware_header_v1_0 -> SDMA0 + SDMA0_JT)
;
; Zero UEFI or OS dependencies. Standard SysV x86-64 ABI.
; Every offset + size is validated in 64-bit arithmetic against file length.
;
; Copyright notice for the adapted amdgpu_ucode.h container layouts:
;
; Copyright (C) 2012 Advanced Micro Devices, Inc.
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

; Internal helper: check (off + sz) <= limit with overflow protection.
; edi = offset (u32), esi = size (u32), rdx = file_len (u64) -> eax = 1 ok / 0 bad
nv23_span_ok:
    mov eax,edi
    mov ecx,esi
    add rax,rcx                         ; 64-bit sum of two u32s cannot wrap u64
    cmp rax,rdx
    ja .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; nv23_parse_sos_fw(rdi = buf, rsi = len, rdx = out_sos_info) -> eax (0 ok / >0 err)
; Parses psp_firmware_header_v1_3 (matching psp_init_sos_base_fw + v1_3 in amdgpu_psp.c).
; ----------------------------------------------------------------------------
nv23_parse_sos_fw:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes (40 B) -> rsp % 16 == 0

    mov r12,rdi                         ; buf
    mov r13,rsi                         ; len
    mov r14,rdx                         ; out_sos_info

    test r14,r14
    jz .err1
    ; Zero out_sos_info (80 bytes = 10 qwords)
    mov rdi,r14
    xor eax,eax
    mov ecx,NV23_SOS_INFO_SIZE/8
    rep stosq

    test r12,r12
    jz .err1
    cmp r13,PSP_HDR_V1_3_SIZE
    jb .err2

    ; Check common header version 1.3 and ucode_array_offset
    cmp word [r12+UCODE_HDR_VER_MAJ],1
    jne .err3
    cmp word [r12+UCODE_HDR_VER_MIN],3
    jne .err3
    mov r15d,[r12+UCODE_ARRAY_OFFSET]   ; base offset (256)
    cmp r15,r13
    ja .err4

    ; SysDrv: start = uoff, size = sos.offset_bytes (must be > 0)
    mov ebx,[r12+PSP_V13_SOS_DESC+PSP_DESC_OFF]
    test ebx,ebx
    jz .err5
    mov edi,r15d
    mov esi,ebx
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err5
    mov [r14+NV23_SOS_SYSDRV+NV23_BIN_OFF],r15d
    mov [r14+NV23_SOS_SYSDRV+NV23_BIN_SIZE],ebx
    mov eax,[r12+UCODE_VERSION]
    mov [r14+NV23_SOS_SYSDRV+NV23_BIN_VER],eax

    ; SOS: start = uoff + sos.offset_bytes, size = sos.size_bytes (must be > 0)
    mov edi,r15d
    add edi,ebx                         ; uoff + sos.offset_bytes
    jc .err6
    mov esi,[r12+PSP_V13_SOS_DESC+PSP_DESC_SIZE]
    test esi,esi
    jz .err6
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err6
    mov [r14+NV23_SOS_SOS+NV23_BIN_OFF],edi
    mov [r14+NV23_SOS_SOS+NV23_BIN_SIZE],esi
    mov eax,[r12+UCODE_VERSION]
    mov [r14+NV23_SOS_SOS+NV23_BIN_VER],eax

    ; TOC (optional if size == 0, but present on Navi 23)
    mov esi,[r12+PSP_V13_TOC_DESC+PSP_DESC_SIZE]
    test esi,esi
    jz .do_kdb
    mov edi,[r12+PSP_V13_TOC_DESC+PSP_DESC_OFF]
    add edi,r15d
    jc .err7
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err7
    mov [r14+NV23_SOS_TOC+NV23_BIN_OFF],edi
    mov [r14+NV23_SOS_TOC+NV23_BIN_SIZE],esi
    mov eax,[r12+PSP_V13_TOC_DESC+PSP_DESC_VER]
    mov [r14+NV23_SOS_TOC+NV23_BIN_VER],eax

.do_kdb:
    mov esi,[r12+PSP_V13_KDB_DESC+PSP_DESC_SIZE]
    test esi,esi
    jz .do_spl
    mov edi,[r12+PSP_V13_KDB_DESC+PSP_DESC_OFF]
    add edi,r15d
    jc .err8
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err8
    mov [r14+NV23_SOS_KDB+NV23_BIN_OFF],edi
    mov [r14+NV23_SOS_KDB+NV23_BIN_SIZE],esi
    mov eax,[r12+PSP_V13_KDB_DESC+PSP_DESC_VER]
    mov [r14+NV23_SOS_KDB+NV23_BIN_VER],eax

.do_spl:
    mov esi,[r12+PSP_V13_SPL_DESC+PSP_DESC_SIZE]
    test esi,esi
    jz .ok
    mov edi,[r12+PSP_V13_SPL_DESC+PSP_DESC_OFF]
    add edi,r15d
    jc .err9
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err9
    mov [r14+NV23_SOS_SPL+NV23_BIN_OFF],edi
    mov [r14+NV23_SOS_SPL+NV23_BIN_SIZE],esi
    mov eax,[r12+PSP_V13_SPL_DESC+PSP_DESC_VER]
    mov [r14+NV23_SOS_SPL+NV23_BIN_VER],eax

.ok:
    xor eax,eax
    jmp .out
.err1: mov eax,1
       jmp .out
.err2: mov eax,2
       jmp .out
.err3: mov eax,3
       jmp .out
.err4: mov eax,4
       jmp .out
.err5: mov eax,5
       jmp .out
.err6: mov eax,6
       jmp .out
.err7: mov eax,7
       jmp .out
.err8: mov eax,8
       jmp .out
.err9: mov eax,9
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_parse_ta_fw(rdi = buf, rsi = len, rdx = out_asd_item) -> eax (0 ok / >0 err)
; Parses ta_firmware_header_v2_0 and locates TA_FW_TYPE_PSP_ASD (type 1).
; ----------------------------------------------------------------------------
nv23_parse_ta_fw:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes (40 B) -> rsp % 16 == 0

    mov r12,rdi
    mov r13,rsi
    mov r14,rdx

    test r14,r14
    jz .err1
    mov qword [r14+0],0
    mov qword [r14+8],0

    test r12,r12
    jz .err1
    cmp r13,TA_V20_BINS
    jb .err2

    cmp word [r12+UCODE_HDR_VER_MAJ],2
    jne .err3
    mov r15d,[r12+UCODE_ARRAY_OFFSET]
    cmp r15,r13
    ja .err4

    mov ebx,[r12+TA_V20_COUNT]
    test ebx,ebx
    jz .err5
    cmp ebx,64
    ja .err5

    ; Ensure descriptor table fits inside file
    mov eax,ebx
    shl rax,4                           ; count * 16
    add rax,TA_V20_BINS
    cmp rax,r13
    ja .err5

    xor ecx,ecx
.scan:
    cmp ecx,ebx
    jae .err6                           ; ASD not found
    mov eax,ecx
    shl eax,4
    lea r8,[r12+TA_V20_BINS+rax]
    cmp dword [r8+TA_BIN_FW_TYPE],TA_FW_TYPE_PSP_ASD
    je .found_asd
    inc ecx
    jmp .scan

.found_asd:
    mov esi,[r8+TA_BIN_SIZE]
    test esi,esi
    jz .err7
    mov edi,[r8+TA_BIN_OFFSET]
    add edi,r15d
    jc .err7
    mov rdx,r13
    push r8
    sub rsp,8                           ; keep 16-byte alignment before call
    call nv23_span_ok
    add rsp,8
    pop r8
    test eax,eax
    jz .err7

    mov [r14+NV23_BIN_OFF],edi
    mov [r14+NV23_BIN_SIZE],esi
    mov eax,[r8+TA_BIN_FW_VER]
    mov [r14+NV23_BIN_VER],eax
    mov dword [r14+NV23_BIN_TYPE],TA_FW_TYPE_PSP_ASD
    xor eax,eax
    jmp .out

.err1: mov eax,1
       jmp .out
.err2: mov eax,2
       jmp .out
.err3: mov eax,3
       jmp .out
.err4: mov eax,4
       jmp .out
.err5: mov eax,5
       jmp .out
.err6: mov eax,6
       jmp .out
.err7: mov eax,7
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_parse_rlc_fw(rdi = buf, rsi = len, rdx = out_items, ecx = max_items)
; Returns eax = number of nv23_fw_items written (>0), or negative error code.
; Emits RLC_G + all non-zero v2.1..v2.4 sub-blobs in PSP load order.
; ----------------------------------------------------------------------------
nv23_parse_rlc_fw:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                           ; 48 + 8 = 56 B -> rsp % 16 == 0

    mov r12,rdi                         ; buf
    mov r13,rsi                         ; len
    mov r14,rdx                         ; out_items
    mov r15d,ecx                        ; max_items

    test r12,r12
    jz .err
    test r14,r14
    jz .err
    cmp r15d,1
    jb .err
    cmp r13,RLC_V24_HDR_SIZE
    jb .err
    cmp word [r12+UCODE_HDR_VER_MAJ],2
    jne .err
    cmp word [r12+UCODE_HDR_VER_MIN],4
    jb .err

    xor ebx,ebx                         ; count = 0
    mov ebp,[r12+UCODE_VERSION]

    ; 1. Main RLC_G payload (ucode_array_offset, ucode_size_bytes)
    mov edi,[r12+UCODE_ARRAY_OFFSET]
    mov esi,[r12+UCODE_DATA_SIZE]
    test esi,esi
    jz .err
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err
    mov [r14+NV23_BIN_OFF],edi
    mov [r14+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_VER],ebp
    mov dword [r14+NV23_BIN_TYPE],PSP_FW_RLC_G
    inc ebx

    ; Macro helper: append optional sub-blob (size_field, off_field, fw_type)
%macro RLC_OPT 3
    mov esi,[r12+%1]
    test esi,esi
    jz %%skip
    cmp ebx,r15d
    jae .err
    mov edi,[r12+%2]
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err
    mov eax,ebx
    shl eax,4
    mov [r14+rax+NV23_BIN_OFF],edi
    mov [r14+rax+NV23_BIN_SIZE],esi
    mov [r14+rax+NV23_BIN_VER],ebp
    mov dword [r14+rax+NV23_BIN_TYPE],%3
    inc ebx
%%skip:
%endmacro

    RLC_OPT RLC_V21_CNTL_SIZE, RLC_V21_CNTL_OFF, PSP_FW_RLC_RESTORE_CNTL
    RLC_OPT RLC_V21_GPM_SIZE,  RLC_V21_GPM_OFF,  PSP_FW_RLC_RESTORE_GPM
    RLC_OPT RLC_V21_SRM_SIZE,  RLC_V21_SRM_OFF,  PSP_FW_RLC_RESTORE_SRM
    RLC_OPT RLC_V22_IRAM_SIZE, RLC_V22_IRAM_OFF, PSP_FW_RLC_IRAM
    RLC_OPT RLC_V22_DRAM_SIZE, RLC_V22_DRAM_OFF, PSP_FW_RLC_DRAM_BOOT
    RLC_OPT RLC_V23_RLCP_SIZE, RLC_V23_RLCP_OFF, PSP_FW_RLC_P
    RLC_OPT RLC_V23_RLCV_SIZE, RLC_V23_RLCV_OFF, PSP_FW_RLC_V
    RLC_OPT RLC_V24_GTAP_SIZE, RLC_V24_GTAP_OFF, PSP_FW_GLOBAL_TAP_DELAYS
    RLC_OPT RLC_V24_SE0_SIZE,  RLC_V24_SE0_OFF,  PSP_FW_SE0_TAP_DELAYS
    RLC_OPT RLC_V24_SE1_SIZE,  RLC_V24_SE1_OFF,  PSP_FW_SE1_TAP_DELAYS
    RLC_OPT RLC_V24_SE2_SIZE,  RLC_V24_SE2_OFF,  PSP_FW_SE2_TAP_DELAYS
    RLC_OPT RLC_V24_SE3_SIZE,  RLC_V24_SE3_OFF,  PSP_FW_SE3_TAP_DELAYS

    mov eax,ebx
    jmp .out
.err:
    mov eax,-1
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_parse_mec_fw(rdi = buf, rsi = len, rdx = out_items[2]) -> eax (1..2 or -1)
; Parses gfx_firmware_header_v1_0 -> CP_MEC + optional CP_MEC_ME1 jump table.
; ----------------------------------------------------------------------------
nv23_parse_mec_fw:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes (40 B) -> rsp % 16 == 0

    mov r12,rdi
    mov r13,rsi
    mov r14,rdx

    test r12,r12
    jz .err
    test r14,r14
    jz .err
    cmp r13,GFX_V10_HDR_SIZE
    jb .err
    cmp word [r12+UCODE_HDR_VER_MAJ],1
    jne .err

    mov r15d,[r12+UCODE_ARRAY_OFFSET]
    mov esi,[r12+UCODE_DATA_SIZE]
    test esi,esi
    jz .err
    mov edi,r15d
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err

    mov ebx,[r12+UCODE_VERSION]
    mov [r14+NV23_BIN_OFF],r15d
    mov [r14+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_VER],ebx
    mov dword [r14+NV23_BIN_TYPE],PSP_FW_CP_MEC

    ; Optional jump table: offset/size in dwords relative to ucode_array_offset
    ; Linux amdgpu_ucode_init_single_fw subtracts jt_size * 4 from CP_MEC main size.
    mov eax,[r12+GFX_V10_JT_SIZE]
    test eax,eax
    jz .one
    cmp eax,0x10000000                  ; prevent *4 overflow
    jae .err
    shl eax,2
    mov esi,eax                         ; jt byte size
    cmp esi,[r14+NV23_BIN_SIZE]         ; reject when jt_bytes >= ucode_size_bytes
    jae .err
    sub [r14+NV23_BIN_SIZE],esi
    mov edi,[r12+GFX_V10_JT_OFFSET]
    cmp edi,0x10000000
    jae .err
    shl edi,2
    add edi,r15d
    jc .err
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err

    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_OFF],edi
    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_VER],ebx
    mov dword [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_TYPE],PSP_FW_CP_MEC_ME1
    mov eax,2
    jmp .out
.one:
    mov eax,1
    jmp .out
.err:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_parse_sdma_fw(rdi = buf, rsi = len, rdx = out_items[2]) -> eax (1..2 or -1)
; Parses sdma_firmware_header_v1_0 -> SDMA0 + optional SDMA0_JT jump table.
; ----------------------------------------------------------------------------
nv23_parse_sdma_fw:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes (40 B) -> rsp % 16 == 0

    mov r12,rdi
    mov r13,rsi
    mov r14,rdx

    test r12,r12
    jz .err
    test r14,r14
    jz .err
    cmp r13,SDMA_V10_HDR_SIZE
    jb .err
    cmp word [r12+UCODE_HDR_VER_MAJ],1
    jne .err

    mov r15d,[r12+UCODE_ARRAY_OFFSET]
    mov esi,[r12+UCODE_DATA_SIZE]
    test esi,esi
    jz .err
    mov edi,r15d
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err

    mov ebx,[r12+UCODE_VERSION]
    mov [r14+NV23_BIN_OFF],r15d
    mov [r14+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_VER],ebx
    mov dword [r14+NV23_BIN_TYPE],PSP_FW_SDMA0

    mov eax,[r12+SDMA_V10_JT_SIZE]
    test eax,eax
    jz .one
    cmp eax,0x10000000
    jae .err
    shl eax,2
    mov esi,eax
    mov edi,[r12+SDMA_V10_JT_OFFSET]
    cmp edi,0x10000000
    jae .err
    shl edi,2
    add edi,r15d
    jc .err
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err

    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_OFF],edi
    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_VER],ebx
    mov dword [r14+NV23_BIN_ITEM_SIZE+NV23_BIN_TYPE],PSP_FW_SDMA0_JT
    mov eax,2
    jmp .out
.one:
    mov eax,1
    jmp .out
.err:
    mov eax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_parse_smc_fw(rdi = buf, rsi = len, rdx = out_item) -> eax (1 ok / 0 err)
; Parses smc_firmware_header_v1_0 or v2_0 (dimgrey_cavefish_smc.bin) -> PSP_FW_SMU.
; ----------------------------------------------------------------------------
nv23_parse_smc_fw:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 B -> 16-byte aligned

    mov r12,rdi
    mov r13,rsi
    mov r14,rdx

    test r12,r12
    jz .err
    test r14,r14
    jz .err
    cmp r13,SMC_V10_HDR_SIZE
    jb .err
    movzx eax,word [r12+UCODE_HDR_VER_MAJ]
    cmp eax,1
    je .ver_ok
    cmp eax,2
    jne .err
    cmp r13,SMC_V20_HDR_SIZE
    jb .err
.ver_ok:
    mov edi,[r12+UCODE_ARRAY_OFFSET]
    mov esi,[r12+UCODE_DATA_SIZE]
    test esi,esi
    jz .err
    mov rdx,r13
    call nv23_span_ok
    test eax,eax
    jz .err

    mov eax,[r12+UCODE_VERSION]
    mov [r14+NV23_BIN_OFF],edi
    mov [r14+NV23_BIN_SIZE],esi
    mov [r14+NV23_BIN_VER],eax
    mov dword [r14+NV23_BIN_TYPE],PSP_FW_SMU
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
