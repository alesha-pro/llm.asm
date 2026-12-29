; ============================================================================
; drivers/amd_navi23/navi23_mec.inc - Pure-NASM GFX10.3 MEC/HQD & PM4 Builder
;
; Reusable across UEFI bring-up (navi23_m3.asm), M4 HAL, and native ELF64 tests.
; All functions follow System V AMD64 ABI and preserve callee-saved registers.
; Requires drivers/amd_navi23/navi23_m3_regs.inc.
;
; Struct NV23_MQD_PARAMS (64 bytes):
;   +0x00: dq mqd_gpu         GPU MC VA of 2 KiB MQD (4-byte aligned)
;   +0x08: dq pq_gpu          GPU MC VA of compute PQ ring (256-byte aligned)
;   +0x10: dq eop_gpu         GPU MC VA of EOP buffer (256-byte aligned)
;   +0x18: dq rptr_gpu        GPU MC VA of 8-byte RPTR report slot
;   +0x20: dq wptr_gpu        GPU MC VA of 8-byte WPTR poll slot
;   +0x28: dd pq_size_bytes   Ring size in bytes (power of 2, >= 256)
;   +0x2c: dd eop_size_bytes  EOP size in bytes (power of 2, >= 256)
;   +0x30: dd doorbell_idx    BAR2 dword index (e.g. NV23_DB_MEC_RING0_IDX)
;   +0x34: dd vmid            VMID for queue (0 = Context0 GART, 1 = Context1)
;   +0x38: dd reserved
;   +0x3c: dd flags           bit 0 = use_doorbell
;
; Copyright notice for adapted AMD v10_compute_mqd & PM4 layouts
; (v10_structs.h, nvd.h, gfx_v10_0.c):
;
; Copyright (C) 2019 Advanced Micro Devices, Inc.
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
;
; Struct NV23_DISPATCH_PARAMS (64 bytes):
;   +0x00: dq code_va         GPU VA of kernel ISA entry (256-byte aligned)
;   +0x08: dq kernarg_va      GPU VA of kernarg buffer (passed in s[0:1])
;   +0x10: dd rsrc1           COMPUTE_PGM_RSRC1
;   +0x14: dd rsrc2           COMPUTE_PGM_RSRC2 (incl. LDS_SIZE at bit 15)
;   +0x18: dd rsrc3           COMPUTE_PGM_RSRC3 (0 on gfx1032)
;   +0x1c: dd initiator       COMPUTE_DISPATCH_INITIATOR (0x8005 for Wave32)
;   +0x20: dd dim_x           Workgroups X (>= 1)
;   +0x24: dd dim_y           Workgroups Y (>= 1)
;   +0x28: dd dim_z           Workgroups Z (>= 1)
;   +0x2c: dd num_thread_x    Workgroup size X (>= 1)
;   +0x30: dd num_thread_y    Workgroup size Y (>= 1)
;   +0x34: dd num_thread_z    Workgroup size Z (>= 1)
;   +0x38: dd gc_base0        GC base[0] dword offset (0 -> default 0x1260)
;   +0x3c: dd reserved
;
; Struct NV23_MEC_RING (56 bytes):
;   +0x00: dq ring_cpu
;   +0x08: dq ring_gpu
;   +0x10: dq rptr_gpu
;   +0x18: dq wptr_cpu
;   +0x20: dq wptr_gpu
;   +0x28: dd ring_dw_mask    (ring_bytes / 4) - 1
;   +0x2c: dd doorbell_idx
;   +0x30: dq wptr_dw         Monotonic dword WPTR (MEC HW WPTR is in dwords!)
; ============================================================================

%ifndef NAVI23_MEC_INC
%define NAVI23_MEC_INC

%define MQDP_MQD_GPU                    0x00
%define MQDP_PQ_GPU                     0x08
%define MQDP_EOP_GPU                    0x10
%define MQDP_RPTR_GPU                   0x18
%define MQDP_WPTR_GPU                   0x20
%define MQDP_PQ_SIZE                    0x28
%define MQDP_EOP_SIZE                   0x2c
%define MQDP_DB_IDX                     0x30
%define MQDP_VMID                       0x34
%define MQDP_FLAGS                      0x3c
%define MQDP_STRUCT_SIZE                0x40

%define DISP_CODE_VA                    0x00
%define DISP_KARG_VA                    0x08
%define DISP_RSRC1                      0x10
%define DISP_RSRC2                      0x14
%define DISP_RSRC3                      0x18
%define DISP_INITIATOR                  0x1c
%define DISP_DIM_X                      0x20
%define DISP_DIM_Y                      0x24
%define DISP_DIM_Z                      0x28
%define DISP_NTHR_X                     0x2c
%define DISP_NTHR_Y                     0x30
%define DISP_NTHR_Z                     0x34
%define DISP_GC_BASE0                   0x38
%define DISP_STRUCT_SIZE                0x40

%define MEC_RING_CPU                    0x00
%define MEC_RING_GPU                    0x08
%define MEC_RING_RPTR_GPU               0x10
%define MEC_RING_WPTR_CPU               0x18
%define MEC_RING_WPTR_GPU               0x20
%define MEC_RING_DW_MASK                0x28
%define MEC_RING_DB_IDX                 0x2c
%define MEC_RING_WPTR_DW                0x30
%define MEC_RING_STRUCT_SIZE            0x38

%define PM4_ACQUIRE_MEM_DW              8
%define PM4_DISPATCH_DW                 36
%define PM4_RELEASE_MEM_DW              8

; ----------------------------------------------------------------------------
; Internal helper: _nv23_log2_pow2(edi = val) -> eax (log2 if power-of-2, else -1)
; ----------------------------------------------------------------------------
_nv23_log2_pow2:
    test edi,edi
    jz .bad
    lea eax,[edi-1]
    test eax,edi
    jnz .bad
    bsr eax,edi
    ret
.bad:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; nv23_mqd_init(rdi = mqd_cpu*, rsi = NV23_MQD_PARAMS*) -> eax (0 ok, -1 invalid)
;   Populates a 2048-byte struct v10_compute_mqd matching gfx_v10_0_compute_mqd_init.
; ----------------------------------------------------------------------------
nv23_mqd_init:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 -> 16-byte aligned

    mov rbx,rdi                         ; mqd_cpu
    mov r12,rsi                         ; params

    ; Validate alignments and sizes
    test qword [r12+MQDP_MQD_GPU],3
    jnz .bad
    test qword [r12+MQDP_PQ_GPU],0xff
    jnz .bad
    test qword [r12+MQDP_EOP_GPU],0xff
    jnz .bad
    cmp dword [r12+MQDP_VMID],15
    ja .bad

    mov edi,[r12+MQDP_PQ_SIZE]
    cmp edi,256
    jb .bad
    shr edi,2                           ; dwords
    call _nv23_log2_pow2
    test eax,eax
    js .bad
    dec eax                             ; QUEUE_SIZE = log2(dw) - 1
    mov r13d,eax

    mov edi,[r12+MQDP_EOP_SIZE]
    cmp edi,256
    jb .bad
    shr edi,2                           ; dwords
    call _nv23_log2_pow2
    test eax,eax
    js .bad
    dec eax                             ; EOP_SIZE = log2(dw) - 1
    mov r14d,eax

    ; Zero full 2048-byte v10_compute_mqd
    mov rdi,rbx
    xor eax,eax
    mov ecx,MQD_SIZE_BYTES / 8
    rep stosq

    ; Static header and shader engine masks
    mov dword [rbx+MQD_OFF_HEADER],MQD_HEADER_MAGIC
    mov dword [rbx+MQD_OFF_PIPELINESTAT_EN],1
    mov dword [rbx+MQD_OFF_STATIC_SE0],0xffffffff
    mov dword [rbx+MQD_OFF_STATIC_SE1],0xffffffff
    mov dword [rbx+MQD_OFF_STATIC_SE2],0xffffffff
    mov dword [rbx+MQD_OFF_STATIC_SE3],0xffffffff
    mov dword [rbx+MQD_OFF_MISC_RESERVED],3

    ; EOP base (>> 8) and control
    mov rax,[r12+MQDP_EOP_GPU]
    shr rax,8
    mov [rbx+MQD_OFF_CP_HQD_EOP_BASE_LO],eax
    shr rax,32
    mov [rbx+MQD_OFF_CP_HQD_EOP_BASE_HI],eax
    mov [rbx+MQD_OFF_CP_HQD_EOP_CTRL],r14d

    ; Doorbell control
    xor eax,eax
    test dword [r12+MQDP_FLAGS],1
    jz .no_db
    mov eax,[r12+MQDP_DB_IDX]
    shl eax,CP_HQD_DB_OFFSET_SHIFT
    or eax,CP_HQD_DB_ENABLE
.no_db:
    mov [rbx+MQD_OFF_CP_HQD_DB_CTRL],eax

    ; MQD base and control (VMID 0 for MQD)
    mov rax,[r12+MQDP_MQD_GPU]
    and eax,0xfffffffc
    mov [rbx+MQD_OFF_CP_MQD_BASE_LO],eax
    mov rax,[r12+MQDP_MQD_GPU]
    shr rax,32
    mov [rbx+MQD_OFF_CP_MQD_BASE_HI],eax
    mov dword [rbx+MQD_OFF_CP_MQD_CTRL],0

    ; PQ base (>> 8)
    mov rax,[r12+MQDP_PQ_GPU]
    shr rax,8
    mov [rbx+MQD_OFF_CP_HQD_PQ_BASE_LO],eax
    shr rax,32
    mov [rbx+MQD_OFF_CP_HQD_PQ_BASE_HI],eax

    ; PQ control: QUEUE_SIZE | RPTR_BLOCK_SIZE(9 = 4 KiB) | UNORD | PRIV | KMD
    mov eax,r13d
    or eax,(9 << CP_HQD_PQ_RPTR_BLK_SHIFT)
    or eax,CP_HQD_PQ_UNORD_DISPATCH
    or eax,CP_HQD_PQ_PRIV_STATE
    or eax,CP_HQD_PQ_KMD_QUEUE
    mov [rbx+MQD_OFF_CP_HQD_PQ_CTRL],eax

    ; RPTR writeback address (hi masked to 16 bits per gfx_v10_0)
    mov rax,[r12+MQDP_RPTR_GPU]
    and eax,0xfffffffc
    mov [rbx+MQD_OFF_CP_HQD_RPTR_ADDR_LO],eax
    mov rax,[r12+MQDP_RPTR_GPU]
    shr rax,32
    and eax,0xffff
    mov [rbx+MQD_OFF_CP_HQD_RPTR_ADDR_HI],eax

    ; WPTR poll address (hi masked to 16 bits per gfx_v10_0)
    mov rax,[r12+MQDP_WPTR_GPU]
    and eax,0xfffffffc
    mov [rbx+MQD_OFF_CP_HQD_WPTR_POLL_LO],eax
    mov rax,[r12+MQDP_WPTR_GPU]
    shr rax,32
    and eax,0xffff
    mov [rbx+MQD_OFF_CP_HQD_WPTR_POLL_HI],eax

    ; VMID, persistent state, active
    mov eax,[r12+MQDP_VMID]
    mov [rbx+MQD_OFF_CP_HQD_VMID],eax
    mov dword [rbx+MQD_OFF_CP_HQD_PERSISTENT],CP_HQD_PRELOAD_SIZE_VAL
    mov dword [rbx+MQD_OFF_CP_HQD_ACTIVE],1

    xor eax,eax
    jmp .out
.bad:
    mov eax,-1
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_pm4_emit_acquire_mem(rdi = dst_dw*) -> eax (8 dwords written)
;   Emits GFX10.3 8-dword PACKET3_ACQUIRE_MEM full GCR cache flush/invalidate.
; ----------------------------------------------------------------------------
nv23_pm4_emit_acquire_mem:
    mov dword [rdi+0],PM4_PKT3(PM4_OP_ACQUIRE_MEM, 6)
    mov dword [rdi+4],0
    mov dword [rdi+8],0xffffffff
    mov dword [rdi+12],0x00ffffff
    mov dword [rdi+16],0
    mov dword [rdi+20],0
    mov dword [rdi+24],0x0000000a
    mov dword [rdi+28],PM4_GCR_CNTL_FULL_FLUSH
    mov eax,PM4_ACQUIRE_MEM_DW
    ret

; ----------------------------------------------------------------------------
; nv23_pm4_fill_dispatch(rdi = dst_dw*, rsi = NV23_DISPATCH_PARAMS*)
;   -> eax (PM4_DISPATCH_DW = 36 dwords written, or -1 on invalid params)
;   Builds a complete GFX10.3 PM4 compute dispatch sequence (SH regs + DIRECT).
; ----------------------------------------------------------------------------
nv23_pm4_fill_dispatch:
    ; Validate inputs
    test qword [rsi+DISP_CODE_VA],0xff
    jnz .bad
    cmp dword [rsi+DISP_DIM_X],0
    je .bad
    cmp dword [rsi+DISP_DIM_Y],0
    je .bad
    cmp dword [rsi+DISP_DIM_Z],0
    je .bad
    cmp dword [rsi+DISP_NTHR_X],0
    je .bad
    cmp dword [rsi+DISP_NTHR_Y],0
    je .bad
    cmp dword [rsi+DISP_NTHR_Z],0
    je .bad

    ; sh_delta = (gc_base0 ? gc_base0 : 0x1260) - 0x2c00
    mov r8d,[rsi+DISP_GC_BASE0]
    test r8d,r8d
    jnz .have_base
    mov r8d,GC_DEFAULT_BASE0
.have_base:
    sub r8d,PM4_SH_REG_BASE

    ; 1) SET_SH_REG COMPUTE_PGM_LO / HI (4 dw, code_va >> 8)
    mov dword [rdi+0],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2)
    lea eax,[r8+GC_COMPUTE_PGM_LO_OFF]
    mov [rdi+4],eax
    mov rcx,[rsi+DISP_CODE_VA]
    shr rcx,8
    mov [rdi+8],ecx
    shr rcx,32
    mov [rdi+12],ecx

    ; 2) SET_SH_REG COMPUTE_PGM_RSRC1 / RSRC2 (4 dw)
    mov dword [rdi+16],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2)
    lea eax,[r8+GC_COMPUTE_PGM_RSRC1_OFF]
    mov [rdi+20],eax
    mov eax,[rsi+DISP_RSRC1]
    mov [rdi+24],eax
    mov eax,[rsi+DISP_RSRC2]
    mov [rdi+28],eax

    ; 3) SET_SH_REG COMPUTE_PGM_RSRC3 (3 dw)
    mov dword [rdi+32],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 1)
    lea eax,[r8+GC_COMPUTE_PGM_RSRC3_OFF]
    mov [rdi+36],eax
    mov eax,[rsi+DISP_RSRC3]
    mov [rdi+40],eax

    ; 4) SET_SH_REG COMPUTE_RESOURCE_LIMITS..STATIC_SE3 (8 dw: 6 contiguous regs)
    mov dword [rdi+44],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 6)
    lea eax,[r8+GC_COMPUTE_RESOURCE_LIMITS_OFF]
    mov [rdi+48],eax
    mov dword [rdi+52],0                ; RESOURCE_LIMITS
    mov dword [rdi+56],0xffffffff       ; STATIC_THREAD_MGMT_SE0
    mov dword [rdi+60],0xffffffff       ; STATIC_THREAD_MGMT_SE1
    mov dword [rdi+64],0                ; TMPRING_SIZE
    mov dword [rdi+68],0xffffffff       ; STATIC_THREAD_MGMT_SE2
    mov dword [rdi+72],0xffffffff       ; STATIC_THREAD_MGMT_SE3

    ; 5) SET_SH_REG COMPUTE_START_X..NUM_THREAD_Z (8 dw: 6 contiguous regs)
    mov dword [rdi+76],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 6)
    lea eax,[r8+GC_COMPUTE_START_X_OFF]
    mov [rdi+80],eax
    mov dword [rdi+84],0                ; START_X
    mov dword [rdi+88],0                ; START_Y
    mov dword [rdi+92],0                ; START_Z
    mov eax,[rsi+DISP_NTHR_X]
    mov [rdi+96],eax                    ; NUM_THREAD_X
    mov eax,[rsi+DISP_NTHR_Y]
    mov [rdi+100],eax                   ; NUM_THREAD_Y
    mov eax,[rsi+DISP_NTHR_Z]
    mov [rdi+104],eax                   ; NUM_THREAD_Z

    ; 6) SET_SH_REG COMPUTE_USER_DATA_0..1 (4 dw: kernarg pointer in s[0:1])
    mov dword [rdi+108],PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2)
    lea eax,[r8+GC_COMPUTE_USER_DATA_0_OFF]
    mov [rdi+112],eax
    mov rcx,[rsi+DISP_KARG_VA]
    mov [rdi+116],ecx
    shr rcx,32
    mov [rdi+120],ecx

    ; 7) DISPATCH_DIRECT (5 dw: dim_x, dim_y, dim_z, initiator)
    mov dword [rdi+124],PM4_PKT3_COMPUTE(PM4_OP_DISPATCH_DIRECT, 3)
    mov eax,[rsi+DISP_DIM_X]
    mov [rdi+128],eax
    mov eax,[rsi+DISP_DIM_Y]
    mov [rdi+132],eax
    mov eax,[rsi+DISP_DIM_Z]
    mov [rdi+136],eax
    mov eax,[rsi+DISP_INITIATOR]
    mov [rdi+140],eax

    mov eax,PM4_DISPATCH_DW
    ret
.bad:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; nv23_pm4_emit_release_mem64(rdi = dst_dw*, rsi = fence_va, rdx = seq64)
;   -> eax (8 dwords written, or -1 if fence_va not 8-byte aligned)
; ----------------------------------------------------------------------------
nv23_pm4_emit_release_mem64:
    test rsi,7
    jnz .bad
    mov dword [rdi+0],PM4_PKT3(PM4_OP_RELEASE_MEM, 6)
    mov dword [rdi+4],PM4_RELMEM_DW1_CS_FLUSH
    mov dword [rdi+8],PM4_RELMEM_DW2_DATA64
    mov [rdi+12],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+16],eax
    mov [rdi+20],edx
    mov rax,rdx
    shr rax,32
    mov [rdi+24],eax
    mov dword [rdi+28],0
    mov eax,PM4_RELEASE_MEM_DW
    ret
.bad:
    mov eax,-1
    ret

; ----------------------------------------------------------------------------
; nv23_mec_ring_write(rdi = NV23_MEC_RING*, esi = dword)
; ----------------------------------------------------------------------------
nv23_mec_ring_write:
    mov rax,[rdi+MEC_RING_WPTR_DW]
    mov ecx,[rdi+MEC_RING_DW_MASK]
    mov rdx,[rdi+MEC_RING_CPU]
    mov r8,rax
    and r8,rcx
    mov [rdx+r8*4],esi
    inc rax
    mov [rdi+MEC_RING_WPTR_DW],rax
    ret

; ----------------------------------------------------------------------------
; nv23_mec_ring_emit_ib(rdi = ring*, rsi = ib_va, edx = ib_dw_len, ecx = vmid)
;   -> eax (0 ok, -1 invalid)
; ----------------------------------------------------------------------------
nv23_mec_ring_emit_ib:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8

    test rsi,3
    jnz .bad
    test edx,edx
    jz .bad
    cmp edx,0x000fffff
    ja .bad
    cmp ecx,15
    ja .bad

    mov rbx,rdi
    mov r12,rsi                         ; ib_va
    mov r13d,edx                        ; ib_dw_len
    mov r14d,ecx                        ; vmid

    mov rdi,rbx
    mov esi,PM4_PKT3(PM4_OP_INDIRECT_BUFFER, 2)
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,r12d
    and esi,0xfffffffc
    call nv23_mec_ring_write

    mov rdi,rbx
    mov rax,r12
    shr rax,32
    mov esi,eax
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,r13d
    or esi,PM4_IB_VALID
    mov eax,r14d
    shl eax,PM4_IB_VMID_SHIFT
    or esi,eax
    call nv23_mec_ring_write

    xor eax,eax
    jmp .out
.bad:
    mov eax,-1
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_mec_ring_emit_release_mem64(rdi = ring*, rsi = fence_va, rdx = seq64)
;   -> eax (0 ok, -1 invalid)
; ----------------------------------------------------------------------------
nv23_mec_ring_emit_release_mem64:
    push rbx
    push r12
    push r13
    test rsi,7
    jnz .bad

    mov rbx,rdi
    mov r12,rsi
    mov r13,rdx

    mov rdi,rbx
    mov esi,PM4_PKT3(PM4_OP_RELEASE_MEM, 6)
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,PM4_RELMEM_DW1_CS_FLUSH
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,PM4_RELMEM_DW2_DATA64
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,r12d
    call nv23_mec_ring_write

    mov rdi,rbx
    mov rax,r12
    shr rax,32
    mov esi,eax
    call nv23_mec_ring_write

    mov rdi,rbx
    mov esi,r13d
    call nv23_mec_ring_write

    mov rdi,rbx
    mov rax,r13
    shr rax,32
    mov esi,eax
    call nv23_mec_ring_write

    mov rdi,rbx
    xor esi,esi
    call nv23_mec_ring_write

    xor eax,eax
    jmp .out
.bad:
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_mec_commit_wptr(rdi = ring*) -> rax (wptr_dw in dwords)
; ----------------------------------------------------------------------------
nv23_mec_commit_wptr:
    mov rax,[rdi+MEC_RING_WPTR_DW]
    mov rdx,[rdi+MEC_RING_WPTR_CPU]
    sfence
    mov [rdx],rax
    sfence
    ret

%endif
