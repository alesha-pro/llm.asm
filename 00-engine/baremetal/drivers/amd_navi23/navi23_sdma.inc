; ============================================================================
; drivers/amd_navi23/navi23_sdma.inc - Pure-NASM SDMA v5.2 Ring & Packet Builder
;
; Reusable across UEFI bring-up (navi23_m3.asm), M4 HAL, and native ELF64 tests.
; All functions follow System V AMD64 ABI and preserve callee-saved registers.
; Requires drivers/amd_navi23/navi23_m3_regs.inc.
;
; Ring descriptor struct NV23_SDMA_RING (56 bytes):
;   +0x00: dq ring_cpu       CPU virtual address of ring buffer
;   +0x08: dq ring_gpu       GPU MC VA of ring buffer (256-byte aligned)
;   +0x10: dq rptr_gpu       GPU MC VA of 8-byte RPTR writeback slot
;   +0x18: dq wptr_cpu       CPU virtual address of 8-byte WPTR poll slot
;   +0x20: dq wptr_gpu       GPU MC VA of 8-byte WPTR poll slot
;   +0x28: dd ring_dw_mask   (ring_bytes / 4) - 1 (power-of-2 ring size)
;   +0x2c: dd doorbell_idx   BAR2 dword index (e.g. NV23_DB_SDMA0_IDX = 0x200)
;   +0x30: dq wptr_dw        Monotonic dword write pointer (HW wptr = wptr_dw<<2)
;
; Copyright notice for adapted AMD SDMA v5.2 packet layouts (sdma_v5_2.c):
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
; ============================================================================

%ifndef NAVI23_SDMA_INC
%define NAVI23_SDMA_INC

%define SDMA_RING_CPU                   0x00
%define SDMA_RING_GPU                   0x08
%define SDMA_RING_RPTR_GPU              0x10
%define SDMA_RING_WPTR_CPU              0x18
%define SDMA_RING_WPTR_GPU              0x20
%define SDMA_RING_DW_MASK               0x28
%define SDMA_RING_DB_IDX                0x2c
%define SDMA_RING_WPTR_DW               0x30
%define SDMA_RING_STRUCT_SIZE           0x38

; ----------------------------------------------------------------------------
; nv23_sdma_ring_write(rdi = ring*, esi = dword)
;   Appends one dword to the circular ring buffer and increments wptr_dw.
; ----------------------------------------------------------------------------
nv23_sdma_ring_write:
    mov rax,[rdi+SDMA_RING_WPTR_DW]
    mov ecx,[rdi+SDMA_RING_DW_MASK]
    mov rdx,[rdi+SDMA_RING_CPU]
    mov r8,rax
    and r8,rcx
    mov [rdx+r8*4],esi
    inc rax
    mov [rdi+SDMA_RING_WPTR_DW],rax
    ret

; ----------------------------------------------------------------------------
; nv23_sdma_emit_nop(rdi = ring*, esi = count_dw)
; ----------------------------------------------------------------------------
nv23_sdma_emit_nop:
    push rbx
    push r12
    sub rsp,8
    mov rbx,rdi
    mov r12d,esi
.loop:
    test r12d,r12d
    jz .done
    mov rdi,rbx
    xor esi,esi
    call nv23_sdma_ring_write
    dec r12d
    jmp .loop
.done:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_sdma_emit_copy_linear(rdi = ring*, rsi = src_va, rdx = dst_va,
;                            ecx = byte_count) -> eax (0 ok, -1 invalid)
;   Emits a 7-dword SDMA v5.2 SDMA_OP_COPY / SDMA_SUBOP_COPY_LINEAR packet.
; ----------------------------------------------------------------------------
nv23_sdma_emit_copy_linear:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 32 + 8 = 40 -> 16-byte aligned

    test ecx,ecx
    jz .bad
    cmp ecx,SDMA_COPY_LINEAR_MAX_BYTES
    ja .bad

    mov rbx,rdi
    mov r12,rsi                         ; src_va
    mov r13,rdx                         ; dst_va
    mov r14d,ecx                        ; byte_count
    dec r14d                            ; HW field is byte_count - 1

    mov rdi,rbx
    mov esi,SDMA_PKT_COPY_LINEAR_HDR
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r14d
    call nv23_sdma_ring_write

    mov rdi,rbx
    xor esi,esi                         ; endian swap = 0
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r12d
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov rax,r12
    shr rax,32
    mov esi,eax
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r13d
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov rax,r13
    shr rax,32
    mov esi,eax
    call nv23_sdma_ring_write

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
; nv23_sdma_emit_fence64(rdi = ring*, rsi = fence_va, rdx = seq64)
;   -> eax (0 ok, -1 invalid)
;   Emits two 4-dword uncached SDMA_OP_FENCE packets (low32 at va, high32 at va+4).
; ----------------------------------------------------------------------------
nv23_sdma_emit_fence64:
    push rbx
    push r12
    push r13
    test rsi,3
    jnz .bad

    mov rbx,rdi
    mov r12,rsi                         ; fence_va
    mov r13,rdx                         ; seq64

    ; Low 32 bits at fence_va
    mov rdi,rbx
    mov esi,SDMA_PKT_FENCE_UC_HDR
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r12d
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov rax,r12
    shr rax,32
    mov esi,eax
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r13d
    call nv23_sdma_ring_write

    ; High 32 bits at fence_va + 4
    add r12,4
    mov rdi,rbx
    mov esi,SDMA_PKT_FENCE_UC_HDR
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov esi,r12d
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov rax,r12
    shr rax,32
    mov esi,eax
    call nv23_sdma_ring_write

    mov rdi,rbx
    mov rax,r13
    shr rax,32
    mov esi,eax
    call nv23_sdma_ring_write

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
; nv23_sdma_commit_wptr(rdi = ring*) -> rax (wptr_bytes = wptr_dw << 2)
;   Writes 64-bit byte WPTR to wptr_cpu poll slot with sfence, returns value
;   to write to BAR2 64-bit doorbell at ring->doorbell_idx.
; ----------------------------------------------------------------------------
nv23_sdma_commit_wptr:
    mov rax,[rdi+SDMA_RING_WPTR_DW]
    shl rax,2                           ; SDMA v5.2 WPTR is in bytes
    mov rdx,[rdi+SDMA_RING_WPTR_CPU]
    sfence
    mov [rdx],rax
    sfence
    ret

%endif
