; ============================================================================
; drivers/amd_navi23/navi23_gpuvm.inc - GFX10 4-level GPUVM & Context0 GART
;
; Pure x86-64 NASM page-table builder and walker for AMD Navi 23 (GFXHUB v2.1
; and MMHUB v2.0). Zero UEFI or OS dependencies. Standard SysV x86-64 ABI.
;
; 4-level 48-bit GPUVM hierarchy (PAGE_TABLE_DEPTH = 3, block_size = 9 -> 512
; qword entries per 4 KiB page):
;   Level 3 (PDB2): VA bits [47:39] -> points to PDB1 (4 KiB page)
;   Level 2 (PDB1): VA bits [38:30] -> points to PDB0 (4 KiB page)
;   Level 1 (PDB0): VA bits [29:21] -> 2 MiB leaf (AMDGPU_PDE_PTE bit 54 set)
;                                      OR points to PTB (4 KiB page)
;   Level 0 (PTB):  VA bits [20:12] -> 4 KiB leaf PTE
;
; Public functions:
;   nv23_vm_init(rdi = ctx, rsi = arena_cpu, rdx = arena_gpu, ecx = max_pages,
;                r8 = pde_flags) -> eax (1 ok / 0 err)
;   nv23_vm_map(rdi = ctx, rsi = va, rdx = pa, ecx = leaf_shift (12 or 21),
;               r8 = pte_flags) -> eax (1 ok / 0 err)
;   nv23_vm_walk(rdi = ctx, rsi = va, rdx = out_pa, rcx = out_flags,
;                r8 = out_shift) -> eax (1 mapped / 0 unmapped)
;   nv23_gart_map(rdi = gart_cpu, rsi = gart_num_pages, rdx = gart_va_offset,
;                 rcx = sys_pa, r8 = pte_flags) -> eax (1 ok / 0 err)
;
; Copyright notice for the adapted GFX10 PTE/PDE bit layouts (amdgpu_vm.h):
;
; Copyright (C) 2016 Advanced Micro Devices, Inc.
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

; Internal helper: zero a 4 KiB page at rdi (preserves rdi).
nv23_zero_page:
    push rdi
    xor eax,eax
    mov ecx,512
    rep stosq
    pop rdi
    ret

; Internal helper: convert a table GPU address (rax) inside ctx's contiguous
; arena to its CPU pointer in rax, or 0 if out of range / misaligned.
; r12 = ctx, rax = table_gpu -> rax = table_cpu (or 0)
nv23_vm_gpu2cpu:
    sub rax,[r12+VM_CTX_ARENA_GPU]
    jb .bad
    test eax,0xfff
    jnz .bad
    mov ecx,[r12+VM_CTX_USED_PAGES]
    shl rcx,12
    cmp rax,rcx
    jae .bad
    add rax,[r12+VM_CTX_ARENA_CPU]
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; nv23_vm_init(rdi = ctx, rsi = arena_cpu, rdx = arena_gpu, ecx = max_pages,
;              r8 = pde_flags) -> eax (1 ok / 0 err)
; ----------------------------------------------------------------------------
nv23_vm_init:
    test rdi,rdi
    jz .bad
    test rsi,rsi
    jz .bad
    test rdx,0xfff                      ; arena_gpu must be 4 KiB aligned
    jnz .bad
    test ecx,ecx
    jz .bad
    mov rax,~AMDGPU_ADDR_MASK
    test rdx,rax
    jnz .bad                            ; must fit within 48-bit physical mask

    mov [rdi+VM_CTX_ARENA_CPU],rsi
    mov [rdi+VM_CTX_ARENA_GPU],rdx
    mov [rdi+VM_CTX_MAX_PAGES],ecx
    mov dword [rdi+VM_CTX_USED_PAGES],1 ; page 0 = root PDB2
    mov rax,~AMDGPU_ADDR_MASK
    and r8,rax
    or r8,AMDGPU_PTE_VALID
    mov [rdi+VM_CTX_PDE_FLAGS],r8
    mov [rdi+VM_CTX_ROOT_GPU],rdx
    mov qword [rdi+VM_CTX_RESERVED],0

    ; Zero root PDB2 page
    push rdi
    mov rdi,rsi
    call nv23_zero_page
    pop rdi
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; nv23_vm_map(rdi = ctx, rsi = va, rdx = pa, ecx = leaf_shift (12 or 21),
;             r8 = pte_flags) -> eax (1 ok / 0 err)
;
; Capacity-checks all missing intermediate pages before allocating any page so
; a failed map leaves the page tables unchanged.
; ----------------------------------------------------------------------------
nv23_vm_map:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40                          ; 48 + 40 = 88 B -> rsp % 16 == 0
    ; Locals:
    ;   [rsp+0]  = va
    ;   [rsp+8]  = pa
    ;   [rsp+16] = pte_flags
    ;   [rsp+24] = leaf_shift (12 or 21)
    ;   [rsp+32] = needed_pages

    test rdi,rdi
    jz .fail
    cmp dword [rdi+VM_CTX_USED_PAGES],0
    je .fail

    ; Check VA < 2^48 and PA fits in AMDGPU_ADDR_MASK
    mov rax,rsi
    shr rax,48
    jnz .fail
    mov rax,~AMDGPU_ADDR_MASK
    test rdx,rax
    jnz .fail

    ; Validate leaf_shift and alignment
    cmp ecx,12
    je .chk_4k
    cmp ecx,21
    je .chk_2m
    jmp .fail

.chk_4k:
    test esi,0xfff
    jnz .fail
    test edx,0xfff
    jnz .fail
    jmp .args_ok

.chk_2m:
    test esi,0x1fffff
    jnz .fail
    test edx,0x1fffff
    jnz .fail

.args_ok:
    mov r12,rdi                         ; r12 = ctx
    mov [rsp+0],rsi
    mov [rsp+8],rdx
    mov rax,~AMDGPU_ADDR_MASK
    and r8,rax
    or r8,AMDGPU_PTE_VALID
    mov [rsp+16],r8
    mov [rsp+24],ecx

    ; Dry-run capacity & conflict check across PDB2 -> PDB1 -> PDB0 (-> PTB)
    xor r15d,r15d                       ; needed = 0
    mov rbx,[r12+VM_CTX_ARENA_CPU]      ; rbx = PDB2 cpu

    ; Level 3: PDB2[va[47:39]]
    mov rax,[rsp+0]
    shr rax,39
    and eax,0x1ff
    mov rbp,[rbx+rax*8]
    test rbp,AMDGPU_PTE_VALID
    jnz .chk_l2
    ; Missing PDB1 (+ PDB0, + PTB if 4K)
    mov r15d,2
    cmp dword [rsp+24],12
    jne .chk_cap
    inc r15d
    jmp .chk_cap

.chk_l2:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .fail
    mov rbx,rax                         ; PDB1 cpu
    mov rax,[rsp+0]
    shr rax,30
    and eax,0x1ff
    mov rbp,[rbx+rax*8]
    test rbp,AMDGPU_PTE_VALID
    jnz .chk_l1
    ; Missing PDB0 (+ PTB if 4K)
    mov r15d,1
    cmp dword [rsp+24],12
    jne .chk_cap
    inc r15d
    jmp .chk_cap

.chk_l1:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .fail
    mov rbx,rax                         ; PDB0 cpu
    mov rax,[rsp+0]
    shr rax,21
    and eax,0x1ff
    mov rbp,[rbx+rax*8]
    test rbp,AMDGPU_PTE_VALID
    jz .l1_empty
    ; Existing PDB0 entry: if 2M map -> conflict! If 4K map and PDE_PTE set -> conflict!
    cmp dword [rsp+24],21
    je .fail
    bt rbp,AMDGPU_PDE_PTE_BIT
    jc .fail
    ; Walk into existing PTB and verify target PTE is empty
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .fail
    mov rdx,[rsp+0]
    shr rdx,12
    and edx,0x1ff
    test qword [rax+rdx*8],AMDGPU_PTE_VALID
    jnz .fail
    jmp .chk_cap

.l1_empty:
    cmp dword [rsp+24],12
    jne .chk_cap
    mov r15d,1                          ; need 1 PTB page

.chk_cap:
    mov eax,[r12+VM_CTX_USED_PAGES]
    add eax,r15d
    jc .fail
    cmp eax,[r12+VM_CTX_MAX_PAGES]
    ja .fail

    ; Publish path (guaranteed enough arena pages and no conflicts)
    ; 1. Ensure PDB1 at PDB2[va[47:39]]
    mov rbx,[r12+VM_CTX_ARENA_CPU]      ; PDB2 cpu
    mov rax,[rsp+0]
    shr rax,39
    and eax,0x1ff
    mov r13,rax
    mov rbp,[rbx+r13*8]
    test rbp,AMDGPU_PTE_VALID
    jnz .have_pdb1
    call nv23_vm_alloc_page             ; rax = new page gpu, rdx = new page cpu
    or rax,[r12+VM_CTX_PDE_FLAGS]
    mov [rbx+r13*8],rax
    mov rbx,rdx
    jmp .step_pdb0
.have_pdb1:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    mov rbx,rax

.step_pdb0:
    ; 2. Ensure PDB0 at PDB1[va[38:30]]
    mov rax,[rsp+0]
    shr rax,30
    and eax,0x1ff
    mov r13,rax
    mov rbp,[rbx+r13*8]
    test rbp,AMDGPU_PTE_VALID
    jnz .have_pdb0
    call nv23_vm_alloc_page
    or rax,[r12+VM_CTX_PDE_FLAGS]
    mov [rbx+r13*8],rax
    mov rbx,rdx
    jmp .step_leaf
.have_pdb0:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    mov rbx,rax

.step_leaf:
    ; 3. PDB0[va[29:21]]
    mov rax,[rsp+0]
    shr rax,21
    and eax,0x1ff
    mov r13,rax
    cmp dword [rsp+24],21
    je .install_2m

    ; 4 KiB leaf: ensure PTB at PDB0[r13]
    mov rbp,[rbx+r13*8]
    test rbp,AMDGPU_PTE_VALID
    jnz .have_ptb
    call nv23_vm_alloc_page
    or rax,[r12+VM_CTX_PDE_FLAGS]
    mov [rbx+r13*8],rax
    mov rbx,rdx
    jmp .install_4k
.have_ptb:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbp
    and rax,r10
    call nv23_vm_gpu2cpu
    mov rbx,rax

.install_4k:
    mov rax,[rsp+0]
    shr rax,12
    and eax,0x1ff
    mov rdx,[rsp+8]                     ; PA (4K aligned)
    or rdx,[rsp+16]                     ; PTE flags (with VALID)
    mov [rbx+rax*8],rdx
    mov eax,1
    jmp .out

.install_2m:
    mov rdx,[rsp+8]                     ; PA (2M aligned)
    or rdx,[rsp+16]                     ; PTE flags
    bts rdx,AMDGPU_PDE_PTE_BIT          ; mark PDB0 entry as 2 MiB leaf (PDE_PTE)
    mov [rbx+r13*8],rdx
    mov eax,1
    jmp .out

.fail:
    xor eax,eax
.out:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Internal helper: allocate next 4 KiB page from ctx (r12), zero it.
; Returns rax = page_gpu, rdx = page_cpu (preserves rbx, r12, r13).
nv23_vm_alloc_page:
    mov eax,[r12+VM_CTX_USED_PAGES]
    inc dword [r12+VM_CTX_USED_PAGES]
    shl rax,12
    mov rdx,[r12+VM_CTX_ARENA_CPU]
    add rdx,rax
    add rax,[r12+VM_CTX_ARENA_GPU]
    push rax
    push rdx
    sub rsp,8                           ; keep 16-byte alignment before call
    mov rdi,rdx
    call nv23_zero_page
    add rsp,8
    pop rdx
    pop rax
    ret

; ----------------------------------------------------------------------------
; nv23_vm_walk(rdi = ctx, rsi = va, rdx = out_pa, rcx = out_flags,
;              r8 = out_shift) -> eax (1 mapped / 0 unmapped)
; ----------------------------------------------------------------------------
nv23_vm_walk:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes (40 B) -> rsp % 16 == 0

    test rdi,rdi
    jz .unmapped
    cmp dword [rdi+VM_CTX_USED_PAGES],0
    je .unmapped
    mov rax,rsi
    shr rax,48
    jnz .unmapped

    mov r12,rdi                         ; ctx
    mov r13,rdx                         ; out_pa
    mov r14,rcx                         ; out_flags
    mov r15,r8                          ; out_shift

    ; PDB2
    mov rbx,[r12+VM_CTX_ARENA_CPU]
    mov rax,rsi
    shr rax,39
    and eax,0x1ff
    mov rbx,[rbx+rax*8]
    test rbx,AMDGPU_PTE_VALID
    jz .unmapped

    ; PDB1
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .unmapped
    mov rdx,rsi
    shr rdx,30
    and edx,0x1ff
    mov rbx,[rax+rdx*8]
    test rbx,AMDGPU_PTE_VALID
    jz .unmapped

    ; PDB0
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .unmapped
    mov rdx,rsi
    shr rdx,21
    and edx,0x1ff
    mov rbx,[rax+rdx*8]
    test rbx,AMDGPU_PTE_VALID
    jz .unmapped

    ; Check 2 MiB leaf (AMDGPU_PDE_PTE bit 54)
    bt rbx,AMDGPU_PDE_PTE_BIT
    jnc .walk_ptb

    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    mov rdx,rsi
    and edx,0x1fffff                    ; 2 MiB in-page offset
    or rax,rdx
    test r13,r13
    jz .f2m
    mov [r13],rax
.f2m:
    mov r10,~AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    test r14,r14
    jz .s2m
    mov [r14],rax
.s2m:
    test r15,r15
    jz .mapped
    mov dword [r15],21
    jmp .mapped

.walk_ptb:
    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    call nv23_vm_gpu2cpu
    test rax,rax
    jz .unmapped
    mov rdx,rsi
    shr rdx,12
    and edx,0x1ff
    mov rbx,[rax+rdx*8]
    test rbx,AMDGPU_PTE_VALID
    jz .unmapped

    mov r10,AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    mov rdx,rsi
    and edx,0xfff                       ; 4 KiB in-page offset
    or rax,rdx
    test r13,r13
    jz .f4k
    mov [r13],rax
.f4k:
    mov r10,~AMDGPU_ADDR_MASK
    mov rax,rbx
    and rax,r10
    test r14,r14
    jz .s4k
    mov [r14],rax
.s4k:
    test r15,r15
    jz .mapped
    mov dword [r15],12

.mapped:
    mov eax,1
    jmp .out
.unmapped:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_gart_map(rdi = gart_cpu, rsi = gart_num_pages, rdx = va_offset,
;               rcx = sys_pa, r8 = pte_flags) -> eax (1 ok / 0 err)
; Writes one 4 KiB Context0 flat GART PTE entry.
; ----------------------------------------------------------------------------
nv23_gart_map:
    test rdi,rdi
    jz .bad
    test edx,0xfff
    jnz .bad
    test ecx,0xfff
    jnz .bad
    mov rax,~AMDGPU_ADDR_MASK
    test rcx,rax
    jnz .bad
    shr rdx,12                          ; page index
    cmp rdx,rsi
    jae .bad
    mov rax,~AMDGPU_ADDR_MASK
    and r8,rax
    or rcx,r8
    or rcx,AMDGPU_PTE_VALID
    mov [rdi+rdx*8],rcx
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
