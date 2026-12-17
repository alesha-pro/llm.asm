; ============================================================================
; drivers/amd_rdna3/rdna3_smoke.inc - gfx1100 end-to-end compute smoke test
;
; One Wave32 dispatch that writes a magic qword to kernarg_address (which is
; cbuf0's GPU VA) and exits.  If that qword shows up in VRAM, the whole path is
; live: VMID 0 aperture, MQD, HQD block, doorbell, CP microcode fetch, AQL
; packet parse, kernel descriptor parse, and global_store through the aperture.
;
; The kernel object below is assembled with ../kernels/gfx1100/rdna3.inc, the
; same macros the Linux-side kernels use.  This used to be a hand-rolled copy:
; a legacy 256-byte HSAIL amd_kernel_code_t plus nine literal dd words.  That
; descriptor was the wrong layout - gfx1100 consumes the modern 64-byte
; descriptor, so the version major/minor and machine-kind words landed in
; group_segment_fixed_size, private_segment_fixed_size and kernarg_size, and
; compute_pgm_rsrc1 was 0x000C0000 where llvm-mc emits 0xE0AC0000 (the missing
; bits are DX10 clamp, denorms, IEEE, WGP mode, MEM_ORDERED and FWD_PROGRESS).
; rsrc2 and kernel_code_properties happened to agree, which is what hid it.
;
; AMD_KD emits the layout llvm-mc -mcpu=gfx1100 produces and that the
; silicon-measured kernels in kernels/gfx1100 use.  Its trailing `align 256`
; puts the code at +0x100, which is the entry_byte_offset this driver already
; assumed, so QUEUE_OFF_PROG and the AQL kernel_object need no change.
; Verified byte-for-byte:
;
;   @0x00 group seg 0   @0x08 kernarg 8   @0x10 entry offset 0x100
;   @0x30 rsrc1 0xE0AC0000  @0x34 rsrc2 0x84  @0x38 props 0x0408
;
; GLC and DLC are both set on the store on purpose: L0 vector caches are not
; coherent across WGPs, and this store is the completion signal the host CPU
; polls, so it has to reach L2 (and the HDP) rather than sit in one WGP's L0.
; G_STOREX_GLC alone clears only GLC, which is why rdna3.inc gained
; G_STOREX_GLC_DLC rather than the store being downgraded to GLC-only.
; ============================================================================

; kernarg +0 : the qword the kernel writes SMOKE_MAGIC to (cbuf0[0])
AMD_KD gfx1100_smoke_kd, gfx1100_smoke_code, 8, 0, RSRC1_GFX11(8), RSRC2_KARG_TGIDX
gfx1100_smoke_code:
    V_VOP1 VOP1_MOV_B32, 0, LIT                 ; v_mov_b32_e32 v0, 0xcafebabe
    dd 0xcafebabe
    V_VOP1 VOP1_MOV_B32, 1, LIT                 ; v_mov_b32_e32 v1, 0xdeadbeef
    dd 0xdeadbeef
    V_VOP1 VOP1_MOV_B32, 2, IK(0)               ; v_mov_b32_e32 v2, 0
    G_STOREX_GLC_DLC GLOBAL_STORE_B64, 2, 0, 0, 0   ; global_store_b64 v2, v[0:1], s[0:1] glc dlc
    S_WAIT_VM0                                  ; s_waitcnt vmcnt(0)
    S_ENDPGM
gfx1100_smoke_shader_end:
    ; The instruction prefetcher may read up to 3 cache lines past the last
    ; instruction, so the kernel pack pads with s_code_end; same here.
    S_CODE_END_PAD
gfx1100_smoke_end:
SMOKE_IMAGE_BYTES     equ gfx1100_smoke_end - gfx1100_smoke_kd

SMOKE_MAGIC           equ 0xDEADBEEFCAFEBABE

; ----------------------------------------------------------------------------
; rd_smoke_run() -> eax = 1 saw the magic / 0 did not
;
; Driven from gpu_probe, which is the only entry point the base calls into a
; driver (loader.asm:331, and the `gpu` shell verb).  No new shell verb is
; added, so the base stays untouched.
; ----------------------------------------------------------------------------
rd_smoke_run:
    push rbx
    push r12
    push r13
    push r14

    cmp byte [rd_queue_ready],0
    je .fail
    mov rax,[rd_prog_cpu]
    test rax,rax
    jz .fail
    mov rax,[rd_cbuf_cpu]
    test rax,rax
    jz .fail

    ; --- upload the kernel object -----------------------------------------
    mov rdi,[rd_prog_va]
    call rd_vram_off
    cmp rax,-1
    je .fail
    mov rbx,rax
    mov rdi,rbx
    mov rsi,gfx1100_smoke_kd
    mov edx,SMOKE_IMAGE_BYTES
    call rd_vram_write
    test rax,rax
    jz .fail

    ; --- clear cbuf0[0] so the wait below cannot succeed by luck ----------
    mov r12,[rd_cbuf_cpu]
    mov qword [r12],0
    call rd_hdp_flush

    ; --- fill the AQL dispatch packet -------------------------------------
    ; rsi = prog_va, rcx = cbuf0_va == kernarg_address, r8d = 8 kernarg bytes,
    ; r9d = 0 LDS bytes, r10 = cbuf0's CPU alias.
    mov rdi,rd_aql_pkt
    mov rsi,[rd_prog_va]
    mov edx,SMOKE_IMAGE_BYTES
    mov rcx,[rd_cbuf_va]
    mov r8d,8
    mov r9d,0
    mov r10,r12
    call driver_fill_launch
    test eax,eax
    jz .fail

    ; --- enqueue and ring the doorbell ------------------------------------
    mov rdi,rd_aql_pkt
    mov esi,AQL_PACKET_DWORDS
    call driver_submit_compute
    test eax,eax
    jz .fail

    ; --- poll cbuf0[0] for the magic --------------------------------------
    ; A bounded spin, not driver_wait_u64: that helper compares >= target, and
    ; the target here is a 64-bit pattern, not a counter.
    ; The magic does not fit a signed imm32, so it lives in a register.
    mov r14,SMOKE_MAGIC
    mov r13,0x40000000
.poll:
    mov rax,[r12]
    cmp rax,r14
    je .done_ok
    dec r13
    jnz .poll
    call rd_hdp_flush
    mov rax,[r12]
    cmp rax,r14
    jne .timeout

.done_ok:
    mov [rd_smoke_result],rax
    mov eax,1
    jmp .out
.timeout:
    mov rax,[r12]
    mov [rd_smoke_result],rax
    xor eax,eax
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
