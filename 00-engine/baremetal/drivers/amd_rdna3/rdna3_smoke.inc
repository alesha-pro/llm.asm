; ============================================================================
; drivers/amd_rdna3/rdna3_smoke.inc - gfx1100 end-to-end compute smoke test
;
; One Wave32 dispatch that writes a magic qword to kernarg_address (which is
; cbuf0's GPU VA) and exits.  If that qword shows up in VRAM, the whole path is
; live: VMID 0 aperture, MQD, HQD block, doorbell, CP microcode fetch, AQL
; packet parse, amd_kernel_code_t parse, and global_store through the aperture.
;
; Every machine-code word below is `llvm-mc -triple amdgcn-amd-amdhsa
; -mcpu=gfx1100 -show-encoding` output, not a hand-encoded bitfield:
;
;   v_mov_b32_e32 v0, 0xcafebabe        7E0002FF CAFEBABE
;   v_mov_b32_e32 v1, 0xdeadbeef        7E0202FF DEADBEEF
;   v_mov_b32_e32 v2, 0                 7E040280
;   global_store_b64 v2,v[0:1],s[0:1] glc dlc
;                                       DC6E6000 00000002
;   s_waitcnt vmcnt(0)                  BF8903F7
;   s_endpgm                            BFB00000
;
; GLC and DLC are set on the store on purpose: L0 vector caches are not
; coherent across WGPs, and this store is the completion signal the host CPU
; polls, so it has to reach L2 (and the HDP) rather than sit in one WGP's L0.
;
; amd_kernel_code_t offsets come from compiling the real kern.h: sizeof is 256
; (control_directives is 128 bytes and the struct is AMD_ISA_ALIGN_BYTES = 256
; aligned), kernarg_segment_byte_size is at +0x48 and wavefront_size at +0x67,
; and kernel_code_properties is a u32 at +0x38, not two u16s.
; ============================================================================

align 256
gfx1100_smoke_shader:
    ; --- 256-byte amd_kernel_code_t header --------------------------------
    dd 1                                        ; +0x00 version major
    dd 2                                        ; +0x04 version minor
    dw KCS_MACHINE_KIND_AMDGPU                  ; +0x08 machine kind
    dw 11                                       ; +0x0A machine version major
    dw 0                                        ; +0x0C minor
    dw 0                                        ; +0x0E stepping
    dq KCS_SIZE                                 ; +0x10 entry_byte_offset
    dq 0                                        ; +0x18 prefetch offset
    dq 0                                        ; +0x20 prefetch size
    dq 0                                        ; +0x28 max scratch backing
    dd KCS_RSRC1_WAVE32_8VGPR                   ; +0x30 compute_pgm_rsrc1
    dd KCS_RSRC2_KERNARG_PTR                    ; +0x34 compute_pgm_rsrc2
    dd KCS_PROP_WAVE32_KERNARG_PTR              ; +0x38 kernel_code_properties
    dd 0                                        ; +0x3C workitem private seg
    dd 0                                        ; +0x40 workgroup group seg
    dd 0                                        ; +0x44 gds seg
    dq 8                                        ; +0x48 kernarg_segment_byte_size
    dd 0                                        ; +0x50 fbarrier
    dw 0                                        ; +0x54 wavefront_sgpr_count
    dw 0                                        ; +0x56 workitem_vgpr_count
    times (KCS_OFF_KERNARG_SEG_ALIGN - ($ - gfx1100_smoke_shader)) db 0
    db KCS_KERNARG_ALIGN_LOG2                   ; +0x64 kernarg seg alignment
    db 0                                        ; +0x65 group seg alignment
    db 0                                        ; +0x66 private seg alignment
    db KCS_WAVEFRONT_SIZE_LOG2                  ; +0x67 wavefront_size (log2)
    db 0                                        ; +0x68 call_convention
    times (KCS_OFF_RUNTIME_LOADER_SYMBOL - ($ - gfx1100_smoke_shader)) db 0
    dq 0                                        ; +0x78 runtime loader symbol
    times (KCS_SIZE - ($ - gfx1100_smoke_shader)) db 0

    ; --- gfx1100 machine code, at entry_byte_offset -----------------------
    dd 0x7E0002FF                               ; v_mov_b32_e32 v0, 0xcafebabe
    dd 0xCAFEBABE
    dd 0x7E0202FF                               ; v_mov_b32_e32 v1, 0xdeadbeef
    dd 0xDEADBEEF
    dd 0x7E040280                               ; v_mov_b32_e32 v2, 0
    dd 0xDC6E6000                               ; global_store_b64 v2, v[0:1],
    dd 0x00000002                               ;   s[0:1], glc dlc
    dd 0xBF8903F7                               ; s_waitcnt vmcnt(0)
    dd 0xBFB00000                               ; s_endpgm
gfx1100_smoke_shader_end:
SMOKE_IMAGE_BYTES     equ gfx1100_smoke_shader_end - gfx1100_smoke_shader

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
    mov rsi,gfx1100_smoke_shader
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
