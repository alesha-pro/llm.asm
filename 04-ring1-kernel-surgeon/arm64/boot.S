/* =====================================================================
 * 04 Ring -1 · arm64 milestone 1 — EL2 boot proof (wave 3k).
 *
 * The x86 original is a bare-metal Type-1 AMD-SVM hypervisor: Linux runs
 * at Ring 0 while #VMEXIT traps into the hypervisor at Ring -1 (VMCB,
 * VMRUN, NPT, LAPIC SMP).  The ARM64 counterpart of "Ring -1" is EL2
 * (the hypervisor exception level); this milestone proves the EL2
 * execution environment under qemu-system-aarch64 before any hypervisor
 * machinery is built:
 *
 *   1. CurrentEL reports the boot EL: qemu -M virt (virtualization off)
 *      enters at EL1; -M virt,virtualization=on enters at EL2 on
 *      EL2-capable CPUs (cortex-a72/a76/max).  The code accepts either.
 *   2. EL2 system registers read/write (HCR_EL2, VBAR_EL2).
 *   3. The EL2 exception machinery works: HVC #0 traps to the VBAR_EL2
 *      synchronous vector, the handler decodes ESR_EL2 and ERETs back —
 *      the same trap/return skeleton every #VMEXIT handler will use.
 *
 * No MMU (flat phys==virt), no GIC, no FP — deliberately minimal.
 * Entry: 0x40080000 (qemu -kernel), x0 = 0 (no DTB magic for flat).
 * ===================================================================== */
    .equ UART0, 0x09000000            /* qemu virt PL011 */
    .equ GUEST_IMAGE_PA, 0x41000000   /* m136: guest Linux Image load PA —
                                       * qemu -device loader,file=vmlinuz,
                                       * addr=GUEST_IMAGE_PA.  Free RAM above
                                       * the hypervisor (0x40080000); the 37 MB
                                       * Debian arm64 Image ends ~0x43500000,
                                       * inside the 512 MB window, clear of the
                                       * HV/LLM arenas npt_init punches out. */

    .section .text
    .globl _start
_start:
    /* m136: qemu -machine virt passes the (auto-generated) DTB address in
     * x0 at -kernel entry (booting.rst; hv/test_linux_boot_start.S relies on
     * the same contract and T5 verifies RAM base == 0x40000000 from it).
     * Save it before the SP setup clobbers x0 — hv_main receives it as the
     * guest DTB.  .data (not .bss) so the zeroing loop below cannot wipe it. */
    adrp    x1, g_dtb_addr
    add     x1, x1, :lo12:g_dtb_addr
    str     x0, [x1]
    /* stack (SP_el2 is the EL2 stack pointer — plain mov sp sets it) */
    ldr     x0, =stack_top
    mov     sp, x0

    /* zero .bss */
    ldr     x0, =bss_start
    ldr     x1, =bss_end
    mov     x2, xzr
.bss_loop:
    cmp     x0, x1
    b.ge    .bss_done
    str     x2, [x0], #8
    b       .bss_loop
.bss_done:

    /* --- PL011 init: CR = UARTEN | UOE (qemu ignores baud) --- */
    ldr     x0, =UART0
    str     xzr, [x0, #0x30]          /* CR: disable first */
    mov     w1, #0x301                /* UARTEN | UOE */
    str     w1, [x0, #0x30]

    /* --- 1. CurrentEL: qemu -M virt boots a flat -kernel image at EL1
     * (verified: raw CurrentEL byte 0x04 + the EL2-only VBAR_EL2 write
     * trapping UNDEF).  Accept and report EL1 or EL2. --- */
    mrs     x0, CurrentEL
    mov     x19, x0
    lsr     x1, x19, #2
    and     x1, x1, #3
    cmp     x1, #2
    beq     .at_el2
    cmp     x1, #1
    b.ne    .fail_not_el
    adrp    x0, m_at_el1
    add     x0, x0, :lo12:m_at_el1
    bl      write_cstr
    b       .el_ok
.at_el2:
    adrp    x0, m_at_el2
    add     x0, x0, :lo12:m_at_el2
    bl      write_cstr
.el_ok:

    /* --- 2. exception round-trip: install the vector table at EL1, then
     * SMC #0.  With reset SCR_EL3.SMD=1 an SMC from EL1 is UNDEFINED, so
     * it traps into OUR EL1 vector (VBAR_EL1): el2_sync decodes ESR_EL1,
     * skips the faulting instruction (ELR_EL1 += 4) and ERETs back — the
     * full trap/dispatch/return skeleton a #VMEXIT handler will use.
     * (HVC at EL1 is gated by SCR_EL3.HCE, not by any HCR_EL2 bit — QEMU
     * pre_hvc raises UNDEF unless HCE=1, and QEMU sets HCE only when the
     * kernel boots at EL2; there is no "HVCEN" field, bit 12 is DC.  SMC
     * with SMD=1 is the deterministic EL1 trap under plain -M virt.) --- */
    lsr     x1, x19, #2
    and     x1, x1, #3
    ldr     x0, =el2_vectors
    cmp     x1, #2
    b.ne    .use_el1_vec
    msr     VBAR_EL2, x0
    isb
    hvc     #0                        /* HVC at EL2 traps to EL2 */
    b       .trap_done
.use_el1_vec:
    msr     VBAR_EL1, x0
    isb
    smc     #0                        /* SMC at EL1 = UNDEF (SMD=1) */
.trap_done:
    adrp    x0, m_hvc_ok
    add     x0, x0, :lo12:m_hvc_ok
    bl      write_cstr
    lsr     x1, x19, #2               /* recompute: write_cstr clobbers x0-x2 */
    and     x1, x1, #3
    cmp     x1, #2
    b.ne    .m1_marker
    mrs     x0, HCR_EL2
    bl      write_hex16
    adrp    x0, m_hcr_hit
    add     x0, x0, :lo12:m_hcr_hit
    bl      write_cstr
    adrp    x0, m_el2_ok
    add     x0, x0, :lo12:m_el2_ok
    bl      write_cstr
    adrp    x0, m_ok2
    add     x0, x0, :lo12:m_ok2
    bl      write_cstr

    /* --- M4: stage-2 translation — the NPT counterpart of SVM's nested
     * paging (x86 NPT <-> ARM stage-2).  HCR_EL2.VM turns stage-2 on for
     * the EL1&0 regime.  The guest runs EL1 with SCTLR.M=0, so its VA==IPA;
     * stage-2 then maps IPA==PA through an L1 identity block table — the
     * mirror of 02's stage-1 pagetab_l1, but in stage-2 descriptor encoding
     * (S2AP=RW, Normal-WB MemAttr, AF).  The start level is VTCR.SL0=1
     * (explicit): QEMU check_s2_mmu_setup computes startlevel = 2 - SL0 for
     * a 4 KiB granule, so SL0=1 walks from L1 — NOT the stage-1
     * inputsize formula.  T0SZ=25 gives a 39-bit IPA window, inside the
     * [31,43] range QEMU requires for SL0=1. --- */
    ldr     x0, =stage2_pgtab
    mov     x1, #0x4FD                    /* AF|S2AP=0b11(RW)|MemAttr=0b1111(Normal WB)|block */
    mov     x2, xzr
.s2_pt_fill:
    lsl     x3, x2, #30                   /* entry i -> 1 GiB block at i<<30 */
    orr     x3, x3, x1
    str     x3, [x0, x2, lsl #3]
    add     x2, x2, #1
    cmp     x2, #37                       /* cover 0..37 GiB, like 02 */
    b.lt    .s2_pt_fill
    dsb     sy                            /* table stores visible to the walker */

    /* VTTBR_EL2 = stage-2 table base; VMID=0 lives in [63:48]. */
    ldr     x0, =stage2_pgtab
    msr     VTTBR_EL2, x0
    /* VTCR_EL2 = T0SZ=25 | SL0=1 (start at L1) | TG0=0b00 (4 KiB) |
     * PS=0b010 (40-bit PA == cortex-a72 PARange).  QEMU ignores the
     * IRGN0/ORGN0/SH0 fields, left 0.  (0x20059: bits[15:14]=TG0 must be
     * 0b00 for the 4 KiB granule the table below is built for — a 64 KiB
     * TG0 would make QEMU start the S2 walk at L2 and misread the table.) */
    ldr     x0, =0x20059
    msr     VTCR_EL2, x0
    dsb     sy
    isb

    /* --- m136: MAIR_EL2.  The stage-2 descriptor MemAttr field (bits[4:2])
     * is an INDEX into MAIR_EL2, not the attribute value itself: our tables
     * use MemAttr=7, but MAIR_EL2 resets to 0, so index 7 = 0x00 =
     * Device-nGnRnE and the whole stage-2 RAM window behaved as Device
     * memory (the 0x4FD "Normal WB" comment below conflated index with
     * value).  Give all 8 indices 0xFF = Normal, WB, R/W-allocate, the
     * same encoding the guest kernel uses for its linear map. --- */
    mov     x0, #0xffff
    movk    x0, #0xffff, lsl #16
    movk    x0, #0xffff, lsl #32
    movk    x0, #0xffff, lsl #48
    msr     MAIR_EL2, x0
    dsb     sy
    isb

    /* HCR_EL2.VM=1: EL1&0 accesses now traverse stage-2 (IPA->PA). */
    mrs     x0, HCR_EL2
    orr     x0, x0, #1
    msr     HCR_EL2, x0
    dsb     sy
    isb

    adrp    x0, m_ok_m4
    add     x0, x0, :lo12:m_ok_m4
    bl      write_cstr

    /* --- 4. milestone 3: guest entry/exit — the VMRUN/#VMEXIT pair.
     * Clear HCR_EL2.DC (bit 12), set RW (bit 31), ERET to a guest at EL1,
     * the guest exits via HVC #0, and el2_sync reclaims control at EL2.
     * (HVC-from-EL1 trapping needs no HCR_EL2 bit: QEMU traps HVC from
     * EL1 to EL2 whenever SCR_EL3.HCE=1, which QEMU's reset sets when the
     * kernel boots at EL2 — see the M1 note above.) --- */
    mrs     x0, HCR_EL2
    /* m136: DC MUST be 0 for a real guest.  QEMU regime_translation_disabled()
     * reads "HCR.DC means SCTLR_EL1.M behaves as 0" (ptw.c) — with DC=1 the
     * guest's stage-1 MMU is silently bypassed and every EL1&0 access takes
     * the get_phys_addr_disabled() identity path.  The synthetic stage-1-off
     * guest (M1-M3) never noticed, and low-VA guest accesses (0x42xxxxxx,
     * VA==PA) kept working by accident; the first kernel-VA store
     * (0xffff800081f64898, TBI1=1 => addrtop=55) tripped the identity path's
     * VA-range check (bits[55:44]=0xff8 != 0) => AddressSize fault at level
     * 0 => DFSC=0b000000, the m136 mystery.  The guest now carries its own
     * SCTLR_EL1.M + MAIR_EL1, and stage-2 MemAttr (MAIR_EL2, set above)
     * governs RAM attributes, so DC has no remaining use. */
    bic     x0, x0, #(1 << 12)        /* DC: clear — see m136 note */
    orr     x0, x0, #(1 << 31)        /* RW: the lower EL (EL1 guest) is
                                       * A64 — with RW=0 (reset) an ERET
                                       * to EL1h targets A32 and traps
                                       * (EC=0x0E), looping forever */
    msr     HCR_EL2, x0
    isb
    /* PC-relative: the `=guest_main` literal-pool entry once resolved to
     * a garbage address and the ERET landed mid-panic. */
    adrp    x0, guest_main
    add     x0, x0, :lo12:guest_main
    msr     ELR_EL2, x0
    mov     x0, #0x3C5                /* SPSR_EL2: EL1h + DAIF masked */
    msr     SPSR_EL2, x0
    eret                              /* -> guest at EL1 */
hypervisor_post_guest:
    adrp    x0, m_guest_handled
    add     x0, x0, :lo12:m_guest_handled
    bl      write_cstr
    adrp    x0, m_ok3
    add     x0, x0, :lo12:m_ok3
    bl      write_cstr

    /* --- 5. PSCI probe (round-90): PSCI_VERSION over SMC at EL2.
     * F8's wave-3n probe reported NOT_SUPPORTED (-1) with an unverified
     * FID encoding.  Candidates: 0xC0000000 and 0x84000000 (PSCI spec
     * service-ID ambiguity).  The agent returns the status in x0 when it
     * handles the SMC directly; a trap to el2_sync prints ESR-HIT and
     * resumes after the SMC instead — the two cases are distinguishable
     * from the output alone. --- */
    adrp    x4, m_psci_s
    add     x4, x4, :lo12:m_psci_s
    mov     x0, x4
    bl      write_cstr
    /* FID sweep: svc<<24 for svc in {00,40,80,84,C0,C4} — the
     * PSCI_VERSION candidate under each service ID.  Output order =
     * table order; anything other than ffffffffffffffff is a PSCI
     * version number (conduit + FID proven). */
    mov     w0, #0x0000                 /* 0x00000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr
    mov     w0, #0x0000
    movk    w0, #0x4000, lsl #16        /* 0x40000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr
    mov     w0, #0x0000
    movk    w0, #0x8000, lsl #16        /* 0x80000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr
    mov     w0, #0x0000
    movk    w0, #0x8400, lsl #16        /* 0x84000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr
    mov     w0, #0xc000
    movk    w0, #0xc000, lsl #16        /* 0xC0000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr
    mov     w0, #0x0000
    movk    w0, #0xc400, lsl #16        /* 0xC4000000 */
    smc     #0
    bl      write_hex16
    adrp    x0, m_psci_nl
    add     x0, x0, :lo12:m_psci_nl
    bl      write_cstr

    /* --- 6. SMP bring-up (round-90): PSCI CPU_ON (FID 0xC4000003)
     * releases the secondary at secondary_entry.  Requires -smp 2;
     * with -smp 1 the agent answers INVALID_PARAMS/NOT_SUPPORTED. --- */
    adrp    x0, m_cpu_on
    add     x0, x0, :lo12:m_cpu_on
    bl      write_cstr
    mrs     x0, MPIDR_EL1               /* primary's own MPIDR (sanity) */
    bl      write_hex16
    adrp    x0, m_prim_mpidr
    add     x0, x0, :lo12:m_prim_mpidr
    bl      write_cstr
    /* QEMU matches CPU_ON on arm_cpu_mp_affinity — "MP ID without
     * feature bits" (target/arm/cpu.c: arm_build_mp_affinity builds
     * Aff1=idx/clustersz, Aff0=idx%clustersz; ARM_AFF1_SHIFT=8;
     * default clustersz=8).  The MPIDR_EL1 readout ORs in the V7MP
     * feature bit 31 (target/arm/helper.c), so the primary prints
     * 0x80000000 while its affinity is 0 and the secondary's is
     * 0x00000001. */
    adrp    x19, m_cpu_on_res
    add     x19, x19, :lo12:m_cpu_on_res
    mov     w20, #0x0001                /* 0x00000001 = secondary affinity */
    bl      .cpu_on_try
    mov     w20, #0x0100                /* 0x00000100 (clustersz=1 variant) */
    bl      .cpu_on_try
    mov     w20, #0x0001
    movk    w20, #0x8000, lsl #16       /* 0x80000001 (affinity + feature bit) */
    bl      .cpu_on_try
    mov     w20, #0x0101
    movk    w20, #0x8000, lsl #16       /* 0x80000101 */
    bl      .cpu_on_try
    mov     w20, #0x0000
    movk    w20, #0x8001, lsl #16       /* 0x80010000 */
    bl      .cpu_on_try
    /* sweep done: release the secondary to print (it polls probe_done),
     * then park.  Under -smp 1 no secondary exists and the flag is
     * simply never observed — no hang. */
    adrp    x0, probe_done
    mov     w1, #1
    str     w1, [x0]
    dmb     ish

    /* m136 debug: reset el2_trap_count so el2_sync's first-16-traps debug
     * window covers ONLY traps after the C hypervisor starts — the boot-proof
     * phase (PSCI sweep, HVC round-trip) already burned ~10 traps. */
    adrp    x9, el2_trap_count
    add     x9, x9, :lo12:el2_trap_count
    str     xzr, [x9]

    /* --- m136: hand off to the C EL2 hypervisor (the x86 boot.asm -> hv_main
     * hand-off).  dtb = qemu -kernel x0 (saved at _start entry into g_dtb_addr);
     * the guest Linux Image is loaded by qemu -device loader at GUEST_IMAGE_PA;
     * image_size=0 -> linux_boot_init reads it from the Image header.  hv_main
     * does not return until the guest halts the hypervisor (el2_sync's halt ERET
     * lands back on the instruction after this bl), then we park. --- */
    adrp    x0, g_dtb_addr
    add     x0, x0, :lo12:g_dtb_addr
    ldr     x0, [x0]                  /* dtb_addr */
    ldr     x1, =GUEST_IMAGE_PA       /* image_addr */
    mov     x2, xzr                   /* image_size = 0 (from header) */
    bl      hv_main
    b       .idle

/* .cpu_on_try: w20 = target MPIDR; CPU_ON -> status + newline. */
.cpu_on_try:
    stp     x29, x30, [sp, #-16]!
    mov     x0, x20                     /* BEFORE marker: the target */
    bl      write_hex16
    /* m136 debug: one-shot VBAR/TTBR0/TCR/SCTLR dump, gated on the real-guest
     * phase (el2_guest_active) so it fires on the flood's first .cpu_on_try,
     * not on the boot sweep.  The guest's data abort vectors into this sweep
     * tail (VBAR_EL1+0x200 == 0x400802a0); we need the guest's translation
     * regime (TCR_EL1.T0SZ) to decode the address-size fault. */
    adrp    x9, vbar_dbg_done
    add     x9, x9, :lo12:vbar_dbg_done
    ldr     w10, [x9]
    cbnz    w10, 9f
    adrp    x11, el2_guest_active
    add     x11, x11, :lo12:el2_guest_active
    ldr     x11, [x11]
    cbz     x11, 9f                    /* boot phase -- keep flag for guest */
    mov     w10, #1
    str     w10, [x9]
    adrp    x0, m_vbar_dbg
    add     x0, x0, :lo12:m_vbar_dbg
    bl      write_cstr
    mrs     x0, VBAR_EL1
    bl      write_hex16
    adrp    x0, m_ttbr_dbg
    add     x0, x0, :lo12:m_ttbr_dbg
    bl      write_cstr
    mrs     x0, TTBR0_EL1
    bl      write_hex16
    adrp    x0, m_tcr_dbg
    add     x0, x0, :lo12:m_tcr_dbg
    bl      write_cstr
    mrs     x0, TCR_EL1
    bl      write_hex16
    adrp    x0, m_sctlr_dbg
    add     x0, x0, :lo12:m_sctlr_dbg
    bl      write_cstr
    mrs     x0, SCTLR_EL1
    bl      write_hex16
    adrp    x0, m_ttbr1_dbg
    add     x0, x0, :lo12:m_ttbr1_dbg
    bl      write_cstr
    mrs     x0, TTBR1_EL1
    bl      write_hex16
    adrp    x0, m_mair_dbg
    add     x0, x0, :lo12:m_mair_dbg
    bl      write_cstr
    mrs     x0, MAIR_EL1
    bl      write_hex16
9:
    mov     w0, #0x0003
    movk    w0, #0xc400, lsl #16        /* 0xC4000003 CPU_ON (64-bit) */
    mov     w1, w20                     /* target MPIDR */
    adrp    x2, secondary_entry
    add     x2, x2, :lo12:secondary_entry
    mov     x3, xzr                     /* context_id */
    smc     #0
    bl      write_hex16
    mov     x0, x19
    bl      write_cstr
    ldp     x29, x30, [sp], #16
    ret
.m1_marker:

    /* NOTE: PSCI_VERSION over SMC #0 is milestone 2 work — with the reset
     * SCR_EL3.SMD=1 an SMC from EL1 is UNDEFINED and traps back to the EL1
     * vector in a loop (observed).  Reaching the PSCI firmware needs the
     * EL3/EL2 entry sequence documented in README.md. --- */

    /* --- 3. milestone marker (test script greps for this) --- */
    adrp    x0, m_ok
    add     x0, x0, :lo12:m_ok
    bl      write_cstr
.idle:
    wfe
    b       .idle

/* ----- secondary CPU (EL2, released by PSCI CPU_ON): own VBAR/SP,
 * banner + MPIDR, then park.  QEMU's arm_set_cpu_on_async_work does
 * cpu_reset + arm_emulate_firmware_reset(target_el=2) + cpu_set_pc, so
 * the secondary enters at EL2/AArch64 with SP=0 and VBAR_EL2=0 — and
 * write_cstr/write_hex16 both push to [sp,#-16].  Without a stack the
 * first bl data-aborts at EL2, the vector fetch goes to VBAR=0
 * (unmapped), and the abort re-enters itself forever.  SP and VBAR must
 * therefore be established BEFORE the first call. ----- */
secondary_entry:
    adrp    x0, sec_stack             /* 16B-aligned .bss region */
    add     x0, x0, #4096             /* top of the secondary stack */
    mov     sp, x0
    adrp    x0, el2_vectors           /* share the primary's vector table */
    msr     VBAR_EL2, x0
    isb
    /* The PL011 is shared: concurrent writes interleave (observed with
     * the first working CPU_ON).  Wait for the primary to finish its
     * CPU_ON sweep (probe_done, .data) so the banner prints cleanly,
     * then park. */
    adrp    x0, probe_done
.sec_wait:
    ldr     w1, [x0]
    cbz     w1, .sec_wait
    dmb     ish
    adrp    x0, m_sec_hello
    add     x0, x0, :lo12:m_sec_hello
    bl      write_cstr
    mrs     x0, MPIDR_EL1
    bl      write_hex16
    adrp    x0, m_sec_mpidr
    add     x0, x0, :lo12:m_sec_mpidr
    bl      write_cstr
    b       .

.fail_not_el:
    adrp    x0, m_fail
    add     x0, x0, :lo12:m_fail
    bl      write_cstr
.fail_idle:
    wfe
    b       .fail_idle


/* ----- EL2 vector table: 16 slots x 128 B, VBAR_EL2-aligned -----
 * The three synchronous "current EL" slots (SP0/SPx) and the "lower EL
 * A64" slot all route to the same HVC round-trip handler; the slot that
 * actually fires is identified empirically by the serial trace (qemu TCG
 * and real silicon agree on the layout, but we verify rather than assume).
 */
    .align 11
el2_vectors:
    .org    el2_vectors + 0x000
    b       el2_sync                  /* sync, current EL, SP0  */
    .org    el2_vectors + 0x080
    b       el2_panic                 /* IRQ,    current EL, SP0  */
    .org    el2_vectors + 0x100
    b       el2_panic                 /* FIQ,    current EL, SP0  */
    .org    el2_vectors + 0x180
    b       el2_panic                 /* SError, current EL, SP0  */
    .org    el2_vectors + 0x200
    b       el2_sync                  /* sync, current EL, SPx  */
    .org    el2_vectors + 0x280
    b       el2_panic                 /* IRQ,    current EL, SPx  */
    .org    el2_vectors + 0x300
    b       el2_panic                 /* FIQ,    current EL, SPx  */
    .org    el2_vectors + 0x380
    b       el2_panic                 /* SError, current EL, SPx  */
    .org    el2_vectors + 0x400
    b       el2_sync                  /* sync, lower EL A64 (EL1 traps) */
    .org    el2_vectors + 0x480
    b       el2_panic                 /* IRQ, lower EL A64 */
    .org    el2_vectors + 0x500
    b       el2_panic                 /* FIQ, lower EL A64 */
    .org    el2_vectors + 0x580
    b       el2_panic                 /* SError, lower EL A64 */
    .org    el2_vectors + 0x600
    b       el2_panic                 /* sync, lower EL A32 */
    .org    el2_vectors + 0x800
    b       el2_panic                 /* (unused tail) */

/* HVC round-trip handler: decode ESR_EL2, report, ERET to ELR_EL2.
 * ESR_EL2.EC (bits[31:26]) == 0x16 (0b010110) => HVC64 from AArch64. */
el2_sync:
    /* Capy #2: save the COMPLETE guest state at vector entry, BEFORE the
     * m136 diagnostics / boot-proof write_cstr / dispatch below -- those call
     * helpers that clobber x0-x30 (and NEON v8-v31), so saving later stored
     * the clobbered regs and hv_guest_exit saw a corrupted guest frame. */
    /* --- Save guest GP frame (x0-x30 + SP_EL1) into El2GuestGp --- */
    str     x30, [sp, #-16]!           /* park guest x30 (x30 is the base) */
    adrp    x30, el2_guest_gp
    add     x30, x30, :lo12:el2_guest_gp
    stp     x0, x1, [x30, #0]
    stp     x2, x3, [x30, #16]
    stp     x4, x5, [x30, #32]
    stp     x6, x7, [x30, #48]
    str     x8, [x30, #64]
    str     x9, [x30, #72]
    stp     x10, x11, [x30, #80]
    stp     x12, x13, [x30, #96]
    stp     x14, x15, [x30, #112]
    stp     x16, x17, [x30, #128]
    stp     x18, x19, [x30, #144]
    stp     x20, x21, [x30, #160]
    stp     x22, x23, [x30, #176]
    stp     x24, x25, [x30, #192]
    stp     x26, x27, [x30, #208]
    stp     x28, x29, [x30, #224]
    mrs     x1, SP_EL1                 /* guest kernel stack */
    str     x1, [x30, #248]
    ldr     x1, [sp], #16              /* guest x30 */
    str     x1, [x30, #240]
    /* --- Save guest FP bank (v0-v31) --- */
    adrp    x0, el2_guest_fp
    add     x0, x0, :lo12:el2_guest_fp
    stp     q0, q1, [x0, #0]
    stp     q2, q3, [x0, #32]
    stp     q4, q5, [x0, #64]
    stp     q6, q7, [x0, #96]
    stp     q8, q9, [x0, #128]
    stp     q10, q11, [x0, #160]
    stp     q12, q13, [x0, #192]
    stp     q14, q15, [x0, #224]
    stp     q16, q17, [x0, #256]
    stp     q18, q19, [x0, #288]
    stp     q20, q21, [x0, #320]
    stp     q22, q23, [x0, #352]
    stp     q24, q25, [x0, #384]
    stp     q26, q27, [x0, #416]
    stp     q28, q29, [x0, #448]
    stp     q30, q31, [x0, #480]
    /* m136 debug: first 16 sync traps — which EL did they come from?
     * (CurrentEL: 0x0=EL0 0x4=EL1 0x8=EL2).  Tells us whether the real
     * guest is trapping at all and down the EL1 or EL2 dispatch path. */
    adrp    x9, el2_trap_count
    add     x9, x9, :lo12:el2_trap_count
    ldr     w10, [x9]
    add     w10, w10, #1
    str     w10, [x9]
    cmp     w10, #16
    b.gt    .sync_el_probe
    mrs     x0, CurrentEL
    bl      write_hex16
    adrp    x0, m_dbg_trap
    add     x0, x0, :lo12:m_dbg_trap
    bl      write_cstr
.sync_el_probe:
    /* Which EL trapped?  CurrentEL FIRST — SPSR_EL2 is UNDEF at EL1, so
     * the guest/hypervisor SPSR check may only run on the EL2 path
     * (wave 3m: an unconditional SPSR_EL2 read recursed on the M1 SMC
     * trap and bricked the EL1 path). */
    mrs     x4, CurrentEL
    lsr     x4, x4, #2
    and     x4, x4, #3
    cmp     x4, #2
    b.ne    .sync_el1_trap
    /* EL2 trap: guest (SPSR_EL2.M == 0b0101) or hypervisor (0b1001)? */
    mrs     x0, SPSR_EL2
    and     x0, x0, #0xF
    cmp     x0, #5
    b.ne    .sync_el2_trap
    /* Guest trap: real guest (el2_enter_guest armed el2_guest_active) or the
     * milestone-3 boot-proof guest?  Boot-proof reclaims at EL2; the real
     * guest dispatches to hv_guest_exit (the C VMRUN-loop dispatcher). */
    adrp    x0, el2_guest_active
    add     x0, x0, :lo12:el2_guest_active
    ldr     x0, [x0]
    cbnz    x0, .sync_guest_dispatch
    /* Boot-proof guest #VMEXIT: the guest wrote 'G' then trapped; print its
     * banner on its behalf, then reclaim control at EL2 instead of returning
     * — the post-exit decision a hypervisor makes. */
    adrp    x0, m_guest_hello
    add     x0, x0, :lo12:m_guest_hello
    bl      write_cstr
    adrp    x0, m_guest_trap
    add     x0, x0, :lo12:m_guest_trap
    bl      write_cstr
    ldr     x0, =hypervisor_post_guest
    msr     ELR_EL2, x0
    mov     x0, #0x3C9                /* SPSR_EL2: EL2h + DAIF masked */
    msr     SPSR_EL2, x0
    eret

/* ----- Real-guest trap dispatch (m135): save the EL1 guest's full state,
 * call hv_guest_exit (the C dispatcher replacing the x86 VMRUN loop), then
 * ERET back to the guest (resume) or to hv_main (halt).  Frame layout
 * mirrors the x86 VMCB save area: El2GuestGp.x[0..30]+sp <-> GuestRegs,
 * El2TrapInfo <-> the exit-code/info triple.  The FP bank (v0-v31) is saved
 * too: surgeon.c wraps r1_llm_generate in arm64_fp_save/restore, but kprintf's
 * variadic prologue and NEON struct copies in the fault path can touch
 * v8-v31 outside that wrap, so the vector handler owns the bank. ----- */
.sync_guest_dispatch:

    /* --- Save trap registers into El2TrapInfo --- */
    adrp    x0, el2_trap_info
    add     x0, x0, :lo12:el2_trap_info
    mrs     x1, ELR_EL2
    str     x1, [x0, #0]               /* pc */
    mrs     x1, ESR_EL2
    str     x1, [x0, #8]               /* esr */
    mrs     x1, FAR_EL2
    str     x1, [x0, #16]              /* far */
    mrs     x1, SPSR_EL2
    str     x1, [x0, #24]              /* spsr */
    /* --- hv_guest_exit(gp, trap) -> bool (true = halt) --- */
    adrp    x0, el2_guest_gp
    add     x0, x0, :lo12:el2_guest_gp
    adrp    x1, el2_trap_info
    add     x1, x1, :lo12:el2_trap_info
    bl      hv_guest_exit
    cbnz    w0, .sync_guest_halt       /* true -> halt: back to hv_main */
    /* --- Resume: restore FP bank, then GP frame, then ERET to guest --- */
    adrp    x0, el2_guest_fp
    add     x0, x0, :lo12:el2_guest_fp
    ldp     q0, q1, [x0, #0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q8, q9, [x0, #128]
    ldp     q10, q11, [x0, #160]
    ldp     q12, q13, [x0, #192]
    ldp     q14, q15, [x0, #224]
    ldp     q16, q17, [x0, #256]
    ldp     q18, q19, [x0, #288]
    ldp     q20, q21, [x0, #320]
    ldp     q22, q23, [x0, #352]
    ldp     q24, q25, [x0, #384]
    ldp     q26, q27, [x0, #416]
    ldp     q28, q29, [x0, #448]
    ldp     q30, q31, [x0, #480]
    adrp    x30, el2_guest_gp
    add     x30, x30, :lo12:el2_guest_gp
    ldp     x0, x1, [x30, #0]
    ldp     x2, x3, [x30, #16]
    ldp     x4, x5, [x30, #32]
    ldp     x6, x7, [x30, #48]
    ldr     x8, [x30, #64]
    ldr     x9, [x30, #72]
    ldp     x10, x11, [x30, #80]
    ldp     x12, x13, [x30, #96]
    ldp     x14, x15, [x30, #112]
    ldp     x16, x17, [x30, #128]
    ldp     x18, x19, [x30, #144]
    ldp     x20, x21, [x30, #160]
    ldp     x22, x23, [x30, #176]
    ldp     x24, x25, [x30, #192]
    ldp     x26, x27, [x30, #208]
    ldp     x28, x29, [x30, #224]
    ldr     x30, [x30, #248]           /* guest SP_EL1 */
    msr     SP_EL1, x30
    adrp    x30, el2_guest_gp          /* reload base for the x30 slot */
    add     x30, x30, :lo12:el2_guest_gp
    ldr     x30, [x30, #240]           /* guest x30 */
    /* ELR_EL2 = trap->pc (hv_guest_exit may have advanced it for HVC/SVC),
     * SPSR_EL2 = trap->spsr, then ERET back to the guest. */
    adrp    x0, el2_trap_info
    add     x0, x0, :lo12:el2_trap_info
    ldr     x1, [x0, #0]
    msr     ELR_EL2, x1
    ldr     x1, [x0, #24]
    msr     SPSR_EL2, x1
    eret
.sync_guest_halt:
    /* hv_guest_exit returned true: ERET to hv_main's continuation (the
     * address el2_enter_guest stashed).  EL2h + DAIF masked. */
    adrp    x0, el2_guest_return
    add     x0, x0, :lo12:el2_guest_return
    ldr     x0, [x0]
    msr     ELR_EL2, x0
    mov     x0, #0x3C9                 /* SPSR_EL2: EL2h + DAIF masked */
    msr     SPSR_EL2, x0
    eret
.sync_el2_trap:
    mrs     x0, ESR_EL2
    bl      write_hex16
    adrp    x0, m_esr_hit
    add     x0, x0, :lo12:m_esr_hit
    bl      write_cstr
    /* m136 debug: faulting PC (ELR) + data address (FAR) */
    mrs     x0, ELR_EL2
    bl      write_hex16
    adrp    x0, m_dbg_elr
    add     x0, x0, :lo12:m_dbg_elr
    bl      write_cstr
    mrs     x0, FAR_EL2
    bl      write_hex16
    adrp    x0, m_dbg_far
    add     x0, x0, :lo12:m_dbg_far
    bl      write_cstr
    /* m136 fix: call exceptions (EC 0x15/0x16/0x17 = SVC/HVC/SMC64) already
     * carry ELR = call+4 from hardware, so they must NOT be advanced again.
     * Only aborts/UNDEF skip the faulting instruction.  The M2 HVC proof was
     * double-advancing (ELR 0x4008009c -> 0x400800a0) into .use_el1_vec,
     * whose `msr VBAR_EL1, x0` then wrote the ERET-target leftover (x0 =
     * 0x400800a0) into VBAR_EL1 -- derailing the real guest's first data
     * abort into .cpu_on_try instead of Linux's own vector handler. */
    mrs     x0, ESR_EL2
    lsr     x0, x0, #26               /* EC */
    mrs     x1, ELR_EL2
    mov     x2, #4
    sub     x3, x0, #0x15             /* 0=SVC 1=HVC 2=SMC; anything else big */
    cmp     x3, #2
    csel    x2, x2, xzr, hi           /* call -> 0 (no skip); abort/undef -> 4 */
    add     x1, x1, x2
    msr     ELR_EL2, x1
    eret
.sync_el1_trap:
    mrs     x0, ESR_EL1
    bl      write_hex16
    adrp    x0, m_esr_hit
    add     x0, x0, :lo12:m_esr_hit
    bl      write_cstr
    mrs     x0, ELR_EL1
    add     x0, x0, #4
    msr     ELR_EL1, x0
    eret

    /* guest_main sits directly after el2_sync's ERET — no padding.  The
     * wave-3m "instruction-fetch window" workaround (pad the guest down to
     * VA 0x400810d8, because TCG aborted fetches outside
     * [0x400810d8,0x400810ec]) is obsolete: with M4 stage-2 on, the L1
     * identity block map covers every guest VA (the guest runs EL1 with
     * SCTLR.M=0, so VA==IPA==PA) and the guest executes from 0x4008109c
     * without aborts.  Its own UART write is now observable — the 'G'
     * that precedes the handler's GUEST-HELLO banner below.
     *
     * The UART base is a movz immediate, never a pool load (the guest's
     * `=UART0` pool entry once resolved to a .text address). --- */
/* ----- guest (EL1): the "VM" — writes 'G' to the UART, then exits via
 * HVC #0 (#VMEXIT); el2_sync reclaims control at EL2 and prints the
 * GUEST-HELLO banner.  Chain: ERET -> guest -> HVC trap -> SPSR dispatch
 * -> reclaim -> markers, fully proven. --- */
guest_main:
    ldr     x0, =stack_top            /* sp setup is vestigial — the guest
                                       /* never touches the stack.  Kept
                                       /* load-first from the wave-3m build
                                       /* (a movz-first guest once aborted on
                                       /* its first fetch; moot under M4
                                       /* stage-2). */
    mov     sp, x0
    movz    w3, #0x0900, lsl #16      /* UART0 = 0x09000000 */
    mov     w1, #0x47                 /* 'G' */
    str     w1, [x3]
    hvc     #0                        /* #VMEXIT -> el2_sync reclaims */
    b       .                         /* unreachable unless the handler
                                       * returns to guest+4 */

/* ----- el2_enter_guest (m135): the VMRUN analogue — enter the guest at
 * EL1.  x0 = entry PC, x1 = dtb (guest x0), x2 = guest SP_EL1.  Stashes the
 * BL return address for the halt path, arms el2_guest_active so el2_sync
 * dispatches to hv_guest_exit instead of the boot-proof reclaim, then ERETs.
 * Does not return: the guest traps to el2_sync, which resumes it (ERET back)
 * or halts (ERET to the stashed address -> hv_main continues after its
 * el2_enter_guest call).  SP_EL1 write from EL2 is KVM-proven (hyp/sysreg-
 * sr.h read/write sysreg sp_el1 around guest entry/exit). ----- */
    .globl  el2_enter_guest
    .type   el2_enter_guest, %function
el2_enter_guest:
    adrp    x3, el2_guest_return
    add     x3, x3, :lo12:el2_guest_return
    str     x30, [x3]                  /* halt return address (into hv_main) */
    adrp    x3, el2_guest_active
    add     x3, x3, :lo12:el2_guest_active
    mov     w4, #1
    str     w4, [x3]                   /* arm the real-guest dispatch path */
    msr     ELR_EL2, x0                /* guest entry PC */
    mov     x0, #0x3C5                 /* SPSR_EL2: EL1h + DAIF masked */
    msr     SPSR_EL2, x0
    msr     SP_EL1, x2                 /* guest kernel stack */
    mov     x0, x1                     /* x0 = dtb (Linux boot protocol) */
    mov     x1, xzr
    mov     x2, xzr
    mov     x3, xzr
    eret                               /* -> guest at EL1 */
    .size   el2_enter_guest, . - el2_enter_guest

/* Weak stub so kernel.elf (boot.o only) links before the hv/ C layer is
 * wired into the kernel image; the real hv_guest_exit (hv/main.c) overrides
 * it at link time once main.o joins the build. */
    .weak   hv_guest_exit
    .type   hv_guest_exit, %function
hv_guest_exit:
    mov     w0, #0                     /* false = resume */
    ret
    .size   hv_guest_exit, . - hv_guest_exit

el2_panic:
    adrp    x0, m_panic
    add     x0, x0, :lo12:m_panic
    bl      write_cstr
    mrs     x4, CurrentEL
    lsr     x4, x4, #2
    and     x4, x4, #3
    cmp     x4, #2
    b.ne    .panic_esr1
    mrs     x0, ESR_EL2
    b       .panic_have
.panic_esr1:
    mrs     x0, ESR_EL1
.panic_have:
    bl      write_hex16
    adrp    x0, m_esr_hit
    add     x0, x0, :lo12:m_esr_hit
    bl      write_cstr
.panic_idle:
    wfe
    b       .panic_idle

/* ----- serial helpers: clobber x0-x4, preserve x19+ ----- */
/* write_cstr: x0 = NUL-terminated string */
write_cstr:
    stp     x1, x2, [sp, #-16]!
    mov     x2, x0
.wc_loop:
    ldrb    w1, [x2], #1
    cbz     w1, .wc_done
    ldr     x3, =UART0                /* x3, not x0: callers may read x0
                                       * after the call (it used to return
                                       * UART0's address) */
    str     w1, [x3]
    b       .wc_loop
.wc_done:
    ldp     x1, x2, [sp], #16
    ret

/* write_hex16: x0 = value -> 16 lowercase hex digits (MSB first).
 * Clobbers x0-x3 ONLY (callers keep live state in x4+).  Wave 3l fix:
 * the old loop reloaded the UART base into x2 — clobbering the value
 * being printed after the first digit — so every print after the first
 * emitted 0x9000000 (UART0's own digits).  The base now lives in x3.
 * Contract: clobbers x0-x3; callers keep live state in x4+ (el2_sync
 * holds its EL field in x4). */
write_hex16:
    stp     x1, x2, [sp, #-16]!
    mov     x2, x0
    mov     x1, #60                   /* nibble shift: 60,56,...,0 */
.wh_loop:
    mov     x0, x2
    lsr     x0, x0, x1
    and     x0, x0, #0xF
    cmp     x0, #10
    b.ge    .wh_alpha
    add     x0, x0, #48
    b       .wh_emit
.wh_alpha:
    add     x0, x0, #87               /* 'a' - 10 */
.wh_emit:
    ldr     x3, =UART0                /* x3, NOT x2: x2 holds the value */
    str     w0, [x3]
    sub     x1, x1, #4
    cmp     x1, #0
    b.ge    .wh_loop
    ldp     x1, x2, [sp], #16
    ret

    .section .rodata
m_currentel:  .asciz "CurrentEL=0x"
m_mpidr:      .asciz "MPIDR_EL1=0x"
m_hcr:        .asciz "HCR_EL2=0x"
m_esr_hit:    .asciz " <- ESR, exception round-trip via EL vector\n"
m_dbg_elr:    .asciz " ELR="              /* m136 debug */
m_dbg_far:    .asciz " FAR="              /* m136 debug */
m_dbg_trap:   .asciz " <- el2_sync trap\n" /* m136 debug: trap counter */
m_vbar_dbg:   .asciz " VBAR1="            /* m136 debug: VBAR_EL1 dump */
m_ttbr_dbg:   .asciz " TTBR0="            /* m136 debug: TTBR0_EL1 dump */
m_tcr_dbg:    .asciz " TCR1="            /* m136 debug: TCR_EL1 dump */
m_sctlr_dbg:  .asciz " SCTLR1="          /* m136 debug: SCTLR_EL1 dump */
m_ttbr1_dbg:  .asciz " TTBR1="           /* m136 debug: TTBR1_EL1 dump */
m_mair_dbg:   .asciz " MAIR1="           /* m136 debug: MAIR_EL1 dump */
m_hcr_hit:    .asciz " <- HCR_EL2 (EL2 trap controls)\n"
m_el2_ok:     .asciz "EL2-RT-OK\n"
m_prim_mpidr: .asciz "  <- primary MPIDR\n"
m_cpu_on:     .asciz "CPU-ON probe (FID 0xC4000003):\n"
m_cpu_on_res: .asciz "  <- CPU_ON status (0 = SUCCESS)\n"
m_sec_hello:  .asciz "SECONDARY-ALIVE (EL2, PSCI CPU_ON)\n"
m_sec_mpidr:  .asciz "  <- secondary MPIDR\n"
m_psci_s:     .asciz "PSCI-PROBE-START (FID sweep: 00/40/80/84/C0/C4 <<24)\n"
m_psci_nl:    .asciz "\n"
m_hvc_ok:     .asciz "TRAP-RT-OK\n"
m_ok:         .asciz "RING1-M1-OK\n"
m_ok2:        .asciz "RING1-M2-OK\n"
m_ok3:        .asciz "RING1-M3-OK\n"
m_ok_m4:      .asciz "RING1-M4-OK (stage-2 identity on, guest unchanged)\n"
m_guest_hello: .asciz "GUEST-HELLO (EL1 guest — HVC #VMEXIT trapped, reclaimed at EL2)\n"
m_guest_trap: .asciz " <- trap from EL1 guest, reclaiming at EL2\n"
m_guest_handled: .asciz "GUEST-EXIT-HANDLED\n"
m_fail:       .asciz "RING1-M1-FAIL: not at EL1/EL2\n"
m_fail_psci:  .asciz "RING1-M1-FAIL: PSCI SMC error\n"
m_panic:      .asciz "RING1-PANIC\n"
m_nl:         .asciz "\n"
m_at_el2:     .asciz "AT-EL2 (qemu -M virt,virtualization=on)\n"
m_at_el1:     .asciz "AT-EL1 (qemu virt default: virtualization=off)\n"
m_at_el0:     .asciz "AT-EL0\n"
m_weird:      .asciz "AT-EL?\n"

    .section .data
    .align 4
probe_done:   .quad 0                  /* primary->secondary handshake: set
                                        * after the CPU_ON sweep so the
                                        * secondary prints after the primary's
                                        * statuses (no UART interleave) */
    .align 4
el2_guest_active: .quad 0              /* m135: 1 once el2_enter_guest arms
                                        * the real-guest dispatch path; el2_sync
                                        * branches on it (boot-proof guest = 0) */
el2_guest_return: .quad 0              /* m135: el2_enter_guest's BL return
                                        * address — the ERET target when
                                        * hv_guest_exit returns true (halt) */
g_dtb_addr:     .quad 0                /* m136: qemu -kernel x0 (DTB address),
                                        * saved at _start entry, handed to
                                        * hv_main as the guest DTB */
    .align 4
el2_trap_count: .quad 0                /* m136 debug: el2_sync entry counter —
                                         * first 16 traps print CurrentEL */
vbar_dbg_done: .quad 0                 /* m136 debug: one-shot flag for the
                                         * VBAR_EL1/TTBR0_EL1 dump */

    .section .bss
    .align 4
sec_stack:    .space 4096               /* secondary CPU EL2 stack */
bss_start:
    .space  16384                     /* 16 KiB EL2 stack */
stack_top:
    /* m135: EL2 guest trap frames — El2GuestGp (x[31]+sp, 256 B), the guest
     * FP bank (v0-v31, 512 B), El2TrapInfo (pc/esr/far/spsr, 32 B).  Written
     * by the el2_sync guest vector, read by hv_guest_exit / the resume path.
     * Placed ABOVE the 16 KiB EL2 stack (SP starts at stack_top and grows
     * down) so the stack can never clobber them; inside [bss_start,bss_end)
     * so the _start zeroing loop clears them. */
    .align 4
el2_guest_gp:    .space 256
el2_guest_fp:    .space 512
el2_trap_info:   .space 32
bss_end:

    /* M4: stage-2 (NPT) L1 identity block table — NOBITS, built at runtime
     * by boot.S (.s2_pt_fill).  4 KiB aligned; an L1 table holds 512 entries
     * but we fill only 37 (0..37 GiB), mirroring 02's pagetab_l1.  Kept out
     * of .bss so the zeroing loop can never wipe it (02's lesson). */
    .section .pgtab, "aw", %nobits
    .align 12
stage2_pgtab:
    .space 4096
