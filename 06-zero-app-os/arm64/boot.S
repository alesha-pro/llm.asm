/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 bare-metal boot (MILESTONE 1).
 *
 * qemu -M virt -kernel loads the flat image at 0x40080000 and enters at
 * _start (x0 = 0; ARM64 has no Multiboot magic).  Adapted from
 * 02-baremetal-os/arm64/boot.S.
 *
 * Boot trampoline: _start sets up stack/.bss/UART/VBAR, then hands off to
 * kernel_main (kernel.S — milestone 3: GIC + timer IRQ; the real entry
 * ports src/kernel.asm's 1338 lines incrementally).  MMU is OFF here
 * (physical addressing); 02's identity-mapped MMU-on boot lands with a
 * later kernel milestone.
 * ====================================================================== */
.globl _start
.equ    UART0, 0x09000000          /* qemu virt PL011 */
.section .text

/* ----- EL1 exception vectors (16 slots x 128B); 0x280 IRQ -> irq_handler (m3), rest panic ----- */
.align 11
vector_table:
    .macro Vec off
    .org  vector_table + \off
    b     .panic
    .endm
    Vec   0x000
    Vec   0x080
    Vec   0x100
    Vec   0x180
    Vec   0x200
    .org  vector_table + 0x280
    b     irq_handler                      /* 0x280 IRQ EL1 SPx (milestone 3) */
    Vec   0x300
    Vec   0x380
    .org  vector_table + 0x400
    b     el0_exit                         /* 0x400 SVC from EL0 (m4d) */
    .org  vector_table + 0x480
    b     irq_handler                      /* 0x480 IRQ from EL0 (m8d watchdog:
                                            * timer preempts a running sandbox
                                            * app; same handler, eret returns
                                            * to EL0 via SPSR=EL0t) */
    Vec   0x500
    Vec   0x580
    Vec   0x600
    Vec   0x680
    Vec   0x700
    Vec   0x780

/* .panic — the fault sink.
 *
 * It used to be one line and a loop: print, then `b .panic`, which printed again,
 * forever.  So a single fault produced 289602 identical lines and read like 289602
 * faults, and the register that says WHAT faulted was loaded and thrown away.  That
 * is why v88's SVE trap took three rounds to narrow to "the SVE path" and still has
 * no syndrome -- the one instruction that could have answered it never printed.
 *
 * Now: report ESR_EL1 / FAR_EL1 / ELR_EL1 once, then spin silently.  ESR_EL1.EC
 * (bits 31:26) is the exception class, and it is the single field that separates the
 * two candidate causes of a v88 failure -- an unmapped address (Data Abort, EC 0x24/
 * 0x25) from an SVE access trapped by CPACR/CPTR (which reports through ISS, EC
 * 0x1C-0x1E for FP/SIMD/SVE) -- so printing it turns "it panics" into a branch.
 *
 * panic_hex64 lives here rather than being borrowed from kernel.S because boot.S has
 * to be able to report a fault before anything else exists; write_cstr is already
 * local for exactly that reason. */
.panic:
    /* Save every register this handler reads into.  It used to save only x19 and
     * x30 while holding five more values in x20-x23, which is why CPACR_EL1 and
     * ID_AA64PFR0_EL1 printed as 0 and as 0x2480000000012492 -- both nonsense, and
     * both plausible-looking enough to be believed for two runs before the pattern
     * (a value that cannot be a register reading) gave it away.  write_cstr happens
     * to preserve x19/x20 itself, which is what made x21-x23 the ones that broke. */
    stp   x19, x20, [sp, #-64]!
    stp   x21, x22, [sp, #16]
    stp   x23, x30, [sp, #32]
    stp   x24, x25, [sp, #48]
    mrs   x19, ESR_EL1
    mrs   x20, FAR_EL1
    mrs   x21, ELR_EL1
    /* Two more, because ESR=0/EC=0 rules out the ordinary abort encodings and the
     * question is now whether SVE is AVAILABLE at all rather than what faulted on it.
     * CPACR_EL1 is the enable we set at boot (ZEN, the SVE half of bits 23:20) and
     * ID_AA64PFR0_EL1.SVE (bits 19:16) is what the CPU reports it has; 0x1 means
     * FEAT_SVE present.  If ZEN reads back as 0 the enable never took, and if SVE
     * reads 0 the CPU does not have the feature and no amount of enabling helps. */
    mrs   x22, CPACR_EL1
    mrs   x23, ID_AA64PFR0_EL1
    /* EXPERIMENT: which EL is .panic running at, and which bank do the
     * mrs reads hit?  CurrentEL is the ground truth; SCTLR_EL1 is a known
     * value (0x280000019, written above).  If CurrentEL reads EL2 here, the
     * exception was taken to EL2 and ESR/FAR/ELR went to the EL2 banks
     * while these mrs read the EL1 ones -- stale zeros. */
    mrs   x24, CurrentEL
    mrs   x25, SCTLR_EL1
.Lpanic_print:
    adrp  x0, msg_panic
    add   x0, x0, :lo12:msg_panic
    bl    write_cstr
    adrp  x0, msg_esr_lbl
    add   x0, x0, :lo12:msg_esr_lbl
    bl    write_cstr
    mov   x0, x19
    bl    panic_hex64
    adrp  x0, msg_far_lbl
    add   x0, x0, :lo12:msg_far_lbl
    bl    write_cstr
    mov   x0, x20
    bl    panic_hex64
    adrp  x0, msg_elr_lbl
    add   x0, x0, :lo12:msg_elr_lbl
    bl    write_cstr
    mov   x0, x21
    bl    panic_hex64
    adrp  x0, msg_cpacr_lbl
    add   x0, x0, :lo12:msg_cpacr_lbl
    bl    write_cstr
    mov   x0, x22
    bl    panic_hex64
    adrp  x0, msg_pfr_lbl
    add   x0, x0, :lo12:msg_pfr_lbl
    bl    write_cstr
    mov   x0, x23
    bl    panic_hex64
    adrp  x0, msg_curi_lbl
    add   x0, x0, :lo12:msg_curi_lbl
    bl    write_cstr
    mov   x0, x24
    bl    panic_hex64
    adrp  x0, msg_sctlr_lbl
    add   x0, x0, :lo12:msg_sctlr_lbl
    bl    write_cstr
    mov   x0, x25
    bl    panic_hex64
    adrp  x0, msg_panic_nl
    add   x0, x0, :lo12:msg_panic_nl
    bl    write_cstr
    ldp   x25, x24, [sp, #48]
    ldp   x23, x30, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #64
    b     .                       /* reported once; now hang without spamming */

/* panic_hex64(x0 = value) — 16 hex digits, no allocation, no recursion.  Writes to
 * UART0 directly: at panic time the console layer above may be the thing that
 * faulted, and a diagnostic that can fail the same way as what it diagnoses is not
 * a diagnostic. */
.globl panic_hex64
panic_hex64:
    ldr   x2, =UART0                /* the .equ at the top of this file, not a literal:
                                     * the first attempt here hardcoded 0x40000000 and
                                     * wrote sixteen characters into DRAM, which is why
                                     * the line printed as "ESR= FAR= ELR=" with nothing
                                     * between the labels.  0x40000000 is the -M virt
                                     * DRAM base; the PL011 is at 0x09000000. */
    mov   x1, x0
    /* Round 116: the shift base was #15 with a step of #1 -- sixteen OVERLAPPING
     * 4-bit windows (bits[18:15] down to bits[3:0]), so every reading was a
     * misprint: bits[63:19] never printed at all, and the low 19 bits printed
     * with each digit overlapping its neighbour.  This is the true root cause of
     * the 0xDEADBEEF self-test coming out as B6DB7FFEDB7EDB7E (0xDEADBEEF>>15&0xf
     * = B, >>14 = 6, >>13 = D, >>12 = B -- the first four digits ARE the windows
     * of the constant; the TX-FIFO wait loop below fixed a real but separate
     * hazard and was mis-credited with this one).  The docs' "CPACR=0x136C80" and
     * "PFR0 SVE=1" readings in 06-sve-el1-enable.md came from this broken printer
     * and are re-derived below once it prints truth. */
    mov   x3, #60
.Lph_loop:
    mov   x0, x1
    lsr   x0, x0, x3
    and   x0, x0, #0xF
    cmp   x0, #10
    b.ge  .Lph_alpha
    add   x0, x0, #0x30            /* '0' */
    b     .Lph_emit
.Lph_alpha:
    add   x0, x0, #0x37            /* 'A' - 10 */
.Lph_emit:
    /* Wait for room in the TX FIFO before writing.  PL011 silently DROPS a write when
     * UARTFR.TXFF (bit 5) is already set, and write_cstr gets away without this check
     * only because the strings it prints are short and paced by the kernel's own
     * work between them.  Sixteen back-to-back byte writes overflowed it, and the
     * evidence is unambiguous: the self-test for the constant 0xDEADBEEF came out as
     * B6DB7FFEDB7EDB7E, and the ELR reading shifted by one digit between two runs of
     * byte-identical code.  A shifted reading means a LOST character, not a wrong one
     * -- which is why the self-test was worth writing before trusting any reading. */
.Lph_wait:
    ldr   w4, [x2, #0x18]           /* UARTFR */
    tst   w4, #(1 << 5)             /* TXFF: transmit FIFO full */
    b.ne  .Lph_wait
    str   w0, [x2]                  /* 32-bit, exactly as write_cstr does it.  The
                                     * first version used `strb w0` and the output was
                                     * wrong in a way no instruction could explain: the
                                     * disassembly was correct instruction for
                                     * instruction, the literal pool held the right
                                     * UART0, and yet the constant 0xDEADBEEF printed as
                                     * B6DB7FFEDB7EDB7E while a longer string printed
                                     * stably for its first ten characters and then
                                     * drifted between runs.  Partly-right, partly-garbage
                                     * is a transport symptom, not a code symptom. */
    subs  x3, x3, #4               /* next nibble down: 60, 56, ..., 4, 0 */
    b.ge  .Lph_loop
    ret
.size panic_hex64, .-panic_hex64

_start:
    /* stack (top of the .bss reserve below) */
    ldr  x1, =stack_end
    mov  sp, x1

    /* zero .bss */
    ldr  x0, =bss_start
    ldr  x1, =bss_end
    mov  x2, #0
.bss_loop:
    cmp  x0, x1
    b.ge .bss_done
    str  x2, [x0], #8
    b    .bss_loop
.bss_done:

    /* --- PL011 UART0 init: CR = UARTEN | UOE (04's pattern; qemu ignores
     * baud).  Without this TXFF stays set and the serial never emits. --- */
    ldr  x0, =UART0
    str  xzr, [x0, #0x30]            /* CR: disable first */
    mov  w1, #0x301                  /* UARTEN | UOE */
    str  w1, [x0, #0x30]

    /* === MMU identity map (1 GiB blocks) + FP/NEON enable — lift 02 boot.S:131 ===
     * TCR.T0SZ=39 => L1 is the walk start; TTBR0 -> pagetab_l1; L1[i]=(i<<30)|0x445
     * for i in 0..37 (0..37 GiB identity).  SCTLR=0x1001 (M|I): 02 ran 0x1000 (I only,
     * MMU OFF) — bit0(M) added so the MMU is genuinely on (sandbox foundation); C stays
     * OFF because the identity map marks MMIO as normal memory (caching it breaks UART).
     * CPACR.FPEN=0b11 untraps FP/NEON (reset traps; zapp_llm's NEON kernels need it). */
    ldr  x0, =pagetab_l1
    mov  x1, #0x401                  /* AF|block; AP=00 EL1rw AttrIndx=0 -> MAIR[0]=0xFF NormalWB (02 0x445 -> MAIR[0]=0x00 Device, faulted on fetch) */
    mov  x2, xzr
.pt_fill:
    lsl  x3, x2, #30
    orr  x3, x3, x1
    str  x3, [x0, x2, lsl #3]
    add  x2, x2, #1
    cmp  x2, #37
    b.lt .pt_fill
    ldr  x0, =0x100404000FFF          /* MAIR[0]=0xFF NormalWB (kernel/RAM); 02 had 0x00 Device */
    msr  MAIR_EL1, x0
    ldr  x0, =0x280270019            /* IPS=0b010 (40-bit PA, A72) | T1SZ=39 | T0SZ=25
                                      * (39-bit VA: 64-39=25 => TTBR0->L1 walk start).
                                      * 02's T0SZ=39 was a LATENT BUG — 02 runs MMU-off
                                      * (SCTLR bit0=0) so never translated; region=2^(64-T0SZ)
                                      * => T0SZ=39 is a 25-bit VA, faulting the 1GiB identity
                                      * map at 0x40080xxx once the MMU is genuinely on. */
    msr  TCR_EL1, x0
    ldr  x0, =pagetab_l1
    msr  TTBR0_EL1, x0
    ldr  x0, =0x1001                 /* SCTLR M(bit0)|I(bit12): MMU on + icache */
    msr  SCTLR_EL1, x0
    isb
    /* CPACR_EL1 at EL1: FPEN (bits 21:20) untraps FP/NEON, and ZEN (bit 22) untraps
     * SVE.  The old `3 << 20` enabled only the first, which is why every NEON kernel
     * passed on all four ISA variants while v88 -- the only one that compiles
     * matmul.S's `.if ISA_SVE` block -- trapped on its first SVE instruction, after
     * 21 milestones.  A trap here is not a wrong answer, it is an exception, so the
     * symptom was a panic rather than a mismatch: nothing upstream of the fault could
     * see it, because the SVE path is only assembled when ISA_SVE=1 and 06 defaults
     * to v80.  0x700000 keeps FPEN=0b11 for the NEON path and adds ZEN for SVE.
     *
     * Restored after an editing pass deleted these three instructions and left the
     * `isb` behind: with no write at all CPACR_EL1 read back 0 in every variant, and
     * since ZEN was never set the v88 SVE probe trapped on its first instruction.  The
     * stray isb is what gave it away -- a barrier with nothing to order. */
    /* (3 << 20) | (3 << 16), from the Linux header the values were checked against:
     *
     *   /usr/src/linux-headers-6.12.47+rpt-common-rpi/arch/arm64/include/asm/sysreg.h
     *   #define CPACR_EL1_FPEN_EL1EN  (BIT(20))   -- enable EL1 access
     *   #define CPACR_EL1_FPEN_EL0EN  (BIT(21))   -- enable EL0 access, if EL1EN set
     *   #define CPACR_EL1_ZEN_EL1EN   (BIT(16))   -- enable EL1 access
     *   #define CPACR_EL1_ZEN_EL0EN   (BIT(17))   -- enable EL0 access, if EL1EN set
     *
     * So ZEN is bits [17:16] and FPEN is bits [21:20] -- two ADJACENT but DISJOINT
     * fields.  The old `3 << 20` set FPEN and nothing else, and the `7 << 20` tried
     * after it reached for bit 22, which belongs to neither field: it was three runs
     * of guessing at a bit layout that one header file states outright.  The probe
     * that kept trapping was never wrong about SVE; it was right, and the enable it
     * was waiting for was in the wrong half of the register. */
    ldr  x0, =0x330000               /* FPEN[21:20]=0b11 | ZEN[17:16]=0b11.
                                      * Round 116: this was 0x300030 -- the ZEN
                                      * contribution written as 0x30 (bits[5:4])
                                      * instead of 0x30000 (bits[17:16]), two hex
                                      * digits short.  The comment above always
                                      * said (3<<20)|(3<<16)=0x330000; the literal
                                      * did not match it.  qemu's sve_exception_el
                                      * (helper.c, its CheckSVEEnabled) switches
                                      * on ZEN: 0/2 trap to EL1, 3 matches no case
                                      * and falls through -- so 0x300030 (ZEN=0)
                                      * trapped every SVE access at EL1 with
                                      * EC=0x19 regardless of anything at EL2,
                                      * and the docs' "0x300030 is the correct
                                      * value" was itself the bug.  CPTR_EL2.TZ
                                      * resets 0 in qemu, so with ZEN right the
                                      * EL2 half of the enable sequence is never
                                      * even reached.  A literal-pool load, not
                                      * `mov #0x330000`: gas refuses an arbitrary
                                      * 32-bit immediate. */
    msr  CPACR_EL1, x0
    isb

    /* EL1 vector base.  Restored here after the SVE-probe edit accidentally removed
     * it: without VBAR_EL1 there is no handler at all, so the probe's fault went
     * nowhere and the log simply stopped -- which reads like "the kernel hung" rather
     * than like "the handler was never installed".  It must precede any instruction
     * that can fault, the SVE probe included. */
    adrp x0, vector_table
    add  x0, x0, :lo12:vector_table
    msr  VBAR_EL1, x0
    isb

    /* === SVE at EL1 -- resolved, round 116 (v88) =========================
     *
     * The v88 SVE failure (milestone 21, open since round 106) traced at
     * last to the CPACR_EL1 literal above: 0x300030 put the ZEN contribution
     * at bits[5:4] instead of bits[17:16] -- two hex digits short of the
     * (3<<20)|(3<<16)=0x330000 its own comment specified.  qemu's
     * sve_exception_el (target/arm/helper.c, its CheckSVEEnabled) switches
     * on ZEN: 0/2 trap to EL1, 3 matches no case and falls through to the
     * CPTR_EL2.TZ check -- and CPTR_EL2.TZ resets 0 in qemu -- so with ZEN
     * correct the EL2 half of the enable sequence is never reached, and 06's
     * EL1 entry needs no EL2 dance at all.
     *
     * What the wrong literal cost, and why it hid for ten rounds:
     * panic_hex64 printed sixteen OVERLAPPING 4-bit windows (shift base #15,
     * step #1) instead of nibbles 60-down-to-0, so every register reading in
     * the panic line was a misprint.  The true ESR of the SVE trap
     * (0x66000000, EC=0x19) has bits[18:0]=0 and printed as "ESR=0", which
     * read as "not an ordinary abort encoding" and sent the diagnosis down
     * the EL2-register route: mrs CPTR_EL2 from EL1 is UNDEFINED (EC=0x00),
     * eret with SPSR_EL1=EL2h is an illegal return (EC=0x0E ILL) -- both
     * measured, both dead ends, before the printer was fixed and the
     * syndrome came clean.  The docs' recommended 0x300030 was itself the
     * bug: a recommended constant copied without recomputing it. */
    .if ISA_SVE
    /* Boot-time SVE self-test: the first SVE instruction in the image.  It
     * traps iff the enable sequence is wrong -- which is how round 116 found
     * the CPACR_EL1 ZEN literal two hex digits short of the value its own
     * comment specified.  Trapping here panics at boot with the true ESR
     * (EC=0x19) instead of hiding behind milestone 21. */
    ptrue p0.b
    adrp  x0, msg_sve_ok
    add   x0, x0, :lo12:msg_sve_ok
    bl    write_cstr
    .endif

    /* hand off to the kernel (kernel.S kernel_main, milestone 2) */
    bl   kernel_main
    b    .                          /* unreachable until the kernel halts */

/* ----- PL011 UART0 @ 0x09000000 (qemu virt) -----
 * write_cstr: 02-baremetal's proven pattern — indexed load + callee-saved
 * x19/x20 (NO post-index writeback: that burned milestone-1 via the w0/x0
 * aliasing, RETRO R3), x0 hoisted to the UART base, no TXFF poll.
 * EXPORTED — kernel.S kernel_main calls it (lift-don't-derive, RETRO #50). */
.globl write_cstr
write_cstr:                          /* x0 = NUL-terminated string */
    stp  x19, x20, [sp, #-16]!
    mov  x19, x0                     /* x19 = string pointer */
    mov  x20, #0                     /* x20 = index */
    mov  x0, #UART0                  /* UART base (x0 free once ptr saved) */
.wcs_loop:
    ldrb w1, [x19, x20]
    cbz  w1, .wcs_done
    str  w1, [x0]
    add  x20, x20, #1
    b    .wcs_loop
.wcs_done:
    ldp  x19, x20, [sp], #16
    ret

.section .rodata
msg_boot:
    .asciz "ZERO-APP-OS ARM64 BOOT — milestone 1: kernel_main reached (MMU off)\n"
msg_panic:
    .asciz "PANIC (06 arm64 boot) "
msg_esr_lbl:
    .asciz "ESR="
msg_far_lbl:
    .asciz " FAR="
msg_elr_lbl:
    .asciz " ELR="
msg_cpacr_lbl:
    .asciz " CPACR="
msg_pfr_lbl:
    .asciz " PFR0="
msg_curi_lbl:
    .asciz " CURI="
msg_sctlr_lbl:
    .asciz " SCTLR="
msg_panic_nl:
    .asciz "\n"
msg_sve_ok:
    .asciz " SVE probe passed\n"

.section .bss
.align 4
stack_start:
    .space 65536                     /* 64 KiB boot stack */
stack_end:

.align 12
.globl pagetab_l1
pagetab_l1:
    .space 4096                      /* L1 block table (TTBR0, identity 1GiB map) */
