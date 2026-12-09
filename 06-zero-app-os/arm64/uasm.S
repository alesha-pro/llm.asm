/* ============================================================================
 * arm64/uasm.S — Built-in 1-to-1 Micro-Assembler, A64 target
 * Zero-App Ephemeral OS (Stage 1) — ARM64 port of src/uasm.asm (round-15/w4b)
 *
 * Single-pass direct emitter with fixed 4-byte A64 instructions, forward
 * label fixups (B/BL imm26, B.cond imm19), and source-line debug map for
 * data-abort line-number reporting.  The SOURCE language is the same
 * x86-flavored micro-asm as x86 uasm.asm (identical mnemonics + register
 * names + operand syntax); the ENCODINGS are AArch64.
 *
 * Register mapping (identity — x86 enc numbers 0..15 = A64 register nums):
 *     rax..r15 / eax..r15d / al,cl,dl,bl  ->  x0..x15 / w0..w15 / b0..b3
 * Scratch registers x16/x17 (IP0/IP1 — never in the app register table) are
 * used by the encoders for immediate materialization, indexed addressing and
 * div remainder.  Every encoding was cross-checked against
 * aarch64-linux-gnu-as 2.44 in tests/uasm_enc_ref.py (97/97 forms).
 *
 * Contract (unchanged from x86):
 *   int64 uasm_assemble(const char *src x0, uint64 len x1,
 *                       uint8 *out x2, uint64 out_max x3)
 *   -> emitted byte count >= 0, or -1 (g_uasm_err_line/g_uasm_err_msg set).
 *   uint32 uasm_lookup_line(uint64 code_offset x0) -> 1-based line or 0.
 *
 * Register discipline (mirrors x86 original):
 *   main loop:  x19=line-start x20=line-end x21=src-end x22=cur
 *               (all callee-saved; helpers never touch x21-x24)
 *   helpers:    x0-x18 scratch; x19/x20 saved when used
 *   encoders:   x0-x18 + x19/x20 (saved by encode_instruction prologue)
 * ========================================================================== */

/* Operand kinds */
.set OP_NONE,     0
.set OP_REG,      1
.set OP_IMM,      2
.set OP_MEM,      3
.set OP_LBL,      4

/* Operand struct offsets (32 bytes) */
.set O_KIND,      0       /* uint8  */
.set O_SIZE,      1       /* uint8  (0=unspec, 8, 32, 64) */
.set O_REG,       2       /* int8   (0..15 or -1) */
.set O_INDEX,     3       /* int8   (0..15 or -1) */
.set O_SCALE,     4       /* uint8  (1, 2, 4, 8) */
.set O_IMM,       8       /* int64  (immediate or disp) */
.set O_LBL_PTR,   16      /* uint64 */
.set O_LBL_LEN,   24      /* uint64 */

/* Table limits */
.set MAX_LABELS,  256
.set MAX_FIXUPS,  512
.set MAX_LINEMAP, 2048
.set LBL_ENTRY,   32
.set FIX_ENTRY,   32

/* ---- A64 encoding constants (gas-verified: tests/uasm_enc_ref.py) ---- */
.set AND_SH32,  0x0A000000
.set AND_SH64,  0x8A000000
.set EOR_SH32,  0x4A000000
.set EOR_SH64,  0xCA000000
.set SUB_SH32,  0x4B000000
.set SUB_SH64,  0xCB000000
.set ADD_SH32,  0x0B000000
.set ADD_SH64,  0x8B000000
.set SUBS_SH32, 0x6B000000
.set SUBS_SH64, 0xEB000000
.set ANDS_SH32, 0x6A000000
.set ANDS_SH64, 0xEA000000
.set ORR_SH32,  0x2A000000
.set ORR_SH64,  0xAA000000
.set ADDIMM32,  0x11000000
.set ADDIMM64,  0x91000000
.set SUBIMM32,  0x51000000
.set SUBIMM64,  0xD1000000
.set SUBSIMM32, 0x71000000
.set SUBSIMM64, 0xF1000000
.set MOVZ32,    0x52800000
.set MOVZ64,    0xD2800000
.set MOVK32,    0x72800000
.set MOVK64,    0xF2800000
.set MOVN32,    0x12800000
.set MOVN64,    0x92800000
.set MADD32,    0x1B000000
.set MADD64,    0x9B000000
.set UDIV32,    0x1AC00800
.set UDIV64,    0x9AC00800
.set LDRU8,     0x39400000
.set LDRU16,    0x79400000
.set LDRU32,    0xB9400000
.set LDRU64,    0xF9400000
.set STRU8,     0x39000000
.set STRU16,    0x79000000
.set STRU32,    0xB9000000
.set STRU64,    0xF9000000
.set STUR8,     0x38000000
.set STUR16,    0x78000000
.set STUR32,    0xB8000000
.set STUR64,    0xF8000000
.set LDUR8,     0x38400000
.set LDUR16,    0x78400000
.set LDUR32,    0xB8400000
.set LDUR64,    0xF8400000
.set LDRSW,     0xB9800000
.set LDR_R8,    0x38606800
.set LDR_R16,   0x78606800
.set LDR_R32,   0xB8606800
.set LDR_R64,   0xF8606800
.set STR_R8,    0x38206800
.set STR_R16,   0x78206800
.set STR_R32,   0xB8206800
.set STR_R64,   0xF8206800
.set UBFM32,    0x53000000
.set UBFM64,    0xD3400000
.set SBFM32,    0x13000000
.set SBFM64,    0x93400000
.set STP32,     0x29800000
.set STP64,     0xA9800000
.set LDP32,     0x28C00000
.set LDP64,     0xA8C00000
.set ENCB,      0x14000000
.set ENCB_L,    0x94000000
/* Convention-X call/ret (x86 semantics: each call pushes ITS return
 * address, each ret pops it).  Plain bl/ret clobbers the caller's x30
 * for any non-leaf caller (e.g. arkanoid draw_all_bricks calls
 * draw_rect_4x in a loop then rets) — the ret then jumps into the loop
 * instead of home.  These three fixed words implement the stack-based
 * return-address convention uniformly for leaf and non-leaf callers. */
.set ENCALL_ADR, 0x1000007E    /* adr  x30, #12   (H_ret = adr+12) */
.set ENCALL_STP, 0xA9BF7FFE    /* stp  x30, xzr, [sp, #-16]!       */
.set ENCRET_POP, 0xF84107FE    /* ldr  x30, [sp], #16              */
.set ENCB_C,    0x54000000
.set ENCRET,    0xD65F03C0
.set ENCNOP,    0xD503201F
.set ENC_WFE,   0xD503205F
.set ENC_UDF,   0x00000000
.set ENC_SVC,   0xD4000001
.set ORN32,     0x2A200000
.set ORN64,     0xAA200000

.text

.globl uasm_assemble
.globl uasm_lookup_line
.globl g_uasm_err_line
.globl g_uasm_err_msg
.globl g_uasm_n_labels
.globl g_uasm_n_insns

/* ============================================================================
 * int64 uasm_assemble(const char *src x0, uint64 len x1,
 *                     uint8 *out x2, uint64 out_max x3)
 * ============================================================================ */
uasm_assemble:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!

    adrp  x9, u_src_ptr
    add   x9, x9, :lo12:u_src_ptr
    str   x0, [x9]
    add   x1, x0, x1
    adrp  x9, u_src_end
    add   x9, x9, :lo12:u_src_end
    str   x1, [x9]
    adrp  x9, u_out_ptr
    add   x9, x9, :lo12:u_out_ptr
    str   x2, [x9]
    adrp  x9, u_out_max
    add   x9, x9, :lo12:u_out_max
    str   x3, [x9]
    adrp  x9, u_out_pos
    add   x9, x9, :lo12:u_out_pos
    str   wzr, [x9]
    adrp  x9, u_line_num
    add   x9, x9, :lo12:u_line_num
    str   wzr, [x9]
    adrp  x9, g_uasm_n_labels
    add   x9, x9, :lo12:g_uasm_n_labels
    str   wzr, [x9]
    adrp  x9, u_n_fixups
    add   x9, x9, :lo12:u_n_fixups
    str   wzr, [x9]
    adrp  x9, u_n_linemap
    add   x9, x9, :lo12:u_n_linemap
    str   wzr, [x9]
    adrp  x9, g_uasm_n_insns
    add   x9, x9, :lo12:g_uasm_n_insns
    str   wzr, [x9]
    adrp  x9, g_uasm_err_line
    add   x9, x9, :lo12:g_uasm_err_line
    str   wzr, [x9]
    adrp  x9, g_uasm_err_msg
    add   x9, x9, :lo12:g_uasm_err_msg
    str   xzr, [x9]

    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    str   x0, [x9]
    adrp  x9, u_src_end
    add   x9, x9, :lo12:u_src_end
    ldr   x21, [x9]                    /* x21 = src_end */
    ldr   x22, [x9]                    /* placeholder; set below */
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x22, [x9]                    /* x22 = cur == src */

.line_lp:
    cmp   x22, x21
    b.ge  .resolve_fixups

    adrp  x9, u_line_num
    add   x9, x9, :lo12:u_line_num
    ldr   w0, [x9]
    add   w0, w0, #1
    str   w0, [x9]
    mov   x19, x22                     /* x19 = line start */
.find_eol:
    cmp   x22, x21
    b.ge  .got_eol
    ldrb  w0, [x22]
    cmp   w0, #10
    b.eq  .eol_lf
    cmp   w0, #13
    b.eq  .eol_cr
    add   x22, x22, #1
    b     .find_eol
.eol_cr:
    mov   x20, x22                     /* x20 = line end */
    add   x22, x22, #1
    cmp   x22, x21
    b.ge  .parse_line
    ldrb  w0, [x22]
    cmp   w0, #10
    b.ne  .parse_line
    add   x22, x22, #1
    b     .parse_line
.eol_lf:
    mov   x20, x22
    add   x22, x22, #1
    b     .parse_line
.got_eol:
    mov   x20, x22

.parse_line:
    mov   x0, x19                      /* strip comment at ';' */
.strip_cmt:
    cmp   x0, x20
    b.ge  .cmt_done
    ldrb  w1, [x0]
    cmp   w1, #';'
    b.eq  .found_cmt
    add   x0, x0, #1
    b     .strip_cmt
.found_cmt:
    mov   x20, x0
.cmt_done:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    str   x19, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    str   x20, [x9]

.after_label:
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .line_lp                     /* blank/comment line */

    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    mov   w1, #24
    bl    read_ident
    cmp   w0, #0
    b.le  .err_syntax

    /* followed by ':' -> label definition */
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .is_mnemonic
    ldrb  w2, [x0]
    cmp   w2, #':'
    b.ne  .is_mnemonic

    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]                     /* consume ':' */
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    bl    add_label
    cmp   x0, #0
    b.lt  .fail
    b     .after_label

.is_mnemonic:
    /* linemap entry: [15:0]=out_pos>>2, [31:16]=line_num */
    adrp  x9, u_n_linemap
    add   x9, x9, :lo12:u_n_linemap
    ldr   w0, [x9]
    cmp   w0, #MAX_LINEMAP
    b.ge  .skip_lm
    adrp  x8, u_linemap
    add   x8, x8, :lo12:u_linemap
    adrp  x10, u_out_pos
    add   x10, x10, :lo12:u_out_pos
    ldr   x11, [x10]
    lsr   x11, x11, #2
    adrp  x10, u_line_num
    add   x10, x10, :lo12:u_line_num
    ldr   w12, [x10]
    lsl   w12, w12, #16               /* line -> [31:16] */
    orr   w11, w11, w12               /* [15:0] = word offset */
    lsl   w0, w0, #2
    str   w11, [x8, x0]
    lsr   w0, w0, #2
    add   w0, w0, #1
    str   w0, [x9]
.skip_lm:
    adrp  x9, g_uasm_n_insns
    add   x9, x9, :lo12:g_uasm_n_insns
    ldr   w0, [x9]
    add   w0, w0, #1
    str   w0, [x9]

    adrp  x0, op1
    add   x0, x0, :lo12:op1
    bl    clear_op
    adrp  x0, op2
    add   x0, x0, :lo12:op2
    bl    clear_op
    adrp  x0, op3
    add   x0, x0, :lo12:op3
    bl    clear_op

    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .dispatch_mnem

    adrp  x0, op1
    add   x0, x0, :lo12:op1
    bl    parse_operand
    cmp   x0, #0
    b.lt  .fail

    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .dispatch_mnem
    ldrb  w2, [x0]
    cmp   w2, #','
    b.ne  .err_syntax
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]

    adrp  x0, op2
    add   x0, x0, :lo12:op2
    bl    parse_operand
    cmp   x0, #0
    b.lt  .fail

    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .dispatch_mnem
    ldrb  w2, [x0]
    cmp   w2, #','
    b.ne  .err_syntax
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]

    adrp  x0, op3
    add   x0, x0, :lo12:op3
    bl    parse_operand
    cmp   x0, #0
    b.lt  .fail

.dispatch_mnem:
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.lt  .err_syntax                  /* trailing junk */

    bl    encode_instruction
    cmp   x0, #0
    b.lt  .fail
    b     .line_lp

/* --- Pass 2: Resolve all forward label fixups --- */
.resolve_fixups:
    mov   x19, #0                      /* fixup index */
.fix_lp:
    adrp  x9, u_n_fixups
    add   x9, x9, :lo12:u_n_fixups
    ldr   w0, [x9]
    cmp   x19, x0
    b.ge  .success
    lsl   x23, x19, #5                 /* x23 = fixup index * 32 */
    adrp  x9, u_fixups
    add   x9, x9, :lo12:u_fixups
    add   x9, x9, x23                  /* x9 = FixupEntry* */

    mov   x0, x9                      /* name ptr = entry itself (inline) */
    bl    find_label
    cmp   x0, #-1
    b.ne  .fix_have_target
    /* reserved `exit` label -> append exit epilogue (svc #0) */
    adrp  x9, u_fixups
    add   x9, x9, :lo12:u_fixups
    add   x9, x9, x23
    mov   x0, x9
    adrp  x1, mn_exit
    add   x1, x1, :lo12:mn_exit
    bl    streq
    cbz   w0, .err_undef_lbl
    adrp  x0, mn_exit
    add   x0, x0, :lo12:mn_exit
    bl    add_label
    cmp   x0, #0
    b.lt  .fail
    ldr   w0, =ENC_SVC                 /* append svc #0 epilogue */
    bl    emit_word
    cmp   x0, #0
    b.lt  .fail
    adrp  x0, mn_exit
    add   x0, x0, :lo12:mn_exit
    bl    find_label
.fix_have_target:
    /* x0 = target byte offset; patch word at entry.patch_off */
    adrp  x9, u_fixups
    add   x9, x9, :lo12:u_fixups
    add   x9, x9, x23
    ldr   w1, [x9, #24]                /* patch_off (byte) */
    sub   x2, x0, x1                   /* rel bytes */
    adrp  x9, u_out_ptr
    add   x9, x9, :lo12:u_out_ptr
    ldr   x9, [x9]
    add   x9, x9, x1                   /* x9 = &insn */
    ldr   w3, [x9]
    /* B.cond? (word & 0xFE000000) == 0x54000000 */
    mov   w4, #0xFE000000              /* mask bits [31:25] */
    and   w5, w3, w4
    mov   w6, #0x54000000
    cmp   w5, w6
    b.eq  .patch_cond
    /* B/BL: imm26 = bits 25-0 */
    mov   w4, #0xFC000000              /* mov w4,#0xFC000000 -> movz+movk */
    and   w3, w3, w4                   /* keep bits 31-26 */
    asr   x2, x2, #2
    and   x2, x2, #0x03FFFFFF
    orr   w3, w3, w2
    str   w3, [x9]
    b     .fix_next
.patch_cond:
    mov   w4, #0xFE00001F              /* keep opcode [31:25] + cond [4:0] */
    and   w3, w3, w4
    asr   x2, x2, #2
    and   x2, x2, #0x7FFFF
    lsl   x2, x2, #5
    orr   w3, w3, w2
    str   w3, [x9]
.fix_next:
    add   x19, x19, #1
    b     .fix_lp

.err_undef_lbl:
    adrp  x9, u_fixups
    add   x9, x9, :lo12:u_fixups
    add   x9, x9, x23
    ldr   w0, [x9, #28]                /* saved line_num */
    adrp  x9, g_uasm_err_line
    add   x9, x9, :lo12:g_uasm_err_line
    str   w0, [x9]
    adrp  x0, err_undef_label
    add   x0, x0, :lo12:err_undef_label
    bl    set_err
    mov   x0, #-1
    b     .ret
.err_syntax:
    adrp  x0, err_syntax_msg
    add   x0, x0, :lo12:err_syntax_msg
    bl    set_err
.fail:
    adrp  x9, g_uasm_err_msg
    add   x9, x9, :lo12:g_uasm_err_msg
    ldr   x0, [x9]
    cbnz  x0, .fail_keep_err
    adrp  x0, err_generic_msg
    add   x0, x0, :lo12:err_generic_msg
    bl    set_err
.fail_keep_err:
    mov   x0, #-1
    b     .ret

.success:
    adrp  x9, u_out_pos
    add   x9, x9, :lo12:u_out_pos
    ldr   x0, [x9]
    cbz   x0, .err_empty
    /* append 4-byte UDF guard (x86: 2-byte ud2 0F 0B) */
    adrp  x9, u_out_ptr
    add   x9, x9, :lo12:u_out_ptr
    ldr   x9, [x9]
    add   x10, x0, #4
    adrp  x11, u_out_max
    add   x11, x11, :lo12:u_out_max
    ldr   x11, [x11]
    cmp   x10, x11
    b.hi  .ret
    ldr   w12, =ENC_UDF
    str   w12, [x9, x0]
    add   x0, x0, #4                 /* return count includes guard */
    b     .ret
.err_empty:
    adrp  x0, err_empty_msg
    add   x0, x0, :lo12:err_empty_msg
    bl    set_err
    mov   x0, #-1
.ret:
    ldp   x29, x30, [sp], #16
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * uint32 uasm_lookup_line(uint64 code_offset x0) -> w0 = 1-based line or 0
 * ============================================================================ */
uasm_lookup_line:
    adrp  x9, u_n_linemap
    add   x9, x9, :lo12:u_n_linemap
    ldr   w1, [x9]
    cbz   w1, .ul_not_found
    lsr   x0, x0, #2                   /* byte offset -> word offset */
    adrp  x9, u_linemap
    add   x9, x9, :lo12:u_linemap
    mov   w2, #0                       /* best line */
    mov   w3, #0
.ul_lp:
    cmp   w3, w1
    b.ge  .ul_done
    ldr   w4, [x9, w3, uxtw #2]
    uxtw  x5, w4
    lsr   x5, x5, #16                  /* offset half? NO — layout below */
    /* entry word: [15:0]=word-offset, [31:16]=line */
    ldr   w4, [x9, w3, uxtw #2]
    and   w6, w4, #0xFFFF              /* insn word offset */
    lsr   w7, w4, #16                  /* line */
    cmp   x6, x0
    b.hi  .ul_done
    mov   w2, w7
    add   w3, w3, #1
    b     .ul_lp
.ul_done:
    mov   w0, w2
    ret
.ul_not_found:
    mov   w0, #0
    ret

/* ============================================================================
 * set_err: x0 = err cstr -> globals, returns -1
 * ============================================================================ */
set_err:
    adrp  x9, g_uasm_err_msg
    add   x9, x9, :lo12:g_uasm_err_msg
    str   x0, [x9]
    adrp  x9, u_line_num
    add   x9, x9, :lo12:u_line_num
    ldr   w0, [x9]
    adrp  x9, g_uasm_err_line
    add   x9, x9, :lo12:g_uasm_err_line
    str   w0, [x9]
    mov   x0, #-1
    ret

/* ============================================================================
 * emit_word: w0 = instruction word -> append 4 bytes; 0 ok / <0 err
 * ============================================================================ */
emit_word:
    adrp  x9, u_out_pos
    add   x9, x9, :lo12:u_out_pos
    ldr   x1, [x9]
    add   x2, x1, #4
    adrp  x8, u_out_max
    add   x8, x8, :lo12:u_out_max
    ldr   x8, [x8]
    cmp   x2, x8
    b.hi  .ew_ovf
    adrp  x8, u_out_ptr
    add   x8, x8, :lo12:u_out_ptr
    ldr   x10, [x8]
    str   w0, [x10, x1]
    str   x2, [x9]                     /* u_out_pos = new pos */
    mov   w0, #0
    ret
.ew_ovf:
    adrp  x0, err_buf_ovf
    add   x0, x0, :lo12:err_buf_ovf
    b     set_err

/* ============================================================================
 * mov_imm_rt: x0 = dest reg (0..31), w1 = w-flag (1 => 32-bit),
 *             x2 = immediate value.  Emits MOVZ/MOVK chain (MOVN for
 *             all-ones, MOVZ#0 for zero).  Clobbers x0-x15.
 * ============================================================================ */
/* emit_word clobbers x0/x1/x2/x8/x9/x10 — loop state lives in
 * x11 (imm), x12 (wflag, after the mask check), x13 (rd), x14 (hw),
 * x15 (first-flag).  x16/x17 may BE rd (callers pass them), so they
 * are never used as internal state. */
mov_imm_rt:
    stp   x29, x30, [sp, #-16]!
    mov   w9, w1                      /* wflag (pre-emit only) */
    mov   x13, x0                     /* rd */
    mov   x11, x2                     /* imm */
    cbnz  w9, .mir_m32
    mov   x12, #-1                    /* 64-bit mask */
    b     .mir_mask
.mir_m32:
    mov   x12, #0xFFFFFFFF
    movk  x12, #0xFFFF, lsl #16
.mir_mask:
    and   x11, x11, x12
    cbnz  x11, .mir_nz
    mov   w0, w9                      /* imm == 0 -> MOVZ rd, #0 */
    mov   x1, #0
    mov   x2, #0
    mov   x3, x13
    bl    emit_movz
    b     .mir_ret
.mir_nz:
    cmp   x11, x12                    /* all-ones? (mask still needed) */
    b.ne  .mir_loop
    mov   w0, w9                      /* all-ones -> MOVN rd, #0 */
    mov   x1, #0
    mov   x2, #0
    mov   x3, x13
    bl    emit_movn
    b     .mir_ret
.mir_loop:
    mov   w12, w9                     /* wflag (mask no longer needed) */
    mov   w14, #0                     /* hw */
    mov   x15, #1                     /* first-flag */
.mir_hw:
    cmp   w14, #4
    b.ge  .mir_ret
    lsl   x0, x14, #4
    lsr   x0, x11, x0
    and   x0, x0, #0xFFFF
    cbz   x0, .mir_hnext
    /* emit_movz/movk args: w0=wflag, x1=chunk, x2=hw, x3=rd */
    mov   x1, x0                      /* chunk */
    mov   x2, x14                     /* hw */
    mov   x3, x13                     /* rd */
    mov   w0, w12                     /* wflag */
    cbnz  x15, .mir_first
    bl    emit_movk
    b     .mir_hnext2
.mir_first:
    mov   x15, #0
    bl    emit_movz
.mir_hnext2:
.mir_hnext:
    add   w14, w14, #1
    b     .mir_hw
.mir_ret:
    ldp   x29, x30, [sp], #16
    ret

/* emit_movz: w0 = wflag, x1 = chunk(16b), x2 = hw, x3 = rd -> emit_word */
emit_movz:
    stp   x29, x30, [sp, #-16]!
    cbnz  w0, .emz32
    ldr   w0, =MOVZ64
    b     .emz_c
.emz32:
    ldr   w0, =MOVZ32
.emz_c:
    lsl   x4, x2, #21
    orr w0, w0, w4
    lsl   x4, x1, #5
    orr w0, w0, w4
    orr w0, w0, w3
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* emit_movk: w0 = wflag, x1 = chunk, x2 = hw, x3 = rd -> emit_word */
emit_movk:
    stp   x29, x30, [sp, #-16]!
    cbnz  w0, .emk32
    ldr   w0, =MOVK64
    b     .emk_c
.emk32:
    ldr   w0, =MOVK32
.emk_c:
    lsl   x4, x2, #21
    orr w0, w0, w4
    lsl   x4, x1, #5
    orr w0, w0, w4
    orr w0, w0, w3
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* emit_movn: w0 = wflag, x1 = imm16 (0), x3 = rd -> emit_word */
emit_movn:
    stp   x29, x30, [sp, #-16]!
    cbnz  w0, .emn32
    ldr   w0, =MOVN64
    b     .emn_c
.emn32:
    ldr   w0, =MOVN32
.emn_c:
    lsl   x4, x1, #5
    orr w0, w0, w4
    orr w0, w0, w3
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* ============================================================================
 * skip_ws
 * ============================================================================ */
skip_ws:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
.sw_lp:
    cmp   x0, x1
    b.ge  .sw_done
    ldrb  w2, [x0]
    cmp   w2, #' '
    b.eq  .sw_adv
    cmp   w2, #9
    b.eq  .sw_adv
    b     .sw_done
.sw_adv:
    add   x0, x0, #1
    b     .sw_lp
.sw_done:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    str   x0, [x9]
    ret

/* ============================================================================
 * is_ident_char: w0 = char -> w0 = 1 if [A-Za-z0-9_.]
 * ============================================================================ */
is_ident_char:
    cmp   w0, #'a'
    b.lt  .ic_chk_up
    cmp   w0, #'z'
    b.ls  .ic_yes
.ic_chk_up:
    cmp   w0, #'A'
    b.lt  .ic_chk_dig
    cmp   w0, #'Z'
    b.ls  .ic_yes
.ic_chk_dig:
    cmp   w0, #'0'
    b.lt  .ic_chk_sym
    cmp   w0, #'9'
    b.ls  .ic_yes
.ic_chk_sym:
    cmp   w0, #'_'
    b.eq  .ic_yes
    cmp   w0, #'.'
    b.eq  .ic_yes
    mov   w0, #0
    ret
.ic_yes:
    mov   w0, #1
    ret

/* ============================================================================
 * read_ident: x0 = dst, w1 = max_len -> w0 = len (lowercased); u_cur adv.
 * ============================================================================ */
read_ident:
    stp   x19, x20, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0                      /* dst */
    sub   w20, w1, #1                  /* leave NUL room */
    mov   w9, #0                       /* count */
    adrp  x10, u_cur
    add   x10, x10, :lo12:u_cur
    ldr   x8, [x10]                    /* cursor */
    adrp  x10, u_eol
    add   x10, x10, :lo12:u_eol
    ldr   x7, [x10]                    /* eol */
.ri_lp:
    cmp   x8, x7
    b.ge  .ri_done
    ldrb  w0, [x8]
    /* first char cannot be digit */
    cbnz  w9, .ri_chk_any
    cmp   w0, #'0'
    b.lt  .ri_chk_any
    cmp   w0, #'9'
    b.ls  .ri_done
.ri_chk_any:
    mov   w10, w0
    bl    is_ident_char
    cbz   w0, .ri_done
    /* lowercase A..Z */
    cmp   w10, #'A'
    b.lt  .ri_store
    cmp   w10, #'Z'
    b.gt  .ri_store
    add   w10, w10, #32
.ri_store:
    cmp   w9, w20
    b.ge  .ri_skip
    strb  w10, [x19, x9]
    add   w9, w9, #1
.ri_skip:
    add   x8, x8, #1
    b     .ri_lp
.ri_done:
    mov   w10, #0
    strb  w10, [x19, x9]
    adrp  x10, u_cur
    add   x10, x10, :lo12:u_cur
    str   x8, [x10]
    mov   w0, w9
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * streq: x0 = a, x1 = b -> w0 = 1 if equal
 * ============================================================================ */
streq:
.sq_lp:
    ldrb  w2, [x0]
    ldrb  w3, [x1]
    cmp   w2, w3
    b.ne  .sq_no
    cbz   w2, .sq_yes
    add   x0, x0, #1
    add   x1, x1, #1
    b     .sq_lp
.sq_yes:
    mov   w0, #1
    ret
.sq_no:
    mov   w0, #0
    ret

/* ============================================================================
 * add_label: x0 = name -> current u_out_pos; 0 ok, <0 err
 * ============================================================================ */
add_label:
    stp   x19, x20, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0
    bl    find_label
    cmp   x0, #-1
    b.ne  .al_dup_lbl
    adrp  x9, g_uasm_n_labels
    add   x9, x9, :lo12:g_uasm_n_labels
    ldr   w20, [x9]
    cmp   w20, #MAX_LABELS
    b.ge  .al_full
    lsl   x0, x20, #5
    adrp  x9, u_labels
    add   x9, x9, :lo12:u_labels
    add   x9, x9, x0
    mov   w0, #0
.al_cpy:
    cmp   w0, #23
    b.ge  .al_cpy_end
    ldrb  w1, [x19, x0]
    strb  w1, [x9, x0]
    cbz   w1, .al_cpy_done
    add   w0, w0, #1
    b     .al_cpy
.al_cpy_end:
    mov   w1, #0
    strb  w1, [x9, #23]
.al_cpy_done:
    adrp  x10, u_out_pos
    add   x10, x10, :lo12:u_out_pos
    ldr   x11, [x10]
    str   x11, [x9, #24]
    add   w20, w20, #1
    adrp  x10, g_uasm_n_labels
    add   x10, x10, :lo12:g_uasm_n_labels
    str   w20, [x10]
    mov   w0, #0
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.al_dup_lbl:
    adrp  x0, err_dup_lbl
    add   x0, x0, :lo12:err_dup_lbl
    bl    set_err
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.al_full:
    adrp  x0, err_too_many_lbl
    add   x0, x0, :lo12:err_too_many_lbl
    bl    set_err
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * find_label: x0 = name -> x0 = offset or -1
 * ============================================================================ */
find_label:
    stp   x19, x20, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0
    mov   w20, #0
.fl_lp:
    adrp  x9, g_uasm_n_labels
    add   x9, x9, :lo12:g_uasm_n_labels
    ldr   w0, [x9]
    cmp   w20, w0
    b.ge  .fl_not_found
    lsl w0, w20, #5
    adrp  x9, u_labels
    add   x9, x9, :lo12:u_labels
    add   x9, x9, x0
    mov   x0, x19
    mov   x1, x9
    bl    streq
    cbnz  w0, .fl_found
    add   w20, w20, #1
    b     .fl_lp
.fl_found:
    ldr   x0, [x9, #24]
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.fl_not_found:
    mov   x0, #-1
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * lookup_reg: x0 = tok, x1 = out_size ptr -> w0 = reg 0..15 or -1
 * ============================================================================ */
lookup_reg:
    stp   x19, x20, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0
    mov   x20, x1
    adrp  x9, reg_table
    add   x9, x9, :lo12:reg_table
.lr_lp:
    ldrb  w0, [x9]
    cbz   w0, .lr_not_found
    mov   x0, x19
    mov   x1, x9
    bl    streq
    cbnz  w0, .lr_found
    add   x9, x9, #8
    b     .lr_lp
.lr_found:
    ldrb  w0, [x9, #6]
    ldrb  w1, [x9, #7]
    strb  w1, [x20]
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.lr_not_found:
    mov   w0, #-1
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * parse_int: x0 = out ptr (int64) -> w0 = 1 ok / 0 fail
 * ============================================================================ */
parse_int:
    stp   x19, x20, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x20, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x9, [x9]
    cmp   x20, x9
    b.ge  .pi_fail

    mov   w10, #0                      /* neg flag */
    ldrb  w0, [x20]
    cmp   w0, #'-'
    b.eq  .pi_neg
    cmp   w0, #'+'
    b.eq  .pi_pos
    cmp   w0, #'\''
    b.eq  .pi_char
    b     .pi_chk_prefix
.pi_neg:
    mov   w10, #1
.pi_pos:
    add   x20, x20, #1
    cmp   x20, x9
    b.ge  .pi_fail
    ldrb  w0, [x20]

.pi_chk_prefix:
    cmp   w0, #'0'
    b.lt  .pi_fail
    cmp   w0, #'9'
    b.gt  .pi_fail
    cmp   w0, #'0'
    b.ne  .pi_dec
    add   x0, x20, #1
    cmp   x0, x9
    b.ge  .pi_dec
    ldrb  w1, [x0]
    cmp   w1, #'x'
    b.eq  .pi_hex
    cmp   w1, #'X'
    b.eq  .pi_hex

.pi_dec:
    mov   x11, #0
    mov   w12, #10
.pi_dec_lp:
    cmp   x20, x9
    b.ge  .pi_finish
    ldrb  w0, [x20]
    cmp   w0, #'0'
    b.lt  .pi_finish
    cmp   w0, #'9'
    b.gt  .pi_finish
    madd  x11, x11, x12, xzr           /* val *= 10 */
    sub   w0, w0, #'0'
    add   x11, x11, x0
    add   x20, x20, #1
    b     .pi_dec_lp

.pi_hex:
    add   x20, x20, #2
    cmp   x20, x9
    b.ge  .pi_fail
    mov   x11, #0
    mov   w12, #0                      /* digit count */
.pi_hex_lp:
    cmp   x20, x9
    b.ge  .pi_hex_done
    ldrb  w0, [x20]
    cmp   w0, #'0'
    b.lt  .pi_hex_done
    cmp   w0, #'9'
    b.ls  .pi_h_dig
    cmp   w0, #'a'
    b.lt  .pi_h_up
    cmp   w0, #'f'
    b.ls  .pi_h_lo
    b     .pi_hex_done
.pi_h_up:
    cmp   w0, #'A'
    b.lt  .pi_hex_done
    cmp   w0, #'F'
    b.gt  .pi_hex_done
    sub   w0, w0, #'A' - 10
    b     .pi_h_add
.pi_h_lo:
    sub   w0, w0, #'a' - 10
    b     .pi_h_add
.pi_h_dig:
    sub   w0, w0, #'0'
.pi_h_add:
    lsl   x11, x11, #4
    orr w11, w11, w0
    add   w12, w12, #1
    add   x20, x20, #1
    b     .pi_hex_lp
.pi_hex_done:
    cbz   w12, .pi_fail
    b     .pi_finish

.pi_char:
    add   x0, x20, #2
    cmp   x0, x9
    b.ge  .pi_fail
    ldrb  w1, [x20, #2]
    cmp   w1, #'\''
    b.ne  .pi_fail
    ldrb  w11, [x20, #1]
    add   x20, x20, #3

.pi_finish:
    cbz   w10, .pi_pos_val
    neg   x11, x11
.pi_pos_val:
    str   x11, [x19]
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    str   x20, [x9]
    mov   w0, #1
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.pi_fail:
    mov   w0, #0
    ldp   x29, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * clear_op / parse_operand
 * ============================================================================ */
clear_op:
    str   xzr, [x0, #0]
    str   xzr, [x0, #8]
    str   xzr, [x0, #16]
    str   xzr, [x0, #24]
    mov   w1, #-1
    strb  w1, [x0, #O_REG]
    strb  w1, [x0, #O_INDEX]
    mov   w1, #1
    strb  w1, [x0, #O_SCALE]
    ret

parse_operand:
    stp   x19, x21, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!
    mov   x19, x0                      /* Op* */
    bl    clear_op
    bl    skip_ws

    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_err

    ldrb  w2, [x0]
    cmp   w2, #'['
    b.eq  .po_parse_mem

    cmp   w2, #'-'
    b.eq  .po_try_imm
    cmp   w2, #'+'
    b.eq  .po_try_imm
    cmp   w2, #'\''
    b.eq  .po_try_imm
    cmp   w2, #'0'
    b.lt  .po_try_ident
    cmp   w2, #'9'
    b.ls  .po_try_imm

.po_try_ident:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x21, [x9]                    /* save start for OP_LBL */
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w1, #24
    bl    read_ident
    cmp   w0, #0
    b.le  .po_err
    /* x20 = token len — but x20 not saved here; keep in w20 (callee-saved,
     * we saved x19/x21 only).  Use a stack slot instead: store len at
     * [sp, #... ] — simpler: recompute below via strlen for OP_LBL only. */

    /* size qualifiers */
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, kw_byte
    add   x1, x1, :lo12:kw_byte
    bl    streq
    cbnz  w0, .po_sz_8
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, kw_word
    add   x1, x1, :lo12:kw_word
    bl    streq
    cbnz  w0, .po_sz_16
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, kw_dword
    add   x1, x1, :lo12:kw_dword
    bl    streq
    cbnz  w0, .po_sz_32
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, kw_qword
    add   x1, x1, :lo12:kw_qword
    bl    streq
    cbnz  w0, .po_sz_64

    /* register? */
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    add   x1, x19, #O_SIZE
    bl    lookup_reg
    cmp   w0, #-1
    b.ne  .po_is_reg

    /* label reference */
    mov   w1, #OP_LBL
    strb  w1, [x19, #O_KIND]
    str   x21, [x19, #O_LBL_PTR]
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w1, #0
.po_lbl_len:
    ldrb  w2, [x0, x1]
    cbz   w2, .po_lbl_len_done
    add   w1, w1, #1
    b     .po_lbl_len
.po_lbl_len_done:
    str   x1, [x19, #O_LBL_LEN]
    mov   w0, #0
    b     .po_ret

.po_is_reg:
    mov   w1, #OP_REG
    strb  w1, [x19, #O_KIND]
    strb  w0, [x19, #O_REG]
    mov   w0, #0
    b     .po_ret

.po_try_imm:
    add   x0, x19, #O_IMM
    bl    parse_int
    cbz   w0, .po_err
    mov   w1, #OP_IMM
    strb  w1, [x19, #O_KIND]
    mov   w0, #0
    b     .po_ret

.po_sz_8:
    mov   w1, #8
    strb  w1, [x19, #O_SIZE]
    b     .po_expect_mem
.po_sz_16:
    mov   w1, #16
    strb  w1, [x19, #O_SIZE]
    b     .po_expect_mem
.po_sz_32:
    mov   w1, #32
    strb  w1, [x19, #O_SIZE]
    b     .po_expect_mem
.po_sz_64:
    mov   w1, #64
    strb  w1, [x19, #O_SIZE]
.po_expect_mem:
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_err
    ldrb  w2, [x0]
    cmp   w2, #'['
    b.eq  .po_parse_mem
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w1, #24
    bl    read_ident
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, kw_ptr
    add   x1, x1, :lo12:kw_ptr
    bl    streq
    cbz   w0, .po_err
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_err
    ldrb  w2, [x0]
    cmp   w2, #'['
    b.ne  .po_err

.po_parse_mem:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]
    mov   w1, #OP_MEM
    strb  w1, [x19, #O_KIND]
    mov   w1, #-1
    strb  w1, [x19, #O_REG]
    strb  w1, [x19, #O_INDEX]
    mov   w1, #1
    strb  w1, [x19, #O_SCALE]
    str   xzr, [x19, #O_IMM]

    mov   w21, #1                      /* x21 = sign (+1/-1) */
.po_mem_term:
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_err
    ldrb  w2, [x0]
    cmp   w2, #']'
    b.eq  .po_mem_done

    cmp   w2, #'0'
    b.lt  .po_mem_ident
    cmp   w2, #'9'
    b.gt  .po_mem_ident
    adrp  x0, tmp_int
    add   x0, x0, :lo12:tmp_int
    bl    parse_int
    cbz   w0, .po_err
    adrp  x9, tmp_int
    add   x9, x9, :lo12:tmp_int
    ldr   x0, [x9]
    cmp   w21, #0
    b.ge  .po_disp_add
    neg   x0, x0
.po_disp_add:
    ldr   x1, [x19, #O_IMM]
    add   x1, x1, x0
    str   x1, [x19, #O_IMM]
    b     .po_mem_next

.po_mem_ident:
    cmp   w21, #0
    b.lt  .po_err
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w1, #24
    bl    read_ident
    cmp   w0, #0
    b.le  .po_err
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    adrp  x1, tmp_sz
    add   x1, x1, :lo12:tmp_sz
    bl    lookup_reg
    cmp   w0, #-1
    b.eq  .po_err
    /* w0 = reg num — stash in x20 (saved below at .po_ret? NO).  Keep in
     * tmp_sz's neighbor?  Use a dedicated bss slot: mem_reg */
    adrp  x9, mem_reg
    add   x9, x9, :lo12:mem_reg
    strb  w0, [x9]

    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_no_scale
    ldrb  w2, [x0]
    cmp   w2, #'*'
    b.ne  .po_no_scale
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]
    adrp  x0, tmp_int
    add   x0, x0, :lo12:tmp_int
    bl    parse_int
    cbz   w0, .po_err
    adrp  x9, tmp_int
    add   x9, x9, :lo12:tmp_int
    ldr   x0, [x9]
    cmp   x0, #1
    b.eq  .po_sc_ok
    cmp   x0, #2
    b.eq  .po_sc_ok
    cmp   x0, #4
    b.eq  .po_sc_ok
    cmp   x0, #8
    b.ne  .po_err
.po_sc_ok:
    ldrsb w1, [x19, #O_INDEX]
    cmp   w1, #-1
    b.ne  .po_err
    adrp  x9, mem_reg
    add   x9, x9, :lo12:mem_reg
    ldrb  w0, [x9]
    cmp   w0, #4                       /* rsp cannot be index */
    b.eq  .po_err
    strb  w0, [x19, #O_INDEX]
    adrp  x9, tmp_int
    add   x9, x9, :lo12:tmp_int
    ldr   x0, [x9]
    strb  w0, [x19, #O_SCALE]
    b     .po_mem_next

.po_no_scale:
    ldrsb w1, [x19, #O_REG]
    cmp   w1, #-1
    b.ne  .po_as_index
    adrp  x9, mem_reg
    add   x9, x9, :lo12:mem_reg
    ldrb  w0, [x9]
    strb  w0, [x19, #O_REG]
    b     .po_mem_next
.po_as_index:
    ldrsb w1, [x19, #O_INDEX]
    cmp   w1, #-1
    b.ne  .po_err
    adrp  x9, mem_reg
    add   x9, x9, :lo12:mem_reg
    ldrb  w0, [x9]
    cmp   w0, #4
    b.eq  .po_err
    strb  w0, [x19, #O_INDEX]
    mov   w1, #1
    strb  w1, [x19, #O_SCALE]

.po_mem_next:
    bl    skip_ws
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    adrp  x9, u_eol
    add   x9, x9, :lo12:u_eol
    ldr   x1, [x9]
    cmp   x0, x1
    b.ge  .po_err
    ldrb  w2, [x0]
    cmp   w2, #']'
    b.eq  .po_mem_done
    cmp   w2, #'+'
    b.eq  .po_mem_plus
    cmp   w2, #'-'
    b.eq  .po_mem_minus
    b     .po_err
.po_mem_plus:
    mov   w21, #1
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]
    b     .po_mem_term
.po_mem_minus:
    mov   w21, #-1
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]
    b     .po_mem_term

.po_mem_done:
    adrp  x9, u_cur
    add   x9, x9, :lo12:u_cur
    ldr   x0, [x9]
    add   x0, x0, #1
    str   x0, [x9]
    mov   w0, #0
    b     .po_ret

.po_err:
    adrp  x0, err_operand_msg
    add   x0, x0, :lo12:err_operand_msg
    bl    set_err
.po_ret:
    ldp   x29, x30, [sp], #16
    ldp   x19, x21, [sp], #16
    ret

/* ============================================================================
 * mem_ldst — emit load/store for a memory operand.
 *   x0 = operand slot (0=op1, 1=op2), w1 = width (8/16/32/64),
 *   w2 = dest/src reg (0..31), w3 = store flag (0=load, 1=store).
 *   Non-negative disp -> unsigned scaled imm12; negative -> LDUR/STUR
 *   unscaled imm9; indexed [base+idx*scale(+disp)] -> scratch x16 offset
 *   + register-offset form.  Clobbers x0-x15 (x16/x17 scratch).
 * ============================================================================ */
mem_ldst:
    stp   x29, x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!        /* encoder state: Op*, width/writeback */
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!        /* a64op / sex */
    /* select op pointer */
    cbz   x0, .ml_op1
    adrp  x8, op2
    add   x8, x8, :lo12:op2
    b     .ml_have_op
.ml_op1:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
.ml_have_op:
    mov   x19, x8                     /* Op* (x19/x20 free during encode) */
    mov   w20, w1                     /* width */
    mov   w21, w2                     /* reg */
    mov   w22, w3                     /* store */
    adrp  x9, u_mem_sex               /* sex flag (movsxd only; consume) */
    add   x9, x9, :lo12:u_mem_sex
    ldrb  w23, [x9]
    strb  wzr, [x9]

    ldrsb w0, [x19, #O_REG]           /* base (-1 = none) */
    ldrsb w1, [x19, #O_INDEX]         /* index (-1 = none) */
    ldrsb w2, [x19, #O_SCALE]
    ldr   x3, [x19, #O_IMM]           /* disp */

    cmp   w1, #-1                     /* -1 = no index (0 is a valid index!) */
    b.ne  .ml_indexed

    /* ---- simple base + disp ---- */
    cmp   w0, #-1
    b.ne  .ml_have_base
    mov   w0, #31                     /* no base -> XZR */
.ml_have_base:
    mov   w4, w0                      /* base reg */
    cmp   x3, #0
    b.lt  .ml_neg
    /* scale by width: 8->1, 16->2, 32->4, 64->8 */
    mov   w5, #1
    cmp   w20, #64
    b.eq  .ml_sc8
    cmp   w20, #32
    b.eq  .ml_sc4
    cmp   w20, #16
    b.eq  .ml_sc2
    b     .ml_sc_done
.ml_sc8: mov w5, #8
    b     .ml_sc_done
.ml_sc4: mov w5, #4
    b     .ml_sc_done
.ml_sc2: mov w5, #2
.ml_sc_done:
    udiv  x6, x3, x5
    cmp   x6, #4095
    b.hi  .ml_big_pos              /* large positive disp -> register-offset */
    bl    .ml_ldst_base               /* w0 = base word (w20 width, w22 store) */
    lsl   x6, x6, #10
    orr   w0, w0, w6
    lsl   w6, w4, #5
    orr   w0, w0, w6
    orr   w0, w0, w21
    bl    .ml_emit
    b     .ml_ret

.ml_neg:
    cmp   x3, #-256
    b.lt  .ml_ovf_err
    cmp   x3, #255
    b.gt  .ml_ovf_err
    bl    .ml_ldur_base               /* w0 = LDUR/STUR base */
    and   x6, x3, #0x1FF
    lsl   x6, x6, #12
    orr   w0, w0, w6
    lsl   w6, w4, #5
    orr   w0, w0, w6
    orr   w0, w0, w21
    bl    .ml_emit
    b     .ml_ret

.ml_indexed:
    /* mov x16, xINDEX  (orr x16, xzr, xN) */
    ldr   w0, =ORR_SH64
    lsl   w6, w1, #16
    orr   w0, w0, w6
    mov   w6, #31
    lsl   w6, w6, #5
    orr   w0, w0, w6
    orr   w0, w0, #16
    bl    emit_word
    /* emit_word clobbered w2 (it clobbers x0/x1/x2/x8-x12) — reload the
     * scale from the operand struct, mirroring the disp reload at
     * .ml_disp_check.  Without this the scale check below reads a
     * clobbered w2 and [base+idx*4] stores/loads silently lose the x4
     * scale (snake ring-buffer corruption -> wild tile addresses). */
    ldrsb w2, [x19, #O_SCALE]
    /* if scale != 1: lsl x16, x16, #log2(scale) */
    cmp   w2, #1
    b.eq  .ml_disp_check
    mov   w6, #1
    cmp   w2, #8
    b.eq  .ml_sh3
    cmp   w2, #4
    b.eq  .ml_sh2
    b     .ml_do_sh                 /* scale==2: w6=1 set above -> lsl #1
                                     * (was b .ml_disp_check, silently
                                     * dropping the *2 scale) */
.ml_sh3: mov w6, #3
    b     .ml_do_sh
.ml_sh2: mov w6, #2
.ml_do_sh:
    /* lsl x16,x16,#n = UBFM64 immr=(64-n)&0x3F, imms=63-n, Rn=Rt=16 */
    mov   w7, #64
    sub   w7, w7, w6
    and   w7, w7, #0x3F
    mov   w8, #63
    sub   w8, w8, w6
    ldr   w0, =UBFM64
    lsl w9, w7, #16
    orr   w0, w0, w9
    lsl w9, w8, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
.ml_disp_check:
    ldr   x3, [x19, #O_IMM]           /* reload disp (emit clobbered x3) */
    cbz   x3, .ml_idx_emit
    mov   x2, x3
    cmp   x3, #0
    b.ge  .ml_idx_pos
    neg   x2, x3                      /* x2 = |disp| */
.ml_idx_pos:
    cmp   x2, #4095
    b.hi  .ml_idx_big
    cmp   x3, #0
    b.ge  .ml_idx_add_imm
    /* sub x16, x16, #|disp| */
    ldr   w0, =SUBIMM64
    lsl   x9, x2, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .ml_idx_emit
.ml_idx_add_imm:
    /* add x16, x16, #disp */
    ldr   w0, =ADDIMM64
    lsl   x9, x2, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .ml_idx_emit
.ml_idx_big:
    /* mov x17, #|disp| ; add/sub x16, x16, x17 */
    mov   w0, #17
    mov   w1, #0
    bl    mov_imm_rt
    cmp   x3, #0
    b.ge  .ml_idx_add_reg
    ldr   w0, =SUB_SH64
    mov   w9, #17
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .ml_idx_emit
.ml_idx_add_reg:
    /* add x16, x16, x17 */
    ldr   w0, =ADD_SH64
    mov   w9, #17
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
.ml_idx_emit:
    /* [base, x16] register-offset load/store */
    ldrsb w4, [x19, #O_REG]
    cmp   w4, #-1
    b.ne  .ml_idx_base
    mov   w4, #31
.ml_idx_base:
    bl    .ml_ldst_regbase            /* w0 = LDR_R/STR_R base by w20/w22 */
    mov   w9, #16
    lsl   w9, w9, #16                 /* Rm = x16 */
    orr   w0, w0, w9
    lsl   w9, w4, #5
    orr   w0, w0, w9
    orr   w0, w0, w21                 /* Rt */
    bl    emit_word
    b     .ml_ret

.ml_big_pos:
    /* Positive disp too large for scaled imm12 (e.g. falling-sand
     * `mov dword [r15+0x5010], #40`: 0x5010/4 = 5124 > 4095).  Materialize
     * x16 = disp then use the register-offset form [base, x16] via
     * .ml_idx_emit (which hardcodes Rm=x16).  x3 (disp) is still live here
     * — no emit_word ran on this path — and mov_imm_rt preserves x19/x21
     * (the .ml_idx_big path already depends on that). */
    mov   w0, #16
    mov   w1, #0                     /* 64-bit */
    mov   x2, x3                     /* imm = disp */
    bl    mov_imm_rt                 /* x16 = disp */
    b     .ml_idx_emit

.ml_ovf_err:
    adrp  x0, err_operand_msg
    add   x0, x0, :lo12:err_operand_msg
    bl    set_err
    mov   x0, #-1
    b     .ml_ret

.ml_ret:
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ldp   x29, x30, [sp], #16
    ret

.ml_emit:
    /* final load/store word: apply sex flag, tail-call emit_word */
    cbnz  w23, .ml_emit_sex
.ml_emit_go:
    b     emit_word
.ml_emit_sex:
    add   w0, w0, #0x00400000         /* LDR/LDUR -> LDRSW/LDURSW: carry bit22->23 */
    b     .ml_emit_go

/* .ml_ldst_base: w20 = width, w22 = store -> w0 = LDR/STR unsigned base */
.ml_ldst_base:
    /* width code: 8->0, 16->1, 32->2, 64->3 ; idx = code*2 + store */
    mov   w9, #0
    cmp   w20, #64
    b.eq  .mlb_c3
    cmp   w20, #32
    b.eq  .mlb_c2
    cmp   w20, #16
    b.eq  .mlb_c1
    b     .mlb_idx
.mlb_c3: mov w9, #3
    b     .mlb_idx
.mlb_c2: mov w9, #2
    b     .mlb_idx
.mlb_c1: mov w9, #1
.mlb_idx:
    lsl   w9, w9, #1
    orr   w9, w9, w22
    lsl   w9, w9, #2
    adrp  x8, ldst_bases
    add   x8, x8, :lo12:ldst_bases
    ldr   w0, [x8, x9]
    ret

/* .ml_ldur_base: w20 = width, w22 = store -> w0 = LDUR/STUR base */
.ml_ldur_base:
    mov   w9, #0
    cmp   w20, #64
    b.eq  .mlu_c3
    cmp   w20, #32
    b.eq  .mlu_c2
    cmp   w20, #16
    b.eq  .mlu_c1
    b     .mlu_idx
.mlu_c3: mov w9, #3
    b     .mlu_idx
.mlu_c2: mov w9, #2
    b     .mlu_idx
.mlu_c1: mov w9, #1
.mlu_idx:
    lsl   w9, w9, #1
    orr   w9, w9, w22
    lsl   w9, w9, #2
    adrp  x8, ldur_bases
    add   x8, x8, :lo12:ldur_bases
    ldr   w0, [x8, x9]
    ret

/* .ml_ldst_regbase: w20 = width, w22 = store -> w0 = register-offset base */
.ml_ldst_regbase:
    mov   w9, #0
    cmp   w20, #64
    b.eq  .mlr_c3
    cmp   w20, #32
    b.eq  .mlr_c2
    cmp   w20, #16
    b.eq  .mlr_c1
    b     .mlr_idx
.mlr_c3: mov w9, #3
    b     .mlr_idx
.mlr_c2: mov w9, #2
    b     .mlr_idx
.mlr_c1: mov w9, #1
.mlr_idx:
    lsl   w9, w9, #1
    orr   w9, w9, w22
    lsl   w9, w9, #2
    adrp  x8, ldr_r_bases
    add   x8, x8, :lo12:ldr_r_bases
    ldr   w0, [x8, x9]
    ret

/* ============================================================================
 * encode_instruction
 * ============================================================================ */
encode_instruction:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    stp   x25, x26, [sp, #-16]!
    stp   x27, x28, [sp, #-16]!
    stp   x29, x30, [sp, #-16]!

    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_mov
    add   x1, x1, :lo12:mn_mov
    bl    streq
    cbnz  w0, .enc_mov
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_movzx
    add   x1, x1, :lo12:mn_movzx
    bl    streq
    cbnz  w0, .enc_movzx
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_movsxd
    add   x1, x1, :lo12:mn_movsxd
    bl    streq
    cbnz  w0, .enc_movsxd
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_lea
    add   x1, x1, :lo12:mn_lea
    bl    streq
    cbnz  w0, .enc_lea
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_push
    add   x1, x1, :lo12:mn_push
    bl    streq
    cbnz  w0, .enc_push
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_pop
    add   x1, x1, :lo12:mn_pop
    bl    streq
    cbnz  w0, .enc_pop
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_add
    add   x1, x1, :lo12:mn_add
    bl    streq
    cbnz  w0, .enc_alu_add
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_or
    add   x1, x1, :lo12:mn_or
    bl    streq
    cbnz  w0, .enc_alu_or
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_and
    add   x1, x1, :lo12:mn_and
    bl    streq
    cbnz  w0, .enc_alu_and
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_sub
    add   x1, x1, :lo12:mn_sub
    bl    streq
    cbnz  w0, .enc_alu_sub
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_xor
    add   x1, x1, :lo12:mn_xor
    bl    streq
    cbnz  w0, .enc_alu_xor
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_cmp
    add   x1, x1, :lo12:mn_cmp
    bl    streq
    cbnz  w0, .enc_alu_cmp
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_test
    add   x1, x1, :lo12:mn_test
    bl    streq
    cbnz  w0, .enc_test
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_imul
    add   x1, x1, :lo12:mn_imul
    bl    streq
    cbnz  w0, .enc_imul
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_inc
    add   x1, x1, :lo12:mn_inc
    bl    streq
    cbnz  w0, .enc_inc
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_dec
    add   x1, x1, :lo12:mn_dec
    bl    streq
    cbnz  w0, .enc_dec
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_not
    add   x1, x1, :lo12:mn_not
    bl    streq
    cbnz  w0, .enc_not
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_neg
    add   x1, x1, :lo12:mn_neg
    bl    streq
    cbnz  w0, .enc_neg
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_div
    add   x1, x1, :lo12:mn_div
    bl    streq
    cbnz  w0, .enc_div
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_idiv
    add   x1, x1, :lo12:mn_idiv
    bl    streq
    cbnz  w0, .enc_idiv
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_shl
    add   x1, x1, :lo12:mn_shl
    bl    streq
    cbnz  w0, .enc_shl
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_shr
    add   x1, x1, :lo12:mn_shr
    bl    streq
    cbnz  w0, .enc_shr
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_sar
    add   x1, x1, :lo12:mn_sar
    bl    streq
    cbnz  w0, .enc_sar
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jmp
    add   x1, x1, :lo12:mn_jmp
    bl    streq
    cbnz  w0, .enc_jmp
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_call
    add   x1, x1, :lo12:mn_call
    bl    streq
    cbnz  w0, .enc_call
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_je
    add   x1, x1, :lo12:mn_je
    bl    streq
    cbnz  w0, .enc_je
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jz
    add   x1, x1, :lo12:mn_jz
    bl    streq
    cbnz  w0, .enc_je
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jne
    add   x1, x1, :lo12:mn_jne
    bl    streq
    cbnz  w0, .enc_jne
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jnz
    add   x1, x1, :lo12:mn_jnz
    bl    streq
    cbnz  w0, .enc_jne
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jl
    add   x1, x1, :lo12:mn_jl
    bl    streq
    cbnz  w0, .enc_jl
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jle
    add   x1, x1, :lo12:mn_jle
    bl    streq
    cbnz  w0, .enc_jle
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jg
    add   x1, x1, :lo12:mn_jg
    bl    streq
    cbnz  w0, .enc_jg
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jge
    add   x1, x1, :lo12:mn_jge
    bl    streq
    cbnz  w0, .enc_jge
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jb
    add   x1, x1, :lo12:mn_jb
    bl    streq
    cbnz  w0, .enc_jb
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jbe
    add   x1, x1, :lo12:mn_jbe
    bl    streq
    cbnz  w0, .enc_jbe
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_ja
    add   x1, x1, :lo12:mn_ja
    bl    streq
    cbnz  w0, .enc_ja
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jae
    add   x1, x1, :lo12:mn_jae
    bl    streq
    cbnz  w0, .enc_jae
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_js
    add   x1, x1, :lo12:mn_js
    bl    streq
    cbnz  w0, .enc_js
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_jns
    add   x1, x1, :lo12:mn_jns
    bl    streq
    cbnz  w0, .enc_jns
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_ret
    add   x1, x1, :lo12:mn_ret
    bl    streq
    cbnz  w0, .enc_ret
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_nop
    add   x1, x1, :lo12:mn_nop
    bl    streq
    cbnz  w0, .enc_nop
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_pause
    add   x1, x1, :lo12:mn_pause
    bl    streq
    cbnz  w0, .enc_pause
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_cdq
    add   x1, x1, :lo12:mn_cdq
    bl    streq
    cbnz  w0, .enc_cdq
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_cqo
    add   x1, x1, :lo12:mn_cqo
    bl    streq
    cbnz  w0, .enc_cqo
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_ud2
    add   x1, x1, :lo12:mn_ud2
    bl    streq
    cbnz  w0, .enc_ud2
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_int
    add   x1, x1, :lo12:mn_int
    bl    streq
    cbnz  w0, .enc_int
    adrp  x0, tok_mnem
    add   x0, x0, :lo12:tok_mnem
    adrp  x1, mn_exit
    add   x1, x1, :lo12:mn_exit
    bl    streq
    cbnz  w0, .enc_exit

    adrp  x0, err_unknown_mnem
    add   x0, x0, :lo12:err_unknown_mnem
    bl    set_err
    b     .enci_done

.enci_done:
    ldp   x29, x30, [sp], #16
    ldp   x27, x28, [sp], #16
    ldp   x25, x26, [sp], #16
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ============================================================================
 * [ENCODER BODIES]
 * ============================================================================ */

/* --- shared emit helpers --- */

/* alu_shifted: w0 = a64 op (0=and 1=eor 2=sub 3=add 4=orr 5=subs 6=ands),
 *              w1 = rd, w2 = rn, w3 = rm, w4 = wflag (1 => 32-bit).  Emit. */
alu_shifted:
    stp   x29, x30, [sp, #-16]!
    lsl   w5, w0, #1
    add   w5, w5, w4
    lsl   w5, w5, #2
    adrp  x8, alu_bases
    add   x8, x8, :lo12:alu_bases
    ldr   w6, [x8, x5]
    lsl w7, w3, #16
    orr   w6, w6, w7
    lsl w7, w2, #5
    orr   w6, w6, w7
    orr   w6, w6, w1
    mov   w0, w6
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* addsub_imm_emit: w0 = op (0=add 1=sub 2=subs), w1 = rd, w2 = rn,
 *                  x3 = imm (0..4095), w4 = wflag.  Emit. */
addsub_imm_emit:
    stp   x29, x30, [sp, #-16]!
    lsl   w5, w0, #1
    add   w5, w5, w4
    lsl   w5, w5, #2
    adrp  x8, imm_bases
    add   x8, x8, :lo12:imm_bases
    ldr   w6, [x8, x5]
    lsl   x7, x3, #10
    orr   w6, w6, w7
    lsl w7, w2, #5
    orr   w6, w6, w7
    orr   w6, w6, w1
    mov   w0, w6
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* --- MOV --- */
.enc_mov:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w25, [x9, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .mov_r_x
    cmp   w24, #OP_MEM
    b.eq  .mov_m_x
    b     .bad_ops_enc
.mov_r_x:
    cmp   w25, #OP_REG
    b.eq  .mov_r_r
    cmp   w25, #OP_MEM
    b.eq  .mov_r_m
    cmp   w25, #OP_IMM
    b.eq  .mov_r_i
    b     .bad_ops_enc
.mov_r_r:
    /* mov rd, rs  ->  orr rd, xzr, rs */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    ldrb  w4, [x8, #O_SIZE]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w0, #4
    mov   w2, #31
    cmp   w4, #32
    b.ne  .mov_rr_64
    mov   w26, #1
    b     .mov_rr_go
.mov_rr_64:
    mov   w26, #0
.mov_rr_go:
    mov   w4, w26
    bl    alu_shifted
    b     .enci_done
.mov_r_m:
    /* mov rd, [mem]  ->  LDR/LDRB/LDRH (width = op1 size, mem = op2) */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w2, [x8, #O_REG]
    ldrb  w1, [x8, #O_SIZE]
    mov   w0, #1
    mov   w3, #0
    bl    mem_ldst
    b     .enci_done
.mov_r_i:
    /* mov rd, #imm */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w0, [x8, #O_REG]
    ldrb  w4, [x8, #O_SIZE]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]
    mov   w1, #0
    cmp   w4, #32
    b.ne  .mov_ri_64
    mov   w1, #1
.mov_ri_64:
    bl    mov_imm_rt
    b     .enci_done
.mov_m_x:
    cmp   w25, #OP_REG
    b.eq  .mov_m_r
    cmp   w25, #OP_IMM
    b.eq  .mov_m_i
    b     .bad_ops_enc
.mov_m_r:
    /* mov [mem], rs  ->  STR (width = op2 size) */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w2, [x9, #O_REG]
    ldrb  w1, [x9, #O_SIZE]
    mov   w0, #0
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done
.mov_m_i:
    /* mov [mem], #imm  ->  x16 = imm; STR (width = op1 qualifier, dflt 32) */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w4, [x8, #O_SIZE]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]
    mov   w0, #17                     /* x17 = imm (x16 reserved for a
                                       * large-disp offset in mem_ldst) */
    mov   w1, #0
    cmp   w4, #32
    b.ne  .mov_mi_64
    mov   w1, #1
.mov_mi_64:
    bl    mov_imm_rt
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
    cbnz  w1, .mov_mi_w
    mov   w1, #32
.mov_mi_w:
    mov   w0, #0
    mov   w2, #17
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* --- MOVZX --- */
.enc_movzx:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.ne  .bad_ops_enc
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w25, [x9, #O_KIND]
    cmp   w25, #OP_MEM
    b.ne  .movzx_reg
    /* movzx rd, byte/word [mem] -> LDRB/LDRH W-form (zero-extends) */
    ldrsb w2, [x8, #O_REG]
    ldrb  w4, [x9, #O_SIZE]
    cbnz  w4, .movzx_mw
    mov   w4, #8
.movzx_mw:
    mov   w0, #1
    mov   w1, w4
    mov   w3, #0
    bl    mem_ldst
    b     .enci_done
.movzx_reg:
    /* movzx rd, r8/r16: dest32 -> UXTB/UXTH; dest64 -> and via x16 */
    cmp   w25, #OP_REG
    b.ne  .bad_ops_enc
    ldrsb w2, [x8, #O_REG]           /* dest */
    ldrb  w4, [x8, #O_SIZE]          /* dest size */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]           /* src */
    ldrb  w5, [x9, #O_SIZE]          /* src size 8/16 */
    cmp   w4, #32
    b.ne  .movzx_64
    mov   w26, #7
    cmp   w5, #16
    b.ne  .movzx_u
    mov   w26, #15
.movzx_u:
    ldr   w0, =UBFM32
    lsl   x9, x26, #10
    orr   w0, w0, w9
    lsl w9, w3, #5
    orr   w0, w0, w9
    orr   w0, w0, w2
    bl    emit_word
    b     .enci_done
.movzx_64:
    mov   x26, #0xFF
    cmp   w5, #16
    b.ne  .movzx_m
    mov   x26, #0xFFFF
.movzx_m:
    mov   w0, #16
    mov   w1, #0
    mov   x2, x26
    bl    mov_imm_rt
    mov   w0, #0
    mov   w1, w2
    mov   w2, w3
    mov   w3, #16
    mov   w4, #0
    bl    alu_shifted
    b     .enci_done

/* --- MOVSXD --- */
.enc_movsxd:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.ne  .bad_ops_enc
    ldrsb w2, [x8, #O_REG]            /* rd (64-bit) */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w25, [x9, #O_KIND]
    cmp   w25, #OP_REG
    b.eq  .movsxd_r_r
    cmp   w25, #OP_MEM
    b.eq  .movsxd_r_m
    b     .bad_ops_enc
.movsxd_r_m:
    /* LDRSW xt, [mem] — sign-extend 32-bit source to 64-bit */
    adrp  x9, u_mem_sex
    add   x9, x9, :lo12:u_mem_sex
    mov   w10, #1
    strb  w10, [x9]                   /* request LDRSW family */
    mov   w0, #1                      /* mem operand = op2 */
    mov   w1, #32                     /* width 32: scale 4 / imm9 semantics */
    mov   w3, #0                      /* load */
    bl    mem_ldst
    b     .enci_done
.movsxd_r_r:
    ldrsb w3, [x9, #O_REG]
    /* SXTW Xd, Wm = SBFM64 #0,#31 */
    ldr   w0, =SBFM64
    mov   w9, #31
    lsl   x9, x9, #10
    orr   w0, w0, w9
    lsl w9, w3, #5
    orr   w0, w0, w9
    orr   w0, w0, w2
    bl    emit_word
    b     .enci_done

/* --- LEA --- */
.enc_lea:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.ne  .bad_ops_enc
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w25, [x9, #O_KIND]
    cmp   w25, #OP_MEM
    b.ne  .bad_ops_enc
    ldrsb w2, [x8, #O_REG]           /* dest */
    ldrsb w4, [x9, #O_INDEX]         /* index (-1 none) */
    cmp   w4, #-1
    b.ne  .lea_indexed
    /* simple base+disp */
    ldrsb w5, [x9, #O_REG]           /* base (-1 none) */
    ldr   x3, [x9, #O_IMM]
    cmp   w5, #-1
    b.ne  .lea_have_base
    /* lea rd, [disp] -> mov_imm_rt (full 64-bit) */
    mov   w0, w2
    mov   w1, #0
    mov   x2, x3
    bl    mov_imm_rt
    b     .enci_done
.lea_have_base:
    cmp   x3, #0
    b.eq  .lea_mov                   /* lea rd,[rn] = mov rd,rn */
    b.lt  .lea_sub
    cmp   x3, #4095
    b.hi  .lea_big
    /* add rd, rn, #disp */
    mov   w0, #0                      /* sub flag = 0 (add) */
    mov   w1, w2
    mov   w2, w5
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .lea_add_go
    mov   w4, #1
.lea_add_go:
    bl    addsub_imm_emit
    b     .enci_done
.lea_sub:
    neg   x3, x3
    cmp   x3, #4095
    b.hi  .lea_big
    mov   w0, #1
    mov   w1, w2
    mov   w2, w5
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .lea_sub_go
    mov   w4, #1
.lea_sub_go:
    bl    addsub_imm_emit
    b     .enci_done
.lea_mov:
    /* mov rd, rn = orr rd, xzr, rn */
    mov   w0, #4
    mov   w1, w2
    mov   w2, #31
    mov   w3, w5
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .lea_mov_go
    mov   w4, #1
.lea_mov_go:
    bl    alu_shifted
    b     .enci_done
.lea_big:
    /* |disp| too large: x16 = |disp|; add/sub rd, rn, x16 */
    ldr   x3, [x9, #O_IMM]
    cmp   x3, #0
    b.ge  .lea_big_pos
    neg   x3, x3
.lea_big_pos:
    mov   x2, x3
    mov   w0, #16
    mov   w1, #0
    bl    mov_imm_rt
    ldr   x3, [x9, #O_IMM]
    cmp   x3, #0
    b.ge  .lea_big_add
    /* sub rd, rn, x16 */
    mov   w0, #2
    mov   w1, w2
    mov   w2, w5
    mov   w3, #16
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .lea_big_sub
    mov   w4, #1
.lea_big_sub:
    bl    alu_shifted
    b     .enci_done
.lea_big_add:
    mov   w0, #3
    mov   w1, w2
    mov   w2, w5
    mov   w3, #16
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .lea_big_addgo
    mov   w4, #1
.lea_big_addgo:
    bl    alu_shifted
    b     .enci_done
.lea_indexed:
    /* off = index*scale (+disp) -> x16; add rd, base, x16.
     * emit_word clobbers x1/x2/x8/x9/x10/x11/x12: dest -> w24,
     * disp -> x20, op1 size -> w21 before the first emit. */
    ldrsb w5, [x9, #O_REG]           /* base */
    ldrsb w4, [x9, #O_INDEX]         /* index */
    ldrsb w26, [x9, #O_SCALE]        /* scale */
    ldr   x20, [x9, #O_IMM]          /* disp */
    ldrb  w21, [x8, #O_SIZE]         /* op1 size (x8 still valid here) */
    mov   w24, w2                    /* dest copy */
    /* scale==1 && disp==0 && base -> direct add rd, base, index */
    cmp   w26, #1
    b.ne  .lea_idx_gen
    cbnz  x20, .lea_idx_gen
    cmp   w5, #-1
    b.eq  .lea_idx_gen
    mov   w0, #3
    mov   w1, w24
    mov   w2, w5
    mov   w3, w4
    mov   w4, #0
    cmp   w21, #32
    b.ne  .lea_idx_dir
    mov   w4, #1
.lea_idx_dir:
    bl    alu_shifted
    b     .enci_done
.lea_idx_gen:
    /* mov x16, xINDEX */
    ldr   w0, =ORR_SH64
    lsl   w6, w4, #16
    orr   w0, w0, w6
    mov   w6, #31
    lsl   w6, w6, #5
    orr   w0, w0, w6
    orr   w0, w0, #16
    bl    emit_word
    cmp   w26, #1
    b.eq  .lea_idx_disp
    mov   w6, #1
    cmp   w26, #8
    b.eq  .lea_sh3
    cmp   w26, #4
    b.eq  .lea_sh2
    b     .lea_do_sh                /* scale==2: w6=1 set above -> lsl #1 */
.lea_sh3: mov w6, #3
    b     .lea_do_sh
.lea_sh2: mov w6, #2
.lea_do_sh:
    mov   w7, #64
    sub   w7, w7, w6
    and   w7, w7, #0x3F
    mov   w8, #63
    sub   w8, w8, w6
    ldr   w0, =UBFM64
    lsl   w9, w7, #16
    orr   w0, w0, w9
    lsl   w9, w8, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
.lea_idx_disp:
    cbz   x20, .lea_idx_emit
    mov   x11, x20
    cmp   x20, #0
    b.ge  .lea_idx_pos
    neg   x11, x20
.lea_idx_pos:
    cmp   x11, #4095
    b.hi  .lea_idx_big
    cmp   x20, #0
    b.ge  .lea_idx_addi
    ldr   w0, =SUBIMM64
    lsl   x9, x11, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .lea_idx_emit
.lea_idx_addi:
    ldr   w0, =ADDIMM64
    lsl   x9, x11, #10
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .lea_idx_emit
.lea_idx_big:
    /* disp > 4095: x17 = disp; x16 -= / += x17 */
    mov   w0, #17
    mov   w1, #0
    mov   x2, x20
    bl    mov_imm_rt
    cmp   x20, #0
    b.ge  .lea_idx_addr
    ldr   w0, =SUB_SH64
    mov   w9, #17
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
    b     .lea_idx_emit
.lea_idx_addr:
    ldr   w0, =ADD_SH64
    mov   w9, #17
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #16
    lsl   w10, w9, #5
    orr   w10, w10, w9
    orr   w0, w0, w10
    bl    emit_word
.lea_idx_emit:
    /* add rd, base, x16 */
    cmp   w5, #-1
    b.ne  .lea_idx_base
    mov   w5, #31
.lea_idx_base:
    mov   w0, #3
    mov   w1, w24
    mov   w2, w5
    mov   w3, #16
    mov   w4, #0
    cmp   w21, #32
    b.ne  .lea_idx_go
    mov   w4, #1
.lea_idx_go:
    bl    alu_shifted
    b     .enci_done

/* --- PUSH / POP --- */
.enc_push:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.ne  .bad_ops_enc
    ldrsb w2, [x8, #O_REG]
    ldrb  w4, [x8, #O_SIZE]
    cmp   w4, #32
    b.ne  .push_64
    ldr   w0, =STP32
    mov   w26, #-4
    b     .push_emit
.push_64:
    ldr   w0, =STP64
    mov   w26, #-2
.push_emit:
    and   w26, w26, #0x7F
    lsl   x26, x26, #15
    orr w0, w0, w26
    mov   x26, #31
    lsl   x26, x26, #10
    orr w0, w0, w26
    mov   x26, #31
    lsl   x26, x26, #5
    orr w0, w0, w26
    orr w0, w0, w2
    bl    emit_word
    b     .enci_done
.enc_pop:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.ne  .bad_ops_enc
    ldrsb w2, [x8, #O_REG]
    ldrb  w4, [x8, #O_SIZE]
    cmp   w4, #32
    b.ne  .pop_64
    ldr   w0, =LDP32
    mov   w26, #4
    b     .pop_emit
.pop_64:
    ldr   w0, =LDP64
    mov   w26, #2
.pop_emit:
    lsl   x26, x26, #15
    orr w0, w0, w26
    mov   x26, #31
    lsl   x26, x26, #10
    orr w0, w0, w26
    mov   x26, #31
    lsl   x26, x26, #5
    orr w0, w0, w26
    orr w0, w0, w2
    bl    emit_word
    b     .enci_done

/* --- ALU (add/or/and/sub/xor/cmp shared) --- */
.enc_alu_add: mov w0, #0
    mov   w1, #1
    b     .enc_alu
.enc_alu_or:  mov w0, #1
    mov   w1, #1
    b     .enc_alu
.enc_alu_and: mov w0, #4
    mov   w1, #1
    b     .enc_alu
.enc_alu_sub: mov w0, #5
    mov   w1, #1
    b     .enc_alu
.enc_alu_xor: mov w0, #6
    mov   w1, #1
    b     .enc_alu
.enc_alu_cmp: mov w0, #7
    mov   w1, #0
    b     .enc_alu

.enc_alu:
    /* w0 = x86 op, w1 = writeback.  Locals: x23=a64op x24=op1kind x25=wflag
     * x26=op2kind (x19-x28 all scratch: encode_instruction saved them) */
    mov   w19, w0
    mov   w20, w1
    adrp  x8, x86_to_a64
    add   x8, x8, :lo12:x86_to_a64
    ldrsb w23, [x8, x19]
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w26, [x9, #O_KIND]
    /* wflag: 1 = 32-bit, 0 = 64-bit.  op1 reg -> op1 size;
     * elif op2 reg -> op2 size; else default 1 (32-bit). */
    mov   w25, #1
    cmp   w24, #OP_REG
    b.ne  .alu_wf2
    ldrb  w10, [x8, #O_SIZE]
    cmp   w10, #32
    b.eq  .alu_dispatch
    mov   w25, #0
    b     .alu_dispatch
.alu_wf2:
    cmp   w26, #OP_REG
    b.ne  .alu_dispatch
    ldrb  w10, [x9, #O_SIZE]
    cmp   w10, #32
    b.eq  .alu_dispatch
    mov   w25, #0
.alu_dispatch:
    cmp   w24, #OP_REG
    b.eq  .alu_r_x
    cmp   w24, #OP_MEM
    b.eq  .alu_m_x
    b     .bad_ops_enc
.alu_r_x:
    cmp   w26, #OP_REG
    b.eq  .alu_rr
    cmp   w26, #OP_MEM
    b.eq  .alu_rm
    cmp   w26, #OP_IMM
    b.eq  .alu_ri
    b     .bad_ops_enc
.alu_rr:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w2, w1
    cmp   w23, #5
    b.eq  .alu_rr_z
    cmp   w23, #6
    b.ne  .alu_rr_go
.alu_rr_z:
    mov   w1, #31                    /* cmp: Rd = XZR */
.alu_rr_go:
    mov   w0, w23
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_rm:
    /* op reg, [mem]: width = op2 size else op1 size */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
    cbnz  w1, .alu_rm_w
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
.alu_rm_w:
    mov   w2, #16
    mov   w0, #1
    mov   w3, #0
    bl    mem_ldst                   /* x16 = [op2] */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    mov   w2, w1                     /* rn = op1 */
    /* cmp/test must NOT write back: rd = XZR (mirror .alu_rr's check).
     * Without this, `cmp r9d,[mem]` encoded as subs w9,w9,x16 and
     * clobbered r9d — falling-sand's render loop then drifted. */
    cmp   w23, #5                    /* a64 subs (x86 cmp)? */
    b.eq  .alu_rm_z
    cmp   w23, #6                    /* a64 ands (x86 test)? */
    b.ne  .alu_rm_go
.alu_rm_z:
    mov   w1, #31                    /* rd = XZR */
.alu_rm_go:
    mov   w0, w23
    mov   w3, #16
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_ri:
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w26, [x8, #O_REG]          /* op1 reg — survives mov_imm_rt */
    cmp   w23, #3
    b.eq  .alu_ri_add
    cmp   w23, #2
    b.eq  .alu_ri_sub
    cmp   w23, #5
    b.eq  .alu_ri_cmp
    /* logical: x16 = imm; op rd, rn, x16 */
    mov   w0, #16
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, w23
    mov   w1, w26
    mov   w2, w26
    mov   w3, #16
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_ri_add:
    cmp   x2, #4095
    b.hi  .alu_ri_add_big
    mov   x3, x2
    mov   w0, #0
    mov   w1, w26
    mov   w2, w26
    mov   w4, w25
    bl    addsub_imm_emit
    b     .enci_done
.alu_ri_add_big:
    mov   w0, #16
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #3
    mov   w1, w26
    mov   w2, w26
    mov   w3, #16
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_ri_sub:
    cmp   x2, #0
    b.lt  .alu_ri_sub_neg
    cmp   x2, #4095
    b.hi  .alu_ri_sub_big
    mov   x3, x2
    mov   w0, #1
    mov   w1, w26
    mov   w2, w26
    mov   w4, w25
    bl    addsub_imm_emit
    b     .enci_done
.alu_ri_sub_neg:
    neg   x2, x2
    cmp   x2, #4095
    b.hi  .alu_ri_sub_big
    mov   x3, x2
    mov   w0, #0
    mov   w1, w26
    mov   w2, w26
    mov   w4, w25
    bl    addsub_imm_emit
    b     .enci_done
.alu_ri_sub_big:
    mov   w0, #16
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #2
    mov   w1, w26
    mov   w2, w26
    mov   w3, #16
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_ri_cmp:
    cmp   x2, #4095
    b.hi  .alu_ri_cmp_big
    mov   x3, x2
    mov   w0, #2
    mov   w1, #31
    mov   w2, w26
    mov   w4, w25
    bl    addsub_imm_emit
    b     .enci_done
.alu_ri_cmp_big:
    mov   w0, #16
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #5
    mov   w1, #31
    mov   w2, w26                 /* Rn = operand (was #16: self-compare bug) */
    mov   w3, #16
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_m_x:
    cmp   w26, #OP_REG
    b.eq  .alu_mr
    cmp   w26, #OP_IMM
    b.eq  .alu_mi
    b     .bad_ops_enc
.alu_mr:
    /* op [mem], reg: width = op1 size else op2 size */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
    cbnz  w1, .alu_mr_w
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
.alu_mr_w:
    mov   w21, w1                    /* save width across alu_shifted */
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst                   /* x16 = [op1] */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w0, w23
    mov   w1, #16
    mov   w2, #16
    mov   w4, w25
    bl    alu_shifted                /* x16 = x16 op reg */
    cbnz  w20, .alu_mr_store
    b     .enci_done
.alu_mr_store:
    mov   w1, w21
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done
.alu_mi:
    /* op [mem], #imm: width = op1 qualifier else 32 */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
    cbnz  w1, .alu_mi_w
    mov   w1, #32
.alu_mi_w:
    mov   w21, w1                    /* save width across arithmetic */
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst                   /* x16 = [op1] */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]
    cmp   w23, #3
    b.eq  .alu_mi_add
    cmp   w23, #2
    b.eq  .alu_mi_sub
    cmp   w23, #5
    b.eq  .alu_mi_cmp
    /* logical: x17 = imm; op x16, x16, x17 (x16 holds loaded value!) */
    mov   w0, #17
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, w23
    mov   w1, #16
    mov   w2, #16
    mov   w3, #17
    mov   w4, w25
    bl    alu_shifted
    b     .alu_mi_store
.alu_mi_add:
    cmp   x2, #4095
    b.hi  .alu_mi_add_big
    mov   x3, x2
    mov   w0, #0
    mov   w1, #16
    mov   w2, #16
    mov   w4, w25
    bl    addsub_imm_emit
    b     .alu_mi_store
.alu_mi_add_big:
    mov   w0, #17
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #3
    mov   w1, #16
    mov   w2, #16
    mov   w3, #17
    mov   w4, w25
    bl    alu_shifted
    b     .alu_mi_store
.alu_mi_sub:
    cmp   x2, #0
    b.lt  .alu_mi_sub_neg
    cmp   x2, #4095
    b.hi  .alu_mi_sub_big
    mov   x3, x2
    mov   w0, #1
    mov   w1, #16
    mov   w2, #16
    mov   w4, w25
    bl    addsub_imm_emit
    b     .alu_mi_store
.alu_mi_sub_neg:
    neg   x2, x2
    cmp   x2, #4095
    b.hi  .alu_mi_sub_big
    mov   x3, x2
    mov   w0, #0
    mov   w1, #16
    mov   w2, #16
    mov   w4, w25
    bl    addsub_imm_emit
    b     .alu_mi_store
.alu_mi_sub_big:
    mov   w0, #17
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #2
    mov   w1, #16
    mov   w2, #16
    mov   w3, #17
    mov   w4, w25
    bl    alu_shifted
    b     .alu_mi_store
.alu_mi_cmp:
    cmp   x2, #4095
    b.hi  .alu_mi_cmp_big
    mov   x3, x2
    mov   w0, #2
    mov   w1, #16
    mov   w2, #16
    mov   w4, w25
    bl    addsub_imm_emit            /* subs x16,x16,#imm — flags */
    b     .enci_done
.alu_mi_cmp_big:
    mov   w0, #17
    mov   w1, w25
    bl    mov_imm_rt
    mov   w0, #5
    mov   w1, #16
    mov   w2, #16
    mov   w3, #17
    mov   w4, w25
    bl    alu_shifted
    b     .enci_done
.alu_mi_store:
    mov   w1, w21
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* --- TEST --- */
.enc_test:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w26, [x9, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .test_rr
    cmp   w24, #OP_MEM
    b.eq  .test_mr
    b     .bad_ops_enc
.test_rr:
    cmp   w26, #OP_REG
    b.eq  .test_rrr
    cmp   w26, #OP_IMM
    b.eq  .test_ri
    b     .bad_ops_enc
.test_rrr:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w2, w1
    mov   w0, #6
    mov   w1, #31
    mov   w4, #0
    cmp   w27, #32
    b.ne  .test_rrr_go
    mov   w4, #1
.test_rrr_go:
    bl    alu_shifted
    b     .enci_done
.test_ri:
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w26, [x8, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    mov   w0, #16
    mov   w1, #0
    cmp   w27, #32
    b.ne  .test_ri_go
    mov   w1, #1
.test_ri_go:
    bl    mov_imm_rt
    mov   w0, #6
    mov   w1, #31
    mov   w2, w26
    mov   w3, #16
    mov   w4, #0
    cmp   w27, #32
    b.ne  .test_ri_and
    mov   w4, #1
.test_ri_and:
    bl    alu_shifted
    b     .enci_done
.test_mr:
    cmp   w26, #OP_IMM          /* m120: test mem, imm -- apps160/snake.uasm:45
                                 * `test dword [rbp+40],3`.  .test_mr used to
                                 * take only the reg form and reject the imm one
                                 * with bad_ops_enc ("invalid operand"). */
    b.eq  .test_mi
    cmp   w26, #OP_REG
    b.ne  .bad_ops_enc
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
    cbnz  w1, .test_mr_w
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
.test_mr_w:
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    ldrb  w27, [x9, #O_SIZE]
    mov   w0, #6
    mov   w1, #31
    mov   w2, #16
    mov   w4, #0
    cmp   w27, #32
    b.ne  .test_mr_go
    mov   w4, #1
.test_mr_go:
    bl    alu_shifted
    b     .enci_done

.test_mi:
    /* m120: test mem, imm -- x86 `test [mem], imm` = AND, flags only.  A64 has
     * no TST-with-immediate, so: load the memory operand into IP0 (x16),
     * materialise the immediate into IP1 (x17), then ANDS the two.  Width
     * follows the memory operand (dword -> 32-bit).  mov_imm_rt preserves
     * x16/x8 (it scratches x9/x11-x15 only -- verified above), so the loaded
     * memory value survives the materialisation. */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]     /* memory operand size */
    cbnz  w1, .test_mi_ld
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
.test_mi_ld:
    mov   w2, #16               /* dest = x16 (IP0) */
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst              /* [mem] -> x16 */
    adrp  x8, op1               /* reload: mem_ldst may clobber x8 */
    add   x8, x8, :lo12:op1
    ldrb  w27, [x8, #O_SIZE]    /* test width = memory width */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldr   x2, [x9, #O_IMM]      /* immediate value */
    mov   w0, #17               /* dest = x17 (IP1) */
    mov   w1, #0
    cmp   w27, #32
    b.ne  .test_mi_mat
    mov   w1, #1
.test_mi_mat:
    bl    mov_imm_rt            /* imm -> x17 (keeps x16) */
    mov   w0, #6                /* ANDS: x86 test semantics (flags, no writeback) */
    mov   w1, #31
    mov   w2, #16               /* x16 = memory value */
    mov   w3, #17               /* x17 = immediate */
    mov   w4, #0
    cmp   w27, #32
    b.ne  .test_mi_go
    mov   w4, #1
.test_mi_go:
    bl    alu_shifted
    b     .enci_done

/* --- IMUL --- */
.enc_imul:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w26, [x9, #O_KIND]
    adrp  x10, op3
    add   x10, x10, :lo12:op3
    ldrb  w27, [x10, #O_KIND]
    mov   w20, #1
    cmp   w24, #OP_REG
    b.ne  .imul_wf2
    ldrb  w20, [x8, #O_SIZE]
    cmp   w20, #32
    b.eq  .imul_dispatch
    mov   w20, #0
    b     .imul_dispatch
.imul_wf2:
    cmp   w26, #OP_REG
    b.ne  .imul_dispatch
    ldrb  w20, [x9, #O_SIZE]
    cmp   w20, #32
    b.eq  .imul_dispatch
    mov   w20, #0
.imul_dispatch:
    cmp   w24, #OP_REG
    b.eq  .imul_r_x
    cmp   w24, #OP_MEM
    b.eq  .imul_m_x
    b     .bad_ops_enc
.imul_r_x:
    cmp   w26, #OP_REG
    b.eq  .imul_rr
    cmp   w26, #OP_MEM
    b.eq  .imul_rm
    b     .bad_ops_enc
.imul_rr:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    cmp   w27, #OP_IMM
    b.eq  .imul_rr_i
    mov   w0, w20
    cbnz  w0, .imul_rr_32
    ldr   w0, =MADD64
    b     .imul_rr_go
.imul_rr_32:
    ldr   w0, =MADD32
.imul_rr_go:
    lsl w9, w3, #16
    orr w0, w0, w9
    lsl w9, w1, #5
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #10
    orr w0, w0, w9
    orr w0, w0, w1
    bl    emit_word
    b     .enci_done
.imul_rr_i:
    /* imul rd, rs, #imm: madd rd, rs, x16(imm), xzr */
    adrp  x10, op3
    add   x10, x10, :lo12:op3
    ldr   x2, [x10, #O_IMM]
    mov   w26, w1                     /* save op1 reg */
    mov   w0, #16
    mov   w1, w20
    bl    mov_imm_rt
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w0, w20
    cbnz  w0, .imul_ri_32
    ldr   w0, =MADD64
    b     .imul_ri_go
.imul_ri_32:
    ldr   w0, =MADD32
.imul_ri_go:
    mov   x9, #16
    lsl   x9, x9, #16                 /* Rm = x16 */
    orr w0, w0, w9
    lsl w9, w3, #5                  /* Rn = op2 */
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #10
    orr w0, w0, w9
    orr w0, w0, w26                 /* Rd = op1 */
    bl    emit_word
    b     .enci_done
.imul_rm:
    /* imul rd, [mem]: x16 = [op2]; madd rd, op1, x16, xzr */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
    cbnz  w1, .imul_rm_w
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
.imul_rm_w:
    mov   w2, #16
    mov   w0, #1
    mov   w3, #0
    bl    mem_ldst
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrsb w1, [x8, #O_REG]
    mov   w0, w20
    cbnz  w0, .imul_rm_32
    ldr   w0, =MADD64
    b     .imul_rm_go
.imul_rm_32:
    ldr   w0, =MADD32
.imul_rm_go:
    mov   x9, #16
    lsl   x9, x9, #16
    orr w0, w0, w9
    lsl w9, w1, #5
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #10
    orr w0, w0, w9
    orr w0, w0, w1
    bl    emit_word
    b     .enci_done
.imul_m_x:
    /* imul [mem], ...: x16 = [op1]; madd; store */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w1, [x8, #O_SIZE]
    cbnz  w1, .imul_mx_w
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w1, [x9, #O_SIZE]
.imul_mx_w:
    mov   w21, w1                    /* save width across imul */
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst
    cmp   w27, #OP_IMM
    b.eq  .imul_mx_i
    cmp   w26, #OP_REG
    b.ne  .bad_ops_enc
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    mov   w0, w20
    cbnz  w0, .imul_mx_32
    ldr   w0, =MADD64
    b     .imul_mx_go
.imul_mx_32:
    ldr   w0, =MADD32
.imul_mx_go:
    lsl w9, w3, #16
    orr w0, w0, w9
    mov   x9, #16
    lsl   x9, x9, #5
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #10
    orr w0, w0, w9
    orr   x0, x0, #16
    bl    emit_word
    b     .imul_mx_store
.imul_mx_i:
    /* imul [mem], reg, #imm: x17 = imm; madd x16, reg, x17 */
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrsb w3, [x9, #O_REG]
    adrp  x10, op3
    add   x10, x10, :lo12:op3
    ldr   x2, [x10, #O_IMM]
    mov   w0, #17
    mov   w1, w20
    bl    mov_imm_rt
    mov   w0, w20
    cbnz  w0, .imul_mxi_32
    ldr   w0, =MADD64
    b     .imul_mxi_go
.imul_mxi_32:
    ldr   w0, =MADD32
.imul_mxi_go:
    mov   x9, #17
    lsl   x9, x9, #16
    orr w0, w0, w9
    lsl w9, w3, #5
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #10
    orr w0, w0, w9
    orr   x0, x0, #16
    bl    emit_word
.imul_mx_store:
    mov   w1, w21
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* --- INC / DEC --- */
.enc_inc:
    mov   w0, #0
    b     .enc_incdec
.enc_dec:
    mov   w0, #1
    b     .enc_incdec
.enc_incdec:
    mov   w26, w0
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .incdec_r
    cmp   w24, #OP_MEM
    b.eq  .incdec_m
    b     .bad_ops_enc
.incdec_r:
    ldrsb w1, [x8, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .incdec_r_go
    mov   w4, #1
.incdec_r_go:
    cmp   w26, #0
    b.ne  .incdec_r_dec
    mov   w0, #3                  /* inc: ADDS (x86 inc sets flags) */
    mov   w2, w1
    mov   x3, #1
    bl    addsub_imm_emit
    b     .enci_done
.incdec_r_dec:
    mov   w0, #2                  /* dec: SUBS (x86 dec sets flags) */
    mov   w2, w1
    mov   x3, #1
    bl    addsub_imm_emit
    b     .enci_done
.incdec_m:
    ldrb  w27, [x8, #O_SIZE]
    cbnz  w27, .incdec_m_w
    mov   w27, #32
.incdec_m_w:
    mov   w1, w27
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst
    mov   w4, #0
    cmp   w27, #32
    b.ne  .incdec_m_wf
    mov   w4, #1
.incdec_m_wf:
    cmp   w26, #0
    b.ne  .incdec_m_dec
    mov   w0, #0
    mov   w1, #16
    mov   w2, #16
    mov   x3, #1
    bl    addsub_imm_emit
    b     .incdec_m_store
.incdec_m_dec:
    mov   w0, #1
    mov   w1, #16
    mov   w2, #16
    mov   x3, #1
    bl    addsub_imm_emit
.incdec_m_store:
    mov   w1, w27
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* --- NOT / NEG --- */
.enc_not:
    mov   w26, #0
    b     .enc_notneg
.enc_neg:
    mov   w26, #1
    b     .enc_notneg
.enc_notneg:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .notneg_r
    cmp   w24, #OP_MEM
    b.eq  .notneg_m
    b     .bad_ops_enc
.notneg_r:
    ldrsb w1, [x8, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    mov   w4, #0
    cmp   w27, #32
    b.ne  .notneg_r_go
    mov   w4, #1
.notneg_r_go:
    cmp   w26, #0
    b.ne  .notneg_r_neg
    /* mvn rd, rm = orn rd, xzr, rm */
    mov   w0, w4
    cbnz  w0, .notneg_r_o32
    ldr   w0, =ORN64
    b     .notneg_r_o
.notneg_r_o32:
    ldr   w0, =ORN32
.notneg_r_o:
    lsl w9, w1, #16
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #5
    orr w0, w0, w9
    orr w0, w0, w1
    bl    emit_word
    b     .enci_done
.notneg_r_neg:
    /* neg rd, rm = sub rd, xzr, rm */
    mov   w0, #2
    mov   w2, #31
    mov   w3, w1
    bl    alu_shifted
    b     .enci_done
.notneg_m:
    ldrb  w27, [x8, #O_SIZE]
    cbnz  w27, .notneg_m_w
    mov   w27, #32
.notneg_m_w:
    mov   w1, w27
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst
    mov   w4, #0
    cmp   w27, #32
    b.ne  .notneg_m_wf
    mov   w4, #1
.notneg_m_wf:
    cmp   w26, #0
    b.ne  .notneg_m_neg
    mov   w0, w4
    cbnz  w0, .notneg_m_o32
    ldr   w0, =ORN64
    b     .notneg_m_o
.notneg_m_o32:
    ldr   w0, =ORN32
.notneg_m_o:
    mov   x9, #31
    lsl   x9, x9, #16
    orr w0, w0, w9
    mov   x9, #31
    lsl   x9, x9, #5
    orr w0, w0, w9
    orr   w0, w0, #16
    bl    emit_word
    b     .notneg_m_store
.notneg_m_neg:
    mov   w0, #2
    mov   w1, #16
    mov   w2, #31
    mov   w3, #16
    bl    alu_shifted
.notneg_m_store:
    mov   w1, w27
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* --- DIV / IDIV --- */
.enc_div:
    mov   w26, #0
    b     .enc_divmod
.enc_idiv:
    mov   w26, #1
    b     .enc_divmod
.enc_divmod:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .divmod_r
    cmp   w24, #OP_MEM
    b.eq  .divmod_m
    b     .bad_ops_enc
.divmod_r:
    ldrsb w1, [x8, #O_REG]
    mov   w20, w1                     /* save divisor (emit_word clobbers w1) */
    ldrb  w27, [x8, #O_SIZE]
    /* udiv/sdiv x16, x0, xdiv ; msub x2, xdiv, x16, x0 ; mov x0, x16 */
    cmp   w27, #32
    b.eq  .divmod_r_32
    cmp   w26, #0
    b.ne  .divmod_r_s64
    ldr   w0, =UDIV64
    b     .divmod_r_emit
.divmod_r_s64:
    ldr   w0, =UDIV64
    mov   w9, #3
    lsl   w9, w9, #10
    orr   w0, w0, w9
    b     .divmod_r_emit
.divmod_r_32:
    cmp   w26, #0
    b.ne  .divmod_r_s32
    ldr   w0, =UDIV32
    b     .divmod_r_emit
.divmod_r_s32:
    ldr   w0, =UDIV32
    mov   w9, #3
    lsl   w9, w9, #10
    orr   w0, w0, w9
.divmod_r_emit:
    lsl w9, w1, #16                 /* Rm = divisor */
    orr w0, w0, w9
    orr   w0, w0, #16                 /* Rd = x16 */
    bl    emit_word
    /* msub x2, xdiv, x16, x0: x2 = x0 - xdiv*x16 */
    cmp   w27, #32
    b.eq  .divmod_r_m32
    ldr   w0, =MADD64
    b     .divmod_r_m
.divmod_r_m32:
    ldr   w0, =MADD32
.divmod_r_m:
    mov   w9, #(1<<15)                /* MSUB flag bit 15 */
    orr w0, w0, w9
    mov   x9, #16
    lsl   x9, x9, #16                 /* Rm = x16 (quotient) */
    orr w0, w0, w9
    lsl   w9, w20, #5                 /* Rn = divisor */
    orr w0, w0, w9
    orr   x0, x0, #2                  /* Rd = x2 (rdx); Ra = x0 = 0<<10 */
    bl    emit_word
    /* mov x0/w0, x16/w16 */
    cmp   w27, #32
    b.eq  .divmod_r_m32w
    ldr   w0, =ORR_SH64
    b     .divmod_r_mv
.divmod_r_m32w:
    ldr   w0, =ORR_SH32
.divmod_r_mv:
    mov   w9, #16
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #31
    lsl   w9, w9, #5
    orr   w0, w0, w9
    bl    emit_word
    b     .enci_done
.divmod_m:
    /* divisor = [op1]: load -> x17 */
    ldrb  w27, [x8, #O_SIZE]
    cbnz  w27, .divmod_m_w
    mov   w27, #32
.divmod_m_w:
    mov   w1, w27
    mov   w2, #17
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst                   /* x17 = [op1] */
    cmp   w27, #32
    b.eq  .divmod_m_32
    cmp   w26, #0
    b.ne  .divmod_m_s64
    ldr   w0, =UDIV64
    b     .divmod_m_emit
.divmod_m_s64:
    ldr   w0, =UDIV64
    mov   w9, #3
    lsl   w9, w9, #10
    orr   w0, w0, w9
    b     .divmod_m_emit
.divmod_m_32:
    cmp   w26, #0
    b.ne  .divmod_m_s32
    ldr   w0, =UDIV32
    b     .divmod_m_emit
.divmod_m_s32:
    ldr   w0, =UDIV32
    mov   w9, #3
    lsl   w9, w9, #10
    orr   w0, w0, w9
.divmod_m_emit:
    mov   x9, #17
    lsl   x9, x9, #16                 /* Rm = x17 */
    orr w0, w0, w9
    orr   w0, w0, #16                 /* Rd = x16 */
    bl    emit_word
    cmp   w27, #32
    b.eq  .divmod_m_m32
    ldr   w0, =MADD64
    b     .divmod_m_m
.divmod_m_m32:
    ldr   w0, =MADD32
.divmod_m_m:
    mov   w9, #(1<<15)
    orr w0, w0, w9
    mov   x9, #16
    lsl   w9, w9, #16                 /* Rm = x16 (quotient) */
    orr w0, w0, w9
    mov   x9, #17
    lsl   w9, w9, #5                  /* Rn = x17 (divisor) */
    orr w0, w0, w9
    orr   w0, w0, #2                  /* Rd = x2; Ra = x0 = 0<<10 */
    bl    emit_word
    cmp   w27, #32
    b.eq  .divmod_m_m32w
    ldr   w0, =ORR_SH64
    b     .divmod_m_mv
.divmod_m_m32w:
    ldr   w0, =ORR_SH32
.divmod_m_mv:
    mov   w9, #16
    lsl   w9, w9, #16
    orr   w0, w0, w9
    mov   w9, #31
    lsl   w9, w9, #5
    orr   w0, w0, w9
    bl    emit_word
    b     .enci_done

/* --- SHIFTS --- */
.enc_shl:
    mov   w26, #0
    b     .enc_shift
.enc_shr:
    mov   w26, #1
    b     .enc_shift
.enc_sar:
    mov   w26, #2
    b     .enc_shift
.enc_shift:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w24, [x8, #O_KIND]
    adrp  x9, op2
    add   x9, x9, :lo12:op2
    ldrb  w25, [x9, #O_KIND]
    cmp   w24, #OP_REG
    b.eq  .shift_r
    cmp   w24, #OP_MEM
    b.eq  .shift_m
    b     .bad_ops_enc
.shift_r:
    cmp   w25, #OP_IMM
    b.eq  .shift_ri
    cmp   w25, #OP_REG
    b.eq  .shift_rr
    b     .bad_ops_enc
.shift_ri:
    ldrsb w1, [x8, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    ldr   x2, [x9, #O_IMM]
    mov   w0, w26
    mov   w4, #0
    cmp   w27, #32
    b.ne  .shift_ri_go
    mov   w4, #1
.shift_ri_go:
    mov   x3, x2                      /* n */
    mov   w2, w1                      /* rn = dest */
    bl    shift_emit_imm
    b     .enci_done
.shift_rr:
    ldrsb w1, [x8, #O_REG]
    ldrsb w2, [x9, #O_REG]
    ldrb  w27, [x8, #O_SIZE]
    mov   w0, w26
    mov   w4, #0
    cmp   w27, #32
    b.ne  .shift_rr_go
    mov   w4, #1
.shift_rr_go:
    bl    var_shift_emit
    b     .enci_done
.shift_m:
    ldrb  w27, [x8, #O_SIZE]
    cbnz  w27, .shift_m_w
    mov   w27, #32
.shift_m_w:
    mov   w1, w27
    mov   w2, #16
    mov   w0, #0
    mov   w3, #0
    bl    mem_ldst
    mov   w4, #0
    cmp   w27, #32
    b.ne  .shift_m_wf
    mov   w4, #1
.shift_m_wf:
    cmp   w25, #OP_IMM
    b.eq  .shift_mi
    ldrsb w2, [x9, #O_REG]
    mov   w0, w26
    mov   w1, #16
    bl    var_shift_emit
    b     .shift_m_store
.shift_mi:
    ldr   x2, [x9, #O_IMM]
    mov   x3, x2
    mov   w0, w26
    mov   w1, #16
    mov   w2, #16
    bl    shift_emit_imm
.shift_m_store:
    mov   w1, w27
    mov   w0, #0
    mov   w2, #16
    mov   w3, #1
    bl    mem_ldst
    b     .enci_done

/* shift_emit_imm: w0 = which (0=lsl 1=lsr 2=asr), w1 = rd, w2 = rn,
 *                 w3 = n, w4 = wflag.  Emit UBFM/SBFM. */
shift_emit_imm:
    stp   x29, x30, [sp, #-16]!
    mov   w5, w0
    cmp   w5, #2
    b.eq  .sei_asr
    mov   w0, w4
    cbnz  w0, .sei_u32
    ldr   w0, =UBFM64
    b     .sei_ub
.sei_u32:
    ldr   w0, =UBFM32
.sei_ub:
    cmp   w5, #0
    b.ne  .sei_lsr
    /* lsl: immr = size-n, imms = size-1-n */
    mov   w6, #64
    mov   w10, #0x3F
    cbnz  w4, .sei_l32
    b     .sei_l_go
.sei_l32:
    mov   w6, #32
    mov   w10, #0x1F
.sei_l_go:
    sub   w8, w6, w3
    and   w8, w8, w10
    sub   w11, w6, #1
    sub   w11, w11, w3
    and   w11, w11, w10
    b     .sei_comb
.sei_lsr:
    mov   w6, #64
    mov   w10, #0x3F
    cbnz  w4, .sei_r32
    b     .sei_r_go
.sei_r32:
    mov   w6, #32
    mov   w10, #0x1F
.sei_r_go:
    mov   w8, w3
    and   w8, w8, w10
    sub   w11, w6, #1
    and   w11, w11, w10
    b     .sei_comb
.sei_asr:
    mov   w0, w4
    cbnz  w0, .sei_a32
    ldr   w0, =SBFM64
    b     .sei_a
.sei_a32:
    ldr   w0, =SBFM32
.sei_a:
    mov   w6, #64
    mov   w10, #0x3F
    cbnz  w4, .sei_ar32
    b     .sei_ar_go
.sei_ar32:
    mov   w6, #32
    mov   w10, #0x1F
.sei_ar_go:
    mov   w8, w3
    and   w8, w8, w10
    sub   w11, w6, #1
    and   w11, w11, w10
.sei_comb:
    lsl w9, w8, #16
    orr   w0, w0, w9
    lsl w9, w11, #10
    orr   w0, w0, w9
    lsl w9, w2, #5
    orr   w0, w0, w9
    orr   w0, w0, w1
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* var_shift_emit: w0 = which (0=lslv 1=lsrv 2=asrv), w1 = rd (=rn),
 *                 w2 = rm (shift reg), w4 = wflag */
var_shift_emit:
    stp   x29, x30, [sp, #-16]!
    mov   w5, w0
    mov   w0, w4
    cbnz  w0, .vs_32
    ldr   w0, =UDIV64
    b     .vs_go
.vs_32:
    ldr   w0, =UDIV32
.vs_go:
    cmp   w5, #0
    b.eq  .vs_lsl
    cmp   w5, #1
    b.eq  .vs_lsr
    mov   w6, #0x0A
    b     .vs_field
.vs_lsl:
    mov   w6, #8
    b     .vs_field
.vs_lsr:
    mov   w6, #9
.vs_field:
    lsl w9, w6, #10
    orr   w0, w0, w9
    lsl w9, w2, #16                 /* Rm */
    orr   w0, w0, w9
    lsl w9, w1, #5                  /* Rn = dest */
    orr   w0, w0, w9
    orr   w0, w0, w1                  /* Rd = dest */
    bl    emit_word
    ldp   x29, x30, [sp], #16
    ret

/* --- BRANCHES --- */
.enc_jmp:
    mov   w0, #0
    bl    branch_emit
    b     .enci_done
.enc_call:
    /* call lbl -> adr x30,#12 ; stp x30,xzr,[sp,#-16]! ; b lbl
     * (push the return address, then branch — see ENCALL_* comment). */
    ldr   w0, =ENCALL_ADR
    bl    emit_word
    ldr   w0, =ENCALL_STP
    bl    emit_word
    mov   w0, #0
    bl    branch_emit
    b     .enci_done
.enc_je:
    mov   w0, #2
    mov   w1, #0
    bl    branch_emit
    b     .enci_done
.enc_jne:
    mov   w0, #2
    mov   w1, #1
    bl    branch_emit
    b     .enci_done
.enc_jb:
    mov   w0, #2
    mov   w1, #3
    bl    branch_emit
    b     .enci_done
.enc_jae:
    mov   w0, #2
    mov   w1, #2
    bl    branch_emit
    b     .enci_done
.enc_jbe:
    mov   w0, #2
    mov   w1, #9
    bl    branch_emit
    b     .enci_done
.enc_ja:
    mov   w0, #2
    mov   w1, #8
    bl    branch_emit
    b     .enci_done
.enc_jl:
    mov   w0, #2
    mov   w1, #11
    bl    branch_emit
    b     .enci_done
.enc_jge:
    mov   w0, #2
    mov   w1, #10
    bl    branch_emit
    b     .enci_done
.enc_jle:
    mov   w0, #2
    mov   w1, #13
    bl    branch_emit
    b     .enci_done
.enc_js:
    mov   w0, #2
    mov   w1, #4
    bl    branch_emit
    b     .enci_done
.enc_jns:
    mov   w0, #2
    mov   w1, #5
    bl    branch_emit
    b     .enci_done
.enc_jg:
    mov   w0, #2
    mov   w1, #12
    bl    branch_emit
    b     .enci_done

/* branch_emit: w0 = kind (0=B 1=BL 2=B.cond), w1 = cond.  op1 = OP_LBL. */
branch_emit:
    stp   x19, x20, [sp, #-48]!       /* m119: x19/x20 = input args, x21/x22
                                      * = label ptr/len -- callee-saved, and
                                      * the bl find_label/emit_word/set_err
                                      * below would otherwise eat the caller's
                                      * values (check_abi: true violation, the
                                      * only one in uasm.S) */
    stp   x21, x22, [sp, #16]
    stp   x29, x30, [sp, #32]
    mov   w19, w0
    mov   w20, w1
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w0, [x8, #O_KIND]
    cmp   w0, #OP_LBL
    b.ne  .be_bad
    ldr   x21, [x8, #O_LBL_PTR]
    ldr   x22, [x8, #O_LBL_LEN]
    cmp   x22, #23
    b.ls  .be_len
    mov   x22, #23
.be_len:
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w1, #0
.be_cpy:
    cmp   w1, w22
    b.ge  .be_cpy_done
    ldrb  w2, [x21, x1]
    cmp   w2, #'A'
    b.lt  .be_st
    cmp   w2, #'Z'
    b.gt  .be_st
    add   w2, w2, #32
.be_st:
    strb  w2, [x0, x1]
    add   w1, w1, #1
    b     .be_cpy
.be_cpy_done:
    mov   w2, #0
    strb  w2, [x0, x1]
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    bl    find_label
    cmp   x0, #-1
    b.ne  .be_known
    /* queue fixup + emit placeholder */
    adrp  x9, u_n_fixups
    add   x9, x9, :lo12:u_n_fixups
    ldr   w0, [x9]
    cmp   w0, #MAX_FIXUPS
    b.ge  .be_ovf
    lsl   x1, x0, #5
    adrp  x9, u_fixups
    add   x9, x9, :lo12:u_fixups
    add   x9, x9, x1
    adrp  x0, tok_tmp
    add   x0, x0, :lo12:tok_tmp
    mov   w2, #0
.be_name:
    cmp   w2, #23
    b.ge  .be_name_end
    ldrb  w3, [x0, x2]
    strb  w3, [x9, x2]
    cbz   w3, .be_name_done
    add   w2, w2, #1
    b     .be_name
.be_name_end:
    mov   w3, #0
    strb  w3, [x9, #23]
.be_name_done:
    adrp  x10, u_out_pos
    add   x10, x10, :lo12:u_out_pos
    ldr   w3, [x10]
    str   w3, [x9, #24]
    adrp  x10, u_line_num
    add   x10, x10, :lo12:u_line_num
    ldr   w3, [x10]
    str   w3, [x9, #28]
    adrp  x10, u_n_fixups
    add   x10, x10, :lo12:u_n_fixups
    ldr   w3, [x10]
    add   w3, w3, #1
    str   w3, [x10]
    cmp   w19, #0
    b.eq  .be_ph_b
    cmp   w19, #1
    b.eq  .be_ph_bl
    ldr   w0, =ENCB_C
    orr   w0, w0, w20
    b     .be_ph_emit
.be_ph_b:
    ldr   w0, =ENCB
    b     .be_ph_emit
.be_ph_bl:
    ldr   w0, =ENCB_L
.be_ph_emit:
    bl    emit_word
    b     .be_ret
.be_known:
    adrp  x9, u_out_pos
    add   x9, x9, :lo12:u_out_pos
    ldr   x1, [x9]
    sub   x2, x0, x1
    asr   x2, x2, #2
    cmp   w19, #2
    b.eq  .be_known_cond
    cmp   w19, #0
    b.eq  .be_known_b
    ldr   w0, =ENCB_L
    b     .be_known_emit
.be_known_b:
    ldr   w0, =ENCB
.be_known_emit:
    and   x2, x2, #0x03FFFFFF
    orr   w0, w0, w2
    bl    emit_word
    b     .be_ret
.be_known_cond:
    ldr   w0, =ENCB_C
    and   x2, x2, #0x7FFFF
    lsl   x2, x2, #5
    orr   w0, w0, w2
    orr   w0, w0, w20
    bl    emit_word
    b     .be_ret
.be_bad:
    adrp  x0, err_operand_msg
    add   x0, x0, :lo12:err_operand_msg
    bl    set_err
    b     .be_ret
.be_ovf:
    adrp  x0, err_too_many_fix
    add   x0, x0, :lo12:err_too_many_fix
    bl    set_err
.be_ret:
    ldp   x29, x30, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #48
    ret

/* --- SPECIALS --- */
.enc_ret:
    /* ret -> ldr x30,[sp],#16 ; ret  (pop the address pushed by call) */
    ldr   w0, =ENCRET_POP
    bl    emit_word
    ldr   w0, =ENCRET
    bl    emit_word
    b     .enci_done
.enc_nop:
    ldr   w0, =ENCNOP
    bl    emit_word
    b     .enci_done
.enc_pause:
    ldr   w0, =ENC_WFE
    bl    emit_word
    b     .enci_done
.enc_cdq:
    ldr   w0, =SBFM64
    mov   w9, #31
    lsl   x9, x9, #10
    orr   w0, w0, w9
    orr   w0, w0, #2
    bl    emit_word
    b     .enci_done
.enc_cqo:
    ldr   w0, =SBFM64
    mov   w9, #63
    lsl   x9, x9, #10
    orr   w0, w0, w9
    orr   w0, w0, #2
    bl    emit_word
    b     .enci_done
.enc_ud2:
    ldr   w0, =ENC_UDF
    bl    emit_word
    b     .enci_done
.enc_int:
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w0, [x8, #O_KIND]
    cmp   w0, #OP_IMM
    b.ne  .bad_ops_enc
    ldr   x2, [x8, #O_IMM]
    ldr   w0, =ENC_SVC
    lsl   x9, x2, #5
    and   x9, x9, #0xFFE0
    orr   w0, w0, w9
    bl    emit_word
    b     .enci_done
.enc_exit:
    /* exit [code]: [mov w7, #code]; mov w0, #0; svc #0
     * (x86: mov edi,code; xor eax,eax; int 0x80 — kernel reads
     *  RDI=exit_code, RAX=frame status; identity: w7/w0) */
    adrp  x8, op1
    add   x8, x8, :lo12:op1
    ldrb  w0, [x8, #O_KIND]
    cmp   w0, #OP_IMM
    b.ne  .exit_nocode
    ldr   x2, [x8, #O_IMM]
    mov   w0, #7
    mov   w1, #1
    bl    mov_imm_rt                  /* w7 = code */
    b     .exit_w0
.exit_nocode:
    mov   w0, #7
    mov   w1, #1
    mov   x2, #0
    bl    mov_imm_rt                  /* w7 = 0 when no code */
.exit_w0:
    mov   w0, #0
    mov   w1, #1
    mov   x2, #0
    bl    mov_imm_rt                  /* w0 = 0 (frame status) */
    ldr   w0, =ENC_SVC
    bl    emit_word
    b     .enci_done
.bad_ops_enc:
    adrp  x0, err_operand_msg
    add   x0, x0, :lo12:err_operand_msg
    bl    set_err
    b     .enci_done

/* ============================================================================
 * Tables
 * ============================================================================ */
.section .rodata

reg_table:
    /* 64-bit GPRs — 8-byte entries: name[6] + num + size */
    .ascii "rax"
    .byte 0, 0, 0
    .byte 0, 64
    .ascii "rcx"
    .byte 0, 0, 0
    .byte 1, 64
    .ascii "rdx"
    .byte 0, 0, 0
    .byte 2, 64
    .ascii "rbx"
    .byte 0, 0, 0
    .byte 3, 64
    .ascii "rsp"
    .byte 0, 0, 0
    .byte 4, 64
    .ascii "rbp"
    .byte 0, 0, 0
    .byte 5, 64
    .ascii "rsi"
    .byte 0, 0, 0
    .byte 6, 64
    .ascii "rdi"
    .byte 0, 0, 0
    .byte 7, 64
    .ascii "r8"
    .byte 0, 0, 0, 0
    .byte 8, 64
    .ascii "r9"
    .byte 0, 0, 0, 0
    .byte 9, 64
    .ascii "r10"
    .byte 0, 0, 0
    .byte 10, 64
    .ascii "r11"
    .byte 0, 0, 0
    .byte 11, 64
    .ascii "r12"
    .byte 0, 0, 0
    .byte 12, 64
    .ascii "r13"
    .byte 0, 0, 0
    .byte 13, 64
    .ascii "r14"
    .byte 0, 0, 0
    .byte 14, 64
    .ascii "r15"
    .byte 0, 0, 0
    .byte 15, 64
    /* 32-bit GPRs */
    .ascii "eax"
    .byte 0, 0, 0
    .byte 0, 32
    .ascii "ecx"
    .byte 0, 0, 0
    .byte 1, 32
    .ascii "edx"
    .byte 0, 0, 0
    .byte 2, 32
    .ascii "ebx"
    .byte 0, 0, 0
    .byte 3, 32
    .ascii "esp"
    .byte 0, 0, 0
    .byte 4, 32
    .ascii "ebp"
    .byte 0, 0, 0
    .byte 5, 32
    .ascii "esi"
    .byte 0, 0, 0
    .byte 6, 32
    .ascii "edi"
    .byte 0, 0, 0
    .byte 7, 32
    .ascii "r8d"
    .byte 0, 0, 0
    .byte 8, 32
    .ascii "r9d"
    .byte 0, 0, 0
    .byte 9, 32
    .ascii "r10d"
    .byte 0, 0
    .byte 10, 32
    .ascii "r11d"
    .byte 0, 0
    .byte 11, 32
    .ascii "r12d"
    .byte 0, 0
    .byte 12, 32
    .ascii "r13d"
    .byte 0, 0
    .byte 13, 32
    .ascii "r14d"
    .byte 0, 0
    .byte 14, 32
    .ascii "r15d"
    .byte 0, 0
    .byte 15, 32
    /* 8-bit */
    .ascii "al"
    .byte 0, 0, 0, 0
    .byte 0, 8
    .ascii "cl"
    .byte 0, 0, 0, 0
    .byte 1, 8
    .ascii "dl"
    .byte 0, 0, 0, 0
    .byte 2, 8
    .ascii "bl"
    .byte 0, 0, 0, 0
    .byte 3, 8
    .byte 0                         /* terminator */

kw_byte:    .asciz "byte"
kw_word:    .asciz "word"
kw_dword:   .asciz "dword"
kw_qword:   .asciz "qword"
kw_ptr:     .asciz "ptr"

mn_mov:     .asciz "mov"
mn_movzx:   .asciz "movzx"
mn_movsxd:  .asciz "movsxd"
mn_lea:     .asciz "lea"
mn_push:    .asciz "push"
mn_pop:     .asciz "pop"
mn_add:     .asciz "add"
mn_or:      .asciz "or"
mn_and:     .asciz "and"
mn_sub:     .asciz "sub"
mn_xor:     .asciz "xor"
mn_cmp:     .asciz "cmp"
mn_test:    .asciz "test"
mn_imul:    .asciz "imul"
mn_inc:     .asciz "inc"
mn_dec:     .asciz "dec"
mn_not:     .asciz "not"
mn_neg:     .asciz "neg"
mn_div:     .asciz "div"
mn_idiv:    .asciz "idiv"
mn_shl:     .asciz "shl"
mn_shr:     .asciz "shr"
mn_sar:     .asciz "sar"
mn_jmp:     .asciz "jmp"
mn_call:    .asciz "call"
mn_je:      .asciz "je"
mn_jz:      .asciz "jz"
mn_jne:     .asciz "jne"
mn_jnz:     .asciz "jnz"
mn_jl:      .asciz "jl"
mn_jle:     .asciz "jle"
mn_jg:      .asciz "jg"
mn_jge:     .asciz "jge"
mn_jb:      .asciz "jb"
mn_jbe:     .asciz "jbe"
mn_ja:      .asciz "ja"
mn_jae:     .asciz "jae"
mn_js:      .asciz "js"
mn_jns:     .asciz "jns"
mn_ret:     .asciz "ret"
mn_nop:     .asciz "nop"
mn_pause:   .asciz "pause"
mn_cdq:     .asciz "cdq"
mn_cqo:     .asciz "cqo"
mn_ud2:     .asciz "ud2"
mn_int:     .asciz "int"
mn_exit:    .asciz "exit"

err_syntax_msg:   .asciz "syntax error"
err_operand_msg:  .asciz "invalid operand"
err_unknown_mnem: .asciz "unknown mnemonic"
err_undef_label:  .asciz "undefined label"
err_too_many_lbl: .asciz "too many labels"
err_dup_lbl:      .asciz "duplicate label"
err_too_many_fix: .asciz "too many fixups"
err_buf_ovf:      .asciz "output buffer overflow"
err_generic_msg:  .asciz "assembly failed"
err_empty_msg:    .asciz "empty program"

/* ---- encoder lookup tables ---- */
ldst_bases:  /* [width_code*2 + store]: code 8->0, 16->1, 32->2, 64->3 */
    .word 0x39400000, 0x39000000
    .word 0x79400000, 0x79000000
    .word 0xB9400000, 0xB9000000
    .word 0xF9400000, 0xF9000000
ldur_bases:   /* idx = code*2 + store: even = LDUR (load), odd = STUR */
    .word 0x38400000, 0x38000000
    .word 0x78400000, 0x78000000
    .word 0xB8400000, 0xB8000000
    .word 0xF8400000, 0xF8000000
ldr_r_bases:  /* idx = code*2 + store: even = LDR (load), odd = STR */
    .word 0x38606800, 0x38206800
    .word 0x78606800, 0x78206800
    .word 0xB8606800, 0xB8206800
    .word 0xF8606800, 0xF8206800
alu_bases:   /* [a64op*2 + wflag]: wflag 0=64-bit, 1=32-bit;
                a64op: 0=and 1=eor 2=sub 3=add 4=orr 5=subs 6=ands */
    .word 0x8A000000, 0x0A000000
    .word 0xCA000000, 0x4A000000
    .word 0xCB000000, 0x4B000000
    .word 0x8B000000, 0x0B000000
    .word 0xAA000000, 0x2A000000
    .word 0xEB000000, 0x6B000000
    .word 0xEA000000, 0x6A000000
imm_bases:   /* [op*2 + wflag]: 0=add 1=sub 2=subs 3=adds */
    .word 0x91000000, 0x11000000
    .word 0xD1000000, 0x51000000
    .word 0xF1000000, 0x71000000
    .word 0xB1000000, 0x31000000
x86_to_a64:  /* [x86 op code] -> a64 alu op (0xFF = n/a)
                x86: 0=add 1=or 4=and 5=sub 6=xor 7=cmp */
    .byte 3, 4, 0xFF, 0xFF, 0, 2, 1, 5

.section .bss
.balign 8
u_src_ptr:          .space 8
u_src_end:          .space 8
u_cur:              .space 8
u_eol:              .space 8
u_out_ptr:          .space 8
u_out_max:          .space 8
u_out_pos:          .space 8
tmp_int:            .space 8
mem_reg:            .space 1
u_mem_sex:          .space 1
    /* The two one-byte variables above leave the running address at 66 mod 8, so
     * without this the pointer below and the 32-bit counters after it are all
     * unaligned: uasm.S only reaches them through adrp/add and never noticed, but
     * a `ldr w?, [x?, :lo12:sym]` from another object cannot be encoded at all
     * (ld: relocation truncated to fit: R_AARCH64_LDST32_ABS_LO12_NC), and an
     * unaligned LDR is a hazard on the A72 once alignment checking is on. */
    .balign 8
g_uasm_err_msg:     .space 8
g_uasm_err_line:    .space 4
g_uasm_n_labels:    .space 4
g_uasm_n_insns:     .space 4
u_n_fixups:         .space 4
u_n_linemap:        .space 4
u_line_num:         .space 4
tmp_sz:             .space 4

.balign 8
op1:                .space 32
op2:                .space 32
op3:                .space 32
tok_mnem:           .space 32
tok_tmp:            .space 32

.balign 8
u_labels:           .space 256 * 32
u_fixups:           .space 512 * 32
u_linemap:          .space 2048 * 4
