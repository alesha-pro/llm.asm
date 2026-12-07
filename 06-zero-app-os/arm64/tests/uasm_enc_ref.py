#!/usr/bin/env python3
"""uasm_enc_ref.py — A64 bit-field reference encoder for the uasm (Zero-App-OS
micro-asm) ARM64 port.  round-15 / wave 4b.

Every encoding uasm.S emits is computed here from bit-field formulas and
CROSS-CHECKED against aarch64-linux-gnu-as (gas 2.44) on a corpus of
instruction forms — per AGENTS.md 禁心算 rule.  The same formulas drive the
expected-byte goldens for the kernel.S uasm selftest (tests/golden_uasm.py).

Register mapping (identity: x86 enc numbers 0..15 -> A64 x0..x15):
    rax..r15 / eax..r15d / al,cl,dl,bl  ->  x0..x15 / w0..w15 / b0..b3
Scratch (never in the app register table): x16 (IP0), x17 (IP1).

Design decisions (all gas-verified 2026-12-07):
  * mov rd,#0            = ORR rd, XZR, Rm-style zero form (mov rd,rd alias)
  * mov rd,rs            = ORR rd, XZR, rs   (gas canonical form)
  * logical imm (and/or/xor/test with #imm) routed through scratch x16
    (movz/movk + shifted-register form) — logical-immediate N/immr/imms
    pattern encoder skipped entirely; costs 1 extra insn, zero risk.
  * add/sub #imm: imm12 direct (0..4095, optional LSL #12), else scratch.
  * mem operands: unsigned scaled imm12 (0..4095*scale) for non-negative
    disp; LDUR/STUR unscaled imm9 (-256..255) for negative disp; indexed
    [base+idx*scale(+disp)] via scratch x16 offset + register-offset form.
  * div/idiv: udiv/sdiv quotient + msub remainder into rdx (x2), scratch x16.
  * imul rd,rm,#imm: scratch imm + madd.  imul rd,rm: madd ...,xzr.
  * shifts imm: LSL/LSR/ASR via UBFM/SBFM bitfield formulas (see below).
  * push/pop: STP/LDP with XZR pad, 16-byte aligned.
  * pause -> WFE, exit -> SVC #0 (code in w0), ud2/guard -> UDF (0x00000000),
    int imm -> SVC #imm.
  * B/BL imm26, B.cond imm19, fixed 4-byte words, word-unit fixups.

Run:  python3 tests/uasm_enc_ref.py          (cross-check vs gas)
      python3 tests/uasm_enc_ref.py --emit   (expected words for sample progs)
"""
import subprocess, sys, tempfile, os

AS = "aarch64-linux-gnu-as"

# ---------------------------------------------------------------- bit helpers
def SF(w):  return 0 if w else (1 << 31)          # sf bit (64-bit = 1)

# shifted-register op bases (32-bit, 64-bit); template:
#   base | (Rm<<16) | (Rn<<5) | Rd      (shift=0, immN=0)
AND_SH  = (0x0A000000, 0x8A000000)
EOR_SH  = (0x4A000000, 0xCA000000)   # = AND + 0x40000000
SUB_SH  = (0x4B000000, 0xCB000000)
ADD_SH  = (0x0B000000, 0x8B000000)
SUBS_SH = (0x6B000000, 0xEB000000)   # = SUB + 0x20000000
ANDS_SH = (0x6A000000, 0xEA000000)   # = AND + 0x60000000
ORR_SH  = (0x2A000000, 0xAA000000)   # = AND + 0x20000000

def shifted(op, rd, rn, rm, w=False):
    b32, b64 = {"and": AND_SH, "eor": EOR_SH, "sub": SUB_SH, "add": ADD_SH,
                "subs": SUBS_SH, "ands": ANDS_SH, "orr": ORR_SH}[op]
    return (b32 if w else b64) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)

def mov_reg(rd, rm, w=False):   return shifted("orr", rd, 31, rm, w)  # gas form
def mov_zero(rd, w=False):      return movz(rd, 0, w=w)     # gas form: MOVZ rd,#0
def movn(rd, imm16, w=False):   # MOVN rd, #imm16  (= ~imm, zero/Sign-extended)
    return (0x12800000 if w else 0x92800000) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
def mvn(rd, rm, w=False):       # ORN rd, XZR, rm
    return shifted("orr", rd, 31, rm, w) | (1 << 21)
def neg(rd, rm, w=False):       return shifted("sub", rd, 31, rm, w)
def tst(rd, rm, w=False):       return shifted("ands", 31, rd, rm, w)
def cmp_reg(rd, rm, w=False):   return shifted("subs", 31, rd, rm, w)

# ------------------------------------------------------------------ MOVZ/MOVK
def movz(rd, imm, hw=0, w=False):
    assert 0 <= imm <= 0xFFFF
    return SF(w) | 0x52800000 | ((hw & 3) << 21) | ((imm & 0xFFFF) << 5) | (rd & 31)

def movk(rd, imm, hw=0, w=False):
    assert 0 <= imm <= 0xFFFF
    return SF(w) | 0x72800000 | ((hw & 3) << 21) | ((imm & 0xFFFF) << 5) | (rd & 31)

def mov_imm(rd, v, w=False):
    """Materialize exact value v (already size-masked) into rd.  Returns list
    of words (movz + optional movk chain, or zero form)."""
    v &= 0xFFFFFFFF if w else 0xFFFFFFFFFFFFFFFF
    if v == 0:
        return [mov_zero(rd, w)]
    if v == (0xFFFFFFFF if w else 0xFFFFFFFFFFFFFFFF):
        return [movn(rd, 0, w)]                      # gas: mov rd,#-1 = MOVN rd,#0
    words, first = [], True
    for hw in range(4):
        chunk = (v >> (hw * 16)) & 0xFFFF
        if chunk == 0:
            continue
        if first:
            words.append(movz(rd, chunk, hw=hw, w=w))
            first = False
        else:
            words.append(movk(rd, chunk, hw=hw, w=w))
    if first:
        words.append(mov_zero(rd, w))
    return words

# -------------------------------------------------------------- ADD/SUB imm
ADD_IMM  = (0x11000000, 0x91000000)
SUB_IMM  = (0x51000000, 0xD1000000)
SUBS_IMM = (0x71000000, 0xF1000000)
ADDS_IMM = (0x31000000, 0xB1000000)

def addsub_imm(op, rd, rn, imm, w=False, sh=0):
    """op in add/sub/subs/adds; imm 0..4095; sh in {0,12}."""
    b32, b64 = {"add": ADD_IMM, "sub": SUB_IMM, "subs": SUBS_IMM,
                "adds": ADDS_IMM}[op]
    return (b32 if w else b64) | ((sh // 12) << 22) | ((imm & 0xFFF) << 10) | \
           ((rn & 31) << 5) | (rd & 31)

# ------------------------------------------------------------------ LDR/STR
# unsigned scaled immediate: base | (imm12<<10) | (Rn<<5) | Rt, imm12=disp//scale
LDR_U = {8: 0x39400000, 16: 0x79400000, 32: 0xB9400000, 64: 0xF9400000}
STR_U = {8: 0x39000000, 16: 0x79000000, 32: 0xB9000000, 64: 0xF9000000}
# signed-offload scaled loads (sign-extend): +0x00800000 over LDR_U
LDRS_SIGNED = {8: 0x39800000, 16: 0x79800000, 32: 0xB9800000}  # LDRSB/LDRSH/LDRSW
# unscaled (LDUR/STUR): imm9 signed bytes (-256..255), no scale
STUR_U = {8: 0x38000000, 16: 0x78000000, 32: 0xB8000000, 64: 0xF8000000}
LDUR_U  = {w: v + 0x00400000 for w, v in STUR_U.items()}
# register offset (no shift): [Rn, Rm]; implicit-scale form (S=1) = +0x1000
LDR_R = {8: 0x38606800, 16: 0x78606800, 32: 0xB8606800, 64: 0xF8606800}
STR_R = {8: 0x38206800, 16: 0x78206800, 32: 0xB8206800, 64: 0xF8206800}
SCALE = {8: 1, 16: 2, 32: 4, 64: 8}

def ldr_u(width, rt, rn, disp):
    imm = disp // SCALE[width]
    assert 0 <= imm <= 4095
    return LDR_U[width] | ((imm & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)

def str_u(width, rt, rn, disp):
    imm = disp // SCALE[width]
    assert 0 <= imm <= 4095
    return STR_U[width] | ((imm & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)

def ldur(width, rt, rn, disp):
    assert -256 <= disp <= 255
    return LDUR_U[width] | ((disp & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)

def stur(width, rt, rn, disp):
    assert -256 <= disp <= 255
    return STUR_U[width] | ((disp & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31)

def ldr_reg(width, rt, rn, rm, implicit_scale=False):
    base = LDR_R[width] | (1 << 12) if implicit_scale else LDR_R[width]
    return base | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)

def str_reg(width, rt, rn, rm, implicit_scale=False):
    base = STR_R[width] | (1 << 12) if implicit_scale else STR_R[width]
    return base | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)

def mem_ld_st(width, rt, rn, disp, store, index=None, scale=1):
    """uasm mem-operand load/store.  index/scale: None or register+offset.
    Returns list of words (index path prepends scratch-offset computation)."""
    words = []
    if index is not None:
        # off = index*scale + disp computed in x16
        words.append(mov_reg(16, index))       # mov_reg returns one word (not a list)
        if scale != 1:
            words.append(lsl_imm(16, 16, scale.bit_length() - 1))
        if disp != 0:
            if abs(disp) <= 4095:
                words.append(addsub_imm("add" if disp > 0 else "sub", 16, 16,
                                        abs(disp)))
            else:
                words += mov_imm(17, abs(disp))
                words.append(shifted("add" if disp > 0 else "sub", 16, 16, 17))
        rn = 31 if rn == -1 else rn
        words.append(ldr_reg(width, rt, rn, 16) if not store
                     else str_reg(width, rt, rn, 16))
        return words
    rn = 31 if rn == -1 else rn
    if disp == 0:
        words.append((LDR_U if not store else STR_U)[width] | ((rn & 31) << 5) | (rt & 31))
    elif disp > 0:
        words.append(ldr_u(width, rt, rn, disp) if not store else str_u(width, rt, rn, disp))
    else:
        words.append(ldur(width, rt, rn, disp) if not store else stur(width, rt, rn, disp))
    return words

# ---------------------------------------------------------------- MADD/MSUB
def madd(rd, rn, rm, ra, w=False):
    base = 0x1B000000 if w else 0x9B000000
    return base | ((rm & 31) << 16) | ((ra & 31) << 10) | \
           ((rn & 31) << 5) | (rd & 31)

def msub(rd, rn, rm, ra, w=False):
    return madd(rd, rn, rm, ra, w) | (1 << 15)   # gas-verified: MSUB flag = bit15

# ---------------------------------------------------------------- UDIV/SDIV
def udiv_sdiv(op, rd, rn, rm, w=False):
    base = (0x1AC00000 if w else 0x9AC00000)
    field = 2 if op == "udiv" else 3
    return base | (field << 10) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)

def div_seq(op, rd, rm, w=False):
    """x86 div/idiv r32/r64: dividend implicit (rd:rd+1 pair -> here rd only,
    x86 edx:eax semantics with edx assumed 0 / sign-extended by cdq).
    quotient -> rd, remainder -> rd2 (x2).  scratch x16.
    Returns instruction list."""
    rd2 = 2
    words = [udiv_sdiv(op, 16, rd, rm, w),
             msub(rd2, rm, 16, rd, w),
             mov_reg(rd, 16, w)]
    return words

# ------------------------------------------------------- bitfield (UBFM/SBFM)
UBFM = {True: 0x53000000, False: 0xD3400000}   # {w: base}  (w=True -> 32-bit)
SBFM = {True: 0x13000000, False: 0x93400000}

def ubfm(rd, rn, immr, imms, w=False):
    return UBFM[w] | ((immr & 0x3F) << 16) | ((imms & 0x3F) << 10) | \
           ((rn & 31) << 5) | (rd & 31)

def sbfm(rd, rn, immr, imms, w=False):
    return SBFM[w] | ((immr & 0x3F) << 16) | ((imms & 0x3F) << 10) | \
           ((rn & 31) << 5) | (rd & 31)

def lsl_imm(rd, rn, n, w=False):
    size = 32 if w else 64
    return ubfm(rd, rn, (size - n) % size, (size - 1 - n) % size, w)

def lsr_imm(rd, rn, n, w=False):
    size = 32 if w else 64
    return ubfm(rd, rn, n % size, size - 1, w)

def asr_imm(rd, rn, n, w=False):
    size = 32 if w else 64
    return sbfm(rd, rn, n % size, size - 1, w)

def sxtw(rd, rm):  return sbfm(rd, rm, 0, 31)       # SXTW Xd, Wm
def sxtx(rd, rm):  return sbfm(rd, rm, 0, 63)       # SXTX Xd, Xm

# ---------------------------------------------------------- variable shifts
def var_shift(op, rd, rn, rm, w=False):
    base = (0x1AC00000 if w else 0x9AC00000)
    field = {"lslv": 8, "lsrv": 9, "asrv": 0x0A}[op]
    return base | (field << 10) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)

# ----------------------------------------------------------------- branches
def b(target, here):
    off = (target - here) // 4
    assert -(1 << 25) <= off < (1 << 25)
    return 0x14000000 | (off & 0x03FFFFFF)

def bl(target, here):
    off = (target - here) // 4
    assert -(1 << 25) <= off < (1 << 25)
    return 0x94000000 | (off & 0x03FFFFFF)

COND = {"eq": 0, "ne": 1, "hs": 2, "cs": 2, "lo": 3, "cc": 3, "mi": 4, "pl": 5,
        "vs": 6, "vc": 7, "hi": 8, "ls": 9, "ge": 10, "lt": 11, "gt": 12, "le": 13}

def bcond(cond, target, here):
    off = (target - here) // 4
    assert -(1 << 18) <= off < (1 << 18)
    return 0x54000000 | ((off & 0x7FFFF) << 5) | (COND[cond] & 0xF)

RET   = 0xD65F03C0
NOP   = 0xD503201F
WFE   = 0xD503205F
UDF   = 0x00000000

def svc(imm=0):
    return 0xD4000001 | ((imm & 0xFFFF) << 5)

# ----------------------------------------------------------------- STP / LDP
def stp_pre(rt1, rt2, rn, imm_bytes, w=False):
    """STP rt1, rt2, [rn, #imm]!  (pre-index writeback).  imm scale = size."""
    scale = 4 if w else 8
    imm7 = imm_bytes // scale
    base = (0x29800000 if w else 0xA9800000)
    return base | ((imm7 & 0x7F) << 15) | ((rt2 & 31) << 10) | \
           ((rn & 31) << 5) | (rt1 & 31)

def ldp_post(rt1, rt2, rn, imm_bytes, w=False):
    """LDP rt1, rt2, [rn], #imm  (post-index)."""
    scale = 4 if w else 8
    imm7 = imm_bytes // scale
    base = (0x28C00000 if w else 0xA8C00000)
    return base | ((imm7 & 0x7F) << 15) | ((rt2 & 31) << 10) | \
           ((rn & 31) << 5) | (rt1 & 31)

# =============================================================== gas harness
def gas_words(lines):
    src = ".text\n" + "\n".join("    " + l for l in lines) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
        f.write(src)
        p = f.name
    out = p + ".o"
    r = subprocess.run([AS, p, "-o", out], capture_output=True, text=True)
    if r.returncode != 0:
        os.unlink(p)
        return None, r.stderr
    d = subprocess.run(["objdump", "-d", out], capture_output=True, text=True)
    words = []
    for ln in d.stdout.splitlines():
        if "\t" in ln:
            for seg in ln.split("\t"):
                seg = seg.strip()
                if seg and len(seg) >= 8 and len(seg) % 8 == 0 and \
                   all(c in "0123456789abcdef" for c in seg):
                    words.extend(int(seg[i:i+8], 16) for i in range(0, len(seg), 8))
    os.unlink(p)
    if os.path.exists(out):
        os.unlink(out)
    return words, None

# (gas line, expected words) — every form uasm.S can emit
CORPUS = [
    # data movement
    ("mov x0, x1",             [lambda: mov_reg(0, 1)]),
    ("mov w0, w1",             [lambda: mov_reg(0, 1, w=True)]),
    ("mov x0, #0",             [lambda: mov_zero(0)]),
    ("mov x0, #0x1234",        [lambda: mov_imm(0, 0x1234)]),
    ("mov w0, #0xABCD",        [lambda: mov_imm(0, 0xABCD, w=True)]),
    ("mov w0, #-1",            [lambda: mov_imm(0, 0xFFFFFFFF, w=True)]),
    ("mov x0, #-1",            [lambda: mov_imm(0, 0xFFFFFFFFFFFFFFFF)]),
    ("mov x0, #0x10000",       [lambda: mov_imm(0, 0x10000)]),
    ("movz x0, #0x5678",       [lambda: movz(0, 0x5678)]),
    ("movk x0, #0x1234, lsl #16", [lambda: movk(0, 0x1234, hw=1)]),
    ("movk x0, #0x1234, lsl #48", [lambda: movk(0, 0x1234, hw=3)]),
    ("ldr x0, [x1]",           [lambda: ldr_u(64, 0, 1, 0)]),
    ("ldr w0, [x1, #8]",       [lambda: ldr_u(32, 0, 1, 8)]),
    ("ldr x0, [x1, #4096]",    [lambda: ldr_u(64, 0, 1, 4096)]),
    ("ldrb w0, [x1, #3]",      [lambda: ldr_u(8, 0, 1, 3)]),
    ("ldrh w0, [x1, #2]",      [lambda: ldr_u(16, 0, 1, 2)]),
    ("ldrsw x0, [x1]",         [lambda: LDRS_SIGNED[32] | (1 << 5)]),
    ("ldr x0, [x1, #-8]",      [lambda: ldur(64, 0, 1, -8)]),
    ("ldr x0, [x1, #-256]",    [lambda: ldur(64, 0, 1, -256)]),
    ("str x0, [x1]",           [lambda: str_u(64, 0, 1, 0)]),
    ("str w0, [x1, #12]",      [lambda: str_u(32, 0, 1, 12)]),
    ("strb w0, [x1, #1]",      [lambda: str_u(8, 0, 1, 1)]),
    ("str x0, [x1, #-248]",    [lambda: stur(64, 0, 1, -248)]),
    ("ldr x0, [x1, x2]",       [lambda: ldr_reg(64, 0, 1, 2)]),
    ("ldr w0, [x1, x2, lsl #2]", [lambda: ldr_reg(32, 0, 1, 2, implicit_scale=True)]),
    ("str x0, [x1, x2]",       [lambda: str_reg(64, 0, 1, 2)]),
    # ALU shifted-register
    ("add x0, x1, x2",         [lambda: shifted("add", 0, 1, 2)]),
    ("add w0, w1, w2",         [lambda: shifted("add", 0, 1, 2, w=True)]),
    ("and x0, x1, x2",         [lambda: shifted("and", 0, 1, 2)]),
    ("and w0, w1, w2",         [lambda: shifted("and", 0, 1, 2, w=True)]),
    ("eor x0, x1, x2",         [lambda: shifted("eor", 0, 1, 2)]),
    ("eor w0, w1, w2",         [lambda: shifted("eor", 0, 1, 2, w=True)]),
    ("orr x0, x1, x2",         [lambda: shifted("orr", 0, 1, 2)]),
    ("sub w0, w1, w2",         [lambda: shifted("sub", 0, 1, 2, w=True)]),
    ("cmp x0, x1",             [lambda: cmp_reg(0, 1)]),
    ("cmp w0, w1",             [lambda: cmp_reg(0, 1, w=True)]),
    ("tst x0, x1",             [lambda: tst(0, 1)]),
    ("tst w0, w1",             [lambda: tst(0, 1, w=True)]),
    ("mvn x0, x1",             [lambda: mvn(0, 1)]),
    ("mvn w0, w1",             [lambda: mvn(0, 1, w=True)]),
    ("neg x0, x1",             [lambda: neg(0, 1)]),
    ("neg w0, w1",             [lambda: neg(0, 1, w=True)]),
    # ADD/SUB immediate
    ("add x0, x1, #5",         [lambda: addsub_imm("add", 0, 1, 5)]),
    ("sub x0, x1, #4095",      [lambda: addsub_imm("sub", 0, 1, 4095)]),
    ("add x0, x1, #1, lsl #12", [lambda: addsub_imm("add", 0, 1, 1, sh=12)]),
    ("sub w0, w1, #1",         [lambda: addsub_imm("sub", 0, 1, 1, w=True)]),
    ("cmp w0, #3",             [lambda: addsub_imm("subs", 31, 0, 3, w=True)]),
    ("cmp x0, #4095",          [lambda: addsub_imm("subs", 31, 0, 4095)]),
    # multiply / divide
    ("madd x0, x1, x2, xzr",   [lambda: madd(0, 1, 2, 31)]),
    ("madd w0, w1, w2, wzr",   [lambda: madd(0, 1, 2, 31, w=True)]),
    ("msub x0, x1, x2, x3",    [lambda: msub(0, 1, 2, 3)]),
    ("msub w0, w1, w2, w3",    [lambda: msub(0, 1, 2, 3, w=True)]),
    ("udiv w0, w1, w2",        [lambda: udiv_sdiv("udiv", 0, 1, 2, w=True)]),
    ("udiv x0, x1, x2",        [lambda: udiv_sdiv("udiv", 0, 1, 2)]),
    ("sdiv x0, x1, x2",        [lambda: udiv_sdiv("sdiv", 0, 1, 2)]),
    ("sdiv w0, w1, w2",        [lambda: udiv_sdiv("sdiv", 0, 1, 2, w=True)]),
    # shifts (immediate via bitfield)
    ("lsl x0, x1, #3",         [lambda: lsl_imm(0, 1, 3)]),
    ("lsl x0, x1, #1",         [lambda: lsl_imm(0, 1, 1)]),
    ("lsl x0, x1, #63",        [lambda: lsl_imm(0, 1, 63)]),
    ("lsr x0, x1, #5",         [lambda: lsr_imm(0, 1, 5)]),
    ("lsr x0, x1, #63",        [lambda: lsr_imm(0, 1, 63)]),
    ("asr x0, x1, #7",         [lambda: asr_imm(0, 1, 7)]),
    ("asr x0, x1, #63",        [lambda: asr_imm(0, 1, 63)]),
    ("lsl w0, w1, #3",         [lambda: lsl_imm(0, 1, 3, w=True)]),
    ("lsr w0, w1, #1",         [lambda: lsr_imm(0, 1, 1, w=True)]),
    ("asr w0, w1, #31",        [lambda: asr_imm(0, 1, 31, w=True)]),
    # variable shifts
    ("lslv x0, x1, x2",        [lambda: var_shift("lslv", 0, 1, 2)]),
    ("lsrv x0, x1, x2",        [lambda: var_shift("lsrv", 0, 1, 2)]),
    ("asrv x0, x1, x2",        [lambda: var_shift("asrv", 0, 1, 2)]),
    ("lslv w0, w1, w2",        [lambda: var_shift("lslv", 0, 1, 2, w=True)]),
    # sign/zero extend
    ("sxtw x0, w1",            [lambda: sxtw(0, 1)]),
    ("sbfm x0, x1, #0, #63",   [lambda: sxtx(0, 1)]),
    ("uxtb w0, w1",            [lambda: ubfm(0, 1, 0, 7, w=True)]),
    ("uxth w0, w1",            [lambda: ubfm(0, 1, 0, 15, w=True)]),
    # branches
    ("b #8",                   [lambda: b(8, 0)]),
    ("bl #16",                 [lambda: bl(16, 0)]),
    ("b.eq #4",                [lambda: bcond("eq", 4, 0)]),
    ("b.ne #4",                [lambda: bcond("ne", 4, 0)]),
    ("b.hi #4",                [lambda: bcond("hi", 4, 0)]),
    ("b.ls #4",                [lambda: bcond("ls", 4, 0)]),
    ("b.ge #4",                [lambda: bcond("ge", 4, 0)]),
    ("b.lt #4",                [lambda: bcond("lt", 4, 0)]),
    ("b.gt #4",                [lambda: bcond("gt", 4, 0)]),
    ("b.le #4",                [lambda: bcond("le", 4, 0)]),
    ("b.mi #4",                [lambda: bcond("mi", 4, 0)]),
    ("b.pl #4",                [lambda: bcond("pl", 4, 0)]),
    ("b.hs #4",                [lambda: bcond("hs", 4, 0)]),
    ("b.lo #4",                [lambda: bcond("lo", 4, 0)]),
    # specials
    ("ret",                    [lambda: RET]),
    ("nop",                    [lambda: NOP]),
    ("wfe",                    [lambda: WFE]),
    ("svc #0",                 [lambda: svc(0)]),
    ("svc #7",                 [lambda: svc(7)]),
    # stack
    ("stp x0, xzr, [sp, #-16]!", [lambda: stp_pre(0, 31, 31, -16)]),
    ("ldp x0, xzr, [sp], #16",   [lambda: ldp_post(0, 31, 31, 16)]),
    ("stp w0, wzr, [sp, #-16]!", [lambda: stp_pre(0, 31, 31, -16, w=True)]),
    ("ldp w0, wzr, [sp], #16",   [lambda: ldp_post(0, 31, 31, 16, w=True)]),
]

def main():
    fails = 0
    for text, fns in CORPUS:
        exp = []
        for f in fns:
            v = f()
            if isinstance(v, list):
                exp.extend(v)
            else:
                exp.append(v)
        exp = [e & 0xFFFFFFFF for e in exp]
        got, err = gas_words([text])
        if got is None:
            print("GAS-FAIL  %-34s %s" % (text, (err or "").strip().splitlines()[-1] if err else "?"))
            fails += 1
            continue
        if got == exp:
            print("ok        %-34s %s" % (text, " ".join("%08X" % w for w in got)))
        else:
            fails += 1
            print("MISMATCH  %-34s" % text)
            print("   gas: %s" % " ".join("%08X" % w for w in got))
            print("   ref: %s" % " ".join("%08X" % w for w in exp))
    print("\n%d/%d corpus forms match gas" % (len(CORPUS) - fails, len(CORPUS)))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())