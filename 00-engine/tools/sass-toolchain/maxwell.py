"""Maxwell GM107 (SM50, Quadro K2200) instruction forms, decoder and assembler.

Maxwell instructions are 64-bit words. Code is laid out in 32-byte bundles: a
64-bit scheduling control word, then three 64-bit instructions. The control
word holds three 21-bit schedule fields (bits 21*k .. 21*k+20 for slot k),
with bit 63 = 0. Each 21-bit schedule field encodes:
  stall[3:0] | (noyield<<4) | (wr<<5) | (rd<<8) | (wait<<11) | (reuse<<17)

nvdisasm numbers instructions by byte address, so the first instruction of a
bundle is at bundle+8. Branch targets are byte addresses relative to pc+8;
branching to the start of a bundle targets the bundle's control word address.
"""
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from isa import FLOAT, NUMBER, PREDICATE, REGISTER, SPECIAL

WORD = (1 << 64) - 1
BUNDLE = 3
SCHED_MASK = (1 << 21) - 1


@dataclass(frozen=True)
class Field:
    pos: int
    width: int
    kind: str
    sign: int = 0

    @property
    def bits(self):
        return self.width + (1 if self.sign else 0)

    @property
    def mask(self):
        m = ((1 << self.width) - 1) << self.pos
        return m | (1 << self.sign if self.sign else 0)

    def insert(self, n):
        word = (n & ((1 << self.width) - 1)) << self.pos
        if self.sign:
            word |= (n >> self.width & 1) << self.sign
        return word

    def extract(self, word):
        n = word >> self.pos & ((1 << self.width) - 1)
        if self.sign:
            n |= (word >> self.sign & 1) << self.width
        return n

    def parse(self, token, pc, labels):
        upper = token.upper()
        if self.kind == "reg":
            n = 255 if upper == "RZ" else int(token[1:])
        elif self.kind == "pred":
            n = 7 if upper == "PT" else int(token[1:])
        elif self.kind == "npred":
            neg = token.startswith("!")
            body = upper.lstrip("!")
            n = (7 if body == "PT" else int(body[1:])) | (8 if neg else 0)
        elif self.kind == "special":
            n = next((i for i, name in SPECIAL.items() if name == upper), None)
            if n is None:
                raise ValueError(f"unknown special register {token}")
        elif self.kind in ("fimm", "f32"):
            n = float_bits(token)
            if self.kind == "fimm":
                if n & 0xfff:
                    raise ValueError(f"{token} needs more than 20 bits of FP32; use MOV32I")
                n >>= 12
        elif self.kind == "target" and token in labels:
            n = labels[token] - (pc + 8)
        else:
            n = int(token, 0)
            if self.kind == "target":
                n -= pc + 8
        if self.kind == "cbuf":
            if n % 4:
                raise ValueError(f"unaligned constant address {token}")
            n //= 4
        if self.kind == "target" and n % 8:
            raise ValueError(f"unaligned branch target {token}")
        if self.kind == "target" and (pc + 8 + n) % 32 == 8:
            raise ValueError(f"branch target {token} skips its bundle's control word; use {pc + n:#x}")
        limit = 1 << self.bits
        if self.kind in ("simm", "cbuf", "target"):
            lower, upper_bound = -(limit // 2), limit // 2
        elif self.kind in ("uimm", "offset"):
            lower, upper_bound = -(limit // 2), limit
        else:
            lower, upper_bound = 0, limit
        if not lower <= n < upper_bound:
            raise ValueError(f"{token} exceeds {self.bits}-bit {self.kind} field")
        return n % limit

    def format(self, n, pc):
        if self.kind == "reg":
            return "RZ" if n == 255 else f"R{n}"
        if self.kind == "pred":
            return "PT" if n == 7 else f"P{n}"
        if self.kind == "npred":
            body = "PT" if n & 7 == 7 else f"P{n & 7}"
            return ("!" if n & 8 else "") + body
        if self.kind == "special":
            if n not in SPECIAL:
                raise ValueError(f"unsupported S2R special register {n:#x}")
            return SPECIAL[n]
        if self.kind in ("fimm", "f32"):
            return float_text(n << 12 if self.kind == "fimm" else n)
        if self.kind == "cbuf":
            if n >> (self.bits - 1):
                n -= 1 << self.bits
            return hex(n * 4)
        if self.kind in ("simm", "target"):
            if n >> (self.bits - 1):
                n -= 1 << self.bits
            return hex(pc + 8 + n) if self.kind == "target" else hex(n)
        if self.kind == "offset":
            if n >> (self.bits - 1):
                n -= 1 << self.bits
            return hex(n)
        return hex(n)


def float_bits(token):
    low = token.lower().lstrip("+")
    if "0x" in low:
        return int(token, 16) & 0xffffffff
    if low in ("inf", "infinity"):
        return 0x7f800000
    if low in ("-inf", "-infinity"):
        return 0xff800000
    if "qnan" in low or "snan" in low or "nan" in low:
        return 0xffc00000 if low.startswith("-") else 0x7fc00000
    return struct.unpack("<I", struct.pack("<f", float(token)))[0]


def float_text(bits):
    """FP32 bits as nvdisasm prints them. It drops a NaN's payload; hex keeps it."""
    if bits & 0x7fffffff >= 0x7f800000:
        names = {0x7f800000: "+INF", 0xff800000: "-INF", 0x7fc00000: "+QNAN", 0xffc00000: "-QNAN"}
        return names.get(bits, hex(bits))
    if bits == 0x80000000:
        return "-0.0"
    value, = struct.unpack("<f", struct.pack("<I", bits))
    return f"{value:.20e}" if abs(value) >= 1e9 else f"{value:.20g}"


GUARD = Field(16, 4, "npred")
FIELDS = {
    "D": Field(0, 8, "reg"),
    "A": Field(8, 8, "reg"),
    "B": Field(20, 8, "reg"),
    "C": Field(39, 8, "reg"),
    "P": Field(3, 3, "pred"),
    "Q": Field(0, 3, "pred"),
    "R": Field(39, 4, "npred"),
    "K": Field(20, 14, "cbuf"),
    "Bank": Field(34, 5, "uint"),
    "I": Field(20, 19, "simm", sign=56),
    "I16": Field(20, 16, "uimm"),
    "F": Field(20, 19, "fimm", sign=56),
    "I32": Field(20, 32, "offset"),
    "U32": Field(20, 32, "uimm"),
    "F32": Field(20, 32, "f32"),
    "Off24": Field(20, 24, "offset"),
    "T": Field(20, 24, "target"),
    "S": Field(20, 8, "special"),
    "U5": Field(20, 5, "uint"),
    "ShAmt": Field(39, 5, "uint"),
    "ShflW": Field(20, 5, "uint"),
    "ShflM": Field(34, 5, "uint"),
    "Z": Field(48, 3, "pred"),
}

PATTERNS = {
    "reg": REGISTER,
    "pred": PREDICATE,
    "npred": rf"!?{PREDICATE}",
    "special": r"SR_[\w.]+",
    "fimm": rf"(?:{FLOAT}|[+-]?(?:QNAN|SNAN|NAN|INF))",
    "f32": rf"(?:{FLOAT}|[+-]?(?:QNAN|SNAN|NAN|INF))",
    "target": rf"(?:{NUMBER}|[A-Za-z_]\w*)",
}


def token_pattern(field):
    return PATTERNS.get(field.kind, NUMBER)


class Form:
    def __init__(self, name, base, template="", guarded=True):
        self.name = name
        self.base = base
        self.template = template
        self.guarded = guarded
        self.keys = re.findall(r"\{([A-Za-z0-9_]+)\}", template)
        used = GUARD.mask if guarded else 0
        for key in self.keys:
            used |= FIELDS[key].mask
        self.mask = WORD & ~used
        self.regex = compile_template(name, template)


def compile_template(name, template):
    parts = [re.escape(name)]
    if template:
        pos = 0
        body = []
        for m in re.finditer(r"\{([A-Za-z0-9_]+)\}", template):
            lit = template[pos:m.start()]
            if lit:
                body.append(re.sub(r"\\ +", r"\\s*", re.escape(lit)))
            key = m[1]
            body.append(rf"(?P<{key}>{token_pattern(FIELDS[key])})")
            pos = m.end()
        tail = template[pos:]
        if tail:
            body.append(re.sub(r"\\ +", r"\\s*", re.escape(tail)))
        parts.append(r"\s+" + "".join(body))
    return re.compile("^" + "".join(parts) + "$", re.I)


# nvdisasm leaves out a zero offset, an RZ base and these forms' last operand when it is zero.
MEMORY = ("LDG.", "LDS.", "STG.", "STS")
OPTIONAL_TAIL = (("LEA ", 3), ("BAR.SYNC ", 1))


def shorten(op):
    """The full operand list of an instruction as nvdisasm prints it."""
    if op.startswith(MEMORY):
        op = re.sub(r"\[(R\w+)\+0x0\]", r"[\1]", op)
        return re.sub(r"\[RZ\+(-?0x\w+)\]", lambda m: f"[{int(m[1], 16) % (1 << 24):#x}]", op)
    for name, last in OPTIONAL_TAIL:
        if op.startswith(name) and op.count(",") == last:
            return op.removesuffix(", 0x0")
    return op


def expand(op):
    """The inverse of shorten."""
    if op.upper().startswith(MEMORY):
        op = re.sub(rf"\[\s*({REGISTER})\s*\]", r"[\1+0x0]", op, flags=re.I)
        return re.sub(rf"\[\s*({NUMBER})\s*\]", r"[RZ+\1]", op)
    for name, last in OPTIONAL_TAIL:
        if op.upper().startswith(name) and op.count(",") == last - 1:
            return op + ", 0x0"
    return op


FORMS = []


def add(name, base, template="", guarded=True):
    FORMS.append(Form(name, base, template, guarded))


# --- Core control & system ---
add("NOP",       0x50b0000000000f00, "", guarded=True)
add("EXIT",      0xe30000000000000f, "", guarded=True)
add("SSY",       0xe290000000000000, "{T}", guarded=False)
add("SYNC",      0xf0f800000000000f, "", guarded=True)
add("BRA",       0xe24000000000000f, "{T}", guarded=True)
add("BAR.SYNC",  0xf0a81b8000000000, "0x0, {U5}", guarded=True)
add("MEMBAR.CTA",0xef98000000000000, "", guarded=True)
add("S2R",       0xf0c8000000000000, "{D}, {S}", guarded=True)
add("DEPBAR.LE", 0xf0f0000034000000, "SB5, {U5}", guarded=True)

# --- Move & constants ---
add("MOV",       0x5c98078000000000, "{D}, {B}", guarded=True)
add("MOV",       0x4c98078000000000, "{D}, c[0x0][{K}]", guarded=True)
add("MOV32I",    0x010000000000f000, "{D}, {U32}", guarded=True)
add("SEL",       0x5ca0000000000000, "{D}, {A}, {B}, {R}", guarded=True)
add("SEL",       0x4ca0000000000000, "{D}, {A}, c[0x0][{K}], {R}", guarded=True)

# --- Integer ALU ---
add("IADD",      0x5c10000000000000, "{D}, {A}, {B}", guarded=True)
add("IADD",      0x3810000000000000, "{D}, {A}, {I}", guarded=True)
add("IADD",      0x4c10000000000000, "{D}, {A}, c[0x0][{K}]", guarded=True)
add("IADD",      0x5c10800000000000, "{D}.CC, {A}, {B}", guarded=True)
add("IADD",      0x4c10800000000000, "{D}.CC, {A}, c[0x0][{K}]", guarded=True)
add("IADD.X",    0x5c10080000000000, "{D}, {A}, {B}", guarded=True)
add("IADD.X",    0x4c10080000000000, "{D}, {A}, c[0x0][{K}]", guarded=True)
add("ISCADD",    0x4c18000000000000, "{D}, {A}, c[0x0][{K}], {ShAmt}", guarded=True)
add("ISCADD",    0x4c18800000000000, "{D}.CC, {A}, c[0x0][{K}], {ShAmt}", guarded=True)
add("SHL",       0x3848000000000000, "{D}, {A}, {U5}", guarded=True)
add("SHR.U32",   0x3828000000000000, "{D}, {A}, {U5}", guarded=True)
add("SHR.U32",   0x5c28000000000000, "{D}, {A}, {B}", guarded=True)
add("SHR",       0x3829000000000000, "{D}, {A}, {U5}", guarded=True)
add("LOP.AND",   0x5c47000000000000, "{D}, {A}, {B}", guarded=True)
add("LOP.AND",   0x3847000000000000, "{D}, {A}, {I}", guarded=True)
add("LOP.OR",    0x5c47020000000000, "{D}, {A}, {B}", guarded=True)
add("LOP.OR",    0x3847020000000000, "{D}, {A}, {I}", guarded=True)
add("LOP32I.AND", 0x0400000000000000, "{D}, {A}, {U32}", guarded=True)
add("IADD32I",    0x1c00000000000000, "{D}, {A}, {I32}", guarded=True)
add("IADD32I",    0x1c10000000000000, "{D}.CC, {A}, {I32}", guarded=True)
add("FMUL32I",    0x1e00000000000000, "{D}, {A}, {F32}", guarded=True)
add("BFI",        0x36f0000000000000, "{D}, {A}, {I16}, {C}", guarded=True)
add("LEA",        0x4bd7000000000000, "{D}, {A}, c[0x0][{K}], {ShAmt}", guarded=True)
add("ICMP.EQ",    0x4b45000000000000, "{D}, {A}, c[0x0][{K}], {C}", guarded=True)
add("ICMP.EQ",    0x5b45000000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("IADD3",      0x5cc0000000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("IADD3",      0x5cc2000000000000, "{D}, {A}, {B}, -{C}", guarded=True)
add("ISCADD",     0x5c18000000000000, "{D}, {A}, {B}, {ShAmt}", guarded=True)
add("ISCADD",     0x5c18800000000000, "{D}.CC, {A}, {B}, {ShAmt}", guarded=True)
add("LOP.XOR",   0x3847040000000000, "{D}, {A}, {I}", guarded=True)

# --- XMAD (Maxwell 16x16->32 multiply-add) ---
add("XMAD",      0x5b00000000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("XMAD",      0x4e00000000000000, "{D}, {A}, c[0x0] [{K}], {C}", guarded=True)
add("XMAD",      0x5100000000000000, "{D}, {A}, {C}, c[0x0][{K}]", guarded=True)
add("LOP.XOR",   0x5c47040000000000, "{D}, {A}, {B}", guarded=True)
add("XMAD.MRG",  0x4f10000000000000, "{D}, {A}, c[0x0] [{K}].H1, {C}", guarded=True)
add("XMAD.CHI",  0x5b28000000000000, "{D}, {A}.H1, {B}, {C}", guarded=True)
add("XMAD",      0x5b20000000000000, "{D}, {A}.H1, {B}, {C}", guarded=True)
add("XMAD",      0x5b20000800000000, "{D}, {A}.H1, {B}.H1, {C}", guarded=True)
add("XMAD.MRG",  0x5b00002000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("XMAD.MRG",  0x5b00002800000000, "{D}, {A}, {B}.H1, {C}", guarded=True)
add("XMAD",      0x5b00000800000000, "{D}, {A}, {B}.H1, {C}", guarded=True)
add("XMAD.PSL",  0x3600001000000000, "{D}, {A}, {I16}, {C}", guarded=True)
add("XMAD.PSL",  0x3620001000000000, "{D}, {A}.H1, {I16}, {C}", guarded=True)
add("XMAD.PSL.CBCC", 0x5b30001800000000, "{D}, {A}.H1, {B}.H1, {C}", guarded=True)

# --- Integer & FP32 Predicates ---
add("ISETP.GE.U32.AND", 0x5b6c000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("ISETP.GE.U32.AND", 0x4b6c000000000000, "{P}, {Q}, {A}, c[0x0][{K}], {R}", guarded=True)
add("ISETP.GE.AND",     0x366d000000000000, "{P}, {Q}, {A}, {I}, {R}", guarded=True)
add("ISETP.LT.AND",     0x5b63000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("ISETP.LT.AND",     0x3663000000000000, "{P}, {Q}, {A}, {I}, {R}", guarded=True)
add("ISETP.EQ.AND",     0x5b65000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("ISETP.EQ.AND",     0x3665000000000000, "{P}, {Q}, {A}, {I}, {R}", guarded=True)

add("FSETP.GT.AND",     0x5bb4000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("FSETP.GT.AND",     0x4bb4000000000000, "{P}, {Q}, {A}, c[0x0][{K}], {R}", guarded=True)
add("FSETP.GT.AND",     0x36b4000000000000, "{P}, {Q}, {A}, {F}, {R}", guarded=True)

# --- FP32 Arithmetic, Conversions & MUFU ---
add("FADD",      0x5c58000000000000, "{D}, {A}, {B}", guarded=True)
add("FADD",      0x5c58200000000000, "{D}, {A}, -{B}", guarded=True)
add("FADD",      0x5c59000000000000, "{D}, -{A}, {B}", guarded=True)
add("FADD",      0x3858000000000000, "{D}, {A}, {F}", guarded=True)
add("FADD",      0x4c58000000000000, "{D}, {A}, c[0x0][{K}]", guarded=True)
add("FMUL",      0x5c68000000000000, "{D}, {A}, {B}", guarded=True)
add("FMUL",      0x3868000000000000, "{D}, {A}, {F}", guarded=True)
add("FMUL",      0x4c68000000000000, "{D}, {A}, c[0x0][{K}]", guarded=True)
add("FFMA",      0x5980000000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("FFMA",      0x5180000000000000, "{D}, {A}, {C}, c[0x0][{K}]", guarded=True)
add("XMAD.CBCC", 0x5b10000000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("ISETP.GE.U32.AND", 0x366c000000000000, "{P}, {Q}, {A}, {I}, {R}", guarded=True)
add("ISETP.NE.AND", 0x4b6b000000000000, "{P}, {Q}, {A}, c[0x0][{K}], {R}", guarded=True)
add("ISETP.NE.AND", 0x5b6b000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("FSETP.EQ.AND", 0x5bb2000000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("FSETP.GT.OR",  0x5bb4200000000000, "{P}, {Q}, {A}, {B}, {R}", guarded=True)
add("FMNMX",     0x3860000000000000, "{D}, {A}, {F}, {R}", guarded=True)
add("I2F.F32.S8", 0x5cb8000000002200, "{D}, {B}", guarded=True)
add("I2F.F32.S8", 0x5cb8020000002200, "{D}, {B}.B1", guarded=True)
add("I2F.F32.S8", 0x5cb8040000002200, "{D}, {B}.B2", guarded=True)
add("I2F.F32.S8", 0x5cb8060000002200, "{D}, {B}.B3", guarded=True)
add("IADD3.RS",  0x5cc0002000000000, "{D}, {A}, {B}, {C}", guarded=True)
add("LDG.E.CI.S8",  0xeed1a00000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.CI.U16", 0xeed2a00000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.CI.64",  0xeed5a00000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.CI.128", 0xeed6a00000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDS.U.128", 0xef4e100000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("STS.64",    0xef5d000000000000, "[{A}+{Off24}], {D}", guarded=True)
add("I2F.F32.S32", 0x5cb8000000002a00, "{D}, {B}", guarded=True)
add("F2F.F32.F16", 0x5ca8000000000600, "{D}, {B}", guarded=True)
add("F2I.S32.F32.TRUNC", 0x5cb0018000001a00, "{D}, {B}", guarded=True)
add("RRO.SINCOS",  0x5c90000000000000, "{D}, {B}", guarded=True)
add("RRO.EX2",     0x5c90008000000000, "{D}, {B}", guarded=True)
add("MUFU.COS",    0x5080000000000000, "{D}, {A}", guarded=True)
add("MUFU.SIN",    0x5080000000100000, "{D}, {A}", guarded=True)
add("MUFU.EX2",    0x5080000000200000, "{D}, {A}", guarded=True)
add("MUFU.RCP",    0x5080000000400000, "{D}, {A}", guarded=True)
add("MUFU.RSQ",    0x5080000000500000, "{D}, {A}", guarded=True)

# --- Memory & Warp Shuffle ---
add("LDG.E.S8",   0xeed1200000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.U16",  0xeed2200000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E",      0xeed4200000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.64",   0xeed5200000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("LDG.E.128",  0xeed6200000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("STG.E",      0xeedc200000000000, "[{A}+{Off24}], {D}", guarded=True)
add("STG.E.64",   0xeedd200000000000, "[{A}+{Off24}], {D}", guarded=True)
add("STG.E.128",  0xeede200000000000, "[{A}+{Off24}], {D}", guarded=True)
add("LDS.U.32",   0xef4c100000000000, "{D}, [{A}+{Off24}]", guarded=True)
add("STS",        0xef5c000000000000, "[{A}+{Off24}], {D}", guarded=True)
add("FMNMX",     0x5c60000000000000, "{D}, {A}, {B}, {R}", guarded=True)
add("SHFL.IDX",   0xef10000020000000, "{Z}, {D}, {A}, {B}, {ShflM}", guarded=True)
add("SHFL.DOWN",  0xef100000b0000000, "{Z}, {D}, {A}, {ShflW}, {ShflM}", guarded=True)
add("SHFL.BFLY",  0xef100000f0000000, "{Z}, {D}, {A}, {ShflW}, {ShflM}", guarded=True)


def bundle_control(scheds):
    assert len(scheds) == BUNDLE
    w = 0
    for i, s in enumerate(scheds):
        w |= (s & SCHED_MASK) << (21 * i)
    return w


def bundle_scheds(control):
    return [(control >> (21 * i)) & SCHED_MASK for i in range(BUNDLE)]


def slot_pc(index, base=0):
    b, s = divmod(index, BUNDLE)
    return base + b * 32 + (s + 1) * 8


def label_pc(index, base=0):
    b, s = divmod(index, BUNDLE)
    return base + b * 32 + (0 if s == 0 else (s + 1) * 8)


@dataclass(frozen=True)
class Instruction:
    pc: int
    word: int
    sched: int
    form: Form

    def text(self, arch="SM50"):
        guard = GUARD.extract(self.word) if self.form.guarded else 7
        prefix = "" if guard == 7 else f"@{GUARD.format(guard, self.pc)} "
        body = self.form.name
        if self.form.template:
            out = self.form.template
            for k in self.form.keys:
                out = out.replace(f"{{{k}}}", FIELDS[k].format(FIELDS[k].extract(self.word), self.pc))
            body = shorten(f"{body} {out}")
        return f"{prefix}{body} | sched={self.sched:#07x}"


def decode(word, pc=0, sched=0):
    for f in FORMS:
        if (word & f.mask) == f.base:
            return Instruction(pc, word, sched, f)
    raise ValueError(f"unsupported SM50 word {word:#018x} at {pc:#x}")


def instructions(data, base=0):
    if len(data) % 32:
        raise ValueError(f"SM50 image length {len(data)} is not a multiple of 32")
    idx = 0
    for off in range(0, len(data), 32):
        ctrl = int.from_bytes(data[off:off+8], "little")
        scheds = bundle_scheds(ctrl)
        for s in range(BUNDLE):
            w = int.from_bytes(data[off+8+s*8:off+16+s*8], "little")
            yield decode(w, base + off + 8 + s * 8, scheds[s])
            idx += 1


def encode(op, pc, labels):
    guard = 7
    m = re.match(r"^@(!?P(?:T|[0-6]))\s+", op, re.I)
    if m:
        guard = GUARD.parse(m[1], pc, labels)
        op = op[m.end():].strip()
    op = expand(op)
    for f in FORMS:
        match = f.regex.match(op)
        if not match:
            continue
        word = f.base
        if f.guarded:
            word |= GUARD.insert(guard)
        elif guard != 7:
            raise ValueError(f"{f.name} takes no guard")
        for key, token in match.groupdict().items():
            if token is not None:
                word |= FIELDS[key].insert(FIELDS[key].parse(token, pc, labels))
        return word
    raise ValueError(f"unknown SM50 instruction or operand form {op!r}")


NOP = encode("NOP", 0, {})
PAD_SCHED = 0x0007e0  # as ptxas pads; nvdisasm refuses a NOP with 0x7f0


def assemble(text, base=0, arch="SM50"):
    if base % 32:
        raise ValueError("SM50 code must start on a 32-byte boundary")
    labels, lines = {}, []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.partition("//")[0].strip()
        label = re.match(r"^([A-Za-z_]\w*):", line)
        if label:
            if label[1] in labels:
                raise ValueError(f"line {lineno}: duplicate label {label[1]}")
            labels[label[1]] = label_pc(len(lines), base)
            line = line[label.end():].strip()
        if line:
            lines.append((lineno, slot_pc(len(lines), base), line))
    words, scheds = [], []
    for lineno, pc, line in lines:
        parts = re.split(r"\s+\|\s+", line.rstrip(";"), maxsplit=1)
        try:
            sched = re.fullmatch(r"sched\s*=\s*(0x[0-9a-f]+|\d+)", parts[1].strip(), re.I) \
                if len(parts) == 2 else None
            if sched is None:
                raise ValueError("SM50 instructions need a schedule word: '| sched=0xNNNNNN'")
            s = int(sched[1], 0)
            if not 0 <= s <= SCHED_MASK:
                raise ValueError(f"schedule {sched[1]} outside 0..{SCHED_MASK:#x}")
            words.append(encode(parts[0].rstrip("; "), pc, labels))
            scheds.append(s)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"line {lineno}: {e}") from e
    while len(words) % BUNDLE:
        words.append(NOP)
        scheds.append(PAD_SCHED)
    code = bytearray()
    for b in range(0, len(words), BUNDLE):
        code += bundle_control(scheds[b:b+BUNDLE]).to_bytes(8, "little")
        for w in words[b:b+BUNDLE]:
            code += w.to_bytes(8, "little")
    return bytes(code)


LISTED = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s*(?:\{\s*)?(.+?)\s*(?:;|\}|/\*|$)", re.I | re.M)
LISTED_WORD = re.compile(r"/\* 0x([0-9a-f]{16}) \*/", re.I)


def differential(data, path, executable):
    """Check every control word and instruction against nvdisasm -b SM50.

    Our text of each instruction must be NVIDIA's, NVIDIA's must encode to the
    same word, and its addresses and hex must match the input."""
    if not data or len(data) % 32:
        raise ValueError(f"{path}: SM50 code is made of 32-byte bundles")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "code.bin"
        raw.write_bytes(data)
        text = subprocess.check_output([executable, "-b", "SM50", "-hex", raw], text=True)
    if b"".join(int(w, 16).to_bytes(8, "little") for w in LISTED_WORD.findall(text)) != data:
        raise ValueError(f"{path}: nvdisasm hex mismatch")
    ops = list(instructions(data))
    rows = LISTED.findall(text)
    if [int(addr, 16) for addr, _ in rows] != [op.pc for op in ops]:
        raise ValueError(f"{path}: nvdisasm listed {len(rows)} of {len(ops)} instructions")
    for op, (_, asm) in zip(ops, rows):
        # nvdisasm also marks register operands with the schedule's reuse bits.
        asm = re.sub(r"QNAN\s+", "QNAN", asm.replace(".reuse", ""))
        ours = op.text().partition(" | ")[0]
        if ours != asm:
            raise ValueError(f"{path}+{op.pc:#x}: NVIDIA prints {asm!r}, not {ours!r}")
        if encode(asm, op.pc, {}) != op.word:
            raise ValueError(f"{path}+{op.pc:#x}: cannot reproduce NVIDIA instruction {asm}")
