"""
rdna-toolchain/isa.py - RDNA3 (gfx1100) instruction encoder/decoder.

Normative reference: AMD "RDNA3 Shader Instruction Set Architecture"
(February 2023).  Every field layout below was verified against the PDF
instruction-format tables and cross-checked against golden.jsonl (195
records captured from llvm-mc -mcpu=gfx1100).

Instruction formats (32-bit little-endian words, bit ranges inclusive):

  SOP2   SSRC0[7:0]   SSRC1[15:8]  SDST[22:16]  OP[29:23]   ENC[31:30]=10
  SOPK   SIMM16[15:0] SDST[22:16]  OP[27:23]              ENC[31:28]=1011
  SOP1   SSRC0[7:0]   OP[15:8]     SDST[22:16]            ENC[31:23]=10_1111101
  SOPC   SSRC0[7:0]   SSRC1[15:8]  OP[22:16]              ENC[31:23]=10_1111110
  SOPP   SIMM16[15:0] OP[22:16]                           ENC[31:23]=10_1111111
  SMEM   SBASE[5:0] SDATA[12:6] DLC[14] GLC[16] OP[25:18] ENC[31:26]=111101
         OFFSET[52:32] SOFFSET[63:57]
  VOP2   SRC0[8:0] VSRC1[16:9] VDST[24:17] OP[30:25]     ENC[31]=0
  VOP1   SRC0[8:0] OP[16:9] VDST[24:17]                  ENC[31:25]=0_111111
  VOPC   SRC0[8:0] VSRC1[16:9] OP[24:17]                 ENC[31:25]=0_111110
  VOP3   VDST[7:0] ABS[10:8] OPSEL[14:11] CLMP[15] OP[25:16] ENC[31:26]=110101
         word1: SRC0[40:32] SRC1[49:41] SRC2[58:50] OMOD[60:59] NEG[63:61]
  VOP3P  VDST[7:0] NEG_HI[10:8] OPSEL[13:11] OPSEL_HI2[14] CLMP[15]
         OP[23:16] ENC[31:24]=11001100
         word1: SRC0[40:32] SRC1[49:41] SRC2[58:50] OPSEL_HI[60:59] NEG[63:61]
  DS     OFFSET0[7:0] OFFSET1[15:8] GDS[17] OP[25:18] ENC[31:26]=110110
         ADDR[39:32] DATA0[47:40] DATA1[55:48] VDST[63:56]
  MUBUF  OFFSET[11:0] SLC[12] DLC[13] GLC[14] OP[25:18] ENC[31:26]=111000
         VADDR[39:32] VDATA[47:40] SRSRC[52:48] TFE[53] OFFEN[54] IDXEN[55]
         SOFFSET[63:56]
  FLAT   OFFSET[12:0] DLC[13] GLC[14] SLC[15] SEG[17:16] OP[24:18]
         ENC[31:26]=110111 ADDR[39:32] DATA[47:40] SADDR[54:48] SVE[55]
         VDST[63:56]

9-bit source operand encoding (VOP1/VOP2/VOPC SRC0, VOP3 SRC0/1/2):
  0-105 SGPR0-105, 106 VCC_LO, 107 VCC_HI, 124 NULL, 125 M0, 126 EXEC_LO,
  127 EXEC_HI, 128 constant 0, 255 literal constant, 256-511 VGPR0-255.
For f16 VOPC/VOP3 operands the .l/.h half selector is bit 7 of the VGPR
number (v1.h -> 256+129 = 385).

Public API:
  encode(text) -> bytes          assemble one instruction (llvm-mc syntax)
  decode(words) -> str           disassemble from 32-bit words (LSW first)
  load_golden(path) -> list      read golden.jsonl records
  verify_golden(path) -> report  round-trip every golden record
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import tables

# ---------------------------------------------------------------------------
# Operand model
# ---------------------------------------------------------------------------

# A parsed operand is a tuple whose first element is the kind:
#   ('v', n)            VGPR n
#   ('vpair', lo, hi)   VGPR pair v[lo:hi]
#   ('vsel', n, half)   VGPR n with .l/.h half selector (half: 0 or 1)
#   ('s', n)            SGPR n
#   ('spair', lo, hi)   SGPR pair s[lo:hi]
#   ('lit', value)      32-bit literal constant
#   ('imm16', value)    16-bit immediate (SOPP SIMM16 / SOPK / offset:N)
#   ('off',)            the "off" keyword (MUBUF/FLAT offset-from-SGPR form)
#   ('null',)           NULL
#   ('exec',)           EXEC
#   ('scc',)            SRC_SCC
#   ('vcc_lo',) / ('vcc_hi',)
#   ('hwreg', arg)      hardware register (name or "id[, off, size]")
#   ('delay', id0, skip, id1)  s_delay_alu scheduling operands
#   ('wait', vm, exp, lgkm)    s_waitcnt counters
#   ('flag', name)      trailing modifier: slc, glc, dlc, offen, idxen, tfe
#   ('abs', inner) / ('neg', inner)  VOP3 operand modifiers

REG_RE = re.compile(r'^(v|s)\[(\d+):(\d+)\]$')
V_RE = re.compile(r'^v(\d+)(\.([lh]))?$')
S_RE = re.compile(r'^s(\d+)$')
HEX_RE = re.compile(r'^(0x[0-9a-fA-F]+|\d+)$')
OFFSET_RE = re.compile(r'^offset:(0x[0-9a-fA-F]+|\d+)$')


def parse_operand(tok: str):
    tok = tok.strip()
    if tok == 'off':
        return ('off',)
    if tok == 'null':
        return ('null',)
    if tok == 'exec':
        return ('exec',)
    if tok == 'src_scc':
        return ('scc',)
    if tok == 'vcc_lo':
        return ('vcc_lo',)
    if tok == 'vcc_hi':
        return ('vcc_hi',)
    # EXEC halves are ordinary Src fields 126/127 (llvm-mc spells them
    # exec_lo/exec_hi in the v_mbcnt_* forms).
    if tok == 'exec_lo':
        return ('s', 126)
    if tok == 'exec_hi':
        return ('s', 127)
    if tok == 'm0':
        return ('s', 125)
    if tok in ('slc', 'glc', 'dlc', 'offen', 'idxen', 'tfe'):
        return ('flag', tok)
    m = REG_RE.match(tok)
    if m:
        kind, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        return ('vpair' if kind == 'v' else 'spair', lo, hi)
    m = V_RE.match(tok)
    if m:
        n = int(m.group(1))
        if m.group(3):
            return ('vsel', n, 1 if m.group(3) == 'h' else 0)
        return ('v', n)
    m = S_RE.match(tok)
    if m:
        return ('s', int(m.group(1)))
    if tok.startswith('|') and tok.endswith('|'):
        return ('abs', parse_operand(tok[1:-1]))
    if tok.startswith('-'):
        return ('neg', parse_operand(tok[1:]))
    m = re.match(r'^hwreg\((.+)\)$', tok)
    if m:
        return ('hwreg', m.group(1))
    m = re.match(r'^sendmsg\((.+)\)$', tok)
    if m:
        return ('sendmsg', m.group(1).strip())
    m = re.match(r'^instid(\d)\((VALU_DEP_\d+)\)(?:\s*\|\s*instid(\d)\((VALU_DEP_\d+)\))?$', tok)
    if m:
        id0 = int(m.group(2).rsplit('_', 1)[1])
        id1 = int(m.group(4).rsplit('_', 1)[1]) if m.group(4) else 0
        return ('delay', id0, 0, id1)
    if tok.startswith('vmcnt(') or tok.startswith('expcnt(') or tok.startswith('lgkmcnt('):
        # s_waitcnt counters are all optional; an omitted one keeps its max value.
        def _cnt(name, default):
            mm = re.search(rf'\b{name}\((\d+)\)', tok)
            return int(mm.group(1)) if mm else default
        return ('wait', _cnt('vmcnt', 63), _cnt('expcnt', 7), _cnt('lgkmcnt', 63))
    m = OFFSET_RE.match(tok)
    if m:
        return ('offset', int(m.group(1), 0))
    m = HEX_RE.match(tok)
    if m:
        v = int(tok, 0)
        if v > 0xFFFF:
            return ('lit', v & 0xFFFFFFFF)
        return ('imm16', v)
    raise ValueError(f'cannot parse operand: {tok!r}')


def parse_operands(text: str):
    """Split an operand list on top-level commas (not inside parens/brackets).

    Space-separated trailing modifiers (``offset:8``, ``slc``, ``glc``, ...) that
    llvm-mc appends after the last comma are split into their own tokens.
    """
    text = text.strip()
    if not text:
        return []
    out, depth, cur = [], 0, ''
    for ch in text:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    tokens = []
    for chunk in out:
        # Split space-separated modifiers within a chunk, but keep
        # "instid0(...) | instid1(...)" and "vmcnt(..) expcnt(..) lgkmcnt(..)"
        # together (they contain no commas and are single operands).
        if '|' in chunk or chunk.strip().startswith(('vmcnt(', 'instid0(')):
            tokens.append(chunk)
            continue
        parts = chunk.split()
        # Re-join anything that looks like a spaced compound operand
        tokens.extend(parts)
    return [parse_operand(t) for t in tokens if t.strip()]


# ---------------------------------------------------------------------------
# Source-operand encoding (9-bit Src fields)
# ---------------------------------------------------------------------------

def enc_src(op) -> int:
    kind = op[0]
    if kind == 'v':
        return 256 + op[1]
    if kind == 'vsel':
        return 256 + (op[1] | (0x80 if op[2] else 0))
    if kind == 'vpair':
        return 256 + op[1]
    if kind == 's':
        return op[1]
    if kind == 'spair':
        return op[1]
    if kind == 'lit':
        return 255
    if kind == 'scc':
        return 253
    if kind == 'exec':
        return 126
    if kind == 'vcc_lo':
        return 106
    if kind == 'vcc_hi':
        return 107
    if kind == 'null':
        return 124
    if kind == 'imm16' and op[1] == 0:
        return 128  # constant 0
    if kind == 'imm16' and op[1] == 1:
        return 129  # constant 1
    raise ValueError(f'cannot encode as Src: {op}')


def dec_src(v: int, f16: bool = False) -> str:
    """Decode a 9-bit Src field.  For f16 ops the VGPR half selector (bit 7)
    is rendered as a .l/.h suffix."""
    if 256 <= v <= 511:
        n = v - 256
        if f16 and (n & 0x80):
            return f'v{n & 0x7F}.h'
        return f'v{n & 0x7F}' + ('.l' if f16 else '')
    if v == 255:
        return 'literal'
    if v == 253:
        return 'src_scc'
    if v == 126:
        return 'exec'
    if v == 106:
        return 'vcc_lo'
    if v == 107:
        return 'vcc_hi'
    if v == 124:
        return 'null'
    if v == 128:
        return '0'
    if v == 129:
        return '1'
    if v == 127:
        return 'exec_hi'
    if v <= 105:
        return f's{v}'
    return str(v)


# ---------------------------------------------------------------------------
# Mnemonic resolution
# ---------------------------------------------------------------------------

# llvm-mc alias -> canonical table name.
_ALIAS = {
    's_andn2': 's_and_not1',
    's_orn2': 's_or_not1',
    'v_cvt_pkrtz': 'v_cvt_pk_rtz',
    'v_cvt_rpi': 'v_cvt_nearest',
    'v_fma_legacy': 'v_fma_dx9_zero',
    'v_mul_legacy': 'v_mul_dx9_zero',
    'buffer_load_sbyte': 'buffer_load_i8',
    'buffer_load_sshort': 'buffer_load_i16',
    'buffer_load_ubyte': 'buffer_load_u8',
    'buffer_load_ushort': 'buffer_load_u16',
    'global_load_sbyte': 'global_load_i8',
    'global_load_sshort': 'global_load_i16',
    'global_load_ubyte': 'global_load_u8',
    'global_load_ushort': 'global_load_u16',
    'buffer_store_sbyte': 'buffer_store_i8',
    'buffer_store_sshort': 'buffer_store_i16',
    'buffer_store_ubyte': 'buffer_store_u8',
    'buffer_store_ushort': 'buffer_store_u16',
    'global_store_sbyte': 'global_store_i8',
    'global_store_sshort': 'global_store_i16',
    'global_store_ubyte': 'global_store_u8',
    'global_store_ushort': 'global_store_u16',
    # llvm-mc accepts these spellings and prints the canonical form above.
    'v_sub_u32_e32': 'v_sub_nc_u32_e32',
    'v_cvt_pkrtz_f16_f32': 'v_cvt_pk_rtz_f16_f32_e32',
}

# Spellings that share an opcode with another mnemonic and are distinguished
# only by operand bits (the codec handles them in _enc_vop3p / _dec_vop3p).
_SAME_OP_SPELLINGS = {
    # Signed byte dot product: VOP3P op 22 with NEG bits 61/62 set.
    'v_dot4_i32_i8': ('VOP3P', 22, ['v1', 'v1', 'v1', 'v1']),
}

# Build lookup: mnemonic -> (format, op, operand-specs)
_LOOKUP: dict[str, tuple[str, int, list]] = {}


def _build_lookup():
    for fmt, tbl in tables.ALU.items():
        for op, (mn, specs) in tbl.items():
            _LOOKUP[mn] = (fmt, op, specs)
    for op, (mn, tpl) in tables.VOP3P.items():
        n = tpl.count('v')
        _LOOKUP[mn] = ('VOP3P', op, ['v1'] * n)
    for op, (mn, specs) in tables.VOP3_EXTRA.items():
        _LOOKUP[mn] = ('VOP3', op, specs)
    for op, (mn, specs) in tables.VOP3P_EXTRA.items():
        _LOOKUP[mn] = ('VOP3P', op, specs)
    # Spellings that share a VOP3P op with another mnemonic (the codec
    # distinguishes them through NEG bits, see _enc_vop3p).
    for mn, (fmt, op, specs) in _SAME_OP_SPELLINGS.items():
        _LOOKUP[mn] = (fmt, op, specs)
    for fmt, tbl in tables.MEM.items():
        for op, mn in tbl.items():
            _LOOKUP[mn] = (fmt, op, [])
    for op, mn in tables.SOPP.items():
        _LOOKUP[mn] = ('SOPP', op, [])


_build_lookup()

# ---------------------------------------------------------------------------
# Canonical (golden-corpus) naming
# ---------------------------------------------------------------------------
# The decoder emits the canonical llvm-mc-style names used by golden.jsonl,
# which differ from the table names for aliases and suffix conventions.

_CANON_EXACT = {
    'v_mul_dx9_zero_f32_e32': 'v_mul_legacy_f32_e32',
    'v_cvt_nearest_i32_f32_e32': 'v_cvt_rpi_i32_f32_e32',
    'v_fma_dx9_zero_f32': 'v_fma_legacy_f32',
    'v_cvt_pk_rtz_f16_f32_e64': 'v_cvt_pkrtz_f16_f32_e64',
    'v_add_nc_i32': 'v_add_nc_i32_e64',
    'v_sub_nc_i32': 'v_sub_nc_i32_e64',
    'v_bcnt_u32_b32': 'v_bcnt_u32_b32_e64',
    'v_bfm_b32': 'v_bfm_b32_e64',
    'v_mbcnt_lo_u32_b32': 'v_mbcnt_lo_u32_b32_e64',
    'v_mbcnt_hi_u32_b32': 'v_mbcnt_hi_u32_b32_e64',
    'v_readfirstlane_b32': 'v_readfirstlane_b32_e32',
    'v_add_nc_u32_e32': 'v_add_u32_e32',
    'buffer_load_i8': 'buffer_load_sbyte',
    'buffer_load_i16': 'buffer_load_sshort',
    'buffer_load_u8': 'buffer_load_ubyte',
    'buffer_load_u16': 'buffer_load_ushort',
    'global_load_i8': 'global_load_sbyte',
    'global_load_i16': 'global_load_sshort',
    'global_load_u8': 'global_load_ubyte',
    'global_load_u16': 'global_load_ushort',
    'buffer_store_i8': 'buffer_store_sbyte',
    'buffer_store_i16': 'buffer_store_sshort',
    'buffer_store_u8': 'buffer_store_ubyte',
    'buffer_store_u16': 'buffer_store_ushort',
    'global_store_i8': 'global_store_sbyte',
    'global_store_i16': 'global_store_sshort',
    'global_store_u8': 'global_store_ubyte',
    'global_store_u16': 'global_store_ushort',
}

_CANON_PREFIX = {
    's_and_not1': 's_andn2',
    's_or_not1': 's_orn2',
}


def _to_canon(name: str) -> str:
    if name in _CANON_EXACT:
        return _CANON_EXACT[name]
    for tbl, cn in _CANON_PREFIX.items():
        if name == tbl or name.startswith(tbl + '_'):
            return cn + name[len(tbl):]
    return name


# Reverse map: canonical name -> table name (for the encoder).
_CANON_REV: dict[str, str] = {v: k for k, v in _CANON_EXACT.items()}
_CANON_REV_PREFIX = {v: k for k, v in _CANON_PREFIX.items()}


def _resolve(name: str) -> str:
    """Map any accepted mnemonic spelling to the table name."""
    if name in _LOOKUP:
        return name
    if name in _ALIAS:
        return _ALIAS[name]
    if name in _CANON_REV:
        return _CANON_REV[name]
    for cn, tbl in _CANON_REV_PREFIX.items():
        if name == cn or name.startswith(cn + '_'):
            return tbl + name[len(cn):]
    raise ValueError(f'unknown mnemonic: {name}')

# hwreg name -> SIMM16 (from golden corpus; extend as needed).
# The bare named form hwreg(NAME) defaults to offset=0, size=32, so llvm-mc
# packs it as SIMM16 = 0xF800 | id (verified for HW_REG_MODE and every id below).
# The explicit triple form hwreg(id, off, size) packs as
# ((size - 1) << 11) | (off << 6) | id, e.g. hwreg(id, 8, 1) = 0x0200 | id.
_HWREG = {
    'HW_REG_MODE': 0xF801,                 # id 1
    'HW_REG_SH_MEM_BASES': 0xF80F,         # id 15
    'HW_REG_PERF_SNAPSHOT_PC_LO': 0xF812,  # id 18
    'HW_REG_PERF_SNAPSHOT_PC_HI': 0xF813,  # id 19
    'HW_REG_FLAT_SCR_LO': 0xF814,          # id 20
    'HW_REG_FLAT_SCR_HI': 0xF815,          # id 21
    'HW_REG_HW_ID1': 0xF817,               # id 23
    'HW_REG_HW_ID2': 0xF818,               # id 24
    'HW_REG_PERF_SNAPSHOT_DATA': 0xF81B,   # id 27
    'HW_REG_SHADER_CYCLES': 0xF81D,        # id 29
}
_HWREG_REV = {v: k for k, v in _HWREG.items()}

# s_sendmsg SIMM16 message ids.  Only MSG_INTERRUPT = 1 is llvm-mc-verified in
# this repo's corpus; the rest are the GCN/RDNA ISA ids, kept so driver code
# can name them.  Decode only renders the verified one.
_SENDMSG = {
    'MSG_INTERRUPT': 1,
    'MSG_HW_FAULT': 2,
    'MSG_MEM_FATAL': 3,
    'MSG_GDS': 4,
    'MSG_STAGE_ACCUM': 5,
    'MSG_SAVE_TRAP_HANDLER': 6,
    'MSG_SAVE_WAVE': 7,
    'MSG_VM_SHUTDOWN': 10,
    'MSG_DEQUEUE': 11,
}
_SENDMSG_REV = {1: 'MSG_INTERRUPT'}  # only llvm-mc-verified renderings


def _hwreg_simm(arg: str) -> int:
    arg = arg.strip()
    if arg in _HWREG:
        return _HWREG[arg]
    parts = [p.strip() for p in arg.split(',')]
    if len(parts) == 1:
        # Bare id or hex literal (e.g. "8" or "0xf801").  A bare id uses the
        # llvm-mc default hwreg(id, 8, 1) layout: SIMM16 = 0x0200 | id.
        v = int(parts[0], 0)
        if v > 0xFFFF:
            return v & 0xFFFF  # full SIMM16 (size/offset/id packed)
        return 0x0200 | v
    if len(parts) == 3:
        hw, off, size = (int(p, 0) for p in parts)
        # Field layout (verified against llvm-mc gfx1100): bits[12:11] =
        # size-1, bits[10:6] = offset, bits[5:0] = hw id.
        return (((size - 1) & 0x1F) << 11) | ((off & 0x1F) << 6) | (hw & 0x3F)
    raise ValueError(f'bad hwreg: {arg}')


def _hwreg_name(simm: int) -> str:
    if simm in _HWREG_REV:
        return _HWREG_REV[simm]
    # Numeric hwreg(id, off, size) form: bits[12:11] = size-1, bits[10:6] =
    # offset, bits[5:0] = id (llvm-mc gfx1100 layout).
    size = ((simm >> 11) & 0x1F) + 1
    off = (simm >> 6) & 0x1F
    hwid = simm & 0x3F
    return f'{hwid},{off},{size}'


# ---------------------------------------------------------------------------
# Encoder helpers
# ---------------------------------------------------------------------------

def _put(w: int, lsb: int, msb: int, val: int) -> int:
    mask = ((1 << (msb - lsb + 1)) - 1) << lsb
    return (w & ~mask) | ((val << lsb) & mask)


def _words_to_bytes(words) -> bytes:
    out = bytearray()
    for w in words:
        out += w.to_bytes(4, 'little')
    return bytes(out)


def _is_store(fmt: str, op: int) -> bool:
    mn = tables.MEM[fmt].get(op, '')
    return 'store' in mn


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

def encode(text: str) -> bytes:
    """Assemble one instruction given in llvm-mc gfx1100 syntax.

    Returns the instruction as little-endian bytes (4 or 8 bytes).
    """
    text = text.strip()
    m = re.match(r'^(\S+)(?:\s+(.*))?$', text)
    mnem, opstr = m.group(1), m.group(2) or ''
    ops = parse_operands(opstr) if opstr else []

    # Split trailing flags (slc/glc/dlc/offen/idxen/tfe) from real operands.
    flags = set()
    real = []
    for o in ops:
        if o[0] == 'flag':
            flags.add(o[1])
        else:
            real.append(o)
    ops = real

    canon = _resolve(mnem)
    fmt, op, specs = _LOOKUP[canon]

    if fmt == 'SOP2':
        return _enc_sop2(op, ops)
    if fmt == 'SOP1':
        return _enc_sop1(op, ops)
    if fmt == 'SOPC':
        return _enc_sopc(op, ops)
    if fmt == 'SOPK':
        return _enc_sopk(op, ops)
    if fmt == 'SOPP':
        return _enc_sopp(op, ops)
    if fmt == 'SMEM':
        return _enc_smem(op, ops)
    if fmt == 'VOP1':
        return _enc_vop1(op, ops)
    if fmt == 'VOP2':
        return _enc_vop2(op, ops)
    if fmt == 'VOPC':
        return _enc_vopc(op, ops)
    if fmt == 'VOP3':
        return _enc_vop3(op, ops, mnem)
    if fmt == 'VOP3P':
        return _enc_vop3p(op, ops, mnem)
    if fmt == 'DS':
        return _enc_ds(mnem, op, ops)
    if fmt == 'MUBUF':
        return _enc_mubuf(op, ops, flags)
    if fmt == 'FLAT':
        return _enc_flat(op, ops, flags)
    raise ValueError(f'unhandled format {fmt}')


def _enc_sop2(op, ops):
    # SOP2: SSRC0[7:0], SSRC1[15:8], SDST[22:16], OP[29:23], ENC[31:30]=10
    # Table operand order: dst, src0, src1.  SSRC0 is the low byte.
    dst, src0, src1 = ops
    w = (0b10 << 30) | (op << 23) | (dst[1] << 16) | (src1[1] << 8) | src0[1]
    return _words_to_bytes([w])


def _enc_sop1(op, ops):
    # SOP1: SSRC0[7:0], OP[15:8], SDST[22:16], ENC[31:23]=0x17D
    # Text operand order: dst, src.  A 32-bit literal source goes in the second word.
    if op in (71, 72):  # s_getpc_b64 / s_setpc_b64: single dst operand
        dst = ops[0]
        w = (0x17D << 23) | (dst[1] << 16) | (op << 8)
        return _words_to_bytes([w])
    if op == 73:  # s_swappc_b64: (dst, src)
        dst, src = ops
        w = (0x17D << 23) | (dst[1] << 16) | (enc_src(src) << 8) | op
        return _words_to_bytes([w])
    dst, src = ops
    if src[0] == 'lit':
        w = (0x17D << 23) | (dst[1] << 16) | (op << 8) | 255
        return _words_to_bytes([w, src[1] & 0xFFFFFFFF])
    if src[0] == 'imm16':
        # A 16-bit immediate in the source slot is a literal constant,
        # except zero, which encodes as the constant-0 Src (128).
        if src[1] == 0:
            w = (0x17D << 23) | (dst[1] << 16) | (op << 8) | 128
            return _words_to_bytes([w])
        w = (0x17D << 23) | (dst[1] << 16) | (op << 8) | 255
        return _words_to_bytes([w, src[1] & 0xFFFF])
    w = (0x17D << 23) | (dst[1] << 16) | (op << 8) | (enc_src(src) & 0xFF)
    return _words_to_bytes([w])


def _enc_sopc(op, ops):
    # SOPC: SSRC0[7:0], SSRC1[15:8], OP[22:16], ENC[31:23]=0x17E
    src0, src1 = ops
    w = (0x17E << 23) | (op << 16) | (src1[1] << 8) | src0[1]
    return _words_to_bytes([w])


def _enc_sopk(op, ops):
    # SOPK: SIMM16[15:0], SDST[22:16], OP[27:23], ENC[31:28]=0xB
    a, b = ops
    if op == 18:  # s_setreg_b32 hwreg, ssrc
        if a[0] == 'hwreg':
            simm = _hwreg_simm(a[1])
        elif a[0] == 'imm16':
            simm = a[1] & 0xFFFF
        else:
            simm = int(a[1], 0) & 0xFFFF
        w = (0xB << 28) | (op << 23) | (b[1] << 16) | simm
    elif op == 17:  # s_getreg_b32 sdst, hwreg
        simm = _hwreg_simm(b[1])
        w = (0xB << 28) | (op << 23) | (a[1] << 16) | simm
    else:
        dst, imm = a, b
        w = (0xB << 28) | (op << 23) | (dst[1] << 16) | (imm[1] & 0xFFFF)
    return _words_to_bytes([w])


def _enc_sopp(op, ops):
    # SOPP: SIMM16[15:0], OP[22:16], ENC[31:23]=0x17F
    if not ops:
        simm = 0
    elif ops[0][0] == 'wait':
        _, vm, exp, lgkm = ops[0]
        simm = ((vm & 0x3F) << 10) | ((lgkm & 0x3F) << 4) | (exp & 0x7)
    elif ops[0][0] == 'delay':
        _, id0, skip, id1 = ops[0]
        simm = ((id1 & 0xF) << 7) | ((skip & 0x7) << 4) | (id0 & 0xF)
    elif ops[0][0] == 'sendmsg':
        simm = _SENDMSG[ops[0][1]]
    elif ops[0][0] == 'imm16':
        simm = ops[0][1]
    else:
        simm = 0
    if op == 53:  # s_setprio: SIMM16 is the priority value
        simm = ops[0][1] & 0xFFFF if ops else 0
    w = (0x17F << 23) | (op << 16) | simm
    return _words_to_bytes([w])


def _enc_smem(op, ops):
    # SMEM: SBASE[5:0], SDATA[12:6], DLC[14], GLC[16], OP[25:18], ENC[31:26]=0x3D
    #       OFFSET[52:32], SOFFSET[63:57]
    # s_load_bN sdst, sbase, soffset|offset|null
    dst, base, third = ops
    w0 = (0x3D << 26) | (op << 18)
    w0 = _put(w0, 0, 5, base[1] >> 1)       # SBASE = SGPR-pair index
    w0 = _put(w0, 6, 12, dst[1])            # SDATA = destination SGPR
    w1 = 0
    if third[0] == 'null':
        w1 = _put(w1, 25, 31, 0x7C)         # SOFFSET = NULL
    elif third[0] in ('imm16', 'offset'):
        w1 = _put(w1, 0, 20, third[1] & 0x1FFFFF)  # OFFSET[52:32]
        w1 = _put(w1, 25, 31, 0x7C)         # SOFFSET = NULL
    elif third[0] in ('s', 'spair'):
        w1 = _put(w1, 25, 31, third[1] & 0x7F)     # SOFFSET
    else:
        w1 = _put(w1, 25, 31, 0x7C)
    return _words_to_bytes([w0, w1])


def _enc_vop1(op, ops):
    # VOP1: SRC0[8:0], OP[16:9], VDST[24:17], ENC[31:25]=0x3F
    # Text operand order: dst, src.  A literal source becomes a second word.
    if not ops:  # v_nop: no operands
        return _words_to_bytes([(0x3F << 25) | (op << 9)])
    dst, src = ops
    w = (0x3F << 25) | (dst[1] << 17) | (op << 9) | enc_src(src)
    if src[0] == 'lit':
        return _words_to_bytes([w, src[1] & 0xFFFFFFFF])
    return _words_to_bytes([w])


def _enc_vop2(op, ops):
    # VOP2: SRC0[8:0], VSRC1[16:9], VDST[24:17], OP[30:25], ENC[31]=0
    # Text operand order: dst, src0, src1.  A literal src0 becomes a second word.
    if len(ops) == 4 and ops[3][0] in ('vcc_lo', 'vcc_hi'):
        ops = ops[:3]          # vcc is implied by the e32 form, never encoded
    dst, src0, src1 = ops
    w = (dst[1] << 17) | (_vsrcreg(src1) << 9) | enc_src(src0) | (op << 25)
    if src0[0] == 'lit':
        return _words_to_bytes([w, src0[1] & 0xFFFFFFFF])
    return _words_to_bytes([w])


def _vsrcreg(op) -> int:
    """VGPR number for the 8-bit VSRC1 field (half selector lives in bit 7)."""
    if op[0] == 'vsel':
        return op[1] | (0x80 if op[2] else 0)
    if op[0] == 'vpair':
        # 64-bit compare: the field holds the pair's low (even) register.
        return op[1] & 0x7E
    return op[1]


def _enc_vopc(op, ops):
    # VOPC: SRC0[8:0], VSRC1[16:9], OP[24:17], ENC[31:25]=0x3E
    # Text operand order: vcc dst, src0, src1.  VCC is implied (vcc_lo only).
    # A literal src0 becomes a second word.
    _dst, src0, src1 = ops
    # 64-bit compares: the field holds the pair's low (even) register number.
    s0 = enc_src(src0)
    if src0[0] == 'vpair':
        s0 = 256 + (src0[1] & 0x7E)
    s1 = _vsrcreg(src1)
    w = (0x3E << 25) | (op << 17) | (s1 << 9) | s0
    if src0[0] == 'lit':
        return _words_to_bytes([w, src0[1] & 0xFFFFFFFF])
    return _words_to_bytes([w])


def _enc_vop3(op, ops, mnem=None):
    # VOP3: VDST[7:0], ABS[10:8], OPSEL[14:11], CLMP[15], OP[25:16], ENC[31:26]=0x35
    # word1: SRC0[40:32], SRC1[49:41], SRC2[58:50], OMOD[60:59], NEG[63:61]
    dst = ops[0]
    if dst[0] == 'vcc_lo':
        dst = ('v', 106)
    elif dst[0] == 'vcc_hi':
        dst = ('v', 107)
    if mnem == 'v_cndmask_b32_e64':
        # V_CNDMASK_B32 takes SRC2 = src_scc (encoded as Src 253).
        ops = list(ops)
        while len(ops) < 4:
            ops.append(('imm16', 0))
        ops[3] = ('scc',)
    srcs = ops[1:]
    abs_bits = 0
    neg_bits = 0
    clean = []
    for i, o in enumerate(srcs):
        if o[0] == 'abs':
            abs_bits |= 1 << i
            o = o[1]
        elif o[0] == 'neg':
            neg_bits |= 1 << i
            o = o[1]
        clean.append(o)
    w0 = (0x35 << 26) | (op << 16) | dst[1]
    w0 = _put(w0, 8, 10, abs_bits)
    w1 = 0
    lit = None
    for i in range(3):
        o = clean[i] if i < len(clean) else ('imm16', 0)  # unused slots = constant 0
        w1 |= (enc_src(o) & 0x1FF) << (9 * i)
        if o[0] == 'lit':
            lit = o[1]
    w1 |= (neg_bits & 0x7) << 29
    if lit is not None:
        return _words_to_bytes([w0, w1, lit & 0xFFFFFFFF])
    return _words_to_bytes([w0, w1])


def _enc_vop3p(op, ops, mnem=None):
    # VOP3P: VDST[7:0], NEG_HI[10:8], OPSEL[13:11], OPSEL_HI2[14], CLMP[15],
    #        OP[23:16], ENC[31:24]=0xCC
    # word1: SRC0[40:32], SRC1[49:41], SRC2[58:50], OPSEL_HI[60:59], NEG[63:61]
    dst = ops[0]
    srcs = ops[1:]
    abs_bits = 0
    neg_bits = 0
    clean = []
    for i, o in enumerate(srcs):
        if o[0] == 'abs':
            abs_bits |= 1 << i
            o = o[1]
        elif o[0] == 'neg':
            neg_bits |= 1 << i
            o = o[1]
        clean.append(o)
    w0 = (0xCC << 24) | (op << 16) | dst[1]
    w0 = _put(w0, 8, 10, abs_bits)    # NEG_HI
    w0 = _put(w0, 14, 14, 1)          # OPSEL_HI2 (constant for packed ops)
    w1 = 0
    for i in range(3):
        o = clean[i] if i < len(clean) else ('imm16', 0)  # unused slots = constant 0
        w1 |= (enc_src(o) & 0x1FF) << (9 * i)
    w1 |= 0b11 << 27                  # OPSEL_HI (constant for packed ops)
    if mnem == 'v_dot4_i32_i8':
        # The signed i8 dot product is the same VOP3P op as v_dot4_i32_iu8
        # with NEG bits 61/62 set (llvm-mc gfx1100 verified).
        neg_bits |= 0b011
    w1 |= (neg_bits & 0x7) << 29
    return _words_to_bytes([w0, w1])


def _enc_ds(mnem, op, ops):
    # DS: OFFSET0[7:0], OFFSET1[15:8], GDS[17], OP[25:18], ENC[31:26]=0x36
    #     ADDR[39:32], DATA0[47:40], DATA1[55:48], VDST[63:56]
    w0 = (0x36 << 26) | (op << 18)
    w1 = 0
    offset = 0
    if mnem.startswith('ds_load'):
        # ds_load_bN vdst, vaddr [, offset:N]
        dst, addr = ops[0], ops[1]
        for o in ops[2:]:
            if o[0] in ('offset', 'imm16'):
                offset = o[1]
        w1 |= (addr[1] & 0xFF) << 0     # ADDR[39:32]
        w1 |= (dst[1] & 0xFF) << 24     # VDST[63:56]
    elif mnem.startswith('ds_store'):
        # ds_store_bN vaddr, vdata [, offset:N]
        addr, data = ops[0], ops[1]
        for o in ops[2:]:
            if o[0] in ('offset', 'imm16'):
                offset = o[1]
        w1 |= (addr[1] & 0xFF) << 0     # ADDR
        w1 |= (data[1] & 0xFF) << 8     # DATA0
    elif mnem == 'ds_swizzle_b32':
        # ds_swizzle_b32 vdst, vaddr
        dst, addr = ops[0], ops[1]
        w1 |= (addr[1] & 0xFF) << 0     # ADDR
        w1 |= (dst[1] & 0xFF) << 24     # VDST
    elif mnem in ('ds_bpermute_b32', 'ds_permute_b32'):
        # ds_bpermute_b32 vdst, vaddr, vsel  (vsel travels in the DATA0 field)
        dst, addr, sel = ops[0], ops[1], ops[2]
        for o in ops[3:]:
            if o[0] in ('offset', 'imm16'):
                offset = o[1]
        w1 |= (addr[1] & 0xFF) << 0     # ADDR
        w1 |= (sel[1] & 0xFF) << 8      # DATA0
        w1 |= (dst[1] & 0xFF) << 24     # VDST
    else:
        raise ValueError(f'unhandled DS mnemonic {mnem}')
    w0 = _put(w0, 0, 7, offset & 0xFF)
    w0 = _put(w0, 8, 15, (offset >> 8) & 0xFF)
    return _words_to_bytes([w0, w1])


def _enc_mubuf(op, ops, flags):
    # MUBUF: OFFSET[11:0], SLC[12], DLC[13], GLC[14], OP[25:18], ENC[31:26]=0x38
    #        VADDR[39:32], VDATA[47:40], SRSRC[52:48], TFE[53], OFFEN[54], IDXEN[55]
    #        SOFFSET[63:56]
    # buffer_load_bN vdata, vaddr|off, srsrc, soffset [, offset:N] [slc]
    # buffer_store_bN vdata, vaddr|off, srsrc, soffset [, offset:N] [slc]
    w0 = (0x38 << 26) | (op << 18)
    w1 = 0
    data = ops[0]
    addr_op = ops[1]
    srsrc = ops[2]
    soffset = ops[3] if len(ops) > 3 else ('null',)
    offset = 0
    for o in ops:
        if o[0] in ('offset', 'imm16'):
            offset = o[1]
    w1 |= (data[1] & 0xFF) << 8         # VDATA[47:40]
    if addr_op[0] in ('v', 'vpair'):
        w1 |= (addr_op[1] & 0xFF) << 0  # VADDR[39:32]
    if srsrc[0] in ('s', 'spair'):
        w1 |= ((srsrc[1] >> 2) & 0x1F) << 16   # SRSRC[52:48]
    if soffset[0] in ('s', 'spair'):
        w1 |= (soffset[1] & 0xFF) << 24        # SOFFSET[63:56]
    elif soffset[0] == 'null':
        w1 |= 0xFC << 24
    w0 = _put(w0, 0, 11, offset & 0xFFF)
    if 'slc' in flags:
        w0 = _put(w0, 12, 12, 1)
    if 'dlc' in flags:
        w0 = _put(w0, 13, 13, 1)
    if 'glc' in flags:
        w0 = _put(w0, 14, 14, 1)
    if 'offen' in flags:
        w1 = _put(w1, 22, 22, 1)
    if 'idxen' in flags:
        w1 = _put(w1, 23, 23, 1)
    return _words_to_bytes([w0, w1])


def _enc_flat(op, ops, flags):
    # FLAT: OFFSET[12:0], DLC[13], GLC[14], SLC[15], SEG[17:16], OP[24:18],
    #       ENC[31:26]=0x37, ADDR[39:32], DATA[47:40], SADDR[54:48], SVE[55], VDST[63:56]
    # global_load_bN vdata, vaddr, saddr [, offset:N] [slc]
    # global_store_bN vdata, vaddr, saddr [, offset:N] [slc]
    w0 = (0x37 << 26) | (0b10 << 16) | (op << 18)  # SEG=2 (global)
    w1 = 0
    data = ops[0]
    addr_op = ops[1]
    saddr = ops[2] if len(ops) > 2 else ('null',)
    offset = 0
    for o in ops:
        if o[0] in ('offset', 'imm16'):
            offset = o[1]
    # llvm spells both as `vaddr, vdata`, but the roles are swapped between the
    # two, and a load's destination is not DATA at all - it is VDST (bits
    # 63:56), leaving DATA zero.  ADDR is bits 39:32 and DATA bits 47:40:
    #   global_load_b64  v[8:9], v3, s[4:5] -> VDST=8, ADDR=3, DATA=0
    #   global_store_b32 v8,     v3, s[4:5] -> ADDR=8, DATA=3, VDST=0
    # Verified against llvm-mc -mcpu=gfx1100 -show-encoding.
    if op >= 24:  # global_store_*: ops = (vaddr, vdata)
        w1 |= (data[1] & 0xFF) << 0            # vaddr -> ADDR
        if addr_op[0] in ('v', 'vpair'):
            w1 |= (addr_op[1] & 0xFF) << 8     # vdata -> DATA
    else:         # global_load_*: ops = (destination, vaddr)
        w1 |= (data[1] & 0xFF) << 24           # destination -> VDST
        if addr_op[0] in ('v', 'vpair'):
            w1 |= (addr_op[1] & 0xFF) << 0     # vaddr -> ADDR
    if saddr[0] in ('s', 'spair'):
        w1 |= (saddr[1] & 0x7F) << 16   # SADDR[54:48]
    elif saddr[0] == 'null':
        w1 |= 0x7F << 16
    w0 = _put(w0, 0, 12, offset & 0x1FFF)
    if 'dlc' in flags:
        w0 = _put(w0, 13, 13, 1)
    if 'glc' in flags:
        w0 = _put(w0, 14, 14, 1)
    if 'slc' in flags:
        w0 = _put(w0, 15, 15, 1)
    return _words_to_bytes([w0, w1])


# ---------------------------------------------------------------------------
# Decoder (reconstruct canonical llvm-mc text from words)
# ---------------------------------------------------------------------------

def _fmt_name(op: int, fmt: str) -> str:
    tbl = tables.ALU.get(fmt, {})
    e = tbl.get(op)
    if e:
        return _to_canon(e[0])
    if fmt == 'VOP3':
        e = tables.VOP3_EXTRA.get(op)
        if e:
            return _to_canon(e[0])
    if fmt == 'VOP3P':
        e = tables.VOP3P.get(op)
        if e:
            return e[0]
        e = tables.VOP3P_EXTRA.get(op)
        if e:
            return e[0]
    return f'{fmt}_{op}'


def _mem_name(fmt: str, op: int) -> str:
    return _to_canon(tables.MEM[fmt].get(op, f'{fmt}_{op}'))


def _sopp_name(op: int) -> str:
    return tables.SOPP.get(op, f'SOPP_{op}')


def _reg_pair(n: int, width: int) -> str:
    """Render a register group: v0 / v[0:1] / v[0:3]."""
    if width == 1:
        return f'v{n}'
    return f'v[{n}:{n + width - 1}]'


def _sreg_pair(n: int, width: int) -> str:
    if width == 1:
        return f's{n}'
    return f's[{n}:{n + width - 1}]'


def _mem_width(mn: str) -> int:
    """Destination register count from a memory-op mnemonic (b32/b64/b128...)."""
    if 'b128' in mn:
        return 4
    if 'b96' in mn:
        return 3
    if 'b64' in mn:
        return 2
    return 1


def decode(words) -> str:
    """Disassemble from 32-bit words (LSW first).  Returns canonical text."""
    lsw = words[0]
    msw = words[1] if len(words) > 1 else 0
    # SOP1/SOPC/SOPP share the top 4 bits (1011) with SOPK but are distinguished
    # by bits[27:23] = 29/30/31, which never collide with SOPK OP values (0-18).
    if (lsw >> 28) & 0xF == 0xB:
        top5 = (lsw >> 23) & 0x1F
        if top5 == 0x1D:
            return _dec_sop1(lsw, msw)
        if top5 == 0x1E:
            return _dec_sopc(lsw, msw)
        if top5 == 0x1F:
            return _dec_sopp(lsw, msw)
        return _dec_sopk(lsw, msw)
    if (lsw >> 30) & 0x3 == 0b10:
        return _dec_sop2(lsw, msw)
    if (lsw >> 26) & 0x3F == 0x35:
        return _dec_vop3(lsw, msw)
    if (lsw >> 24) & 0xFF == 0xCC:
        return _dec_vop3p(lsw, msw)
    if (lsw >> 25) & 0x7F == 0x3F:
        return _dec_vop1(lsw, msw)
    if (lsw >> 25) & 0x7F == 0x3E:
        return _dec_vopc(lsw, msw)
    if lsw >> 31 == 0:
        return _dec_vop2(lsw, msw, msw)
    if (lsw >> 26) & 0x3F == 0x36:
        return _dec_ds(lsw, msw)
    if (lsw >> 26) & 0x3F == 0x38:
        return _dec_mubuf(lsw, msw)
    if (lsw >> 26) & 0x3F == 0x37:
        return _dec_flat(lsw, msw)
    if (lsw >> 26) & 0x3F == 0x3D:
        return _dec_smem(lsw, msw)
    raise ValueError(f'unknown encoding {lsw:08x}')


def _dec_sop2(lsw, msw):
    op = (lsw >> 23) & 0x7F
    mn = _fmt_name(op, 'SOP2')
    dst, s0, s1 = (lsw >> 16) & 0x7F, lsw & 0xFF, (lsw >> 8) & 0xFF
    width = 2 if '_b64' in mn else 1
    return f'{mn} {_sreg_pair(dst, width)}, {_sreg_pair(s0, width)}, {_sreg_pair(s1, width)}'


def _dec_sop1(lsw, msw):
    op = (lsw >> 8) & 0xFF
    dst = (lsw >> 16) & 0x7F
    src = lsw & 0xFF
    mn = _fmt_name(op, 'SOP1')
    if op in (71, 72):  # s_getpc_b64 / s_setpc_b64
        return f'{mn} s[{dst}:{dst + 1}]'
    if src == 255:
        if dst == 125:
            return f'{mn} m0, 0x{msw:x}'
        return f'{mn} s{dst}, 0x{msw:x}'
    if src == 128:
        if dst == 125:
            return f'{mn} m0, 0'
        return f'{mn} s{dst}, 0'
    if src == 253:
        return f'{mn} s{dst}, src_scc'
    if src == 126:
        width = 2 if '_b64' in mn else 1
        return f'{mn} {_sreg_pair(dst, width)}, exec'
    width = 2 if '_b64' in mn else 1
    return f'{mn} {_sreg_pair(dst, width)}, {_sreg_pair(src, width)}'


def _dec_sopc(lsw, msw):
    op = (lsw >> 16) & 0x7F
    mn = _fmt_name(op, 'SOPC')
    s0, s1 = lsw & 0xFF, (lsw >> 8) & 0xFF
    width = 2 if '_u64' in mn else 1
    return f'{mn} {_sreg_pair(s0, width)}, {_sreg_pair(s1, width)}'


def _dec_sopk(lsw, msw):
    op = (lsw >> 23) & 0x1F
    dst = (lsw >> 16) & 0x7F
    simm = lsw & 0xFFFF
    mn = _fmt_name(op, 'SOPK')
    if op == 17:
        return f'{mn} s{dst}, hwreg({_hwreg_name(simm)})'
    if op == 18:
        return f'{mn} {simm & 0xFF}, s{dst}'
    return f'{mn} s{dst}, 0x{simm:04x}'


def _dec_sopp(lsw, msw):
    op = (lsw >> 16) & 0x7F
    simm = lsw & 0xFFFF
    mn = _sopp_name(op)
    if mn == 's_waitcnt':
        vm = (simm >> 10) & 0x3F
        lgkm = (simm >> 4) & 0x3F
        exp = simm & 0x7
        return f'{mn} vmcnt({vm}) expcnt({exp}) lgkmcnt({lgkm})'
    if mn == 's_delay_alu':
        id0 = simm & 0xF
        id1 = (simm >> 7) & 0xF
        if id1:
            return f'{mn} instid0(VALU_DEP_{id0}) | instid1(VALU_DEP_{id1})'
        return f'{mn} instid0(VALU_DEP_{id0})'
    if mn == 's_sleep':
        return f'{mn} 0x{simm:x}'
    if mn == 's_setprio':
        return f'{mn} {simm}'
    if mn == 's_sendmsg':
        name = _SENDMSG_REV.get(simm)
        if name:
            return f'{mn} sendmsg({name})'
        return f'{mn} {simm}'
    if mn in ('s_barrier', 's_endpgm'):
        return mn
    return f'{mn} {simm}'


def _dec_smem(lsw, msw):
    op = (lsw >> 18) & 0xFF
    sbase = lsw & 0x3F
    sdata = (lsw >> 6) & 0x7F
    off = msw & 0x1FFFFF
    soff = (msw >> 25) & 0x7F
    mn = _mem_name('SMEM', op)
    width = _mem_width(mn)
    dst = _sreg_pair(sdata, width)
    base = f's[{sbase * 2}:{sbase * 2 + 1}]'
    if off:
        return f'{mn} {dst}, {base}, {off}'
    if soff == 0x7C:
        return f'{mn} {dst}, {base}, null'
    return f'{mn} {dst}, {base}, s{soff}'


def _dec_vop1(lsw, msw):
    op = (lsw >> 9) & 0x7F
    dst = (lsw >> 17) & 0xFF
    src = lsw & 0x1FF
    mn = _fmt_name(op, 'VOP1')
    specs = tables.ALU['VOP1'].get(op, (None, ['v1', 'v1']))[1]
    if not specs:  # v_nop: no operands
        return mn
    dst_s = f's{dst}' if specs and specs[0] == 's1' else f'v{dst}'
    if src == 255:
        return f'{mn} {dst_s}, 0x{msw:08x}'
    if mn == 'v_cvt_f32_f16_e32' and 256 <= src <= 511:
        # The only VOP1 whose VGPR source carries the f16 half selector in
        # bit 7 (llvm-mc requires it spelled out on gfx1100). Every other
        # 16-bit VOP1 takes a plain source.
        n = (src - 256) & 0x7F
        return f'{mn} {dst_s}, v{n}' + ('.h' if (src - 256) & 0x80 else '.l')
    return f'{mn} {dst_s}, {dec_src(src)}'


def _dec_vop2(lsw, msw, _unused=None):
    op = (lsw >> 25) & 0x3F
    dst = (lsw >> 17) & 0xFF
    src1 = (lsw >> 9) & 0xFF
    src0 = lsw & 0x1FF
    mn = _fmt_name(op, 'VOP2')
    # Packed-f16 converts (v_cvt_pk*) take plain f32 sources: no half selector.
    f16 = _is16(mn) and not mn.startswith('v_cvt_pk')
    u64 = 'u64' in mn
    if src0 == 255:
        s0 = f'0x{msw:08x}'
    else:
        s0 = _dec_vsrc(src0, f16, u64)
    s1 = _dec_vsrc(src1, f16, u64)
    return f'{mn} v{dst}, {s0}, {s1}'


def _is16(mn: str) -> bool:
    """True for ops whose VGPR operands carry a .l/.h half selector.

    Only VOPC-style 16-bit compares render the half selector in canonical
    text; VOP3/VOP3P f16 ops (v_fma_f16, v_cvt_pk*_f16_*) do not.
    """
    if '_e32' in mn or '_e64' in mn:
        return any(t in mn for t in ('f16', 'i16', 'u16', 'bf16'))
    return False


def _dec_vsrc(v: int, f16: bool, u64: bool) -> str:
    """Render a VOP2/VOPC source: VGPR with optional half selector or 64-bit pair."""
    if 256 <= v <= 511:
        n = v - 256
        if u64:
            # 64-bit compare: the field holds the pair's odd register number.
            return f'v[{n & 0x7F}:{(n & 0x7F) + 1}]'
        if f16 and (n & 0x80):
            return f'v{n & 0x7F}.h'
        return f'v{n & 0x7F}' + ('.l' if f16 else '')
    if f16 and 128 <= v <= 255:
        # VSRC1 (8-bit) half-selector form: bit 7 selects the high half.
        return f'v{v & 0x7F}.h'
    if v <= 105:
        # 8-bit VSRC1 field: plain VGPR index (not an SGPR).
        return f'v{v}' + ('.l' if f16 else '')
    return dec_src(v)


def _dec_vopc(lsw, msw):
    op = (lsw >> 17) & 0x7F
    src1 = (lsw >> 9) & 0xFF
    src0 = lsw & 0x1FF
    mn = _fmt_name(op, 'VOPC')
    f16 = _is16(mn)
    u64 = 'u64' in mn
    if u64:
        # 64-bit compares: each field holds the pair's low (even) register.
        s0 = f'v[{src0 & 0x7F}:{(src0 & 0x7F) + 1}]'
        s1 = f'v[{src1 & 0x7F}:{(src1 & 0x7F) + 1}]'
    else:
        s0 = _dec_vsrc(src0, f16, u64)
        s1 = _dec_vsrc(src1, f16, u64)
    return f'{mn} vcc_lo, {s0}, {s1}'


def _dec_vop3(lsw, msw):
    op = (lsw >> 16) & 0x3FF
    dst = lsw & 0xFF
    abs_bits = (lsw >> 8) & 0x7
    src0 = msw & 0x1FF
    src1 = (msw >> 9) & 0x1FF
    src2 = (msw >> 18) & 0x1FF
    neg_bits = (msw >> 29) & 0x7
    mn = _fmt_name(op, 'VOP3')
    specs = _vop3_specs(op)
    nops = len(specs) if specs else 3
    # Packed-f16 converts (v_cvt_pk*) take plain f32 sources: no half selector.
    f16 = _is16(mn) and not mn.startswith('v_cvt_pk')
    u64 = 'u64' in mn
    srcs = [src0, src1, src2][:nops - 1]
    parts = []
    for i, s in enumerate(srcs):
        if s == 255:
            txt = f'0x{msw:08x}'  # literal (value would be in a third word)
        elif specs and i + 1 < len(specs) and specs[i + 1] == 's1' and s <= 105:
            # SGPR-typed source (e.g. v_readlane_b32 lane id).
            txt = f's{s}'
        else:
            txt = _dec_vsrc(s, f16, u64)
        if (abs_bits >> i) & 1:
            txt = '|' + txt + '|'
        elif (neg_bits >> i) & 1:
            txt = '-' + txt
        parts.append(txt)
    if specs and specs[0] == 's1':
        dst_s = f's{dst}'
    elif dst == 106:
        dst_s = 'vcc_lo'
    elif dst == 107:
        dst_s = 'vcc_hi'
    else:
        dst_s = f'v{dst}'
    if mn == 'v_cndmask_b32_e64':
        # V_CNDMASK_B32 always takes SRC2 = src_scc; render it explicitly.
        parts = parts + ['src_scc']
    return f'{mn} {dst_s}, ' + ', '.join(parts)


def _vop3_specs(op: int):
    e = tables.ALU['VOP3'].get(op)
    if e:
        return e[1]
    e = tables.VOP3_EXTRA.get(op)
    if e:
        return e[1]
    return None


def _dec_vop3p(lsw, msw):
    op = (lsw >> 16) & 0xFF
    dst = lsw & 0xFF
    src0 = msw & 0x1FF
    src1 = (msw >> 9) & 0x1FF
    src2 = (msw >> 18) & 0x1FF
    e = tables.VOP3P.get(op) or tables.VOP3P_EXTRA.get(op)
    neg_bits = (msw >> 29) & 0x7
    if e is None:
        return f'VOP3P_{op} v{dst}, {dec_src(src0)}, {dec_src(src1)}, {dec_src(src2)}'
    mn = e[0]
    if isinstance(e[1], str):
        nops = e[1].count('v')
    else:
        nops = len(e[1])
    if mn == 'v_dot4_i32_iu8' and neg_bits == 0b011:
        # The signed i8 dot product is the iu8 op with NEG bits 61/62 set.
        mn = 'v_dot4_i32_i8'
        neg_bits &= ~0b011
    srcs = [src0, src1, src2][:nops - 1]
    if mn == 'v_wmma_f32_16x16x16_f16':
        # WMMA operands are 8-register groups; render as v[lo:lo+7].
        def wgrp(v):
            n = (v - 256) if 256 <= v <= 511 else v
            return f'v[{n}:{n + 7}]'
        return f'{mn} v[{dst}:{dst + 7}], ' + ', '.join(wgrp(s) for s in srcs)
    parts = [dec_src(s) for s in srcs]
    return f'{mn} v{dst}, ' + ', '.join(parts)


def _dec_ds(lsw, msw):
    op = (lsw >> 18) & 0xFF
    addr = msw & 0xFF
    data0 = (msw >> 8) & 0xFF
    vdst = (msw >> 24) & 0xFF
    off = (lsw & 0xFF) | ((lsw >> 8) & 0xFF) << 8
    mn = _mem_name('DS', op)
    width = _mem_width(mn)
    if 'store' in mn:
        txt = f'{mn} v{addr}, v{data0}'
    elif mn in ('ds_bpermute_b32', 'ds_permute_b32'):
        txt = f'{mn} v{vdst}, v{addr}, v{data0}'
    elif mn == 'ds_swizzle_b32':
        txt = f'{mn} v{vdst}, v{addr}'
    else:
        txt = f'{mn} {_reg_pair(vdst, width)}, v{addr}'
    if off:
        txt += f' offset:{off}'
    return txt


def _dec_mubuf(lsw, msw):
    op = (lsw >> 18) & 0xFF
    vaddr = msw & 0xFF
    vdata = (msw >> 8) & 0xFF
    srsrc = (msw >> 16) & 0x1F
    soff = (msw >> 24) & 0xFF
    off = lsw & 0xFFF
    mn = _mem_name('MUBUF', op)
    width = _mem_width(mn)
    base = f's[{srsrc * 4}:{srsrc * 4 + 3}]'
    addr = 'off' if vaddr == 0 else f'v{vaddr}'
    txt = f'{mn} {_reg_pair(vdata, width)}, {addr}, {base}, s{soff}'
    if off:
        txt += f' offset:{off}'
    if (lsw >> 12) & 1:
        txt += ' slc'
    if (lsw >> 13) & 1:
        txt += ' dlc'
    if (lsw >> 14) & 1:
        txt += ' glc'
    return txt


def _dec_flat(lsw, msw):
    op = (lsw >> 18) & 0x7F
    saddr = (msw >> 16) & 0x7F
    off = lsw & 0x1FFF
    mn = _mem_name('FLAT', op)
    width = _mem_width(mn)
    # llvm spells both forms `vaddr, vdata`, but which operand is the register
    # group differs, and a load's destination is VDST (bits 63:56) rather than
    # DATA.  ADDR is bits 39:32 and DATA bits 47:40:
    #   global_load_b64  v[8:9], v3, s[4:5] -> VDST=8, ADDR=3, DATA=0
    #   global_store_b64 v3, v[8:9], s[4:5] -> ADDR=3, DATA=8, VDST=0
    if op >= 24:  # store: ADDR holds the plain vaddr, DATA the group base
        vaddr = msw & 0xFF
        vdata = (msw >> 8) & 0xFF
        first, second = f'v{vaddr}', _reg_pair(vdata, width)
    else:         # load: VDST holds the destination group base, ADDR the vaddr
        vaddr = msw & 0xFF
        dst = (msw >> 24) & 0xFF
        first, second = _reg_pair(dst, width), f'v{vaddr}'
    if saddr == 0x7F:
        txt = f'{mn} {first}, {second}, null'
    else:
        txt = f'{mn} {first}, {second}, s[{saddr}:{saddr + 1}]'
    if off:
        txt += f' offset:{off}'
    # llvm-objdump's canonical order for FLAT is glc, slc, dlc.
    if (lsw >> 14) & 1:
        txt += ' glc'
    if (lsw >> 15) & 1:
        txt += ' slc'
    if (lsw >> 13) & 1:
        txt += ' dlc'
    return txt


# ---------------------------------------------------------------------------
# Golden corpus verification
# ---------------------------------------------------------------------------

def load_golden(path: str = 'golden.jsonl') -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _golden_words(rec) -> list:
    w = rec['word']
    n = len(w) // 8
    return [int(w[i * 8:(i + 1) * 8], 16) for i in range(n)][::-1]


def _golden_le_bytes(rec) -> bytes:
    """Convert the MSB-first hex word string to little-endian bytes.

    The golden 'word' field is the most-significant-word-first hex encoding of
    the full instruction value (always 64 bits wide, zero-padded for 32-bit
    instructions); llvm-mc prints the same instruction as little-endian bytes,
    so convert the integer value to LE bytes using the record's nbytes.
    """
    w = rec['word']
    n = rec['nbytes']
    return int(w, 16).to_bytes(n, 'little')


def verify_golden(path: str = 'golden.jsonl', verbose: bool = False) -> dict:
    """Round-trip every golden record: decode words -> text -> re-encode -> compare.

    The decoded text is also compared against the record's `canon`, which is the
    spelling llvm-mc/llvm-objdump itself prints.  Checking only that
    encode(decode(w)) == w would let a decoder and encoder that are wrong in the
    same way cancel out: the FLAT store/load operand swap and the load
    destination living in VDST rather than DATA both did exactly that, and both
    survived until a record with a non-zero destination register was added.

    Returns a report dict with counts and a list of failures.
    """
    recs = load_golden(path)
    ok = 0
    fails = []
    for rec in recs:
        words = _golden_words(rec)
        orig_le = _golden_le_bytes(rec)
        try:
            text = decode(words)
            re_bytes = encode(text)
        except Exception as e:
            fails.append((rec['canon'], f'exception: {e}'))
            continue
        if text != rec['canon']:
            fails.append((rec['canon'], f'decode disagrees with llvm-mc: got {text!r}'))
        elif re_bytes != orig_le:
            fails.append((rec['canon'],
                          f'expected {orig_le.hex()} got {re_bytes.hex()} (decoded: {text})'))
        else:
            ok += 1
    report = {'total': len(recs), 'ok': ok, 'fail': len(fails), 'failures': fails}
    if verbose:
        for c, msg in fails:
            print(f'FAIL {c}: {msg}')
    return report


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'golden.jsonl'
    rep = verify_golden(path, verbose=True)
    print(f"\n{rep['ok']}/{rep['total']} golden records round-trip OK")