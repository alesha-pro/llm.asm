#!/usr/bin/env python3
"""Extract the x86 .rodata strings and %define constants of 06/src into gas
includes, so the ARM port never re-types a literal by hand (a mistyped
"<|im_start|>" once silently disabled three test cases -- memory RETRO, wave 4h).

  python3 extract_rodata.py            # writes strpool.inc and consts.inc
                                       # next to this script
Names are emitted .globl so other translation units of the port may use them.
Only the forms actually used by src/zapp_ai.asm are supported:
  name:  db "...", 0            (single line, and continuation lines of the
                                 form `  db "...", 0` appended to the previous
                                 label, as SYSTEM_PROMPT_SHORT does)
  %define NAME  0x1234 | 42 | NAME2+2
"""
import re, os, sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # arm64/

def strip_comment(line):
    out, q = '', None
    for ch in line:
        if q:
            out += ch
            if ch == q and not out.endswith('\\'):
                q = None
            continue
        if ch in '"\'':
            q = ch
            out += ch
            continue
        if ch == ';':
            break
        out += ch
    return out


def unescape(s):
    try:
        return s.encode('latin1').decode('unicode_escape').encode('latin1')
    except UnicodeDecodeError:
        # A literal backslash in a single-quoted NASM char list -- drivers.asm:1494
        # has db ..., '\', 'z', ... -- arrives here as a trailing 0x5c with nothing
        # after it to escape, and unicode_escape refuses an incomplete escape.
        # Appending one more backslash turns it into the complete escape for a
        # literal backslash, which decodes to exactly the byte the source meant.
        return (s + '\\').encode('latin1').decode('unicode_escape').encode('latin1')

def split_ops(rhs):
    """Split a db/dw operand list on top-level commas, keeping quoted strings
    intact:  db "%s", 10, 10, "Task: %s", 10, 0  ->  ['"%s"', '10', ...]."""
    out, cur, q = [], '', None
    for ch in rhs:
        if q:
            cur += ch
            if ch == q and not cur.endswith('\\'):
                q = None
            continue
        if ch in '"\'':
            q = ch
            cur += ch
            continue
        if ch == ',':
            out.append(cur.strip())
            cur = ''
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def ops_to_bytes(ops):
    """NASM db operands -> bytes.  A trailing bare 0 is the terminator the
    emitter appends itself, so it is dropped here."""
    b = bytearray()
    for o in ops:
        if o.startswith('"') or o.startswith("'"):
            b.extend(unescape(o[1:-1]))
        elif o.startswith('0x') or o.isdigit() or (o.startswith('-')):
            b.append(int(o, 0) & 0xFF)
        elif o:
            return None                  # an expression we do not model
    if b and b[-1] == 0:
        b = b[:-1]
    return b


def extract_strings(path):
    """Every `name: db ...` (and the form where the label sits on its own line
    with the db lines below it, and continuations) -> {name: bytes}."""
    txt = open(path, encoding='utf-8', errors='replace').read()
    out, order = {}, []
    cur = None
    for raw in txt.split('\n'):
        line = strip_comment(raw)
        m = re.match(r'^([A-Za-z_][\w]*):\s*$', line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, bytearray())
            if cur not in order:
                order.append(cur)
            continue
        m = re.match(r'^([A-Za-z_][\w]*):\s+db\s+(.*?)\s*$', line)
        if m:
            cur = m.group(1)
            b = ops_to_bytes(split_ops(m.group(2)))
            if b is None:
                cur = None
                continue
            if cur not in out:
                order.append(cur)
            out[cur] = bytearray(b)
            continue
        m = re.match(r'^\s+db\s+(.*?)\s*$', line)
        if m and cur is not None and cur in out:
            b = ops_to_bytes(split_ops(m.group(1)))
            if b is None:
                cur = None
                continue
            out[cur].extend(b)
            continue
        if line.strip() and not line.strip().startswith(';') and not re.match(r'^\s*align', line):
            cur = None
    return out, order


def extract_defines(files):
    vals, order = {}, []
    for f in files:
        if not os.path.exists(f):
            continue
        for line in open(f, encoding='utf-8', errors='replace'):
            m = re.match(r'\s*%define\s+([A-Za-z_]\w*)\s+(\S.*?)\s*$', strip_comment(line))
            if not m:
                continue
            name, rhs = m.group(1), m.group(2).split(';')[0].strip()
            try:
                v = int(rhs, 0)
            except ValueError:
                m2 = re.match(r'^([A-Za-z_]\w*)\s*([+-])\s*(\w+)$', rhs)
                if m2 and m2.group(1) in vals:
                    v = vals[m2.group(1)] + int(m2.group(3), 0) * (1 if m2.group(2) == '+' else -1)
                elif re.match(r'^[0-9A-Fa-fx+*/() -]+$', rhs):
                    v = int(eval(rhs, {'__builtins__': {}}, {}))   # 160*120 and friends
                else:
                    continue
            if name not in vals:
                order.append(name)
            vals[name] = v
    return vals, order

strings, sorder = {}, []
# zapp_demos_broken.inc holds the demo prompt/uasm blobs the menu hands to
# run_ai_pipeline (x86 src:4126, 4262, 4355 lea them).  It is a separate file with
# its own labels, so scanning zapp_ai.asm alone never saw DEMO_PF_OCEAN_PROMPT and
# the port would have had to hand-transcribe 385 lines of string data.
# drivers.asm contributes hex_digits, the 16-byte nibble table serial_write_hex64
# indexes.  It was already in the constant list below, which made the omission
# easy to miss: a file can be scanned for %define and still never be scanned for
# db, and the two lists grew independently.
# Every source file that can contribute a db string, not just the ones someone
# happened to remember.  The list grew one file at a time and each omission was
# silent: hex_digits (drivers.asm) and the eight s_ev_* labels (frame160.asm) were
# both missing for rounds before anything complained, because a missing string only
# surfaces as an undefined reference at link time -- and only if the function that
# uses it has already been ported.  `have` below removes whatever the arm64 tree
# already defines, so scanning everything is safe; the four original names stay
# first so that a name defined in two sources still resolves to the same one it
# resolved to before.
_PREFER = ('zapp_ai.asm', 'zapp_llm.asm', 'zapp_demos_broken.inc', 'drivers.asm')
_rest = sorted(f for f in os.listdir(SRC) if f.endswith(('.asm', '.inc')))
SRC_LIST = list(_PREFER) + [f for f in _rest if f not in _PREFER]
for srcname in SRC_LIST:
    st, so = extract_strings(os.path.join(SRC, srcname))
    for n in so:
        if n not in strings:
            strings[n] = st[n]
            sorder.append(n)

# Names the port already defines by hand (the digit tables, the "(null)" and ""
# placeholders) or through tok.inc must not be emitted twice, otherwise the link
# fails with a duplicate symbol.  Anything already defined in an arm64 source or
# include is skipped and reported.
have = set()
for root in (OUT, os.path.join(OUT, '..', '..', 'shared', 'arm64')):
    for fn in os.listdir(root):
        # the generated files are not a source of truth: scanning consts.inc
        # would put its own names into `have` and suppress every constant
        if fn.endswith(('.S', '.inc')) and fn not in ('strpool.inc', 'consts.inc'):
            for line in open(os.path.join(root, fn), encoding='utf-8', errors='replace'):
                m = re.match(r'^([A-Za-z_][\w]*):', line)
                if m:
                    have.add(m.group(1))
                # A hand-written .set/.equ only collides with a generated one if
                # the two end up in the SAME assembly unit.  A .set in a sibling
                # .S file is unit-local and never conflicts at link time, so
                # counting it would suppress a constant the port genuinely needs:
                # ZAPP_MAX_CPUS lives in zapp_smp.S and zapp_ai.S cannot see it,
                # yet the first version of this filter dropped it (round 102).
                # .inc files are textually included, so theirs do count.
                m2 = re.match(r'\s*\.(?:set|equ)\s+([A-Za-z_]\w*)', line)
                if m2 and fn.endswith('.inc'):
                    have.add(m2.group(1))
skipped = [n for n in sorder if n in have]
sorder = [n for n in sorder if n not in have]
print('skipped (already defined in the arm64 tree): %s' % ', '.join(skipped))
with open(os.path.join(OUT, 'strpool.inc'), 'w') as f:
    f.write('/* auto-generated by extract_rodata.py from src/zapp_ai.asm -- do not hand-edit */\n')
    n = 0
    for name in sorder:
        b = bytes(strings[name])
        if not b:
            continue
        f.write('    .globl %s\n%s:\n' % (name, name))
        for i in range(0, len(b), 16):
            f.write('    .byte ' + ', '.join('0x%02x' % c for c in b[i:i+16]) + '\n')
        f.write('    .byte 0x00\n')
        n += 1
print('strpool.inc: %d strings' % n)

# The C model has to format exactly the same strings, so they are emitted as a
# header too: no hand-typed literal on either side of the comparison.
with open(os.path.join(OUT, 'strpool.h'), 'w') as f:
    f.write('/* auto-generated by extract_rodata.py -- do not hand-edit */\n')
    for name in sorder:
        blob = bytes(strings[name])
        if not blob:
            continue
        f.write('static const char %s[] = {%s,0};\n'
                % (name, ','.join(str(c) for c in blob)))
print('strpool.h written for the C model')

incfiles = [os.path.join(SRC, x) for x in ('constants.inc', 'drivers.asm', 'zapp_ai.asm', 'kernel.asm')]
vals, order = extract_defines(incfiles)
# A prefix whitelist was standing in for a real duplicate check.  It had to be
# extended twice -- PROMPT_BUF_SIZE/UASM_BUF_SIZE/HUD_LINE_SIZE (round 100), then
# MB_BOOTLOADER_MAGIC/ARENA_NEED_BYTES (round 102) -- and a fourth constant was
# always going to appear, because "which families does the port happen to use
# today" is not a rule.  `have` now covers hand-written .set/.equ as well as
# labels, so it can do the job the whitelist was guessing at: emit every constant
# the sources define, minus the names the port already claims.
taken = [k for k in order if k in have]
want = [k for k in order if k not in have]
if taken:
    print('consts skipped (already defined in the arm64 tree): %s' % ', '.join(taken))
# Constants whose x86 value is right for x86 and wrong here.  An override is EMITTED
# rather than skipped, because the port still references the name -- skipping would
# leave it undefined.  Attaching the reason to the emitted line is the point: it
# survives regeneration, which patching consts.inc by hand would not, since that file
# is rewritten on every run and a fix there is correct today and gone tomorrow.
#
# PHYS_DIRECT_BASE -- the base of the kernel's direct map.  x86 starts its direct map
# at 512 GiB.  boot.S:77-95 builds an IDENTITY map instead (L1[i] = (i<<30)|0x401,
# i in 0..36), so physical and virtual are the same number and the base is zero.
# Carrying 512 GiB over was worse than merely wrong: TCR.T0SZ=25 caps the VA at
# 2^39 = exactly 512 GiB, so PHYS_DIRECT_BASE became the FIRST address that cannot be
# translated at all.  The five nvdimm probes (4..8 GiB) sat comfortably inside the
# identity map the whole time -- only the base added to them was unreachable.  It
# survived two rounds of check_abi and a clean link because an unmapped address is a
# property of the page tables, not of the instruction, and nothing static can see it.
ARCH_OVERRIDE = {
    'PHYS_DIRECT_BASE': (0, 'identity map, boot.S:77-95'),
}
with open(os.path.join(OUT, 'consts.inc'), 'w') as f:
    f.write('/* auto-generated by extract_rodata.py from src/*.inc and src/*.asm -- do not hand-edit */\n')
    for k in want:
        if k in ARCH_OVERRIDE:
            v, why = ARCH_OVERRIDE[k]
            f.write('    .set %s, %d            /* ARCH OVERRIDE of the x86 value: %s */\n'
                    % (k, v, why))
        else:
            f.write('    .set %s, %d\n' % (k, vals[k]))
print('consts.inc: %d constants (%s...)' % (len(want), ', '.join(want[:6])))
missing = [k for k in ('VIEW_X', 'VIEW_Y', 'VIEW_W', 'VIEW_H') if k not in vals]
if missing:
    sys.exit('missing constants: %s' % missing)
